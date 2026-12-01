"""F44 inference-only Kakuna construction and per-battle native recurrent state.

The CPU attention implementation preserves the declared graph and BF16 boundary,
not a claim of bitwise parity with CUDA FlashAttention. No Experiment, optimizer,
training dataset, server, or network checkpoint lookup is constructed.
"""
from pathlib import Path
import hashlib
import time

import gin
import numpy as np
import torch
from amago.agent import MultiTaskAgent
from amago.envs.amago_env import SequenceWrapper
from amago.cli_utils import use_config
from amago.nets.traj_encoders import TformerTrajEncoder
from amago.nets.transformer import Cache, TformerHiddenState
from metamon.rl.pretrained import Kakuna
from metamon.rl.metamon_to_amago import make_placeholder_env, MetamonPerceiverTstepEncoder, MetamonDiscrete
from amago.nets.policy_dists import _Categorical

from .attention import F44Attention

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / 'artifacts/vendor/metamon-f43-weights/kakuna/ckpts/policy_weights/policy_epoch_34.pt'
CHECKPOINT_SHA256 = '7e7474d5b2ec6624afdeb29a7cf1dc5c84817d5aee8ec39c1d35a153b18df26c'


def state_digest(policy):
    digest = hashlib.sha256()
    for name, value in sorted(policy.state_dict().items()):
        array = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(tuple(array.shape)).encode()); digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class LegalMetamonDiscrete(MetamonDiscrete):
    """Condition native clipped probabilities on finite masked logits, before sampling.

    Upstream floors zero masked probabilities to 0.001. This explicitly named F44
    inference adaptation removes that illegal mass and preserves all legal ratios.
    It adds no parameters and never resamples or falls back after a draw.
    """
    def forward(self, vec, log_dict=None):
        legal = torch.isfinite(vec)
        if torch.isnan(vec).any() or torch.isposinf(vec).any() or not legal.any(-1).all():
            raise ValueError('Nonfinite or all-masked F44 action logits')
        native = super().forward(vec, log_dict=log_dict)
        self.last_removed_mass = (native.probs * ~legal).sum(-1).detach()
        probs = native.probs.masked_fill(~legal, 0.0)
        return _Categorical(probs=probs / probs.sum(-1, keepdim=True))


class KakunaRuntime:
    def __init__(self, checkpoint=CHECKPOINT, threads=4):
        started = time.perf_counter()
        checkpoint = Path(checkpoint)
        with checkpoint.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != CHECKPOINT_SHA256:
                raise ValueError('Kakuna34 checkpoint hash mismatch')
        torch.set_num_threads(threads)
        self.device = torch.device('cpu')
        self.spec = Kakuna()
        gin.clear_config()
        use_config(self.spec.base_config | {'MetamonDiscrete.temperature': 1.0},
                   [self.spec.model_gin_config_path, self.spec.train_gin_config_path], finalize=False)
        # Apply after upstream files, which explicitly bind FlashAttention.
        gin.bind_parameter('traj_encoders.TformerTrajEncoder.attention_type', F44Attention)
        placeholder = SequenceWrapper(make_placeholder_env(self.spec.observation_space, self.spec.action_space), save_trajs_to=None)
        self.policy = MultiTaskAgent(tstep_encoder_type=MetamonPerceiverTstepEncoder,
            traj_encoder_type=TformerTrajEncoder, obs_space=placeholder.rl2_space['obs'],
            rl2_space=placeholder.rl2_space['rl2'], action_space=placeholder.action_space, max_seq_len=128)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.spec._validate_checkpoint(state, self.policy.state_dict())
        self.policy.load_state_dict(state, strict=True)
        self.policy.on_checkpoint_loaded(is_resume=False)
        original_dist = self.policy.actor.policy_dist
        self.policy.actor.policy_dist = LegalMetamonDiscrete(d_action=13,
            temperature=original_dist.temperature, clip_prob_low=original_dist.clip_prob_low,
            clip_prob_high=original_dist.clip_prob_high)
        self.policy.to(self.device).eval().requires_grad_(False)
        if any(module.training for module in self.policy.modules()):
            raise ValueError('Training mode in frozen inference model')
        self.initial_state_hash = state_digest(self.policy)
        self.tensor_elements = sum(value.numel() for value in state.values())
        self.tensor_keys = len(state)
        del state
        self.last_probabilities = None
        self.policy.actor.register_forward_hook(self._capture_probabilities)
        self.load_seconds = time.perf_counter() - started

    def _capture_probabilities(self, module, arguments, output):
        self.last_probabilities = output.probs.detach().clone()

    def fresh_hidden(self):
        encoder = self.policy.traj_encoder
        def cache():
            return Cache(device=self.device, dtype=torch.bfloat16, layers=encoder.n_layers,
                         batch_size=1, max_seq_len=encoder.max_seq_len,
                         n_heads=encoder.n_heads, head_dim=encoder.head_dim)
        return TformerHiddenState(cache(), cache(), torch.zeros(1, dtype=torch.int32, device=self.device))

    def episode(self, seed):
        return KakunaEpisode(self, seed)

    def verify_frozen(self):
        actual = state_digest(self.policy)
        if actual != self.initial_state_hash:
            raise ValueError('Frozen Kakuna state changed during inference')
        return actual


class KakunaEpisode:
    def __init__(self, runtime, seed):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Expected fixed unsigned32 episode actor seed')
        self.runtime = runtime
        self.hidden = runtime.fresh_hidden()
        self.rng_state = torch.Generator(device='cpu').manual_seed(seed).get_state()
        self.previous_action = None
        self.timestep = 0
        self.inference_seconds = 0.0
        self.last_attempt = None

    def step(self, prepared):
        if prepared is None:
            raise ValueError('Waiting frame must not enter native inference')
        obs = {key: torch.as_tensor(np.asarray(value)).unsqueeze(0).unsqueeze(0)
               for key, value in prepared.observation.items()}
        rl2 = torch.zeros((1, 1, 14), dtype=torch.float32)
        rl2[0, 0, 0] = prepared.reward
        if self.previous_action is not None:
            rl2[0, 0, 1 + self.previous_action] = 1.0
        times = torch.tensor([[[self.timestep]]], dtype=torch.int64)
        began = time.perf_counter()
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.rng_state)
            actions, self.hidden = self.runtime.policy.get_actions(
                obs=obs, rl2s=rl2, time_idxs=times, hidden_state=self.hidden, sample=True)
            self.rng_state = torch.get_rng_state().clone()
        elapsed = time.perf_counter() - began
        action = int(actions.item())
        probabilities = self.runtime.last_probabilities[0, 0, -1].float().cpu().numpy()
        self.last_attempt = {'native_action': action, 'probabilities': probabilities.tolist(),
            'timestep': self.timestep, 'removed_illegal_mass':
                self.runtime.policy.actor.policy_dist.last_removed_mass[0,0,-1].item()}
        if (probabilities.shape != (13,) or not np.isfinite(probabilities).all()
                or not np.isclose(probabilities.sum(), 1.0, atol=1e-5)
                or not 0 <= action < 13 or prepared.native_to_local[action] < 0):
            raise ValueError('Invalid native sampled distribution/action; no redraw')
        if np.any(probabilities[np.asarray(prepared.native_to_local) < 0] != 0):
            raise ValueError('Native distribution assigned mass to masked actions')
        result = {'native_action': action, 'probabilities': probabilities.tolist(),
                  'timestep': self.timestep, 'reward_input': float(prepared.reward),
                  'previous_native_action': self.previous_action,
                  'cache_length_after': int(self.hidden.seq_lens.item()), 'seconds': elapsed,
                  'removed_illegal_mass': self.last_attempt['removed_illegal_mass']}
        self.previous_action = action
        self.timestep += 1
        self.inference_seconds += elapsed
        return result
