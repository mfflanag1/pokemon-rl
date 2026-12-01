"""Stage 2 v2 self-play PPO + R-NaD + PFSP trainer for Maxcalibur's structured transformer.

Upgrades over Stage 1 (scripts/selfplay-train-transformer.py):
  1. Stage 2 v2 encoder (python/pokemon_stage2_encoder.py): exact 851-move Pikapro dex attributes,
     Gen 9 plain & Tera damage/KO projections, leak-free foe Attack, switch-in threats, hazard costs,
     Tailwind/Trick Room speed order, and strict Showdown HP quantization.
  2. Stage 2 v2 model (python/pokemon_stage2_model.py): Pre-RMSNorm + QK-Norm bidirectional transformer
     with BF16 context-conditioned 2-layer action heads.
  3. Throughput optimizations for TPU v5e1:
       - Zero-copy double-buffered pools: pool_self (pure self-play) + pool_league (PFSP rival),
         overlapped via a worker thread so CPU stepping/encoding runs concurrently with TPU inference.
       - Async-pipelined single-minibatch @jax.jit update_step (overlaps CPU indexing & PCIe transfer
         with TPU MXU compute).
       - 1/4-subsampled aux heads + single-scatter multi-label move BCE (~16x less aux HBM traffic).
  4. SOTA RL upgrades:
       - R-NaD (Regularized Nash Dynamics / FTRL): exact analytical KL(pi_theta || stop_gradient(pi_reg))
         toward a smooth EMA regularization policy params_reg inside update_step (zero extra PCIe transfer,
         zero Monte-Carlo variance, damps rock-paper-scissors self-play cycles).
       - PFSP (Prioritized Fictitious Self-Play, AlphaStar): prioritizes historical league checkpoints
         proportional to (1 - winrate)^p.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import signal
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pikapro
from pikapro import rl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pokemon_stage2_encoder import (  # noqa: E402
    BattlePoolStateEncoderV2,
    EVENT_CONT_DIM,
    EVENT_IDS_DIM,
    FIELD_CONT_DIM,
    FORMAT,
    MON_CONT_DIM,
    MON_IDS_DIM,
    MOVE_CONT_DIM,
    MOVE_IDS_DIM,
    N_EVENTS,
    VOCAB_SIZES,
)
from pokemon_stage2_model import (  # noqa: E402
    PRESETS,
    count_params,
    forward,
    init_params,
    load_checkpoint,
    load_trainer_state,
    save_checkpoint,
    save_trainer_state,
)

BUILTIN = ("random", "max_base_power", "simple_heuristics")
REQ_WAIT = pikapro.REQUEST_CODES.index("wait")
OBS_KEYS = ("field_ids", "field_cont", "mon_ids", "mon_cont", "move_ids", "move_cont", "ev_ids", "ev_cont")
AUX_KEYS = ("aux_opp_seen", "aux_opp_untera", "aux_opp_item", "aux_opp_ability", "aux_opp_tera", "aux_opp_moves")


def gae(value, reward, done, valid, last_value, gamma, lam):
    """Advantages on each player's own decisions; wait rounds are skipped."""
    advantage = np.zeros_like(value)
    next_value, next_adv, carry = last_value.copy(), np.zeros_like(last_value), np.zeros_like(last_value)
    for t in range(len(value) - 1, -1, -1):
        d = done[t][:, None]
        next_value = np.where(d, 0.0, next_value)
        next_adv = np.where(d, 0.0, next_adv)
        carry = np.where(d, reward[t], carry)
        a = carry + gamma * next_value - value[t] + gamma * lam * next_adv
        advantage[t] = a
        ok = valid[t]
        next_value = np.where(ok, value[t], next_value)
        next_adv = np.where(ok, a, next_adv)
        carry = np.where(ok, 0.0, carry)
    return advantage


def make_sample_fn(n_heads: int, use_bf16: bool = False):
    @jax.jit
    def sample_fn(params, obs_dict, masks, key):
        flat_obs = {k: v.reshape(-1, *v.shape[masks.ndim - 1:]) for k, v in obs_dict.items()}
        logits, value = forward(params, flat_obs, n_heads, with_aux=False, use_bf16=use_bf16)
        logits = logits.reshape(masks.shape)
        value = value.reshape(masks.shape[:-1])
        log_probs = jax.nn.log_softmax(jnp.where(masks, logits, jnp.float32(-1e9)), axis=-1)
        actions = jax.random.categorical(key, log_probs, axis=-1)
        logp = jnp.take_along_axis(log_probs, actions[..., None], -1)[..., 0]
        return actions, logp, value
    return sample_fn


def _masked_ce(logits, targets, mask):
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    w = (mask & (targets > 0)).astype(jnp.float32)
    return (nll * w).sum() / jnp.maximum(w.sum(), jnp.float32(1.0))


def _masked_moves_bce(logits, move_targets, seen_mask):
    """Single-scatter multi-label BCE over NUM_MOVES for each revealed foe mon's 4 true move IDs."""
    b_ix = jnp.arange(logits.shape[0])[:, None, None]
    m_ix = jnp.arange(logits.shape[1])[None, :, None]
    target_mh = jnp.zeros(logits.shape, dtype=jnp.float32).at[b_ix, m_ix, move_targets].set(1.0).at[..., 0].set(0.0)
    pos_w = jnp.float32(25.0)
    bce = jnp.maximum(logits, 0.0) - logits * target_mh + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    weighted = bce * jnp.where(target_mh > 0.5, pos_w, jnp.float32(1.0))
    per_mon = weighted[..., 1:].mean(axis=-1)
    w = seen_mask.astype(jnp.float32)
    return (per_mon * w).sum() / jnp.maximum(w.sum(), jnp.float32(1.0))


def make_update_step_fn(
    n_heads: int,
    clip: float,
    value_coef: float,
    entropy_coef: float,
    kl_uniform_coef: float,
    aux_coef: float,
    aux_batch: int,
    rnad_batch: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    warmup_steps: int,
    use_bf16: bool = False,
):
    def loss_fn(params, params_reg, eta_eff, obs, mask, action, old_logp, advantage, target, aux_t, opp_act, opp_act_valid):
        logits, value, aux = forward(params, obs, n_heads, with_aux=True, use_bf16=use_bf16, aux_batch=aux_batch)
        logs = jax.nn.log_softmax(jnp.where(mask, logits, jnp.float32(-1e9)), axis=-1)
        act_logp = jnp.take_along_axis(logs, action[:, None], 1)[:, 0]
        ratio = jnp.exp(act_logp - old_logp)
        adv = (advantage - advantage.mean()) / (advantage.std() + jnp.float32(1e-8))
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv).mean()

        probs = jnp.where(mask, jnp.exp(logs), jnp.float32(0.0))
        entropy = -jnp.where(mask, probs * logs, jnp.float32(0.0)).sum(-1).mean()
        n_legal = jnp.maximum(mask.sum(-1).astype(jnp.float32), jnp.float32(1.0))
        kl_unif = (-jnp.where(mask, logs, jnp.float32(0.0)).sum(-1) / n_legal - jnp.log(n_legal)).mean()

        value_loss = jnp.float32(0.5) * ((value - target) ** 2).mean()
        kl = (old_logp - act_logp).mean()

        # Analytical R-NaD / FTRL Nash regularization KL(pi_theta || stop_gradient(pi_reg)) on leading rnad_batch slice
        if rnad_batch > 0:
            obs_r = {k: v[:rnad_batch] for k, v in obs.items()}
            reg_logits, _ = forward(jax.lax.stop_gradient(params_reg), obs_r, n_heads, with_aux=False, use_bf16=use_bf16)
            reg_logits = jax.lax.stop_gradient(reg_logits)
            m_r = mask[:rnad_batch]
            reg_logs = jax.nn.log_softmax(jnp.where(m_r, reg_logits, jnp.float32(-1e9)), axis=-1)
            rnad_kl = jnp.where(m_r, probs[:rnad_batch] * (logs[:rnad_batch] - reg_logs), jnp.float32(0.0)).sum(-1).mean()
        else:
            rnad_kl = jnp.float32(0.0)

        # Auxiliary heads computed on leading aux_batch slice
        l_item = _masked_ce(aux["item"], aux_t["aux_opp_item"], aux_t["aux_opp_seen"])
        l_abil = _masked_ce(aux["ability"], aux_t["aux_opp_ability"], aux_t["aux_opp_seen"])
        l_tera = _masked_ce(aux["tera"], aux_t["aux_opp_tera"], aux_t["aux_opp_untera"])
        l_moves = _masked_moves_bce(aux["moves"], aux_t["aux_opp_moves"], aux_t["aux_opp_seen"])
        opp_logp = jax.nn.log_softmax(aux["opp_act"], axis=-1)
        opp_nll = -jnp.take_along_axis(opp_logp, jnp.clip(opp_act, 0, 14)[:, None], axis=-1)[:, 0]
        ow = opp_act_valid.astype(jnp.float32)
        l_opp = (opp_nll * ow).sum() / jnp.maximum(ow.sum(), jnp.float32(1.0))

        aux_loss = l_item + l_abil + l_tera + l_moves + l_opp
        total = (actor + value_coef * value_loss - entropy_coef * entropy
                 + kl_uniform_coef * kl_unif + eta_eff * rnad_kl + aux_coef * aux_loss)
        return total, jnp.stack([actor, value_loss, entropy, kl, aux_loss, kl_unif, rnad_kl])

    @jax.jit
    def update_step(params, m, v, params_reg, t, eta_eff, batch):
        (_, aux_m), g = jax.value_and_grad(loss_fn, has_aux=True)(params, params_reg, eta_eff, *batch)
        gnorm = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)) + jnp.float32(1e-12))
        scale = jnp.minimum(jnp.float32(1.0), jnp.float32(grad_clip) / gnorm)
        g = jax.tree.map(lambda x: x * scale, g)

        t = t + jnp.int32(1)
        tf = t.astype(jnp.float32)
        step_lr = jnp.float32(lr) * jnp.minimum(jnp.float32(1.0), tf / jnp.float32(max(warmup_steps, 1)))
        m = jax.tree.map(lambda a, b: jnp.float32(0.9) * a + jnp.float32(0.1) * b, m, g)
        v = jax.tree.map(lambda a, b: jnp.float32(0.999) * a + jnp.float32(0.001) * b * b, v, g)
        bc1 = jnp.float32(1.0) - jnp.float32(0.9) ** tf
        bc2 = jnp.float32(1.0) - jnp.float32(0.999) ** tf

        def upd(pw, a, b):
            wd = jnp.float32(weight_decay) * pw if pw.ndim >= 2 else jnp.float32(0.0)
            return pw - step_lr * ((a / bc1) / (jnp.sqrt(b / bc2) + jnp.float32(1e-8)) + wd)

        params = jax.tree.map(upd, params, m, v)
        return params, m, v, t, aux_m

    return update_step


@jax.jit
def ema_update(params_reg, params_dev, tau):
    t = jnp.float32(tau)
    return jax.tree.map(lambda r, p: (jnp.float32(1.0) - t) * r + t * p, params_reg, params_dev)


def evaluate_builtins(params_dev, sample_fn, opponent: str, seed: int, n: int, threads: int) -> float:
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=seed, opponent=opponent,
                    masks="joint", switch_by="position", autoreset="next_step")
    enc = BattlePoolStateEncoderV2(n)
    eval_key = jax.random.key(seed)
    step = env.reset()
    open_, wins = np.ones(n, bool), 0

    pokes = np.empty((n, 2, 6, len(pikapro.POKEMON_COLUMNS)), np.int32)
    sides = np.empty((n, 2, len(pikapro.SIDE_COLUMNS)), np.int32)
    field = np.empty((n, len(pikapro.FIELD_COLUMNS)), np.int32)
    reqs = np.empty((n, 2), np.int8)
    done_mask = np.zeros(n, bool)

    while open_.any():
        for i in range(n):
            b = env.battle(i)
            p, s, f = b.arrays()
            pokes[i], sides[i], field[i] = p, s, f
            reqs[i, 0] = pikapro.REQUEST_CODES.index(b.request_kind(0))
            reqs[i, 1] = pikapro.REQUEST_CODES.index(b.request_kind(1))
        full_masks = np.zeros((n, 2, 15), bool)
        full_masks[:, 0] = step.masks[:, 0]
        obs_all = enc.encode(pokes, sides, field, full_masks, reqs, done=done_mask, return_aux=False)
        obs_p0 = {k: obs_all[k][:, 0] for k in OBS_KEYS}
        eval_key, sub = jax.random.split(eval_key)
        acts, _, _ = sample_fn(params_dev, obs_p0, step.masks[:, 0], sub)
        step = env.step(np.asarray(acts, np.int64))
        ended = step.done & open_
        wins += int((step.winner[ended] == 0).sum())
        open_ &= ~ended
        done_mask = np.asarray(step.done, bool)
    return round(wins / n, 4)


def pick_pfsp_rival(ckpt_pool: list[Path], pfsp_wr: dict[str, float], rng: np.random.Generator, pfsp_pow: float) -> Path:
    k = len(ckpt_pool)
    if k == 1:
        return ckpt_pool[0]
    wrs = np.array([np.clip(pfsp_wr.get(p.name, 0.5), 0.02, 0.98) for p in ckpt_pool], np.float64)
    hard = (1.0 - wrs) ** pfsp_pow
    hard_p = hard / max(hard.sum(), 1e-12)
    probs = 0.85 * hard_p + 0.15 * (1.0 / k)
    probs /= probs.sum()
    return ckpt_pool[int(rng.choice(k, p=probs))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="base")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--n", type=int, default=1024, help="total parallel battles (split into pool_self + pool_league)")
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--aux-frac", type=float, default=0.25, help="fraction of each minibatch evaluated by aux heads")
    ap.add_argument("--rnad-frac", type=float, default=0.5, help="fraction of each minibatch evaluated by R-NaD KL")
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--kl-uniform", type=float, default=0.0015)
    ap.add_argument("--aux-coef", type=float, default=0.1)
    ap.add_argument("--rnad-eta", type=float, default=0.05, help="R-NaD analytical KL(pi||pi_reg) strength")
    ap.add_argument("--rnad-tau", type=float, default=0.005, help="R-NaD EMA update rate for params_reg per iter")
    ap.add_argument("--rnad-warmup", type=int, default=500, help="iterations to linearly ramp R-NaD eta from 0")
    ap.add_argument("--league", type=float, default=0.30, help="fraction of battles in pool_league vs PFSP rival")
    ap.add_argument("--pfsp-pow", type=float, default=2.0)
    ap.add_argument("--snapshot-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    use_bf16 = (jax.default_backend() != "cpu") if a.dtype == "auto" else (a.dtype == "bf16")
    aux_batch = max(1, int(round(a.minibatch * a.aux_frac)))
    rnad_batch = int(round(a.minibatch * a.rnad_frac)) if a.rnad_eta > 0 else 0

    run = Path(a.run)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cfg = dict(PRESETS[a.preset])

    resuming = a.resume and (run / "latest.npz").exists()
    m = v = params_reg = None
    t = jnp.int32(0)
    jax_key = jax.random.key(a.seed)
    env_seed, resume_count = a.seed, 0
    pfsp_wr: dict[str, float] = {}

    if resuming:
        params_host, meta = load_checkpoint(run / "latest.npz")
        cfg = dict(meta["model_cfg"])
        iteration, games_total = int(meta["iteration"]), int(meta["games"])
        state_path = run / "trainer_state.npz"
        if state_path.exists():
            m, v, params_reg, t, rng_state, jax_key, state_meta = load_trainer_state(state_path, params_host)
            rng.bit_generator.state = rng_state
            resume_count = int(state_meta.get("resume_count", 0)) + 1
            pfsp_wr = dict(state_meta.get("pfsp_wr") or {})
            print(f"resumed iter {iteration} ({games_total:,} games, adam_t={int(t)}, resume #{resume_count})", flush=True)
        else:
            resume_count = 1
            jax_key = jax.random.key(a.seed + iteration)
            print(f"resumed iter {iteration} ({games_total:,} games) without trainer_state.npz", flush=True)
        env_seed = int(rng.integers(1, 2**31 - 1))
    else:
        params_host = init_params(cfg, seed=a.seed)
        iteration, games_total = 0, 0
        n_params = count_params(params_host)
        (run / "config.json").write_text(json.dumps(dict(
            vars(a), model_cfg=cfg, arch="stage2-transformer", format=FORMAT,
            pikapro=getattr(pikapro, "__version__", "0.2.0"), jax=jax.__version__,
            backend=jax.default_backend(), device=str(jax.devices()[0]),
            params=n_params, vocab_sizes=VOCAB_SIZES, aux_batch=aux_batch, rnad_batch=rnad_batch,
        ), indent=1))
        print(f"init Stage 2 v2 transformer ({a.preset}, bf16={use_bf16}): {n_params:,} params on {jax.devices()[0]}", flush=True)

    params_dev = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params_host)
    if m is None:
        m = jax.tree.map(jnp.zeros_like, params_dev)
        v = jax.tree.map(jnp.zeros_like, params_dev)
    if params_reg is None:
        params_reg = jax.tree.map(lambda x: jnp.array(x, copy=True), params_dev)

    sample_fn = make_sample_fn(cfg["n_heads"], use_bf16=use_bf16)
    update_step = make_update_step_fn(
        cfg["n_heads"], 0.2, 0.5, a.entropy, a.kl_uniform, a.aux_coef, aux_batch, rnad_batch,
        a.lr, a.weight_decay, a.grad_clip, a.warmup_steps, use_bf16=use_bf16,
    )

    # Zero-copy double-buffered pools: pool_self (N_self pure self-play) + pool_lg (N_lg league battles)
    N, T = a.n, a.rounds
    N_lg = max(1, int(round(a.league * N))) if a.league > 0 else N // 2
    N_self = N - N_lg
    assert N_self >= 1 and N_lg >= 1

    pool_self = pikapro.BattlePool(FORMAT, "sets", n=N_self, seed=env_seed, threads=a.threads, autoreset="same_step")
    pool_lg = pikapro.BattlePool(FORMAT, "sets", n=N_lg, seed=env_seed + 100003, threads=a.threads, autoreset="same_step")
    pool_self.reset()
    pool_lg.reset()
    enc_self = BattlePoolStateEncoderV2(N_self)
    enc_lg = BattlePoolStateEncoderV2(N_lg)

    def _init_pool(pool, enc):
        pokes, sides, field = pool.state()
        masks = np.asarray(pool.masks("choice"), bool)
        reqs = np.asarray(pool.requests(), np.int8)
        obs = enc.encode(pokes, sides, field, masks, reqs, done=None, return_aux=True)
        return obs, masks, reqs

    pend_s, masks_s, reqs_s = _init_pool(pool_self, enc_self)
    pend_l, masks_l, reqs_l = _init_pool(pool_lg, enc_lg)

    def _step_pool(pool, enc, acts, valid):
        step_acts = np.where(valid, acts, -1)
        _status, done_step, winner, _reason = pool.step(step_acts)
        done_b = np.asarray(done_step, bool)
        win_b = np.asarray(winner, np.int8)
        rew = np.zeros(acts.shape, np.float32)
        p0_win = done_b & (win_b == 0)
        p1_win = done_b & (win_b == 1)
        rew[p0_win, 0] = 1.0
        rew[p0_win, 1] = -1.0
        rew[p1_win, 0] = -1.0
        rew[p1_win, 1] = 1.0
        pokes, sides, field = pool.state()
        masks = np.asarray(pool.masks("choice"), bool)
        reqs = np.asarray(pool.requests(), np.int8)
        obs = enc.encode(pokes, sides, field, masks, reqs, done=done_b, return_aux=True)
        return obs, masks, reqs, rew, done_b, win_b

    obs_buf = {
        "field_ids": np.empty((T, N, 2, 2), np.int32),
        "field_cont": np.empty((T, N, 2, FIELD_CONT_DIM), np.float32),
        "mon_ids": np.empty((T, N, 2, 12, MON_IDS_DIM), np.int32),
        "mon_cont": np.empty((T, N, 2, 12, MON_CONT_DIM), np.float32),
        "move_ids": np.empty((T, N, 2, 4, MOVE_IDS_DIM), np.int32),
        "move_cont": np.empty((T, N, 2, 4, MOVE_CONT_DIM), np.float32),
        "ev_ids": np.empty((T, N, 2, N_EVENTS, EVENT_IDS_DIM), np.int32),
        "ev_cont": np.empty((T, N, 2, N_EVENTS, EVENT_CONT_DIM), np.float32),
    }
    aux_buf = {
        "aux_opp_seen": np.empty((T, N, 2, 6), bool),
        "aux_opp_untera": np.empty((T, N, 2, 6), bool),
        "aux_opp_item": np.empty((T, N, 2, 6), np.int32),
        "aux_opp_ability": np.empty((T, N, 2, 6), np.int32),
        "aux_opp_tera": np.empty((T, N, 2, 6), np.int32),
        "aux_opp_moves": np.empty((T, N, 2, 6, 4), np.int32),
    }
    mask_buf = np.empty((T, N, 2, 15), bool)
    valid_buf = np.empty((T, N, 2), bool)
    action_buf = np.empty((T, N, 2), np.int64)
    opp_action_buf = np.empty((T, N, 2), np.int32)
    opp_valid_buf = np.empty((T, N, 2), bool)
    logp_buf = np.empty((T, N, 2), np.float32)
    value_buf = np.empty((T, N, 2), np.float32)
    reward_buf = np.empty((T, N, 2), np.float32)
    done_buf = np.empty((T, N), bool)

    sl_s = slice(0, N_self)
    sl_l = slice(N_self, N)

    ckpt_pool = sorted((run / "checkpoints").glob("iter-*.npz"))
    metrics = (run / "metrics.jsonl").open("a")
    evals = (run / "evals.jsonl").open("a")
    deadline = time.time() + a.minutes * 60
    meta = dict(iteration=iteration, games=games_total, arch="stage2-transformer", preset=a.preset, model_cfg=cfg)
    stop_requested = False

    def handle_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, handle_stop)

    def save_latest():
        save_checkpoint(run / "latest.npz", params_dev, meta)
        save_trainer_state(run / "trainer_state.npz", m, v, params_reg, t, rng, jax_key,
                           dict(meta, env_seed=env_seed, resume_count=resume_count, pfsp_wr=pfsp_wr))

    def do_eval():
        if a.eval_n <= 0:
            return
        row = dict(iteration=iteration, games=games_total, t=time.time(),
                   **{k: evaluate_builtins(params_dev, sample_fn, k, 1000 + i, a.eval_n, a.threads)
                      for i, k in enumerate(BUILTIN)})
        evals.write(json.dumps(row) + "\n")
        evals.flush()
        print(f"eval @ {iteration}: " + "  ".join(f"{k} {row[k]:.1%}" for k in BUILTIN), flush=True)

    def store_slice(step_i: int, sl: slice, pend, masks, reqs, acts, lp, val):
        for k in OBS_KEYS:
            obs_buf[k][step_i, sl] = pend[k]
        for k in AUX_KEYS:
            aux_buf[k][step_i, sl] = pend[k]
        mask_buf[step_i, sl] = masks
        v_cur = reqs != REQ_WAIT
        valid_buf[step_i, sl] = v_cur
        action_buf[step_i, sl] = acts
        logp_buf[step_i, sl] = lp
        value_buf[step_i, sl] = val
        opp_action_buf[step_i, sl] = acts[:, ::-1].astype(np.int32)
        opp_valid_buf[step_i, sl] = v_cur[:, ::-1]
        return v_cur

    if iteration == 0:
        do_eval()

    with ThreadPoolExecutor(max_workers=1) as cpu_ex:
        try:
            while not stop_requested and time.time() < deadline and not (a.games and games_total >= a.games):
                rival_dev = None
                rival_name = None
                if ckpt_pool and a.league > 0:
                    rpath = pick_pfsp_rival(ckpt_pool, pfsp_wr, rng, a.pfsp_pow)
                    rival_name = rpath.name
                    rp, _ = load_checkpoint(rpath)
                    rival_dev = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), rp)

                t0 = time.perf_counter()
                battles = 0
                league_wins = 0
                league_done = 0
                fut_l = None

                for i in range(T):
                    # 1. TPU infers pool_self (zero-copy!) while CPU finishes stepping pool_lg from step i-1
                    jax_key, ks = jax.random.split(jax_key)
                    a_s_d, lp_s_d, v_s_d = sample_fn(params_dev, {k: pend_s[k] for k in OBS_KEYS}, masks_s, ks)
                    if fut_l is not None:
                        pend_l, masks_l, reqs_l, rew_l, done_l, win_l = fut_l.result()
                        reward_buf[i - 1, sl_l] = rew_l
                        done_buf[i - 1, sl_l] = done_l
                        battles += int(done_l.sum())
                        if rival_dev is not None:
                            league_done += int(done_l.sum())
                            league_wins += int((done_l & (win_l == 0)).sum())
                    acts_s, lp_s, val_s = np.asarray(a_s_d, np.int64), np.asarray(lp_s_d, np.float32), np.asarray(v_s_d, np.float32)
                    valid_s = store_slice(i, sl_s, pend_s, masks_s, reqs_s, acts_s, lp_s, val_s)
                    fut_s = cpu_ex.submit(_step_pool, pool_self, enc_self, acts_s, valid_s)

                    # 2. TPU infers pool_lg (zero-copy!) while CPU steps pool_self
                    if rival_dev is None:
                        jax_key, kl = jax.random.split(jax_key)
                        a_l_d, lp_l_d, v_l_d = sample_fn(params_dev, {k: pend_l[k] for k in OBS_KEYS}, masks_l, kl)
                        acts_l, lp_l, val_l = np.asarray(a_l_d, np.int64), np.asarray(lp_l_d, np.float32), np.asarray(v_l_d, np.float32)
                    else:
                        jax_key, kl0, kl1 = jax.random.split(jax_key, 3)
                        a0_d, lp0_d, v0_d = sample_fn(params_dev, {k: pend_l[k][:, 0] for k in OBS_KEYS}, masks_l[:, 0], kl0)
                        a1_d, _, _ = sample_fn(rival_dev, {k: pend_l[k][:, 1] for k in OBS_KEYS}, masks_l[:, 1], kl1)
                        acts_l = np.empty((N_lg, 2), np.int64)
                        lp_l = np.zeros((N_lg, 2), np.float32)
                        val_l = np.zeros((N_lg, 2), np.float32)
                        acts_l[:, 0], lp_l[:, 0], val_l[:, 0] = np.asarray(a0_d, np.int64), np.asarray(lp0_d, np.float32), np.asarray(v0_d, np.float32)
                        acts_l[:, 1] = np.asarray(a1_d, np.int64)

                    pend_s, masks_s, reqs_s, rew_s, done_s, _ = fut_s.result()
                    reward_buf[i, sl_s] = rew_s
                    done_buf[i, sl_s] = done_s
                    battles += int(done_s.sum())
                    valid_l = store_slice(i, sl_l, pend_l, masks_l, reqs_l, acts_l, lp_l, val_l)
                    fut_l = cpu_ex.submit(_step_pool, pool_lg, enc_lg, acts_l, valid_l)

                # Final pool_lg step
                pend_l, masks_l, reqs_l, rew_l, done_l, win_l = fut_l.result()
                reward_buf[T - 1, sl_l] = rew_l
                done_buf[T - 1, sl_l] = done_l
                battles += int(done_l.sum())
                if rival_dev is not None:
                    league_done += int(done_l.sum())
                    league_wins += int((done_l & (win_l == 0)).sum())
                    if league_done > 0:
                        pfsp_wr[rival_name] = 0.85 * pfsp_wr.get(rival_name, 0.5) + 0.15 * (league_wins / league_done)

                last_val = np.empty((N, 2), np.float32)
                jax_key, ks_l, kl_l = jax.random.split(jax_key, 3)
                _, _, lvs = sample_fn(params_dev, {k: pend_s[k] for k in OBS_KEYS}, masks_s, ks_l)
                _, _, lvl = sample_fn(params_dev, {k: pend_l[k] for k in OBS_KEYS}, masks_l, kl_l)
                last_val[sl_s] = np.asarray(lvs, np.float32)
                last_val[sl_l] = np.asarray(lvl, np.float32)

                advantage = gae(value_buf, reward_buf, done_buf, valid_buf, last_val, 1.0, 0.95)
                trainable = valid_buf.copy()
                if rival_dev is not None:
                    trainable[:, sl_l, 1] = False
                t1 = time.perf_counter()

                flat_obs = {k: obs_buf[k].reshape(-1, *obs_buf[k].shape[3:]) for k in OBS_KEYS}
                flat_aux = {k: aux_buf[k].reshape(-1, *aux_buf[k].shape[3:]) for k in AUX_KEYS}
                flat_mask = mask_buf.reshape(-1, 15)
                flat_act = action_buf.reshape(-1)
                flat_logp = logp_buf.reshape(-1)
                flat_adv = advantage.reshape(-1)
                flat_ret = (advantage + value_buf).reshape(-1)
                flat_opp_act = opp_action_buf.reshape(-1)
                flat_opp_val = opp_valid_buf.reshape(-1)

                eta_eff = float(a.rnad_eta * min(1.0, iteration / max(a.rnad_warmup, 1))) if a.rnad_eta > 0 else 0.0
                eta_arr = jnp.float32(eta_eff)
                ids = np.flatnonzero(trainable.reshape(-1))
                steps = 0
                aux_m_dev = None
                for _ in range(a.epochs):
                    order = rng.permutation(ids)
                    for first in range(0, len(order) - a.minibatch + 1, a.minibatch):
                        pick = order[first : first + a.minibatch]
                        pick_aux = pick[:aux_batch]
                        batch = (
                            {k: flat_obs[k][pick] for k in OBS_KEYS},
                            flat_mask[pick],
                            flat_act[pick],
                            flat_logp[pick],
                            flat_adv[pick],
                            flat_ret[pick],
                            {k: flat_aux[k][pick_aux] for k in AUX_KEYS},
                            flat_opp_act[pick_aux],
                            flat_opp_val[pick_aux],
                        )
                        params_dev, m, v, t, aux_m_dev = update_step(params_dev, m, v, params_reg, t, eta_arr, batch)
                        steps += 1

                if a.rnad_eta > 0:
                    params_reg = ema_update(params_reg, params_dev, a.rnad_tau)

                if aux_m_dev is not None:
                    jax.block_until_ready(aux_m_dev)
                    aux_m = np.asarray(aux_m_dev, np.float32)
                else:
                    aux_m = np.zeros(7, np.float32)
                iteration += 1
                games_total += battles
                t2 = time.perf_counter()
                row = dict(
                    iteration=iteration, games=games_total, battles=battles, rows=len(ids),
                    rollout_s=round(t1 - t0, 3), update_s=round(t2 - t1, 3), adam_steps=steps,
                    games_per_hour=round(battles / max(t2 - t0, 1e-6) * 3600),
                    actor_loss=float(aux_m[0]), value_loss=float(aux_m[1]), entropy=float(aux_m[2]),
                    approx_kl=float(aux_m[3]), aux_loss=float(aux_m[4]), kl_unif=float(aux_m[5]),
                    rnad_kl=round(float(aux_m[6]), 5), rnad_eta=round(eta_eff, 5),
                    pfsp_wr_mean=round(float(np.mean(list(pfsp_wr.values()))), 4) if pfsp_wr else None,
                    league=rival_dev is not None, t=time.time(), load=round(os.getloadavg()[0], 1),
                )
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                meta = dict(iteration=iteration, games=games_total, arch="stage2-transformer", preset=a.preset, model_cfg=cfg)
                if iteration % a.snapshot_every == 0:
                    snap = run / "checkpoints" / f"iter-{iteration:05d}.npz"
                    save_checkpoint(snap, params_dev, meta)
                    ckpt_pool.append(snap)
                    pfsp_wr.setdefault(snap.name, 0.5)
                if iteration % a.save_every == 0:
                    save_latest()
                if iteration % a.eval_every == 0:
                    do_eval()
        except KeyboardInterrupt:
            stop_requested = True
            print("interrupted; flushing checkpoint...", flush=True)
        finally:
            save_latest()

    if not stop_requested:
        do_eval()
        save_checkpoint(run / "checkpoints" / f"iter-{iteration:05d}.npz", params_dev, meta)
    metrics.close()
    evals.close()
    print(f"done: {iteration} iterations, {games_total:,} games, adam_t={int(t)}", flush=True)


if __name__ == "__main__":
    main()
