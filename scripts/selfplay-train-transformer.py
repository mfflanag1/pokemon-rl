"""Stage 1 self-play PPO trainer for Maxcalibur's Jaxcalibur-style structured transformer.

Runs vectorized Gen 9 Random Battles on pikapro.BattlePool (single zero-copy Rust state() call per step),
encodes 33 leak-free structured tokens (python/pokemon_stage1_encoder.py), and trains a Pre-RMSNorm
bidirectional transformer (python/pokemon_stage1_model.py) with:
  - Clipped PPO + GAE on each player's own decisions (25% league of past checkpoints)
  - Jaxcalibur zero-avoiding KL regularization toward uniform over legal actions
  - 5 auxiliary hidden-information prediction heads (opponent item, ability, Tera, moves, next action)
  - Global-norm gradient clipping + AdamW + full Drive-resumable state (latest.npz + trainer_state.npz)

Usage:
    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/selfplay-train-transformer.py RUN_DIR \
        [--preset base|medium|small] [--minutes 30] [--games 20000000] [--resume]
"""
from __future__ import annotations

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
from pokemon_stage1_encoder import (  # noqa: E402
    BattlePoolStateEncoder,
    EVENT_CONT_DIM,
    EVENT_IDS_DIM,
    FIELD_CONT_DIM,
    FORMAT,
    MON_CONT_DIM,
    MON_IDS_DIM,
    MOVE_CONT_DIM,
    N_EVENTS,
    VOCAB_SIZES,
)
from pokemon_stage1_model import (  # noqa: E402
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
    """Cross-entropy over (..., C) logits and (...) int32 targets, averaged where mask & (targets > 0)."""
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    w = (mask & (targets > 0)).astype(jnp.float32)
    return (nll * w).sum() / jnp.maximum(w.sum(), jnp.float32(1.0))


def _masked_moves_bce(logits, move_targets, seen_mask):
    """Multi-label BCE over NUM_MOVES for each revealed foe mon's 4 true move IDs."""
    num_m = logits.shape[-1]
    target_mh = sum(jax.nn.one_hot(move_targets[..., j], num_m, dtype=jnp.float32) for j in range(4))
    target_mh = jnp.clip(target_mh, 0.0, 1.0).at[..., 0].set(0.0)  # index 0 is <NONE>
    # Weight positives higher because only <=4 of 852 moves are positive
    pos_w = jnp.float32(25.0)
    bce = jnp.maximum(logits, 0.0) - logits * target_mh + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    weighted = bce * jnp.where(target_mh > 0.5, pos_w, jnp.float32(1.0))
    per_mon = weighted[..., 1:].mean(axis=-1)
    w = seen_mask.astype(jnp.float32)
    return (per_mon * w).sum() / jnp.maximum(w.sum(), jnp.float32(1.0))


def make_update_fn(n_heads: int, clip: float, value_coef: float, entropy_coef: float,
                   kl_uniform_coef: float, aux_coef: float, lr: float, weight_decay: float,
                   grad_clip: float, warmup_steps: int, use_bf16: bool = False):
    def loss_fn(params, obs, mask, action, old_logp, advantage, target, aux_t, opp_act, opp_act_valid):
        logits, value, aux = forward(params, obs, n_heads, with_aux=True, use_bf16=use_bf16)
        logs = jax.nn.log_softmax(jnp.where(mask, logits, jnp.float32(-1e9)), axis=-1)
        act_logp = jnp.take_along_axis(logs, action[:, None], 1)[:, 0]
        ratio = jnp.exp(act_logp - old_logp)
        adv = (advantage - advantage.mean()) / (advantage.std() + jnp.float32(1e-8))
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv).mean()

        probs = jnp.where(mask, jnp.exp(logs), jnp.float32(0.0))
        entropy = -jnp.where(mask, probs * logs, jnp.float32(0.0)).sum(-1).mean()
        # Jaxcalibur zero-avoiding KL: KL(Uniform_legal || pi) = -mean_{a in legal} log pi(a) - log |legal|
        n_legal = jnp.maximum(mask.sum(-1).astype(jnp.float32), jnp.float32(1.0))
        kl_unif = (-jnp.where(mask, logs, jnp.float32(0.0)).sum(-1) / n_legal - jnp.log(n_legal)).mean()

        value_loss = jnp.float32(0.5) * ((value - target) ** 2).mean()
        kl = (old_logp - act_logp).mean()

        # Auxiliary hidden-information losses
        l_item = _masked_ce(aux["item"], aux_t["aux_opp_item"], aux_t["aux_opp_seen"])
        l_abil = _masked_ce(aux["ability"], aux_t["aux_opp_ability"], aux_t["aux_opp_seen"])
        l_tera = _masked_ce(aux["tera"], aux_t["aux_opp_tera"], aux_t["aux_opp_untera"])
        l_moves = _masked_moves_bce(aux["moves"], aux_t["aux_opp_moves"], aux_t["aux_opp_seen"])
        # opp_act is in 0..14 (0 is legal 'move 1'); compute CE directly without >0 filter
        opp_logp = jax.nn.log_softmax(aux["opp_act"], axis=-1)
        opp_nll = -jnp.take_along_axis(opp_logp, jnp.clip(opp_act, 0, 14)[:, None], axis=-1)[:, 0]
        ow = opp_act_valid.astype(jnp.float32)
        l_opp = (opp_nll * ow).sum() / jnp.maximum(ow.sum(), jnp.float32(1.0))

        aux_loss = l_item + l_abil + l_tera + l_moves + l_opp
        total = (actor + value_coef * value_loss - entropy_coef * entropy
                 + kl_uniform_coef * kl_unif + aux_coef * aux_loss)
        return total, (actor, value_loss, entropy, kl, aux_loss, kl_unif)

    @jax.jit
    def adamw_step(params, m, v, t, batch):
        (_, aux_m), g = jax.value_and_grad(loss_fn, has_aux=True)(params, *batch)
        # Global L2 gradient clipping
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

        def upd(p, a, b):
            wd = jnp.float32(weight_decay) * p if p.ndim >= 2 else jnp.float32(0.0)
            return p - step_lr * ((a / bc1) / (jnp.sqrt(b / bc2) + jnp.float32(1e-8)) + wd)

        params = jax.tree.map(upd, params, m, v)
        return params, m, v, t, aux_m

    return adamw_step


def evaluate_builtins(params_dev, sample_fn, opponent: str, seed: int, n: int, threads: int) -> float:
    """Evaluate transformer against a built-in Pikapro player via VecEnv(switch_by='position')."""
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=seed, opponent=opponent,
                    masks="joint", switch_by="position", autoreset="next_step")
    enc = BattlePoolStateEncoder(n)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="base")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--n", type=int, default=1024, help="parallel battles in BattlePool")
    ap.add_argument("--rounds", type=int, default=32, help="steps per PPO rollout")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--kl-uniform", type=float, default=0.002, help="Jaxcalibur zero-avoiding KL coef")
    ap.add_argument("--aux-coef", type=float, default=0.1, help="hidden-information auxiliary loss weight")
    ap.add_argument("--league", type=float, default=0.25)
    ap.add_argument("--snapshot-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto",
                    help="transformer matmul compute dtype (auto: bf16 on GPU/TPU, fp32 on CPU)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    use_bf16 = (jax.default_backend() != "cpu") if a.dtype == "auto" else (a.dtype == "bf16")

    run = Path(a.run)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cfg = dict(PRESETS[a.preset])

    resuming = a.resume and (run / "latest.npz").exists()
    m = v = None
    t = jnp.int32(0)
    jax_key = jax.random.key(a.seed)
    env_seed, resume_count = a.seed, 0

    if resuming:
        params_host, meta = load_checkpoint(run / "latest.npz")
        cfg = dict(meta["model_cfg"])
        iteration, games_total = int(meta["iteration"]), int(meta["games"])
        state_path = run / "trainer_state.npz"
        if state_path.exists():
            m, v, t, rng_state, jax_key, state_meta = load_trainer_state(state_path, params_host)
            rng.bit_generator.state = rng_state
            resume_count = int(state_meta.get("resume_count", 0)) + 1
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
            vars(a), model_cfg=cfg, arch="stage1-transformer", format=FORMAT,
            pikapro=getattr(pikapro, "__version__", "0.2.0"), jax=jax.__version__,
            backend=jax.default_backend(), device=str(jax.devices()[0]),
            params=n_params, vocab_sizes=VOCAB_SIZES,
        ), indent=1))
        print(f"init Stage 1 transformer ({a.preset}, bf16={use_bf16}): {n_params:,} params on {jax.devices()[0]}", flush=True)

    params_dev = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params_host)
    if m is None:
        m = jax.tree.map(jnp.zeros_like, params_dev)
        v = jax.tree.map(jnp.zeros_like, params_dev)

    sample_fn = make_sample_fn(cfg["n_heads"], use_bf16=use_bf16)
    update_step = make_update_fn(
        cfg["n_heads"], 0.2, 0.5, a.entropy, a.kl_uniform, a.aux_coef,
        a.lr, a.weight_decay, a.grad_clip, a.warmup_steps, use_bf16=use_bf16,
    )

    pool_env = pikapro.BattlePool(FORMAT, "sets", n=a.n, seed=env_seed, threads=a.threads, autoreset="same_step")
    pool_env.reset()
    enc = BattlePoolStateEncoder(a.n)
    pokes, sides, field = pool_env.state()
    masks_cur = np.asarray(pool_env.masks("choice"), bool)
    reqs_cur = np.asarray(pool_env.requests(), np.int8)
    pending = enc.encode(pokes, sides, field, masks_cur, reqs_cur, done=None, return_aux=True)

    T, N = a.rounds, a.n
    obs_buf = {
        "field_ids": np.empty((T, N, 2, 2), np.int32),
        "field_cont": np.empty((T, N, 2, FIELD_CONT_DIM), np.float32),
        "mon_ids": np.empty((T, N, 2, 12, MON_IDS_DIM), np.int32),
        "mon_cont": np.empty((T, N, 2, 12, MON_CONT_DIM), np.float32),
        "move_ids": np.empty((T, N, 2, 4), np.int32),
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

    league_mask = np.zeros(N, bool)
    league_mask[: int(a.league * N)] = True
    ckpt_pool = sorted((run / "checkpoints").glob("iter-*.npz"))
    metrics = (run / "metrics.jsonl").open("a")
    evals = (run / "evals.jsonl").open("a")
    deadline = time.time() + a.minutes * 60
    meta = dict(iteration=iteration, games=games_total, arch="stage1-transformer", preset=a.preset, model_cfg=cfg)
    stop_requested = False

    def handle_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, handle_stop)

    def save_latest():
        save_checkpoint(run / "latest.npz", params_dev, meta)
        save_trainer_state(run / "trainer_state.npz", m, v, t, rng, jax_key,
                           dict(meta, env_seed=env_seed, resume_count=resume_count))

    def do_eval():
        if a.eval_n <= 0:
            return
        row = dict(iteration=iteration, games=games_total, t=time.time(),
                   **{k: evaluate_builtins(params_dev, sample_fn, k, 1000 + i, a.eval_n, a.threads)
                      for i, k in enumerate(BUILTIN)})
        evals.write(json.dumps(row) + "\n")
        evals.flush()
        print(f"eval @ {iteration}: " + "  ".join(f"{k} {row[k]:.1%}" for k in BUILTIN), flush=True)

    if iteration == 0:
        do_eval()

    try:
        while not stop_requested and time.time() < deadline and not (a.games and games_total >= a.games):
            rival_dev = None
            if ckpt_pool and a.league > 0:
                rp, _ = load_checkpoint(ckpt_pool[rng.integers(len(ckpt_pool))])
                rival_dev = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), rp)

            t0 = time.perf_counter()
            battles = 0
            for i in range(T):
                for k in OBS_KEYS:
                    obs_buf[k][i] = pending[k]
                for k in AUX_KEYS:
                    aux_buf[k][i] = pending[k]
                mask_buf[i] = masks_cur
                valid_buf[i] = reqs_cur != REQ_WAIT

                jax_key, sub = jax.random.split(jax_key)
                acts, lp, val = sample_fn(params_dev, {k: pending[k] for k in OBS_KEYS}, masks_cur, sub)
                action_buf[i] = np.asarray(acts, np.int64)
                logp_buf[i] = np.asarray(lp, np.float32)
                value_buf[i] = np.asarray(val, np.float32)

                if rival_dev is not None:
                    jax_key, rsub = jax.random.split(jax_key)
                    robs = {k: pending[k][league_mask, 1:2] for k in OBS_KEYS}
                    ra, _, _ = sample_fn(rival_dev, robs, masks_cur[league_mask, 1:2], rsub)
                    action_buf[i][league_mask, 1] = np.asarray(ra, np.int64)[:, 0]

                # Simultaneous opponent action target (player p predicts player 1-p's chosen action)
                opp_action_buf[i] = action_buf[i][:, ::-1].astype(np.int32)
                opp_valid_buf[i] = valid_buf[i][:, ::-1]

                # Pass -1 for waiting sides as BattlePool expects
                step_acts = np.where(valid_buf[i], action_buf[i], -1)
                _status, done_step, winner, _reason = pool_env.step(step_acts)
                done_b = np.asarray(done_step, bool)
                win_b = np.asarray(winner, np.int8)
                rew = np.zeros((N, 2), np.float32)
                p0_win = done_b & (win_b == 0)
                p1_win = done_b & (win_b == 1)
                rew[p0_win, 0] = 1.0
                rew[p0_win, 1] = -1.0
                rew[p1_win, 0] = -1.0
                rew[p1_win, 1] = 1.0
                reward_buf[i] = rew
                done_buf[i] = done_b
                battles += int(done_b.sum())

                pokes, sides, field = pool_env.state()
                masks_cur = np.asarray(pool_env.masks("choice"), bool)
                reqs_cur = np.asarray(pool_env.requests(), np.int8)
                pending = enc.encode(pokes, sides, field, masks_cur, reqs_cur, done=done_b, return_aux=True)

            jax_key, lsub = jax.random.split(jax_key)
            _, _, last_val = sample_fn(params_dev, {k: pending[k] for k in OBS_KEYS}, masks_cur, lsub)
            advantage = gae(value_buf, reward_buf, done_buf, valid_buf, np.asarray(last_val, np.float32), 1.0, 0.95)
            trainable = valid_buf.copy()
            if rival_dev is not None:
                trainable[:, league_mask, 1] = False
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

            ids = np.flatnonzero(trainable.reshape(-1))
            steps, aux_m = 0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for _ in range(a.epochs):
                order = rng.permutation(ids)
                for first in range(0, len(order) - a.minibatch + 1, a.minibatch):
                    pick = order[first:first + a.minibatch]
                    batch = (
                        {k: flat_obs[k][pick] for k in OBS_KEYS},
                        flat_mask[pick],
                        flat_act[pick],
                        flat_logp[pick],
                        flat_adv[pick],
                        flat_ret[pick],
                        {k: flat_aux[k][pick] for k in AUX_KEYS},
                        flat_opp_act[pick],
                        flat_opp_val[pick],
                    )
                    params_dev, m, v, t, aux_m = update_step(params_dev, m, v, t, batch)
                    steps += 1

            jax.block_until_ready(aux_m)
            iteration += 1
            games_total += battles
            t2 = time.perf_counter()
            row = dict(
                iteration=iteration, games=games_total, battles=battles, rows=len(ids),
                rollout_s=round(t1 - t0, 3), update_s=round(t2 - t1, 3), adam_steps=steps,
                games_per_hour=round(battles / max(t2 - t0, 1e-6) * 3600),
                actor_loss=float(aux_m[0]), value_loss=float(aux_m[1]), entropy=float(aux_m[2]),
                approx_kl=float(aux_m[3]), aux_loss=float(aux_m[4]), kl_unif=float(aux_m[5]),
                league=rival_dev is not None, t=time.time(), load=round(os.getloadavg()[0], 1),
            )
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            meta = dict(iteration=iteration, games=games_total, arch="stage1-transformer", preset=a.preset, model_cfg=cfg)
            if iteration % a.snapshot_every == 0:
                snap = run / "checkpoints" / f"iter-{iteration:05d}.npz"
                save_checkpoint(snap, params_dev, meta)
                ckpt_pool.append(snap)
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
