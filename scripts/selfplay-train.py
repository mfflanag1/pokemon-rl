"""Self-play PPO on Pikapro's own observations (option B, docs/STRATEGY_REVIEW_2026_11_24.md).

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/selfplay-train.py RUN_DIR [--minutes 30] [--hidden 512] [--threads 8]
        [--league 0.25] [--eval-every 10] [--resume]

One network chooses for both players in N battles stepped together (Pikapro VecEnv, gen9randombattle,
joint action masks); advantages are computed on each player's own decisions; PPO with a value head and
Adam, jit-compiled JAX on the CPU (scripts/arena-pikapro-ppo-bench.py measured the loop). With
--league F, a fraction F of battles put a past checkpoint in seat 1 (sampled each rollout from the
saved pool); only the learner's own decisions from those battles are trained on.

RUN_DIR gets: config.json, metrics.jsonl (one row per iteration), evals.jsonl (win rates against
Pikapro's random, max_base_power and simple_heuristics players, 1,024 battles each, sampled actions),
checkpoints/iter-NNNNN.npz (the pool) and latest.npz. --resume continues from latest.npz.
Local CPU only. Evaluation against Foul Play needs a separate bridge (not here).
"""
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
from pikapro import rl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pokemon_selfplay_features import Features, StatFeatures, StaticCache  # noqa: E402

FORMAT = "gen9randombattle"
BUILTIN = ("random", "max_base_power", "simple_heuristics")


def init(obs_dim, hidden, actions, rng):
    def layer(a, b, scale):
        return (rng.standard_normal((a, b), dtype=np.float32) * np.float32(scale / np.sqrt(a)), np.zeros(b, np.float32))
    return [layer(obs_dim, hidden, 1.4), layer(hidden, hidden, 1.4), layer(hidden, actions, 0.01), layer(hidden, 1, 1.0)]


def net(params, x, xp):
    *trunk, policy, value = params
    for w, b in trunk:
        x = xp.maximum(x @ w + b, 0)
    return x @ policy[0] + policy[1], (x @ value[0] + value[1])[..., 0]


def sample(params, obs, masks, rng):
    logits, value = net(params, obs.reshape(-1, obs.shape[-1]), np)
    logits, value = logits.reshape(*masks.shape), value.reshape(masks.shape[:-1])
    logits = np.where(masks, logits, -1e9)
    logits -= logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=-1, keepdims=True)
    u = rng.random((*p.shape[:-1], 1), dtype=np.float32)
    actions = (p.cumsum(axis=-1) < u).sum(axis=-1).clip(0, p.shape[-1] - 1).astype(np.int64)
    return actions, np.log(np.take_along_axis(p, actions[..., None], -1)[..., 0] + 1e-12).astype(np.float32), value


def make_sample_jax():
    @jax.jit
    def sample_jax(params, obs, masks, key):
        logits, value = net(params, obs.reshape(-1, obs.shape[-1]), jnp)
        logits, value = logits.reshape(masks.shape), value.reshape(masks.shape[:-1])
        log_probs = jax.nn.log_softmax(jnp.where(masks, logits, jnp.float32(-1e9)), axis=-1)
        actions = jax.random.categorical(key, log_probs, axis=-1)
        logp = jnp.take_along_axis(log_probs, actions[..., None], -1)[..., 0]
        return actions, logp, value
    return sample_jax


def make_update(clip, value_coef, entropy_coef, lr):
    def loss_fn(params, obs, mask, action, old_logp, advantage, target):
        logits, value = net(params, obs, jnp)
        logs = jax.nn.log_softmax(jnp.where(mask, logits, jnp.float32(-1e9)))
        ratio = jnp.exp(jnp.take_along_axis(logs, action[:, None], 1)[:, 0] - old_logp)
        adv = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
        entropy = -jnp.where(mask, jnp.exp(logs) * logs, 0.).sum(1).mean()
        value_loss = .5 * ((value - target) ** 2).mean()
        kl = (old_logp - jnp.take_along_axis(logs, action[:, None], 1)[:, 0]).mean()
        return actor + value_coef * value_loss - entropy_coef * entropy, (actor, value_loss, entropy, kl)

    @jax.jit
    def adam_step(params, m, v, t, batch):
        (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, *batch)
        t = t + jnp.int32(1)
        tf = t.astype(jnp.float32)
        m = jax.tree.map(lambda a, b: jnp.float32(.9) * a + jnp.float32(.1) * b, m, g)
        v = jax.tree.map(lambda a, b: jnp.float32(.999) * a + jnp.float32(.001) * b * b, v, g)
        params = jax.tree.map(
            lambda p, a, b: p - jnp.float32(lr) * (a / (jnp.float32(1) - jnp.float32(.9) ** tf))
            / (jnp.sqrt(b / (jnp.float32(1) - jnp.float32(.999) ** tf)) + jnp.float32(1e-8)),
            params, m, v)
        return params, m, v, t, aux
    return adam_step


def gae(value, reward, done, valid, last_value, gamma, lam):
    """Advantages on each player's own decisions; rounds where it wasn't asked are skipped."""
    advantage = np.zeros_like(value)
    next_value, next_adv, carry = last_value.copy(), np.zeros_like(last_value), np.zeros_like(last_value)
    for t in range(len(value) - 1, -1, -1):
        d = done[t][:, None]
        next_value, next_adv, carry = np.where(d, 0, next_value), np.where(d, 0, next_adv), np.where(d, reward[t], carry)
        a = carry + gamma * next_value - value[t] + gamma * lam * next_adv
        advantage[t] = a
        ok = valid[t]
        next_value, next_adv, carry = np.where(ok, value[t], next_value), np.where(ok, a, next_adv), np.where(ok, 0, carry)
    return advantage


class Featurizer:
    """The network's input for one VecEnv: the basic vector, plus 30 matchup numbers ("matchup"), plus 102
    level/stat/speed/damage numbers ("matchup+stats", python/pokemon_selfplay_features.py). Call once per
    env.step (the stats part keeps a per-battle cache of what each player's view shows)."""

    def __init__(self, kind, env):
        cols = env.observation["columns"]
        self.matchup = Features(cols) if kind in ("matchup", "matchup+stats") else None
        self.stats = StatFeatures(cols) if kind == "matchup+stats" else None
        self.cache = StaticCache(env) if self.stats else None

    def __call__(self, step):
        x = step.obs
        if self.matchup:
            x = self.matchup(x)
        if self.stats:
            x = np.concatenate([x, self.stats(step.obs, self.cache.update(step))], -1)
        return x


def evaluate(params, opponent, seed, n, threads, kind, sample_fn=None):
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=seed, opponent=opponent, masks="joint")
    fz = Featurizer(kind, env)
    rng = np.random.default_rng(seed)
    eval_key = jax.random.key(seed) if sample_fn is not None else None
    step = env.reset()
    open_, wins = np.ones(n, bool), 0
    while open_.any():
        if sample_fn is not None:
            eval_key, sub = jax.random.split(eval_key)
            actions, _, _ = sample_fn(params, fz(step)[:, 0], step.masks[:, 0], sub)
            actions = np.asarray(actions, np.int64)
        else:
            actions, _, _ = sample(params, fz(step)[:, 0], step.masks[:, 0], rng)
        step = env.step(actions)
        ended = step.done & open_
        wins += int((step.winner[ended] == 0).sum())
        open_ &= ~ended
    return round(wins / n, 4)


def save(path, params, extra):
    arrays = ({f"w{i}": np.asarray(w, np.float32) for i, (w, _) in enumerate(params)}
              | {f"b{i}": np.asarray(b, np.float32) for i, (_, b) in enumerate(params)})
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, meta=np.array(json.dumps(extra)))
    tmp.replace(path)


def load(path):
    z = np.load(path, allow_pickle=False)
    k = sum(1 for name in z.files if name.startswith("w"))
    return [(z[f"w{i}"], z[f"b{i}"]) for i in range(k)], json.loads(str(z["meta"]))


def save_state(path, m, v, t, rng, jax_key, extra):
    arrays = ({f"m_w{i}": np.asarray(w, np.float32) for i, (w, _) in enumerate(m)}
              | {f"m_b{i}": np.asarray(b, np.float32) for i, (_, b) in enumerate(m)}
              | {f"v_w{i}": np.asarray(w, np.float32) for i, (w, _) in enumerate(v)}
              | {f"v_b{i}": np.asarray(b, np.float32) for i, (_, b) in enumerate(v)})
    state_meta = dict(extra, adam_t=int(t), rng_state=rng.bit_generator.state)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, jax_key=np.asarray(jax.random.key_data(jax_key), np.uint32),
             meta=np.array(json.dumps(state_meta)))
    tmp.replace(path)


def load_state(path):
    z = np.load(path, allow_pickle=False)
    k = sum(1 for name in z.files if name.startswith("m_w"))
    m = [(jnp.asarray(z[f"m_w{i}"], jnp.float32), jnp.asarray(z[f"m_b{i}"], jnp.float32)) for i in range(k)]
    v = [(jnp.asarray(z[f"v_w{i}"], jnp.float32), jnp.asarray(z[f"v_b{i}"], jnp.float32)) for i in range(k)]
    meta = json.loads(str(z["meta"]))
    t = jnp.int32(meta["adam_t"])
    jax_key = jax.random.wrap_key_data(jnp.asarray(z["jax_key"], np.uint32))
    return m, v, t, meta["rng_state"], jax_key, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--games", type=int, default=0, help="stop once this many self-play games are done (0: time only)")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--n", type=int, default=1024, help="battles stepped together")
    ap.add_argument("--rounds", type=int, default=32, help="request rounds per rollout")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--league", type=float, default=0.25, help="fraction of battles against a past checkpoint")
    ap.add_argument("--opponent", default="external",
                    help='seat 1: "external" (self-play), a built-in name, or a JSON mixture such as {"external": 3, "simple_heuristics": 1}')
    ap.add_argument("--snapshot-every", type=int, default=20, help="iterations between pool checkpoints")
    ap.add_argument("--save-every", type=int, default=1, help="iterations between latest.npz + trainer_state.npz saves")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--infer", choices=("auto", "jax", "numpy"), default="auto",
                    help="rollout forward-pass backend (auto: jax on GPU/TPU, numpy on CPU)")
    ap.add_argument("--features", choices=("none", "matchup", "matchup+stats"), default="matchup",
                    help="append python/pokemon_selfplay_features.py's 30 matchup numbers (and 102 level/stat/speed/"
                         "damage numbers) to the basic observation")
    ap.add_argument("--init-from", help="start from this checkpoint; new inputs get zero weights, so it plays as before")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    infer_mode = ("jax" if jax.default_backend() != "cpu" else "numpy") if a.infer == "auto" else a.infer
    opponent = json.loads(a.opponent) if a.opponent.startswith("{") else a.opponent
    if opponent != "external":
        a.league = 0.0                                  # past checkpoints only stand in for self-play's seat 1
    resuming = a.resume and (run / "latest.npz").exists()
    m = v = None
    t = jnp.int32(0)
    jax_key = jax.random.key(a.seed)
    env_seed, resume_count = a.seed, 0
    if resuming:
        params_host, meta = load(run / "latest.npz")
        iteration, games_total = meta["iteration"], meta["games"]
        state_path = run / "trainer_state.npz"
        if state_path.exists():
            m, v, t, rng_state, jax_key, state_meta = load_state(state_path)
            rng.bit_generator.state = rng_state
            resume_count = int(state_meta.get("resume_count", 0)) + 1
            if abs(int(state_meta.get("iteration", iteration)) - iteration) > 1:
                print(f"warning: latest.npz iter {iteration} vs trainer_state.npz iter {state_meta.get('iteration')}",
                      flush=True)
            print(f"resumed iter {iteration} ({games_total:,} games, adam_t={int(t)}, resume #{resume_count})", flush=True)
        else:
            resume_count = 1
            jax_key = jax.random.key(a.seed + iteration)
            print(f"resumed iter {iteration} ({games_total:,} games) without trainer_state.npz; Adam moments reset",
                  flush=True)
        env_seed = int(rng.integers(1, 2**31 - 1))
    env = rl.VecEnv(FORMAT, n=a.n, threads=a.threads, seed=env_seed, opponent=opponent, masks="joint",
                    autoreset="same_step")
    step = env.reset()
    fz = Featurizer(a.features, env)
    pending = fz(step)                                       # the input for the current step, computed once
    dim, width = pending.shape[-1], step.masks.shape[-1]
    if not resuming:
        params_host, iteration, games_total = init(dim, a.hidden, width, rng), 0, 0
        if a.init_from:
            start, start_meta = load(Path(a.init_from).expanduser())
            w0 = start[0][0]
            if w0.shape[0] > dim or start[0][0].shape[1] != a.hidden:
                raise SystemExit(f"--init-from has input {w0.shape[0]} / hidden {w0.shape[1]}; this run has {dim} / {a.hidden}")
            start[0] = (np.concatenate([w0, np.zeros((dim - w0.shape[0], w0.shape[1]), np.float32)]), start[0][1])
            params_host = [(w.astype(np.float32), b.astype(np.float32)) for w, b in start]
            print(f"initialised from {a.init_from} ({start_meta}); {dim - w0.shape[0]} new inputs at zero weight", flush=True)
        (run / "config.json").write_text(json.dumps(dict(vars(a), obs_dim=dim, actions=width, format=FORMAT,
                                                         pikapro=getattr(rl, "__version__", "0.2.0"), jax=jax.__version__,
                                                         backend=jax.default_backend(), device=str(jax.devices()[0]),
                                                         infer_mode=infer_mode,
                                                         params=sum(w.size + b.size for w, b in params_host)), indent=1))
    params_dev = [(jnp.asarray(w, jnp.float32), jnp.asarray(b, jnp.float32)) for w, b in params_host]
    if m is None:
        m = jax.tree.map(jnp.zeros_like, params_dev)
        v = jax.tree.map(jnp.zeros_like, params_dev)
    update_epoch = make_update(0.2, 0.5, a.entropy, a.lr)
    sample_jax = make_sample_jax() if infer_mode == "jax" else None
    T, N = a.rounds, a.n
    obs = np.empty((T, N, 2, dim), np.float32)
    mask = np.empty((T, N, 2, width), bool)
    valid, action = np.empty((T, N, 2), bool), np.empty((T, N, 2), np.int64)
    logp, value, reward = (np.empty((T, N, 2), np.float32) for _ in range(3))
    done = np.empty((T, N), bool)
    league = np.zeros(N, bool)
    league[: int(a.league * N)] = True                  # these battles put a past checkpoint in seat 1
    pool = sorted((run / "checkpoints").glob("iter-*.npz"))
    metrics, evals = (run / "metrics.jsonl").open("a"), (run / "evals.jsonl").open("a")
    deadline = time.time() + a.minutes * 60
    meta = dict(iteration=iteration, games=games_total, hidden=a.hidden, features=a.features)
    stop_requested = False

    def handle_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, handle_stop)

    def act(p_dev, p_host, o, msk):
        nonlocal jax_key
        if infer_mode == "jax":
            jax_key, sub = jax.random.split(jax_key)
            acts, lp, val = sample_jax(p_dev, o, msk, sub)
            return np.asarray(acts, np.int64), np.asarray(lp, np.float32), np.asarray(val, np.float32)
        return sample(p_host, o, msk, rng)

    def save_latest():
        save(run / "latest.npz", params_dev, meta)
        save_state(run / "trainer_state.npz", m, v, t, rng, jax_key,
                   dict(meta, env_seed=env_seed, resume_count=resume_count))

    def do_eval():
        p_eval = params_dev if infer_mode == "jax" else params_host
        row = dict(iteration=iteration, games=games_total, t=time.time(),
                   **{k: evaluate(p_eval, k, 1000 + i, a.eval_n, a.threads, a.features, sample_jax)
                      for i, k in enumerate(BUILTIN)})
        evals.write(json.dumps(row) + "\n")
        evals.flush()
        print(f"eval @ {iteration}: " + "  ".join(f"{k} {row[k]:.1%}" for k in BUILTIN), flush=True)
    if iteration == 0:
        do_eval()
    try:
        while not stop_requested and time.time() < deadline and not (a.games and games_total >= a.games):
            rival_host = load(pool[rng.integers(len(pool))])[0] if (pool and a.league > 0) else None
            rival_dev = ([(jnp.asarray(w, jnp.float32), jnp.asarray(b, jnp.float32)) for w, b in rival_host]
                         if (rival_host is not None and infer_mode == "jax") else None)
            t0 = time.perf_counter()
            battles = 0
            for i in range(T):
                obs[i], mask[i], valid[i] = (pending if pending is not None else fz(step)), step.masks, step.needs_action
                pending = None
                action[i], logp[i], value[i] = act(params_dev, params_host, obs[i], step.masks)
                if rival_host is not None:
                    ra, _, _ = act(rival_dev, rival_host, obs[i][league, 1:2], step.masks[league, 1:2])
                    action[i][league, 1] = ra[:, 0]
                step = env.step(action[i])
                reward[i], done[i] = step.reward, step.done
                battles += int(done[i].sum())
            pending = fz(step)                                   # the next rollout's first input (one call per step)
            advantage = gae(value, reward, done, valid, act(params_dev, params_host, pending, step.masks)[2], 1.0, 0.95)
            trainable = valid.copy()
            if rival_host is not None:
                trainable[:, league, 1] = False                # the rival's own decisions aren't the learner's
            t1 = time.perf_counter()
            flat = [x.reshape(-1, *x.shape[3:]) for x in (obs, mask, action, logp, advantage, advantage + value)]
            ids = np.flatnonzero(trainable.reshape(-1))
            steps, aux = 0, (0., 0., 0., 0.)
            for _ in range(a.epochs):
                order = rng.permutation(ids)
                for first in range(0, len(order) - a.minibatch + 1, a.minibatch):
                    pick = order[first:first + a.minibatch]
                    params_dev, m, v, t, aux = update_epoch(params_dev, m, v, t, tuple(x[pick] for x in flat))
                    steps += 1
            if infer_mode == "numpy":
                params_host = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in params_dev]
            else:
                jax.block_until_ready(aux)
            iteration += 1
            games_total += battles
            t2 = time.perf_counter()
            metrics.write(json.dumps(dict(iteration=iteration, games=games_total, battles=battles, rows=len(ids),
                                          rollout_s=round(t1 - t0, 3), update_s=round(t2 - t1, 3), adam_steps=steps,
                                          games_per_hour=round(battles / (t2 - t0) * 3600),
                                          actor_loss=float(aux[0]), value_loss=float(aux[1]), entropy=float(aux[2]),
                                          approx_kl=float(aux[3]), league=rival_host is not None, t=time.time(),
                                          load=round(os.getloadavg()[0], 1))) + "\n")
            metrics.flush()
            meta = dict(iteration=iteration, games=games_total, hidden=a.hidden, features=a.features)
            if iteration % a.snapshot_every == 0:
                snap = run / "checkpoints" / f"iter-{iteration:05d}.npz"
                save(snap, params_dev, meta)
                pool.append(snap)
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
        snap = run / "checkpoints" / f"iter-{iteration:05d}.npz"
        save(snap, params_dev, meta)
    metrics.close()
    evals.close()
    print(f"done: {iteration} iterations, {games_total:,} games, adam_t={int(t)}", flush=True)


if __name__ == "__main__":
    main()
