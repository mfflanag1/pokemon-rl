"""Step (b), third measurement: a complete PPO self-play loop on Pikapro's own observations.

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/arena-pikapro-ppo-bench.py [SECONDS]

What scripts/arena-pikapro-selfplay.py left open: the cost of the gradient update. This runs the
whole loop a new learner would run, on the CPU: 1,024 battles stepped together with one network
choosing both sides (numpy forward pass, as before), 32 request rounds per rollout, GAE on each
player's own decisions, then PPO (2 epochs, minibatches of 4,096 rows, Adam) in jit-compiled JAX.
The network is the same MLP as before plus a value head, in two sizes. It reports completed
self-play games per hour including updates, the update's cost per row, and, for the smaller
network, its win rate against Pikapro's three built-in opponents before and after the timed
training (first episode of 1,024 battles each, sampled actions). A throughput measurement and a
sanity check that the loop learns; not a strength claim. Adds the numbers to
~/.cache/maxcalibur-arena/pikapro.json under "ppo_loop".
"""
from pathlib import Path
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from pikapro import rl

OUT = Path.home() / ".cache/maxcalibur-arena/pikapro.json"
FORMAT = "gen9randombattle"
N, T, EPOCHS, MINIBATCH = 1024, 32, 2, 4096
GAMMA, LAM, CLIP, VALUE, ENTROPY, LR = 1.0, 0.95, 0.2, 0.5, 0.01, 3e-4
CORES = os.cpu_count()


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
    # One (rows, features) matrix product: numpy would treat (n, 2, features) as n small ones.
    logits, value = net(params, obs.reshape(-1, obs.shape[-1]), np)
    logits, value = logits.reshape(*masks.shape), value.reshape(masks.shape[:-1])
    logits = np.where(masks, logits, -1e9)
    logits -= logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=-1, keepdims=True)
    u = rng.random((*p.shape[:-1], 1), dtype=np.float32)
    actions = (p.cumsum(axis=-1) < u).sum(axis=-1).clip(0, p.shape[-1] - 1).astype(np.int64)
    return actions, np.log(np.take_along_axis(p, actions[..., None], -1)[..., 0] + 1e-12), value


def loss_fn(params, obs, mask, action, old_logp, advantage, target):
    logits, value = net(params, obs, jnp)
    logs = jax.nn.log_softmax(jnp.where(mask, logits, -1e9))
    ratio = jnp.exp(jnp.take_along_axis(logs, action[:, None], 1)[:, 0] - old_logp)
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    actor = -jnp.minimum(ratio * advantage, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * advantage).mean()
    entropy = -jnp.where(mask, jnp.exp(logs) * logs, 0.).sum(1).mean()
    return actor + VALUE * .5 * ((value - target) ** 2).mean() - ENTROPY * entropy, entropy


@jax.jit
def adam(params, m, v, t, batch):
    (_, entropy), g = jax.value_and_grad(loss_fn, has_aux=True)(params, *batch)
    t = t + 1
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g)
    v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
    params = jax.tree.map(lambda p, a, b: p - LR * (a / (1 - .9 ** t)) / (jnp.sqrt(b / (1 - .999 ** t)) + 1e-8), params, m, v)
    return params, m, v, t, entropy


def gae(value, reward, done, valid, last_value):
    """Advantages on each player's own decisions; rounds where it wasn't asked are skipped."""
    advantage = np.zeros_like(value)
    next_value, next_adv, carry = last_value.copy(), np.zeros_like(last_value), np.zeros_like(last_value)
    for t in range(len(value) - 1, -1, -1):
        d = done[t][:, None]
        next_value, next_adv, carry = np.where(d, 0, next_value), np.where(d, 0, next_adv), np.where(d, reward[t], carry)
        a = carry + GAMMA * next_value - value[t] + GAMMA * LAM * next_adv
        advantage[t] = a
        ok = valid[t]
        next_value, next_adv, carry = np.where(ok, value[t], next_value), np.where(ok, a, next_adv), np.where(ok, 0, carry)
    return advantage


def evaluate(params, opponent, seed):
    env = rl.VecEnv(FORMAT, n=N, threads=CORES, seed=seed, opponent=opponent, masks="joint")
    rng = np.random.default_rng(seed)
    step = env.reset()
    open_, wins = np.ones(N, bool), 0
    while open_.any():
        actions, _, _ = sample(params, step.obs[:, 0], step.masks[:, 0], rng)
        step = env.step(actions)
        ended = step.done & open_          # each battle's first finished episode only
        wins += int((step.winner[ended] == 0).sum())
        open_ &= ~ended
    return round(wins / N, 3)


def run(hidden, seconds, check):
    rng = np.random.default_rng(0)
    env = rl.VecEnv(FORMAT, n=N, threads=CORES, seed=11, opponent="external", masks="joint", autoreset="same_step")
    step = env.reset()
    dim, width = step.obs.shape[-1], step.masks.shape[-1]
    params = init(dim, hidden, width, rng)
    count = sum(w.size + b.size for w, b in params)
    opponents = ("random", "max_base_power", "simple_heuristics") if check else ()
    before = {k: evaluate(params, k, 100 + i) for i, k in enumerate(opponents)}
    m, v, t = jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params), jnp.float32(0)
    obs = np.empty((T, N, 2, dim), np.float32)
    mask = np.empty((T, N, 2, width), bool)
    valid, action = np.empty((T, N, 2), bool), np.empty((T, N, 2), np.int64)
    logp, value, reward = (np.empty((T, N, 2), np.float32) for _ in range(3))
    done = np.empty((T, N), bool)
    rows = []          # per iteration: rollout s, update s, battles, valid rows, adam steps, entropy
    load, start = os.getloadavg(), time.perf_counter()
    while time.perf_counter() - start < seconds:
        t0 = time.perf_counter()
        battles = 0
        for i in range(T):
            obs[i], mask[i], valid[i] = step.obs, step.masks, step.needs_action
            action[i], logp[i], value[i] = sample(params, step.obs, step.masks, rng)
            step = env.step(action[i])
            reward[i], done[i] = step.reward, step.done
            battles += int(done[i].sum())
        advantage = gae(value, reward, done, valid, sample(params, step.obs, step.masks, rng)[2])
        t1 = time.perf_counter()
        flat = [a.reshape(-1, *a.shape[3:]) for a in (obs, mask, action, logp, advantage, advantage + value)]
        ids = np.flatnonzero(valid.reshape(-1))
        steps, entropy = 0, 0.
        for _ in range(EPOCHS):
            order = rng.permutation(ids)
            for first in range(0, len(order) - MINIBATCH + 1, MINIBATCH):
                pick = order[first:first + MINIBATCH]
                params, m, v, t, entropy = adam(params, m, v, t, tuple(a[pick] for a in flat))
                steps += 1
        params = [(np.asarray(w), np.asarray(b)) for w, b in params]
        rows.append((t1 - t0, time.perf_counter() - t1, battles, len(ids), steps, float(entropy)))
    steady = rows[1:] or rows          # the first update compiles
    roll, upd, games, valid_rows, steps = (sum(r[i] for r in steady) for i in range(5))
    after = {k: evaluate(params, k, 100 + i) for i, k in enumerate(opponents)}
    return dict(hidden=hidden, params=count, n=N, rounds_per_rollout=T, epochs=EPOCHS, minibatch=MINIBATCH, threads=CORES,
                iterations=len(rows), games_trained_on=sum(r[2] for r in rows), first_update_s=round(rows[0][1], 2),
                rollout_battles_per_s=round(games / roll, 1), rows_per_game=round(valid_rows / max(games, 1), 1),
                update_share=round(upd / (roll + upd), 3), update_us_per_row_pass=round(1e6 * upd / (steps * MINIBATCH), 2),
                update_ms_per_adam_step=round(1000 * upd / steps, 1), update_row_passes_per_s=round(steps * MINIBATCH / upd),
                end_to_end_battles_per_s=round(games / (roll + upd), 1), games_per_hour=round(games / (roll + upd) * 3600),
                hours_for_50M=round(50e6 / (games / (roll + upd)) / 3600, 1),
                entropy_first_last=[round(rows[0][5], 3), round(rows[-1][5], 3)],
                win_rate_before=before, win_rate_after=after, load_average=[round(x, 1) for x in load])


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    rows = [run(512, seconds, True), run(1024, seconds / 2, False)]
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["ppo_loop"] = dict(rows=rows, measured=time.strftime("%Y-%m-%d %H:%M"), jax=jax.__version__,
                            note="complete PPO self-play loop on the CPU: numpy forward pass for both sides, JAX update; "
                                 "steady-state figures leave out the first (compiling) iteration")
    OUT.write_text(json.dumps(data, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
