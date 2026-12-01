"""Step (b), second measurement: Pikapro self-play throughput with a neural policy choosing both sides.

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/arena-pikapro-selfplay.py [SECONDS]

The policy is an untrained MLP over Pikapro's basic observation (1,688 floats per player), masked
softmax over the 15 joint actions, sampled; two sizes, about 1.1M and 2.8M parameters. Numpy
float32 on the CPU (Accelerate BLAS). This measures the loop a self-play learner would run, minus
the gradient update: environment steps plus one batched forward pass per request round. Adds the
numbers to ~/.cache/maxcalibur-arena/pikapro.json under "selfplay".
"""
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
from pikapro import rl

OUT = Path.home() / ".cache/maxcalibur-arena/pikapro.json"


def mlp(sizes, rng):
    return [(rng.standard_normal((a, b), dtype=np.float32) / np.sqrt(a), np.zeros(b, np.float32))
            for a, b in zip(sizes[:-1], sizes[1:])]


def forward(params, x):
    for i, (w, b) in enumerate(params):
        x = x @ w + b
        if i < len(params) - 1:
            np.maximum(x, 0, out=x)
    return x


def run(hidden, n, seconds, threads):
    rng = np.random.default_rng(0)
    env = rl.VecEnv("gen9randombattle", n=n, threads=threads, seed=11, opponent="external", masks="joint")
    step = env.reset()
    obs_dim = step.obs.shape[-1]
    params = mlp([obs_dim, hidden, hidden, step.masks.shape[-1]], rng)
    n_params = sum(w.size + b.size for w, b in params)
    battles = rounds = 0
    t_policy = t_env = 0.0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        t0 = time.perf_counter()
        logits = forward(params, step.obs.reshape(-1, obs_dim)).reshape(n, 2, -1)
        logits = np.where(step.masks, logits, -1e9)
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=-1, keepdims=True)
        u = rng.random((n, 2, 1), dtype=np.float32)
        actions = (p.cumsum(axis=-1) < u).sum(axis=-1).clip(0, p.shape[-1] - 1).astype(np.int64)
        t1 = time.perf_counter()
        step = env.step(actions)
        t2 = time.perf_counter()
        t_policy += t1 - t0
        t_env += t2 - t1
        rounds += 1
        battles += int(np.sum(step.done))
    elapsed = time.perf_counter() - start
    env.close()
    return dict(hidden=hidden, params=n_params, n=n, threads=threads, seconds=round(elapsed, 1),
                battles_per_s=round(battles / elapsed, 1), request_rounds_per_s=round(rounds / elapsed, 1),
                policy_share=round(t_policy / (t_policy + t_env), 2),
                games_per_hour=round(battles / elapsed * 3600), hours_for_50M=round(50e6 / max(battles / elapsed, 1e-9) / 3600, 1))


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 15
    cores = os.cpu_count()
    rows = [run(512, 1024, seconds, cores), run(1024, 1024, seconds, cores)]
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["selfplay"] = dict(rows=rows, measured=time.strftime("%Y-%m-%d %H:%M"),
                            note="untrained MLP, numpy float32 on CPU; environment steps plus one batched forward pass "
                                 "per request round; no gradient update")
    OUT.write_text(json.dumps(data, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
