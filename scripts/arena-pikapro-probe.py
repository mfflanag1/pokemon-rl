"""Step (b) probe: how fast does Pikapro play gen9randombattle here, against the pinned Showdown?

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/arena-pikapro-probe.py [SECONDS]

Random legal actions on both sides, so this measures the engine, not a policy. The Showdown side
(packages/arena/random-battles.mjs) plays the same kind of battles through the project's own
StructuredSession, one process, which is what the learner's collectors use. Writes the numbers
to ~/.cache/maxcalibur-arena/pikapro.json (read by the Arena's Prime ladder). It does not check
that Pikapro's battles match Showdown's: that parity test is the next step before adopting it.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import numpy as np
import pikapro
from pikapro import rl

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / ".cache/maxcalibur-arena/pikapro.json"


def pikapro_rate(n, threads, seconds):
    env = rl.VecEnv("gen9randombattle", n=n, threads=threads, seed=7, opponent="random")
    rng = np.random.default_rng(0)
    env.reset()
    steps = battles = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        step = env.step(env.sample_actions(rng, players=(0,)))
        steps += n
        battles += int(np.sum(np.asarray(step.terminated) | np.asarray(step.truncated)))
    elapsed = time.perf_counter() - start
    env.close()
    return dict(n=n, threads=threads, seconds=round(elapsed, 2), battles_per_s=round(battles / elapsed, 1),
                requests_per_s=round(steps / elapsed))


def showdown_rate(seconds):
    out = subprocess.run(["node", "packages/arena/random-battles.mjs", str(seconds)], cwd=ROOT,
                         capture_output=True, text=True, timeout=seconds * 4 + 60)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    cores = os.cpu_count()
    rows = [pikapro_rate(256, 1, seconds), pikapro_rate(1024, cores, seconds)]
    sd = showdown_rate(seconds)
    one = rows[0]["battles_per_s"]
    result = dict(pikapro=pikapro.__version__ if hasattr(pikapro, "__version__") else "0.2.0", cores=cores,
                  pikapro_rows=rows, showdown=sd, speedup_one_core=round(one / max(sd["battles_per_s"], 1e-9), 1),
                  parity=None, measured=time.strftime("%Y-%m-%d %H:%M"),
                  summary=(f"{one:,.0f} battles/s on one core vs Showdown's {sd['battles_per_s']:.1f} "
                           f"(×{one / max(sd['battles_per_s'], 1e-9):,.0f}); {rows[1]['battles_per_s']:,.0f}/s on {cores} cores"))
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    if old.get("parity"):                       # keep the parity test's result (scripts/arena-pikapro-parity.py)
        par = old["parity"]
        result["parity"] = par
        result["summary"] += (f" · parity {par['exact']}/{par['games']} exact, "
                              f"{par.get('same_mechanics', par['exact'])}/{par['games']} same mechanics")
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
