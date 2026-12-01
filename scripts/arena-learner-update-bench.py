"""Step (b), update cost of the existing learner: steady-state time of optimize_batch. No battles.

    PYTHONPATH=python .venv/bin/python scripts/arena-learner-update-bench.py

Same inputs as scripts/arena-f47-diagnostic.py (the F34 seed-7103 state, F47's saved 1,024-row
batch). The first optimize_batch call compiles; the next five are timed. One call is one cohort:
2 epochs x 4 minibatches of 256 rows = 8 Adam steps = 2,048 row-passes. Also times the jit-compiled
forward pass alone on the same 1,024 rows (what acting costs once features exist). Adds the
numbers to ~/.cache/maxcalibur-arena/pikapro.json under "existing_learner".
"""
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
BATCH = ROOT / "artifacts/reviews/f47-prime-cpu-sandbox-pilot-v2/exported/output/run/cell-0-workers-4/batch.npz"
OUT = Path.home() / ".cache/maxcalibur-arena/pikapro.json"


def main():
    import numpy as np
    import jax
    from pokemon_online_continuation.common import load_initial
    from pokemon_structured_policy.learning import optimize_batch, ROWS, EPOCHS, MINIBATCH
    from pokemon_structured_policy.network import forward, PARAMETER_COUNT
    from pokemon_full_train.learning import derived_seed
    parameters, optimizer, *_ = load_initial(7103)
    with np.load(BATCH, allow_pickle=False) as z:
        batch = {k: z[k].copy() for k in z.files}
    seed = derived_seed("f45-profile-optimizer-v1", 7103)
    load = os.getloadavg()
    tick = time.perf_counter()
    p, o, _ = optimize_batch(parameters, optimizer, batch, seed)
    first = time.perf_counter() - tick
    times = []
    for _ in range(5):
        tick = time.perf_counter()
        p, o, _ = optimize_batch(p, o, batch, seed)
        times.append(time.perf_counter() - tick)
    fwd = jax.jit(forward)
    x = jax.numpy.asarray(batch["features"])
    jax.block_until_ready(fwd(parameters, x))
    tick = time.perf_counter()
    for _ in range(20):
        jax.block_until_ready(fwd(parameters, x))
    forward_s = (time.perf_counter() - tick) / 20
    best = min(times)
    passes = EPOCHS * ROWS
    row = dict(parameters=int(PARAMETER_COUNT), features=int(batch["features"].shape[1]), rows=ROWS, epochs=EPOCHS,
               minibatch=MINIBATCH, first_call_s=round(first, 3), timed_calls_s=[round(t, 4) for t in times],
               cohort_s=round(best, 4), ms_per_adam_step=round(1000 * best / (passes // MINIBATCH), 2),
               us_per_row_pass=round(1e6 * best / passes, 1), row_passes_per_s=round(passes / best),
               forward_1024_rows_ms=round(1000 * forward_s, 2), forward_us_per_row=round(1e6 * forward_s / ROWS, 1),
               load_average=[round(v, 1) for v in load], measured=time.strftime("%Y-%m-%d %H:%M"))
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["existing_learner"] = row
    OUT.write_text(json.dumps(data, indent=1))
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
