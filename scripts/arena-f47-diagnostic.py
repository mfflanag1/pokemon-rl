"""Step (c): re-run the one call F47 died in, from its saved inputs, on any machine. No battles.

    python scripts/arena-f47-diagnostic.py [--out RESULT.json]

F47 (Prime sandbox, Linux x86_64) collected a 1,024-row batch, then exited with SIGFPE inside the
learner's first compile-and-warmup update. This loads exactly that call's inputs:
- the F34 seed-7103 starting state (optimizer at step 4096), via pokemon_online_continuation.common.load_initial;
- the saved batch: artifacts/reviews/f47-prime-cpu-sandbox-pilot-v2/exported/output/run/cell-0-workers-4/batch.npz;
- the seed derived_seed("f45-profile-optimizer-v1", 7103) from F47's plan;
and calls pokemon_structured_policy.learning.optimize_batch once, with stage markers and Python's fault
handler on (a SIGFPE prints the Python frames). It reports the platform, the 8 step metrics and the
resulting state hash, so runs on macOS, Linux arm64 and Linux x86 can be compared directly.
"""
import faulthandler
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
BATCH = ROOT / "artifacts/reviews/f47-prime-cpu-sandbox-pilot-v2/exported/output/run/cell-0-workers-4/batch.npz"
faulthandler.enable(all_threads=True)


def stage(name, **info):
    print(json.dumps({"stage": name, "t": round(time.perf_counter(), 3), **info}), flush=True)


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    record = {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]}
    stage("start", **record)
    import numpy as np
    import jax
    record.update(numpy=np.__version__, jax=jax.__version__, devices=[str(d) for d in jax.devices()])
    stage("imported", jax=jax.__version__)
    from pokemon_online_continuation.common import load_initial, state_hash
    from pokemon_structured_policy.learning import optimize_batch
    from pokemon_full_train.learning import derived_seed
    parameters, optimizer, catalog, frozen, identity = load_initial(7103)
    record["initial_step"] = int(optimizer[2])
    record["initial_hash"] = state_hash(parameters, optimizer)
    stage("initial state", step=record["initial_step"])
    with np.load(BATCH, allow_pickle=False) as z:
        batch = {k: z[k].copy() for k in z.files}
    record["batch_sha256"] = hashlib.sha256(BATCH.read_bytes()).hexdigest()
    record["batch_rows"] = int(next(iter(batch.values())).shape[0])
    seed = derived_seed("f45-profile-optimizer-v1", 7103)
    stage("batch", rows=record["batch_rows"], keys=sorted(batch))
    tick = time.perf_counter()
    updated, updated_opt, metrics = optimize_batch(parameters, optimizer, batch, seed)
    record.update(seconds=round(time.perf_counter() - tick, 2), steps=len(metrics), final_step=int(updated_opt[2]),
                  state_hash=state_hash(updated, updated_opt), metrics=metrics, completed=True)
    stage("updated", steps=len(metrics), final_step=record["final_step"], seconds=record["seconds"])
    if out:
        out.write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps({k: v for k, v in record.items() if k != "metrics"}, default=str))


if __name__ == "__main__":
    main()
