"""Quick TPU v5e1 throughput tuning (minibatch=4096, epochs=2 vs 1, base vs medium) + Stage 1 TPU resume gate.

Writes /content/tpu_tune_result.json. Runs inside a Colab TPU v5e1 session without holding /dev/accel0 in parent.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    tail = "\n".join(proc.stdout.strip().splitlines()[-4:])
    if tail:
        print(tail, flush=True)


def summarize(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    live = [r for r in rows[1:] if r.get("battles", 0) > 0]
    steady = live[len(live) // 3:] if len(live) >= 6 else (live or rows[1:] or rows)
    tb = sum(r["battles"] for r in steady)
    tt = sum(r["rollout_s"] + r["update_s"] for r in steady)
    mr = sum(r["rollout_s"] for r in steady) / len(steady)
    mu = sum(r["update_s"] for r in steady) / len(steady)
    return dict(
        total_iters=len(rows),
        steady_iters=len(steady),
        total_games=rows[-1]["games"],
        games_per_hour=round(tb / max(tt, 1e-6) * 3600.0),
        games_per_hour_79dec=round((sum(r["rows"] for r in steady) / 79.0) / max(tt, 1e-6) * 3600.0),
        mean_rollout_s=round(mr, 4),
        mean_update_s=round(mu, 4),
        update_share=round(mu / max(mr + mu, 1e-6), 3),
        first_iter_s=round(rows[0]["rollout_s"] + rows[0]["update_s"], 2),
        last_aux_loss=round(rows[-1]["aux_loss"], 4),
        all_finite=all(np.isfinite(r["actor_loss"]) and np.isfinite(r["value_loss"]) for r in rows),
    )


def bench(tag: str, preset: str, minibatch: int, epochs: int, minutes: float, threads: int) -> dict:
    run = Path(f"/content/tune_{tag}")
    cmd = [
        sys.executable, "/content/selfplay-train-transformer.py", str(run),
        "--preset", preset, "--dtype", "bf16", "--minutes", str(minutes),
        "--n", "1024", "--rounds", "32", "--epochs", str(epochs), "--minibatch", str(minibatch),
        "--threads", str(threads), "--eval-n", "0", "--eval-every", "9999",
        "--snapshot-every", "50", "--save-every", "25",
    ]
    print(f">>> [{tag}] {' '.join(cmd)}", flush=True)
    _run(cmd)
    res = summarize(run / "metrics.jsonl")
    print(f"RESULT[{tag}]: {json.dumps(res)}", flush=True)
    return res


def stage1_tpu_resume_gate(threads: int) -> dict:
    run = Path("/content/stage1_tpu_resume_gate")
    base = [
        sys.executable, "/content/selfplay-train-transformer.py", str(run),
        "--preset", "base", "--dtype", "bf16", "--n", "1024", "--rounds", "32",
        "--epochs", "1", "--minibatch", "4096", "--threads", str(threads),
        "--eval-n", "0", "--eval-every", "9999", "--snapshot-every", "5", "--save-every", "1",
    ]
    print(">>> Running Stage 1 9.5M Transformer forced-disconnect (SIGTERM) resume gate on TPU...", flush=True)
    p = subprocess.Popen(base + ["--minutes", "3"])
    while True:
        mp = run / "metrics.jsonl"
        if mp.exists() and len(mp.read_text().splitlines()) >= 3:
            p.send_signal(signal.SIGTERM)
            break
        if p.poll() is not None:
            raise RuntimeError(f"Trainer exited early: {p.returncode}")
        time.sleep(0.5)
    p.wait(timeout=120)
    s1 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
    _run(base + ["--resume", "--games", str(s1["games"] + 1500), "--minutes", "3"])
    s2 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
    passed = (
        s2["iteration"] > s1["iteration"]
        and s2["adam_t"] > s1["adam_t"]
        and s2["resume_count"] == s1["resume_count"] + 1
        and s2["env_seed"] != s1["env_seed"]
    )
    assert passed, f"Stage 1 TPU resume gate failed: {s1} -> {s2}"
    out = dict(
        passed=passed,
        before={k: s1[k] for k in ("iteration", "games", "adam_t", "env_seed", "resume_count")},
        after={k: s2[k] for k in ("iteration", "games", "adam_t", "env_seed", "resume_count")},
    )
    print("STAGE1_TPU_RESUME:", json.dumps(out), flush=True)
    return out


def main():
    threads = min(os.cpu_count() or 24, 32)
    out = {
        "base_mb4096_ep2": bench("base_mb4096_ep2", "base", 4096, 2, 2.0, threads),
        "base_mb4096_ep1": bench("base_mb4096_ep1", "base", 4096, 1, 1.5, threads),
        "medium_mb4096_ep2": bench("medium_mb4096_ep2", "medium", 4096, 2, 1.5, threads),
        "stage1_tpu_resume_gate": stage1_tpu_resume_gate(threads),
    }
    Path("/content/tpu_tune_result.json").write_text(json.dumps(out, indent=2))
    print("TPU_TUNE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
