"""Remote Colab shootout benchmark runner (runs inside a Colab GPU or TPU VM).

Measures apples-to-apples steady-state throughput (games/hour, rollout_s, update_s, VRAM/hardware) for:
  A. Stage 0 MLP (1.2M params, matchup+stats, --infer jax)
  B. Stage 1 Structured Transformer (9.5M params, preset=base, BF16, BattlePool.state() + aux heads)
Optionally runs the Stage 0 forced-disconnect (SIGTERM) resume gate test.

Writes /content/shootout_result.json.
"""
from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pikapro


def hardware_info() -> dict:
    gpu_name = None
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        pass
    # Query JAX inside a short subprocess so the parent Jupyter kernel never holds /dev/accel0 (TPU lock) or GPU VRAM!
    jax_probe = subprocess.check_output(
        [sys.executable, "-c",
         "import json, jax; print(json.dumps({'jax_version': jax.__version__, 'jax_backend': jax.default_backend(), 'jax_devices': [str(d) for d in jax.devices()]}))"],
        text=True,
    ).strip().splitlines()[-1]
    jinfo = json.loads(jax_probe)
    mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    return dict(
        python=platform.python_version(),
        cpu_count=os.cpu_count(),
        ram_gb=mem_gb,
        gpu_name=gpu_name,
        **jinfo,
        pikapro_version=getattr(pikapro, "__version__", "0.2.0"),
    )


def summarize_metrics(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return {"error": "no metrics rows", "iters": 0}
    # Steady state: skip iter 1 JIT compile and initial empty-battle warmup rounds
    live = [r for r in rows[1:] if r.get("battles", 0) > 0]
    steady = live[len(live) // 3:] if len(live) >= 6 else (live or rows[1:] or rows)
    total_b = sum(r["battles"] for r in steady)
    total_t = sum(r["rollout_s"] + r["update_s"] for r in steady)
    mean_roll = sum(r["rollout_s"] for r in steady) / len(steady)
    mean_upd = sum(r["update_s"] for r in steady) / len(steady)
    mean_rows = sum(r["rows"] for r in steady) / len(steady)
    gph = total_b / max(total_t, 1e-6) * 3600.0
    # Also compute decision-normalized games/h at 79 decisions/game (learned-policy length)
    gph_79 = (sum(r["rows"] for r in steady) / 79.0) / max(total_t, 1e-6) * 3600.0
    return dict(
        total_iters=len(rows),
        steady_iters=len(steady),
        total_games=rows[-1]["games"],
        steady_battles=total_b,
        games_per_hour=round(gph),
        games_per_hour_79dec=round(gph_79),
        mean_rollout_s=round(mean_roll, 4),
        mean_update_s=round(mean_upd, 4),
        update_share=round(mean_upd / max(mean_roll + mean_upd, 1e-6), 3),
        mean_rows=round(mean_rows),
        first_iter_s=round(rows[0]["rollout_s"] + rows[0]["update_s"], 2),
        last_entropy=round(rows[-1]["entropy"], 4),
        last_kl=round(rows[-1]["approx_kl"], 5),
        last_aux_loss=round(rows[-1]["aux_loss"], 4) if "aux_loss" in rows[-1] else None,
        last_kl_unif=round(rows[-1]["kl_unif"], 5) if "kl_unif" in rows[-1] else None,
        all_finite=all(np.isfinite(r["actor_loss"]) and np.isfinite(r["value_loss"]) for r in rows),
    )


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
    if tail:
        print(tail, flush=True)


def run_stage0_mlp(threads: int, minutes: float) -> dict:
    run = Path("/content/bench_stage0_mlp")
    cmd = [
        sys.executable, "/content/selfplay-train.py", str(run),
        "--minutes", str(minutes), "--features", "matchup+stats", "--infer", "jax",
        "--n", "1024", "--rounds", "32", "--epochs", "2", "--minibatch", "4096",
        "--threads", str(threads), "--eval-n", "32", "--eval-every", "9999",
        "--snapshot-every", "50", "--save-every", "25",
    ]
    print(">>> Running Stage 0 MLP benchmark:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    _run(cmd)
    res = summarize_metrics(run / "metrics.jsonl")
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


def run_stage1_transformer(threads: int, minutes: float, dtype: str = "bf16", preset: str = "base") -> dict:
    run = Path(f"/content/bench_stage1_{preset}_{dtype}")
    cmd = [
        sys.executable, "/content/selfplay-train-transformer.py", str(run),
        "--preset", preset, "--dtype", dtype, "--minutes", str(minutes),
        "--n", "1024", "--rounds", "32", "--epochs", "2", "--minibatch", "2048",
        "--threads", str(threads), "--eval-n", "0", "--eval-every", "9999",
        "--snapshot-every", "50", "--save-every", "25",
    ]
    print(f">>> Running Stage 1 Transformer ({preset}, {dtype}):", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    _run(cmd)
    res = summarize_metrics(run / "metrics.jsonl")
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    res["preset"] = preset
    res["dtype"] = dtype
    return res


def run_resume_gate(threads: int) -> dict:
    run = Path("/content/stage0_resume_gate")
    base = [
        sys.executable, "/content/selfplay-train.py", str(run),
        "--n", "256", "--rounds", "16", "--minibatch", "1024", "--eval-n", "32",
        "--features", "matchup+stats", "--infer", "jax", "--threads", str(threads),
        "--save-every", "1", "--snapshot-every", "5", "--eval-every", "10",
    ]
    print(">>> Running Stage 0 forced-disconnect (SIGTERM) resume gate...", flush=True)
    p = subprocess.Popen(base + ["--minutes", "3"])
    while True:
        mp = run / "metrics.jsonl"
        if mp.exists() and len(mp.read_text().splitlines()) >= 4:
            p.send_signal(signal.SIGTERM)
            break
        if p.poll() is not None:
            raise RuntimeError(f"Trainer exited early with code {p.returncode}")
        time.sleep(0.5)
    p.wait(timeout=60)
    s1 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
    subprocess.run(base + ["--resume", "--games", str(s1["games"] + 400), "--minutes", "3"], check=True)
    s2 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
    passed = (
        s2["iteration"] > s1["iteration"]
        and s2["adam_t"] > s1["adam_t"]
        and s2["resume_count"] == s1["resume_count"] + 1
        and s2["env_seed"] != s1["env_seed"]
    )
    assert passed, f"Resume gate failed: {s1} -> {s2}"
    return dict(
        passed=passed,
        before={k: s1[k] for k in ("iteration", "games", "adam_t", "env_seed", "resume_count")},
        after={k: s2[k] for k in ("iteration", "games", "adam_t", "env_seed", "resume_count")},
    )


def main():
    threads = min(os.cpu_count() or 8, 32)
    mlp_min = float(os.environ.get("MLP_MINUTES", "2.0"))
    s1_min = float(os.environ.get("S1_MINUTES", "2.5"))
    do_resume = os.environ.get("RUN_RESUME_GATE", "0") == "1"

    out = {"hardware": hardware_info()}
    print("HARDWARE:", json.dumps(out["hardware"]), flush=True)
    out["stage0_mlp"] = run_stage0_mlp(threads, mlp_min)
    print("STAGE0_MLP:", json.dumps(out["stage0_mlp"]), flush=True)
    out["stage1_base_bf16"] = run_stage1_transformer(threads, s1_min, dtype="bf16", preset="base")
    print("STAGE1_BASE_BF16:", json.dumps(out["stage1_base_bf16"]), flush=True)
    if do_resume:
        out["resume_gate"] = run_resume_gate(threads)
        print("RESUME_GATE:", json.dumps(out["resume_gate"]), flush=True)

    Path("/content/shootout_result.json").write_text(json.dumps(out, indent=2))
    print("SHOOTOUT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
