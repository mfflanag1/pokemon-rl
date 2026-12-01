#!/usr/bin/env bash
# Stage 1 5-minute GPU throughput benchmark for the 9.5M-param structured transformer via google-colab-cli.
#
# Run ONLY after Stage 0 clears and Colab compute units are approved.
# Usage:
#     bash scripts/colab-stage1-bench.sh [A100|L4|H100] [base|medium] [minutes]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

GPU="${1:-A100}"
PRESET="${2:-base}"
MINUTES="${3:-5}"
SESSION="maxcalibur-s1-bench"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/artifacts/runs/colab-stage1-bench-${GPU}-${PRESET}"
mkdir -p "${OUT_DIR}"

echo "=== 1. Check Colab compute-unit balance ==="
colab usage

echo "=== 2. Provision ${GPU} session (${SESSION}) ==="
colab new -s "${SESSION}" --gpu "${GPU}"
trap 'echo "=== Cleaning up: stopping ${SESSION} ==="; colab stop -s "${SESSION}" || true' EXIT
echo "=== Live burn rate with ${GPU} active ==="
colab usage

echo "=== 3. Install pikapro==0.2.0 and inspect VM ==="
colab install -s "${SESSION}" pikapro==0.2.0
colab exec -s "${SESSION}" --timeout 120 <<'PY'
import os, jax, pikapro
print("CPUs:", os.cpu_count(), "JAX:", jax.__version__, jax.default_backend(), jax.devices(), "pikapro:", pikapro.__version__)
PY

echo "=== 4. Upload Stage 1 encoder, model, and trainer ==="
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_stage1_encoder.py" /content/pokemon_stage1_encoder.py
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_stage1_model.py" /content/pokemon_stage1_model.py
colab upload -s "${SESSION}" "${REPO_ROOT}/scripts/selfplay-train-transformer.py" /content/selfplay-train-transformer.py

echo "=== 5. Run ${MINUTES}-minute Stage 1 transformer benchmark (${PRESET}) ==="
colab exec -s "${SESSION}" --timeout 0 --env "BENCH_MINUTES=${MINUTES}" --env "PRESET=${PRESET}" <<'PY'
import json, os, subprocess, sys
from pathlib import Path
run = Path("/content/stage1_bench")
cmd = [
    sys.executable, "/content/selfplay-train-transformer.py", str(run),
    "--preset", os.environ["PRESET"], "--minutes", os.environ["BENCH_MINUTES"],
    "--n", "1024", "--rounds", "32", "--minibatch", "2048", "--epochs", "2",
    "--threads", str(os.cpu_count() or 8), "--save-every", "10", "--snapshot-every", "50",
    "--eval-every", "50", "--eval-n", "64",
]
subprocess.run(cmd, check=True)
rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
steady = rows[2:] if len(rows) > 3 else rows
gph = sum(r["games_per_hour"] for r in steady) / len(steady)
roll = sum(r["rollout_s"] for r in steady) / len(steady)
upd = sum(r["update_s"] for r in steady) / len(steady)
print(f"STAGE1_BENCH: preset={os.environ['PRESET']} steady_iters={len(steady)} games_per_hour={gph:,.0f} rollout_s={roll:.3f} update_s={upd:.3f}")
for target_m in (20, 50, 100):
    print(f"  {target_m:3d}M games -> {target_m * 1e6 / gph:6.1f} GPU-hours")
PY

echo "=== 6. Download metrics & config ==="
colab download -s "${SESSION}" /content/stage1_bench/config.json "${OUT_DIR}/config.json"
colab download -s "${SESSION}" /content/stage1_bench/metrics.jsonl "${OUT_DIR}/metrics.jsonl"
colab usage
