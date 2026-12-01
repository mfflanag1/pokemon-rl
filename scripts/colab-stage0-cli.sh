#!/usr/bin/env bash
# Stage 0 Google Colab CLI runner (uses official google-colab-cli installed via `uv tool install google-colab-cli`).
#
# Prerequisite (one-time OAuth sign-in, caches token in macOS Keychain):
#     colab usage
#
# Usage:
#     bash scripts/colab-stage0-cli.sh [A100|L4|H100|T4] [bench_minutes]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

GPU="${1:-A100}"
MINUTES="${2:-10}"
SESSION="maxcalibur-s0"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/artifacts/runs/colab-stage0-${GPU}"
mkdir -p "${OUT_DIR}"

echo "=== 1. Check Colab compute-unit balance & burn rate ==="
colab usage

echo "=== 2. Provision ${GPU} session (${SESSION}) ==="
colab new -s "${SESSION}" --gpu "${GPU}"
trap 'echo "=== Cleaning up: stopping ${SESSION} ==="; colab stop -s "${SESSION}" || true' EXIT
echo "=== Live burn rate with ${GPU} active ==="
colab usage

echo "=== 3. Check VM hardware & install pikapro==0.2.0 ==="
colab install -s "${SESSION}" pikapro==0.2.0
colab exec -s "${SESSION}" --timeout 120 <<'PY'
import os, jax, pikapro
print("CPUs:", os.cpu_count(), "JAX:", jax.__version__, jax.default_backend(), jax.devices(), "pikapro:", pikapro.__version__)
PY

echo "=== 4. Upload Stage 0 trainer + features ==="
colab upload -s "${SESSION}" "${REPO_ROOT}/scripts/selfplay-train.py" /content/selfplay-train.py
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_selfplay_features.py" /content/pokemon_selfplay_features.py

echo "=== 5. Run ${MINUTES}-minute GPU benchmark (MLP + matchup+stats) ==="
colab exec -s "${SESSION}" --timeout 0 --env "BENCH_MINUTES=${MINUTES}" <<'PY'
import json, os, subprocess, sys
from pathlib import Path
run = Path("/content/stage0_bench")
cmd = [
    sys.executable, "/content/selfplay-train.py", str(run),
    "--minutes", os.environ["BENCH_MINUTES"], "--features", "matchup+stats", "--infer", "jax",
    "--threads", str(os.cpu_count() or 8), "--save-every", "10", "--snapshot-every", "50", "--eval-every", "20",
]
subprocess.run(cmd, check=True)
rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
steady = rows[2:] if len(rows) > 3 else rows
gph = sum(r["games_per_hour"] for r in steady) / len(steady)
roll = sum(r["rollout_s"] for r in steady) / len(steady)
upd = sum(r["update_s"] for r in steady) / len(steady)
print(f"BENCH_RESULT: steady_iters={len(steady)} games_per_hour={gph:,.0f} rollout_s={roll:.3f} update_s={upd:.3f}")
PY

echo "=== 6. Run forced-disconnect (SIGTERM) resume gate test ==="
colab exec -s "${SESSION}" --timeout 0 <<'PY'
import json, os, signal, subprocess, sys, time
from pathlib import Path
import numpy as np
run = Path("/content/stage0_resume")
base = [
    sys.executable, "/content/selfplay-train.py", str(run),
    "--n", "256", "--rounds", "16", "--minibatch", "1024", "--eval-n", "128",
    "--features", "matchup+stats", "--infer", "jax", "--threads", str(os.cpu_count() or 8),
    "--save-every", "1", "--snapshot-every", "5", "--eval-every", "5",
]
p = subprocess.Popen(base + ["--minutes", "5"])
while True:
    mp = run / "metrics.jsonl"
    if mp.exists() and len(mp.read_text().splitlines()) >= 4:
        p.send_signal(signal.SIGTERM)
        break
    assert p.poll() is None
    time.sleep(0.5)
p.wait(timeout=60)
s1 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
subprocess.run(base + ["--resume", "--games", str(s1["games"] + 600), "--minutes", "5"], check=True)
s2 = json.loads(str(np.load(run / "trainer_state.npz", allow_pickle=False)["meta"]))
assert s2["iteration"] > s1["iteration"] and s2["adam_t"] > s1["adam_t"] and s2["resume_count"] == s1["resume_count"] + 1 and s2["env_seed"] != s1["env_seed"]
print("RESUME_GATE: PASS", {k: s1[k] for k in ("iteration", "adam_t", "env_seed")}, "->", {k: s2[k] for k in ("iteration", "adam_t", "env_seed", "resume_count")})
PY

echo "=== 7. Download metrics & config to ${OUT_DIR} ==="
colab download -s "${SESSION}" /content/stage0_bench/config.json "${OUT_DIR}/config.json"
colab download -s "${SESSION}" /content/stage0_bench/metrics.jsonl "${OUT_DIR}/metrics.jsonl"
colab download -s "${SESSION}" /content/stage0_bench/evals.jsonl "${OUT_DIR}/evals.jsonl"

echo "=== 8. Post-run Colab compute-unit balance ==="
colab usage
