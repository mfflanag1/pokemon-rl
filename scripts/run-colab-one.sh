#!/usr/bin/env bash
# Run one isolated Colab accelerator benchmark (L4, A100, or TPU v6e1/v5e1) with guaranteed VM teardown.
#
# Usage:
#     bash scripts/run-colab-one.sh <label> <--gpu|--tpu> <variant> [run_resume_gate=0|1]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

LABEL="$1"
ACCEL_FLAG="$2"
VARIANT="$3"
RUN_RESUME="${4:-0}"
EXTRA_ARGS=("${@:5}")
SESSION="mc-${LABEL}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/artifacts/runs/colab-shootout/${LABEL}"
mkdir -p "${OUT_DIR}"

echo "=== [${LABEL}] Balance BEFORE ==="
colab usage | tee "${OUT_DIR}/usage_before.txt"

echo "=== [${LABEL}] Provisioning ${ACCEL_FLAG} ${VARIANT} (session ${SESSION}) ==="
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  colab new -s "${SESSION}" "${ACCEL_FLAG}" "${VARIANT}" "${EXTRA_ARGS[@]}"
else
  colab new -s "${SESSION}" "${ACCEL_FLAG}" "${VARIANT}"
fi
trap 'echo "=== [${LABEL}] Teardown: stopping ${SESSION} ==="; colab stop -s "${SESSION}" || true; echo "=== [${LABEL}] Balance AFTER ==="; colab usage | tee "${OUT_DIR}/usage_after.txt" || true' EXIT

echo "=== [${LABEL}] Live burn rate WHILE ACTIVE ==="
sleep 3
colab usage | tee "${OUT_DIR}/usage_active.txt"

echo "=== [${LABEL}] Installing pikapro==0.2.0 ==="
colab install -s "${SESSION}" pikapro==0.2.0

echo "=== [${LABEL}] Uploading Stage 0 & Stage 1 files ==="
colab upload -s "${SESSION}" "${REPO_ROOT}/scripts/selfplay-train.py" /content/selfplay-train.py
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_selfplay_features.py" /content/pokemon_selfplay_features.py
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_stage1_encoder.py" /content/pokemon_stage1_encoder.py
colab upload -s "${SESSION}" "${REPO_ROOT}/python/pokemon_stage1_model.py" /content/pokemon_stage1_model.py
colab upload -s "${SESSION}" "${REPO_ROOT}/scripts/selfplay-train-transformer.py" /content/selfplay-train-transformer.py
colab upload -s "${SESSION}" "${REPO_ROOT}/scripts/colab-shootout-remote.py" /content/colab-shootout-remote.py

echo "=== [${LABEL}] Executing remote shootout benchmark ==="
colab exec -s "${SESSION}" --timeout 0 \
  --env "MLP_MINUTES=2.0" \
  --env "S1_MINUTES=2.5" \
  --env "RUN_RESUME_GATE=${RUN_RESUME}" \
  -f "${REPO_ROOT}/scripts/colab-shootout-remote.py"

echo "=== [${LABEL}] Downloading results ==="
colab download -s "${SESSION}" /content/shootout_result.json "${OUT_DIR}/shootout_result.json"
colab download -s "${SESSION}" /content/bench_stage0_mlp/metrics.jsonl "${OUT_DIR}/stage0_mlp_metrics.jsonl" || true
colab download -s "${SESSION}" /content/bench_stage1_base_bf16/metrics.jsonl "${OUT_DIR}/stage1_base_bf16_metrics.jsonl" || true

echo "=== [${LABEL}] Done (EXIT trap will stop VM & log final balance) ==="
