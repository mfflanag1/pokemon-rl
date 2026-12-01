# Stage 0 · Google Colab accelerator shootout & bring-up · November 28, 2026

**Use Colab `TPU v5e1` (`24` CPU cores, `3.26` CCU/hr) for Stage 1 and Stage 2 training; skip GPU queues unless A100/H100 capacity clears and beats `93k` games/CCU.** Across the shootout (`0.99` compute units spent total under Max's `10`-unit cap; balance `2500.00 → 2499.01`, `0` active sessions), `TPU v5e1` provisioned immediately on 3 of 3 attempts while `A100`, `A100 --high-mem`, `H100` and `G4` all returned `503 Service Unavailable` and `TPU v6e1` timed out at 120 s. Against `NVIDIA L4` (`12` CPUs, `2.33` CCU/hr), `TPU v5e1` ran the Stage 0 MLP **1.69× faster** (`1.34M` vs `795k` games/h) and the Stage 1 9.5M-parameter BF16 transformer **2.61× faster** (`304k` vs `117k` games/h; **1.86× more games per compute unit**). Both forced-disconnect (`SIGTERM`) resume gates passed cleanly on Colab (Stage 0 MLP on L4; Stage 1 9.5M transformer on TPU v5e1).

## 1. Accelerator availability and live burn rates

Measured 28 Nov 2026 (20:00–20:50 EST) via official `google-colab-cli==0.8.0` (`colab usage` while active; `artifacts/runs/colab-shootout/`):

| Accelerator | Provisioning (3 tries max) | CPU cores | RAM | Live burn rate | JAX backend |
| --- | --- | ---: | ---: | ---: | --- |
| **`TPU v5e1`** | **Ready in <5 s (3/3)** | **24** | 50.5 GB | **3.26 CCU/hr** | `tpu` (`JAX 0.11.2`) |
| `NVIDIA L4` | Ready in <10 s (1/1) | 12 | 56.9 GB | 2.33 CCU/hr | `gpu` (`JAX 0.11.1`, 23 GiB) |
| `NVIDIA A100` (40 GB) | `503 Service Unavailable` | — | — | not observed | — |
| `NVIDIA A100 --high-mem` (80 GB) | `503 Service Unavailable` | — | — | not observed | — |
| `NVIDIA H100` | `503 Service Unavailable` | — | — | not observed | — |
| `NVIDIA G4` | `503 Service Unavailable` | — | — | not observed | — |
| `TPU v6e1` | `120 s ReadTimeout` | — | — | not observed | — |

## 2. Measured throughput (`n=1024`, `rounds=32`, `pikapro==0.2.0`)

Steady-state averages exclude iteration 1 (XLA JIT compile) and the first third of live iterations (initial episode length warm-up). Both raw `games/h` and decision-normalized `@79 dec/game` (learned-policy game length from `docs/STRATEGY_REVIEW_2026_11_24.md`) are reported.

| Workload | Hardware | Batch / Epochs | Games/h (steady) | @79 dec/game | Rollout / Update | Update share | Games / CCU | Compile (iter 1) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Stage 0 MLP (1.2M, `matchup+stats`) | L4 | mb 4096, ep 2 | 794,543 | 624,770 | 3.82 s / 0.35 s | 8.4% | 341k | 14.8 s |
| **Stage 0 MLP (1.2M, `matchup+stats`)** | **TPU v5e1** | mb 4096, ep 2 | **1,341,654** | **938,250** | **2.61 s / 0.12 s** | **4.5%** | **412k** | **5.2 s** |
| Stage 1 Transformer `base` (9.5M, BF16) | L4 | mb 2048, ep 2 | 116,529 | 144,604 | 3.49 s / 15.28 s | 81.4% | 50k | 71.0 s |
| **Stage 1 Transformer `base` (9.5M, BF16)** | **TPU v5e1** | **mb 2048, ep 2** | **303,565** | **289,988** | **2.31 s / 6.87 s** | **74.9%** | **93k** | **22.8 s** |
| Stage 1 Transformer `base` (9.5M, BF16) | TPU v5e1 | mb 4096, ep 2 | 241,764 | 267,876 | 2.32 s / 7.73 s | 76.9% | 74k | 24.9 s |
| **Stage 1 Transformer `base` (9.5M, BF16)** | **TPU v5e1** | **mb 4096, ep 1** | **393,291** | **430,798** | **2.38 s / 3.87 s** | **61.9%** | **121k** | **21.1 s** |
| Stage 1 Transformer `medium` (3.6M, BF16) | TPU v5e1 | mb 4096, ep 2 | 538,916 | 545,853 | 1.50 s / 3.40 s | 69.4% | 165k | 18.2 s |

### Notes from the runs
- **Why `mb=2048` beat `mb=4096` on TPU v5e1 (`base`):** `minibatch=2048` ran 12% faster per epoch (`6.87 s` vs `7.73 s`, likely avoiding activation spilling on TPU v5e1's 16 GB HBM) AND took twice as many Adam steps per iteration, dropping the 5-head hidden-information auxiliary loss from ~18.7 to `1.90` in 15 iterations (10k games) vs `6.55` for `mb=4096` in 11 iterations.
- **Stage 0 MLP learning check:** In 2.0 minutes on TPU v5e1 (45 iterations, 40,363 games), the MLP jumped from `40.6% → 100.0%` vs `random`, `6.2% → 71.9%` vs `max_base_power`, and `0.0% → 40.6%` vs `simple_heuristics`.
- **All runs numerically finite** (`all_finite=true`, zero NaNs/Infs in BF16 with FP32 master weights, RMSNorm, softmax and AdamW moments).
- **TPU gotcha caught and fixed:** Cloud TPU enforces an exclusive `/dev/accel0` lock per process. Any parent launcher must not import `jax` before spawning a training subprocess (fixed in `scripts/colab-shootout-remote.py`).

## 3. Forced-disconnect (`SIGTERM`) resume gates

Both trainers passed forced-disconnect resume verification on Colab hardware (`latest.npz` + `trainer_state.npz`):

| Gate | Hardware | Before `SIGTERM` | After `--resume` | Verdict |
| --- | --- | --- | --- | --- |
| Stage 0 MLP (`selfplay-train.py`) | NVIDIA L4 | iter 5, 207 games, `adam_t=70`, `env_seed=1` | iter 12, 658 games, `adam_t=154`, `env_seed=589417859`, `resume_count=1` | **PASS** |
| Stage 1 9.5M Transformer (`selfplay-train-transformer.py`) | TPU v5e1 | iter 4, 1,591 games, `adam_t=56`, `env_seed=1` | iter 8, 3,609 games, `adam_t=106`, `env_seed=896742308`, `resume_count=1` | **PASS** |

## 4. Projected Stage 1 & Stage 2 cost on `TPU v5e1` (`3.26` CCU/hr)

Against Max's current **`2,499.01` CCU** balance (Google AI Ultra includes 2,000 CCU/month with 90-day rollover):

| Config (TPU v5e1, `3.26` CCU/hr) | Stage 1 · 20M games (Gate G3) | Stage 2 · 50M games | Stage 2 · 100M games |
| --- | --- | --- | --- |
| `base` 9.5M, `mb=2048, ep=2` (`304k` g/h) | **66 h · 215 CCU** | 165 h · 537 CCU | **329 h · 1,074 CCU** |
| `base` 9.5M, `mb=2048, ep=1` *(est. ~430k g/h)* | **~46 h · ~151 CCU** | ~116 h · ~379 CCU | **~233 h · ~758 CCU** |
| `medium` 3.6M, `mb=4096, ep=2` (`539k` g/h) | **37 h · 121 CCU** | 93 h · 302 CCU | **186 h · 605 CCU** |

### Honest uncertainties
- **Game length drift:** Early random/semi-trained games take ~60–75 rounds; mature policies take ~40–50 rounds (making `games/h` roughly 1.2–1.5× faster later in training, though `@79 dec/game` already anchors against that).
- **24-hour runtime limit:** Long runs (66 h for 20M games) span ~3 Colab sessions, so a lightweight local CLI supervisor should periodically `colab download` checkpoints/metrics into `~/.cache/maxcalibur-arena/selfplay/` and auto-recreate + `--resume` across 24 h disconnects.
- **Stage 0 3M-game curve reproduction:** Not yet run (would take ~2.2 h / ~7.2 CCU on TPU v5e1 for the legacy MLP). Because the MLP already hit `40.6%` vs `simple_heuristics` in 2 minutes on TPU v5e1 and both resume gates passed, we can either run that 7-CCU check or go straight into Stage 1's transformer (Gate G3) on Max's call.

## 5. Spend & artifacts

- **Total spent:** **`0.99` compute units** (`2500.00 → 2499.01`; cap was `10.00` CCU).
- **Active sessions after completion:** `0` (`0.00/hr`, verified via `colab sessions` and `colab usage`).
- **Artifacts:**
  - `artifacts/runs/colab-shootout/l4/` (`shootout_result.json`, `usage_*.txt`, `stage0_mlp_metrics.jsonl`, `stage1_base_bf16_metrics.jsonl`)
  - `artifacts/runs/colab-shootout/tpu-v5e1/` (same)
  - `artifacts/runs/colab-shootout/tpu-v5e1-tune/` (`tpu_tune_result.json`, `usage_*.txt`)
