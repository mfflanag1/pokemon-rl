# Stage 1 Complete — 20M-Game Structured Transformer (`base`, 9.50M params)

**Stage 1 self-play training reached `20,000,587` Gen 9 Random Battles (`iter 22,382`, `adam_t = 586,086`) cleanly on Google Colab `TPU v5e1`, finishing at `99.6%` vs `random`, `99.6%` vs `max_base_power`, and `96.1%` vs `simple_heuristics` (`97.7%` peak; `94.3%` average across the final 10 evals). Ready for pre-registered Gate G3 against pinned Foul Play.**

## Checkpoint & Artifacts

- **Pinned immutable checkpoint:** `~/.cache/maxcalibur-arena/selfplay/g3-stage1-transformer-22382.npz` (symlinked at `stage1-policy.npz`)
  - **SHA-256:** `b0f1f97631ec188bb1447423a733470447dbf7552d023f469da79b6c3feb9fc5`
  - **Size:** `38.02 MB` (`9.50M` parameters; `d_model=320, n_heads=8, n_layers=6, d_ff=960`, BF16 matmuls with FP32 master weights/heads/AdamW)
- **Resumable optimizer/RNG state:** `~/.cache/maxcalibur-arena/selfplay/run-2026-11-28-stage1-base/trainer_state.npz` (`76.03 MB`, `adam_t=586,086`, `resume_count=5`)
- **League history:** `103` snapshots (`iter-00100.npz` → `iter-22382.npz`) in `~/.cache/maxcalibur-arena/selfplay/run-2026-11-28-stage1-base/checkpoints/`
- **Logs:** `metrics.jsonl` (`22,548` rows), `evals.jsonl` (`145` rows), `supervisor_summary.json`

## Training Curve (`0 → 20M` Games)

Evaluated via `pikapro.rl.VecEnv(switch_by="position")`, `256` sampled battles per opponent (`evals.jsonl`):

| Milestone | Iter | Games | `random` | `max_base_power` | `simple_heuristics` | Notes |
|---|---:|---:|---:|---:|---:|---|
| Init | `0` | `0` | `51.2%` | `9.0%` | `1.9%` | Random weights |
| 0.5M | `500` | `495,283` | `98.8%` | `84.4%` | `48.0%` | Pilot (`epochs=2, lr=1.5e-4`) |
| 1.0M | `1,000` | `1,000,511` | `99.6%` | `91.0%` | `57.0%` | Pilot |
| 2.0M (pilot end) | `2,006` | `2,000,883` | `99.2%` | `89.8%` | `61.7%` | Pilot peak `69.1%`; `approx_kl ~ 0.09` |
| 2.2M (resume #1) | `2,200` | `2,194,975` | `100.0%` | `98.4%` | `78.9%` | Switched to `epochs=1, lr=1.0e-4` (`kl ~ 0.009`) |
| 2.4M | `2,400` | `2,394,539` | `100.0%` | `95.7%` | `86.3%` | +24.6 pts over pilot end |
| 5.0M | `5,200` | `5,068,134` | `100.0%` | `97.7%` | `92.2%` | Crossed 90%+ |
| 10.0M | `10,600` | `9,920,882` | `100.0%` | `98.0%` | `92.2%` | Sustained 92–96% band |
| 15.0M | `16,400` | `14,931,040` | `100.0%` | `99.6%` | `93.0%` | Games lengthened ~10% |
| Peak | `19,200` | `17,306,299` | `100.0%` | `98.8%` | **`97.7%`** | `250 / 256` wins |
| **Final (20M)** | **`22,382`** | **`20,000,587`** | **`99.6%`** | **`99.6%`** | **`96.1%`** | Final 10-eval avg: `99.9% / 99.5% / 94.3%` |

## Optimization & Compute Accounting

- **Final 50-iter metrics (`metrics.jsonl`):** `566,591` games/hr, `approx_kl = 0.0071`, `entropy = 0.426` (plateaued cleanly with zero collapse), `aux_loss = 2.576`.
- **Key training win:** Switching from `epochs=2, lr=1.5e-4` (`kl ~ 0.09`, `425k` g/h) to `epochs=1, lr=1.0e-4` (`kl ~ 0.007`, `565–660k` g/h) both eliminated KL oscillation (+17.2 pts vs `simple_heuristics` in 200k games) and raised throughput by +35–55%.
- **Compute units (`TPU v5e1`, `3.26` CCU/hr):**
  - 0 → 2M pilot: `~15.8` VM-CCU (`4.85 h`)
  - 2M → 20M resume: **`103.79` VM-CCU** (`~31.8 h`, vs `140.0` CCU cap)
  - **Total Stage 1 (`0 → 20M`):** **`~119.6` VM-CCU** (`~36.7` TPU-hours); final Colab account balance `2,342.73` CCU with `0` active assignments (`0.0/hr`).

## Next Step — Gate G3

- Pre-registered card: `~/.local/state/research-rex/arena/cards/G3-stage1-transformer-gate.json` (`256` fresh seat-swapped pairs against pinned Foul Play `200 ms`, paired `g2` MLP vs `transformer` policy alone, pass rule: transformer lower 95% bound `> 30%` AND paired gain over G2 `> 0%`).
- Note on uncertainty: Built-in `simple_heuristics` (`94–97.7%`) is a sanity floor, not the target — Foul Play's search + set modeling is far stronger, so Gate G3 is the real measurement before any Stage 2 (`50–100M` scale + R-NaD) spend.
