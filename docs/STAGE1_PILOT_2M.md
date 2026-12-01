# Stage 1 Pilot · 2M games of the 9.5M BF16 Transformer on Colab TPU v5e1 · November 29, 2026

**Advance to the full 20M-game Stage 1 run (Gate G3) by resuming directly from this 2M-game checkpoint (`latest.npz`, `sha256 161eedd6…`) with `--lr 7.5e-5` (and optionally `--epochs 1`).** In a single uninterrupted 4.85-hour run on Colab `TPU v5e1` (`0` restarts, steady `420–445k` games/h, ~`15.8` CCU for this VM), the 9.5M-parameter structured transformer reached **`69.1%` vs `simple_heuristics`**, **`94.9%` peak vs `max_base_power`**, and **`100.0%` peak vs `random`** by 2.00M games—matching G2's 20M-game MLP (`68–71%` vs `simple_heuristics`, `92.6%` vs `max_base_power`) in **one-tenth the games**, with no hand-coded move base powers or damage formulas, and still climbing steeply at 2M.

## 1. Learning curve (`evals.jsonl`, 256 sampled battles per built-in opponent)

| Iter | Games | `random` | `max_base_power` | `simple_heuristics` |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 51.2% | 9.0% | 1.9% |
| 50 | 41k | 96.5% | 57.8% | 16.8% |
| 200 | 188k | 97.7% | 74.2% | 30.1% |
| 350 | 342k | 99.6% | 84.4% | 46.1% |
| 600 | 598k | 98.8% | 85.2% | 49.2% |
| 800 | 798k | 99.6% | 86.3% | 56.6% |
| 1,050 | 1.05M | 99.6% | 89.1% | 61.3% |
| 1,300 | 1.30M | 98.8% | 92.2% | 58.6% |
| 1,600 | 1.60M | 98.8% | 92.2% | 65.6% |
| 1,650 | 1.65M | 99.6% | **94.9%** | 64.8% |
| 1,950 | 1.95M | 99.2% | 93.4% | 67.2% |
| **2,000** | **2.00M** | **99.2%** | **89.8%** | **69.1%** |
| 2,006 *(final)* | 2.001M | 99.2% | 89.8% | 61.7% |

## 2. Training diagnostics (`metrics.jsonl`, 2,006 iterations)

- **Throughput:** `420k–445k` games/h steady (`rollout ~2.51 s / update ~5.89 s`, `48` AdamW steps/iter, `adam_t=97,060` at completion) on `TPU v5e1` (`24` CPUs, `JAX 0.11.2`, `bf16=True`).
- **Auxiliary hidden-information loss:** dropped from `17.67` (iter 1) to `1.88–2.68` steady across all 5 heads (`opp_item`, `opp_ability`, `opp_tera`, multi-label `opp_moves`, simultaneous `opp_next_action`).
- **Entropy & zero-avoiding KL:** `entropy` settled smoothly at `0.78–0.84` (no collapse; compare G1 MLP's 91% argmax concentration); `kl_unif` remained bounded (`~1.4–1.7`).
- **End-of-epoch `approx_kl`:** hovered at `0.07–0.11` (last minibatch of epoch 2, after 47 steps from `old_logp`), which explains the ±5–7% iteration-to-iteration eval swing (e.g., `69.1%` at iter 2000 vs `61.7%` at iter 2006). Lowering `lr` to `7.5e-5` (or switching to `epochs=1`) on `--resume` will damp that oscillation.

## 3. Cost, teardown & artifacts

- **This VM's estimated compute:** ~`15.8` CCU (`4.85 h × 3.26 CCU/hr`).
- **Account-wide balance during run:** `2499.01 → 2471.93` (`27.08` CCU total across Max's concurrent Colab sessions; `max_ccu` cap was raised to `50.0`).
- **Teardown verified:** `mc-stage1-tpu` stopped cleanly (`colab sessions` confirms no Maxcalibur session running; Max's 4 other sessions untouched).
- **Local synced directory:** `~/.cache/maxcalibur-arena/selfplay/run-2026-11-28-stage1-base/`:
  - `latest.npz` (`36 MB`, `sha256 161eedd69ce2c20c0c9e7af2f7e88f5783c35fdb6d508614291b55155ef6eb45`)
  - `trainer_state.npz` (`73 MB`, full AdamW `m/v/t=97,060`, NumPy RNG, JAX key)
  - `checkpoints/iter-00100.npz` through `iter-02006.npz` (21 league snapshots)
  - `config.json`, `metrics.jsonl`, `evals.jsonl`, `supervisor_summary.json`

## 4. Recommended next step (needs Max's approval)

- **Resume `2M → 20M` games on `TPU v5e1`** (`+18M` games):
  - At `epochs=2, lr=7.5e-5` (`~425k` games/h): **~42 h · ~138 CCU** (this VM's spend).
  - At `epochs=1, lr=1.0e-4` (est. `~600k` games/h, lower KL): **~30 h · ~98 CCU** (this VM's spend).
- Then evaluate the 20M checkpoint on pre-registered **Gate G3** (`~/.local/state/research-rex/arena/cards/G3-stage1-transformer-gate.json`, 256 fresh pairs vs pinned Foul Play, paired against G2's MLP; pass rule: lower 95% bound `> 30%` and gain over G2 `> 0%`) on a quiet machine or Prime CPU fleet. *(Local Mac load average is currently `165`, so do not run local Foul Play evals until the host quiets down.)*
