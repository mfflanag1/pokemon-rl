# Pokémon battle learning project (Maxcalibur)

A research implementation for Gen 9 Random Battles: a pinned Pokémon Showdown reference engine, player-only observation contracts, Pikapro vectorized self-play PPO / R-NaD + PFSP, structured Pre-RMSNorm bidirectional transformers with learned embeddings and auxiliary hidden-information heads, fixed Foul Play opponent panels, resumable Colab TPU training, and independently checked experiments.

## Current status — 30 November 2026

**Gate G3 PASSED — Stage 1 structured transformer (`20M` self-play games, `9.50M` params, policy alone with `0 ms` search) reached `40.2%` against pinned Foul Play (`200 ms`, `256` fresh seat-swapped pairs = `512` games/arm), clearing the pre-registered `30.0%` lower-bound gate (`95%` CI `36.1%–44.7%`) and beating G2's MLP (`11.5%`) by `+28.7` percentage points (`+23.8%` to `+33.8%`).**

| Milestone | Architecture & Training | Games | Policy-alone vs Foul Play (`200 ms`) | Reference |
|---|---|---:|---:|---|
| Gate G1 | 1.2M MLP (`matchup` features) | `10M` | `9.6%` (`7.2%–13.7%`) | [G1_SELFPLAY_POLICY_GATE.md](docs/G1_SELFPLAY_POLICY_GATE.md) |
| Gate G2 | 1.2M MLP (`matchup+stats` features) | `10M` | `11.5%` (`9.0%–14.3%`) in G3 (`11.3%` in G2) | [G2_SELFPLAY_STATS_GATE.md](docs/G2_SELFPLAY_STATS_GATE.md) |
| **Gate G3 (PASS)** | **Stage 1 structured transformer (`9.50M` BF16, 33 tokens, 5 aux heads)** | **`20M`** | **`40.2%` (`36.1%–44.7%`, `5 ms/move`)** | [G3_STAGE1_TRANSFORMER_GATE.md](docs/G3_STAGE1_TRANSFORMER_GATE.md) · [STAGE1_20M_COMPLETE.md](docs/STAGE1_20M_COMPLETE.md) |
| Stage 2 v2 (ready) | Pre-RMSNorm + QK-Norm transformer (`9.62M`), 851-move Gen 9 damage/KO/hazard features, R-NaD + PFSP | Target `80–100M` | Pre-registered Gate G4: lower 95% bound `> 67%` | [pokemon_stage2_encoder.py](python/pokemon_stage2_encoder.py) · [selfplay-train-stage2.py](scripts/selfplay-train-stage2.py) |

- **Colab TPU v5e1 bring-up & Stage 1 run:** [STAGE0_COLAB_BENCHMARK.md](docs/STAGE0_COLAB_BENCHMARK.md), [STAGE1_PILOT_2M.md](docs/STAGE1_PILOT_2M.md), and [STAGE1_20M_COMPLETE.md](docs/STAGE1_20M_COMPLETE.md). Switching to `epochs=1, lr=1.0e-4` cured end-of-epoch KL drift (`approx_kl ~ 0.007`), lifted throughput to `565–660k` games/hr (`~119.6` CCU total for 20M games), and pushed built-in `simple_heuristics` winrate to `96.1%` final (`97.7%` peak).
- **Stage 2 v2 verified locally (`5/5` tests in [test-stage2.py](scripts/test-stage2.py)):** adversarial `0.000000` leakage proof (including `0-Atk-IV` opponent mutation), `0` ID mismatches across 176 multi-turn Gen 9 Random Battles turns, `2.75 ms` single-threaded pure-NumPy inference matching JAX FP32 to `1.6e-8`, `200/200` legal Showdown bridge decisions, and full R-NaD + PFSP + resume smoke test.

### Earlier milestone — 28 October 2026 (F40)

F40 re-verified the saved F39 production in a separate execution and recomputed its measured results, without repeating training. All 66 prescribed replays, six saved-update recoveries and nine checkpoint comparisons passed. See [F40_VERIFICATION_REPAIR.md](docs/F40_VERIFICATION_REPAIR.md), [F39_ONLINE_CONTINUATION.md](docs/F39_ONLINE_CONTINUATION.md), and the [28 November handoff](docs/HANDOFF_2026_11_28.md) for the transition from F41–F74 search/fleet experiments to Pikapro self-play transformers.

## Repository contents and reproduction

- `packages/`: Node simulator interfaces, player projections, local clients, and opponent adapters.
- `python/`: encoders (`pokemon_stage1_encoder.py`, `pokemon_stage2_encoder.py`), JAX models (`pokemon_stage1_model.py`, `pokemon_stage2_model.py`), pure-NumPy Showdown bridges (`pokemon_stage1_policy.py`, `pokemon_stage2_policy.py`), learners, collectors, and experiment drivers.
- `scripts/`: self-play trainers (`selfplay-train.py`, `selfplay-train-transformer.py`, `selfplay-train-stage2.py`), Colab supervisors (`colab-stage1-supervisor.py`, `colab-stage2-supervisor.py`), arena panel runner (`arena-card.py`), and verification suites (`test-stage1.py`, `test-stage2.py`).
- `notebooks/`: Colab Stage 0 bring-up notebook (`stage0_colab_bringup.ipynb`).
- `contracts/`: versioned schemas, fixed plans, vocabularies, and compact catalogs.
- `tests/`: source tests and curated fixtures.
- `docs/`: scientific designs, measured handoffs, gate verdicts, and historical reviews.

This source update includes code, tests, contracts, documentation, and notebooks. It does not upload new experiment artifacts, raw run logs, `.npz` checkpoints, external teacher data, vendor checkouts, or environments. See [storage and restoration](REPOSITORY_STORAGE.md).
