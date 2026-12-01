# F42: frozen policy sampling diagnostic

Status: completed and independently verified on November 6, 2026. **Changing to greedy selection did not repair F41’s assisted-policy deficit.** Against baseline-v1, assisted remained below matched control under both sampling rules in every seed. Greedy raised observed win rates for both arms; its estimated additional benefit to assistance was positive but uncertain (+0.59 to +5.47 pp). Only seed 9311 reached the +5 pp practical threshold, and no adjusted interaction interval excluded zero. All three predeclared sampling gates failed. This is a valid completed comparison, not proof that sampling has zero effect.

## Primary result

Each cell below contains 512 fresh baseline-v1 games. Every baseline game terminated, with no ties or cutoffs. Rates are wins/games; differences and intervals are percentage points (pp).

| Seed | Control stochastic | Assisted stochastic | Control greedy | Assisted greedy | Gap reduction / interaction | Adjusted bootstrap | Gate |
|---|---:|---:|---:|---:|---:|---|---|
| 7103 | 243/512 (47.46%) | 137/512 (26.76%) | 277/512 (54.10%) | 190/512 (37.11%) | +3.71 | [-7.81, +15.23] | failed |
| 8209 | 261/512 (50.98%) | 159/512 (31.05%) | 301/512 (58.79%) | 202/512 (39.45%) | +0.59 | [-9.96, +11.13] | failed |
| 9311 | 248/512 (48.44%) | 129/512 (25.20%) | 284/512 (55.47%) | 193/512 (37.70%) | +5.47 | [-5.47, +16.99] | failed |

The interaction is `(assisted greedy − control greedy) − (assisted stochastic − control stochastic)`. Point estimates are +3.71, +0.59 and +5.47 pp, but every adjusted interval includes zero. Assisted-minus-control under greedy remains −16.99, −19.34 and −17.77 pp; all three adjusted bootstrap intervals are negative. The conservative bounded intervals are wider and are retained below. A positive interaction would not itself establish assisted superiority.

Greedy-minus-stochastic assisted gains were +10.35, +8.40 and +12.50 pp; the diagnostic adjusted intervals are positive for 7103 and 9311, inconclusive for 8209. Corresponding control gains were +6.64, +7.81 and +7.03 pp, all inconclusive under the larger diagnostic family. These are changes in playing behavior with frozen weights, not learning gains.

## What this changes about the next decision

The simple explanation that better learned rankings were hidden mainly by diffuse sampling has not been established. At these frozen F41 checkpoints, greedy selection is insufficient to recover matched control performance against baseline-v1. The audit’s coverage and information-representation concerns therefore remain higher-priority leads than a larger run of the same assistance objective.

The next proposed step is a bounded learner-state teaching audit: inspect a fixed, representative set of learner-visited decisions, stratified by remaining Pokémon and other relevant state conditions, and distinguish target quality, missing observable information, and state coverage before choosing one training change. Any new teacher labeling, replay acquisition or training would be a separately specified intervention. This result does not establish coverage or representation as the cause, and no next experiment has been launched.

## Fixed design and uncertainty

All six F41 final checkpoints (seeds 7103/8209/9311, control/assisted) retained parameters, Adam moments and step 2048. No optimizer was called. Original stochastic inference was delegated unchanged. Greedy selected the lowest legal slot attaining the maximum of the same masked probability distribution, with behavior log probability zero. Opposing baseline-v1/tactical/base-power/random policies were unchanged.

The fixed budget was 9,216 games: 12 cells × 768, comprising 512 baseline-v1, 128 tactical, 64 base-power and 64 random games per cell. Both seats and all four cells share one resampled team/mechanics family. The 1,152 fixed new schedules contain 2,304 exact team identities, disjoint from F41 teacher train/probe/evaluation identities and the quarantine list. Different policies can consume different mechanics events; this is common starting-schedule pairing, not identical downstream shocks.

The nine primary contrasts are the two baseline assisted-minus-control comparisons and their interaction, separately for each seed. The remaining 51 diagnostics retain mode effects and other-opponent comparisons. All use 20,000 paired-family bootstrap draws and separate multiplicity families. Bootstrap coverage is approximate. The interaction support is [-2,2], so its Hoeffding radius is twice the simple-difference radius. Small diagnostic panels have low power and limited extreme-tail precision; absence of a detected regression does not establish noninferiority.

The per-seed sampling gate required cutoff-aware interaction at least +5 pp, primary-adjusted bootstrap lower bound above zero, and all four baseline cutoff rates ≤5%; all three seeds were required. Only seed 9311 passed the point-size threshold; none passed the interval requirement. All passed the cutoff criterion.

## Complete accounting

The single driver finished in **663.08 seconds (11.05 minutes)** on the qualified CPU FP32 runtime. Evaluation wall time was 607.46 s, including 564.57 s collection. The sampled fresh-worker replay loop took 51.51 s; the broader verification/reporting timer was 52.91 s. These scopes overlap and must not be added. CPU-core seconds were not measured. Peak parent RSS was **680.75 MiB**, excluding worker memory.

Scientific totals: 9,216 evaluation games, 443,081 decision attempts, 9,216 terminals, 0 administrative cutoffs, 4,512 learner wins, 4,704 losses and 0 true ties. The mixed-opponent total is descriptive, not a strength estimate. There were 442,982 accepted decisions and 99 rejected attempts. The 443,081 submitted attempts comprise 221,752 learner-seat choices and 221,329 opponent-seat choices. Learner choices include 84 rejected attempts and 7,992 single-legal-action choices; waiting frames are excluded. The learner action breakdown is 153,486 ordinary moves, 60,715 switches and 7,551 Tera actions. No training games, PPO rows, demonstrations, teacher games, optimizer updates or self-play were generated.

An additional 96 prespecified games were freshly replayed with new eight-worker pools and exactly matched complete production game records. Replays are verification executions, excluded from the 9,216 scientific games.

Qualification passed 25 focused checks and a 100.79-second real-worker preflight comprising 96 fresh engineering games, 96 fresh-worker replays and 12 exact historical F41 stochastic replays. Earlier failed engineering and diagnosis executions are preserved separately and excluded from science. The initial eight-versus-one-worker comparison differed in one logged probability by 3.58e-7, with identical actions/outcomes; replay was qualified at production inference capacity before launch. No batch-shape invariance is claimed.

## All 60 dependent contrasts

Classification counts: {'inconclusive': 48, 'negative': 10, 'positive': 2}. Labels positive/negative/inconclusive refer to the approximate adjusted bootstrap interval, not a promotion or causal verdict. With no outcome cutoffs, point-bound endpoints coincide; sampling uncertainty remains.

| Seed | Opponent | Contrast | Point bounds (pp) | Adjusted bootstrap (pp) | Bounded Hoeffding (pp) | Result |
|---|---|---|---|---|---|---|
| 7103 | baseline-v1 | assisted_vs_control_greedy | [-16.99, -16.99] | [-27.34, -6.64] | [-38.44, +4.45] | negative |
| 7103 | baseline-v1 | assisted_vs_control_stochastic | [-20.70, -20.70] | [-29.10, -12.22] | [-42.15, +0.74] | negative |
| 7103 | baseline-v1 | greedy_vs_stochastic_assisted | [+10.35, +10.35] | [+1.13, +19.92] | [-14.05, +34.75] | positive |
| 7103 | baseline-v1 | greedy_vs_stochastic_control | [+6.64, +6.64] | [-2.93, +16.60] | [-17.76, +31.04] | inconclusive |
| 7103 | baseline-v1 | sampling_interaction | [+3.71, +3.71] | [-7.81, +15.23] | [-39.18, +46.60] | inconclusive |
| 7103 | tactical | assisted_vs_control_greedy | [-20.31, -20.31] | [-45.31, +5.47] | [-69.11, +28.49] | inconclusive |
| 7103 | tactical | assisted_vs_control_stochastic | [-17.19, -17.19] | [-35.16, +0.93] | [-65.99, +31.61] | inconclusive |
| 7103 | tactical | greedy_vs_stochastic_assisted | [+5.47, +5.47] | [-12.50, +24.22] | [-43.33, +54.27] | inconclusive |
| 7103 | tactical | greedy_vs_stochastic_control | [+8.59, +8.59] | [-11.72, +29.69] | [-40.21, +57.39] | inconclusive |
| 7103 | tactical | sampling_interaction | [-3.12, -3.12] | [-29.69, +25.00] | [-100.73, +94.48] | inconclusive |
| 7103 | base_power | assisted_vs_control_greedy | [-1.56, -1.56] | [-29.69, +26.56] | [-70.58, +67.45] | inconclusive |
| 7103 | base_power | assisted_vs_control_stochastic | [-20.31, -20.31] | [-39.06, -3.12] | [-89.33, +48.70] | negative |
| 7103 | base_power | greedy_vs_stochastic_assisted | [+10.94, +10.94] | [-14.37, +32.81] | [-58.08, +79.95] | inconclusive |
| 7103 | base_power | greedy_vs_stochastic_control | [-7.81, -7.81] | [-31.25, +12.50] | [-76.83, +61.20] | inconclusive |
| 7103 | base_power | sampling_interaction | [+18.75, +18.75] | [-17.49, +53.12] | [-119.28, +156.78] | inconclusive |
| 7103 | random | assisted_vs_control_greedy | [-1.56, -1.56] | [-7.81, +0.00] | [-70.58, +67.45] | inconclusive |
| 7103 | random | assisted_vs_control_stochastic | [-6.25, -6.25] | [-18.75, +4.69] | [-75.26, +62.76] | inconclusive |
| 7103 | random | greedy_vs_stochastic_assisted | [+7.81, +7.81] | [+0.00, +19.06] | [-61.20, +76.83] | inconclusive |
| 7103 | random | greedy_vs_stochastic_control | [+3.12, +3.12] | [+0.00, +12.50] | [-65.89, +72.14] | inconclusive |
| 7103 | random | sampling_interaction | [+4.69, +4.69] | [-6.25, +17.19] | [-133.34, +142.72] | inconclusive |
| 8209 | baseline-v1 | assisted_vs_control_greedy | [-19.34, -19.34] | [-28.71, -9.77] | [-40.78, +2.11] | negative |
| 8209 | baseline-v1 | assisted_vs_control_stochastic | [-19.92, -19.92] | [-27.43, -12.41] | [-41.37, +1.52] | negative |
| 8209 | baseline-v1 | greedy_vs_stochastic_assisted | [+8.40, +8.40] | [-0.82, +17.97] | [-16.00, +32.80] | inconclusive |
| 8209 | baseline-v1 | greedy_vs_stochastic_control | [+7.81, +7.81] | [-1.37, +16.91] | [-16.59, +32.21] | inconclusive |
| 8209 | baseline-v1 | sampling_interaction | [+0.59, +0.59] | [-9.96, +11.13] | [-42.30, +43.47] | inconclusive |
| 8209 | tactical | assisted_vs_control_greedy | [-25.78, -25.78] | [-50.93, +1.56] | [-74.58, +23.02] | inconclusive |
| 8209 | tactical | assisted_vs_control_stochastic | [-21.09, -21.09] | [-40.62, +0.00] | [-69.89, +27.71] | inconclusive |
| 8209 | tactical | greedy_vs_stochastic_assisted | [+6.25, +6.25] | [-13.28, +26.56] | [-42.55, +55.05] | inconclusive |
| 8209 | tactical | greedy_vs_stochastic_control | [+10.94, +10.94] | [-7.81, +29.69] | [-37.86, +59.74] | inconclusive |
| 8209 | tactical | sampling_interaction | [-4.69, -4.69] | [-32.97, +25.78] | [-102.29, +92.91] | inconclusive |
| 8209 | base_power | assisted_vs_control_greedy | [-4.69, -4.69] | [-26.56, +18.75] | [-73.70, +64.33] | inconclusive |
| 8209 | base_power | assisted_vs_control_stochastic | [-14.06, -14.06] | [-39.06, +10.94] | [-83.08, +54.95] | inconclusive |
| 8209 | base_power | greedy_vs_stochastic_assisted | [+17.19, +17.19] | [-7.81, +42.49] | [-51.83, +86.20] | inconclusive |
| 8209 | base_power | greedy_vs_stochastic_control | [+7.81, +7.81] | [-12.50, +26.56] | [-61.20, +76.83] | inconclusive |
| 8209 | base_power | sampling_interaction | [+9.38, +9.38] | [-23.44, +40.62] | [-128.65, +147.40] | inconclusive |
| 8209 | random | assisted_vs_control_greedy | [+1.56, +1.56] | [+0.00, +9.38] | [-67.45, +70.58] | inconclusive |
| 8209 | random | assisted_vs_control_stochastic | [-4.69, -4.69] | [-14.06, +0.00] | [-73.70, +64.33] | inconclusive |
| 8209 | random | greedy_vs_stochastic_assisted | [+4.69, +4.69] | [+0.00, +14.06] | [-64.33, +73.70] | inconclusive |
| 8209 | random | greedy_vs_stochastic_control | [-1.56, -1.56] | [-9.38, +0.00] | [-70.58, +67.45] | inconclusive |
| 8209 | random | sampling_interaction | [+6.25, +6.25] | [+0.00, +21.88] | [-131.78, +144.28] | inconclusive |
| 9311 | baseline-v1 | assisted_vs_control_greedy | [-17.77, -17.77] | [-28.02, -7.62] | [-39.22, +3.67] | negative |
| 9311 | baseline-v1 | assisted_vs_control_stochastic | [-23.24, -23.24] | [-30.47, -15.82] | [-44.69, -1.80] | negative |
| 9311 | baseline-v1 | greedy_vs_stochastic_assisted | [+12.50, +12.50] | [+2.89, +22.11] | [-11.90, +36.90] | positive |
| 9311 | baseline-v1 | greedy_vs_stochastic_control | [+7.03, +7.03] | [-2.77, +17.19] | [-17.37, +31.43] | inconclusive |
| 9311 | baseline-v1 | sampling_interaction | [+5.47, +5.47] | [-5.47, +16.99] | [-37.42, +48.36] | inconclusive |
| 9311 | tactical | assisted_vs_control_greedy | [-21.88, -21.88] | [-45.47, -0.78] | [-70.68, +26.93] | negative |
| 9311 | tactical | assisted_vs_control_stochastic | [-17.97, -17.97] | [-35.16, -0.78] | [-66.77, +30.83] | negative |
| 9311 | tactical | greedy_vs_stochastic_assisted | [+7.03, +7.03] | [-8.75, +23.44] | [-41.77, +55.83] | inconclusive |
| 9311 | tactical | greedy_vs_stochastic_control | [+10.94, +10.94] | [-9.53, +32.81] | [-37.86, +59.74] | inconclusive |
| 9311 | tactical | sampling_interaction | [-3.91, -3.91] | [-29.84, +19.53] | [-101.51, +93.69] | inconclusive |
| 9311 | base_power | assisted_vs_control_greedy | [-18.75, -18.75] | [-45.31, +1.87] | [-87.76, +50.26] | inconclusive |
| 9311 | base_power | assisted_vs_control_stochastic | [-26.56, -26.56] | [-51.56, -3.12] | [-95.58, +42.45] | negative |
| 9311 | base_power | greedy_vs_stochastic_assisted | [+14.06, +14.06] | [-14.37, +40.62] | [-54.95, +83.08] | inconclusive |
| 9311 | base_power | greedy_vs_stochastic_control | [+6.25, +6.25] | [-14.06, +25.00] | [-62.76, +75.26] | inconclusive |
| 9311 | base_power | sampling_interaction | [+7.81, +7.81] | [-28.12, +40.62] | [-130.22, +145.84] | inconclusive |
| 9311 | random | assisted_vs_control_greedy | [+0.00, +0.00] | [-10.94, +10.94] | [-69.01, +69.01] | inconclusive |
| 9311 | random | assisted_vs_control_stochastic | [-1.56, -1.56] | [-7.81, +0.00] | [-70.58, +67.45] | inconclusive |
| 9311 | random | greedy_vs_stochastic_assisted | [+0.00, +0.00] | [-7.81, +7.81] | [-69.01, +69.01] | inconclusive |
| 9311 | random | greedy_vs_stochastic_control | [-1.56, -1.56] | [-10.94, +6.25] | [-70.58, +67.45] | inconclusive |
| 9311 | random | sampling_interaction | [+1.56, +1.56] | [-10.94, +17.19] | [-136.47, +139.59] | inconclusive |

## Endpoint outcomes and terminal-only values

Frozen critic values below are averaged per terminal game, with MSE against terminal reward. They describe different visited trajectories and outcomes; lower error does not by itself establish a better critic or explain the treatment deficit.

| Seed | Cell | Opponent | Wins / games | Cutoffs | Attempts | Terminal mean value | Terminal value MSE |
|---|---|---|---:|---:|---:|---:|---:|
| 7103 | control_stochastic | baseline-v1 | 243/512 | 0 | 23015 | 0.490343 | 0.167349 |
| 7103 | control_stochastic | tactical | 50/128 | 0 | 6402 | 0.472443 | 0.172434 |
| 7103 | control_stochastic | base_power | 58/64 | 0 | 2995 | 0.738104 | 0.111232 |
| 7103 | control_stochastic | random | 62/64 | 0 | 3746 | 0.808112 | 0.079253 |
| 7103 | assisted_stochastic | baseline-v1 | 137/512 | 0 | 24540 | 0.259719 | 0.140039 |
| 7103 | assisted_stochastic | tactical | 28/128 | 0 | 7049 | 0.224039 | 0.129155 |
| 7103 | assisted_stochastic | base_power | 45/64 | 0 | 3562 | 0.461708 | 0.248218 |
| 7103 | assisted_stochastic | random | 58/64 | 0 | 4125 | 0.674983 | 0.181312 |
| 7103 | control_greedy | baseline-v1 | 277/512 | 0 | 22740 | 0.523828 | 0.163629 |
| 7103 | control_greedy | tactical | 61/128 | 0 | 6343 | 0.477719 | 0.165307 |
| 7103 | control_greedy | base_power | 53/64 | 0 | 2919 | 0.720324 | 0.113472 |
| 7103 | control_greedy | random | 64/64 | 0 | 3257 | 0.798851 | 0.085524 |
| 7103 | assisted_greedy | baseline-v1 | 190/512 | 0 | 24234 | 0.304365 | 0.185627 |
| 7103 | assisted_greedy | tactical | 35/128 | 0 | 7283 | 0.289805 | 0.153280 |
| 7103 | assisted_greedy | base_power | 52/64 | 0 | 3407 | 0.526232 | 0.213871 |
| 7103 | assisted_greedy | random | 63/64 | 0 | 3351 | 0.695242 | 0.153662 |
| 8209 | control_stochastic | baseline-v1 | 261/512 | 0 | 22929 | 0.526380 | 0.170060 |
| 8209 | control_stochastic | tactical | 56/128 | 0 | 6268 | 0.464628 | 0.179668 |
| 8209 | control_stochastic | base_power | 55/64 | 0 | 2938 | 0.638859 | 0.155025 |
| 8209 | control_stochastic | random | 64/64 | 0 | 3555 | 0.809292 | 0.076295 |
| 8209 | assisted_stochastic | baseline-v1 | 159/512 | 0 | 24967 | 0.260149 | 0.148434 |
| 8209 | assisted_stochastic | tactical | 29/128 | 0 | 6606 | 0.225369 | 0.132518 |
| 8209 | assisted_stochastic | base_power | 46/64 | 0 | 3651 | 0.405333 | 0.241951 |
| 8209 | assisted_stochastic | random | 61/64 | 0 | 3937 | 0.651497 | 0.176379 |
| 8209 | control_greedy | baseline-v1 | 301/512 | 0 | 22143 | 0.571428 | 0.170599 |
| 8209 | control_greedy | tactical | 70/128 | 0 | 5938 | 0.519033 | 0.169935 |
| 8209 | control_greedy | base_power | 60/64 | 0 | 2648 | 0.666595 | 0.161936 |
| 8209 | control_greedy | random | 63/64 | 0 | 3375 | 0.803874 | 0.078556 |
| 8209 | assisted_greedy | baseline-v1 | 202/512 | 0 | 24464 | 0.292215 | 0.178268 |
| 8209 | assisted_greedy | tactical | 37/128 | 0 | 6606 | 0.269837 | 0.150953 |
| 8209 | assisted_greedy | base_power | 57/64 | 0 | 3176 | 0.470542 | 0.283771 |
| 8209 | assisted_greedy | random | 64/64 | 0 | 3357 | 0.704956 | 0.149121 |
| 9311 | control_stochastic | baseline-v1 | 248/512 | 0 | 22696 | 0.448545 | 0.169511 |
| 9311 | control_stochastic | tactical | 45/128 | 0 | 6166 | 0.383938 | 0.163897 |
| 9311 | control_stochastic | base_power | 53/64 | 0 | 2860 | 0.578994 | 0.148358 |
| 9311 | control_stochastic | random | 63/64 | 0 | 4152 | 0.722906 | 0.125181 |
| 9311 | assisted_stochastic | baseline-v1 | 129/512 | 0 | 24325 | 0.251223 | 0.140300 |
| 9311 | assisted_stochastic | tactical | 22/128 | 0 | 6607 | 0.211218 | 0.099885 |
| 9311 | assisted_stochastic | base_power | 36/64 | 0 | 3602 | 0.342891 | 0.212321 |
| 9311 | assisted_stochastic | random | 62/64 | 0 | 4331 | 0.705858 | 0.167941 |
| 9311 | control_greedy | baseline-v1 | 284/512 | 0 | 22907 | 0.505731 | 0.180745 |
| 9311 | control_greedy | tactical | 59/128 | 0 | 6473 | 0.448313 | 0.174424 |
| 9311 | control_greedy | base_power | 57/64 | 0 | 2832 | 0.635564 | 0.153099 |
| 9311 | control_greedy | random | 62/64 | 0 | 4040 | 0.745416 | 0.113537 |
| 9311 | assisted_greedy | baseline-v1 | 193/512 | 0 | 23144 | 0.291878 | 0.172026 |
| 9311 | assisted_greedy | tactical | 31/128 | 0 | 6393 | 0.243139 | 0.147818 |
| 9311 | assisted_greedy | base_power | 45/64 | 0 | 3310 | 0.391534 | 0.294094 |
| 9311 | assisted_greedy | random | 62/64 | 0 | 3717 | 0.685022 | 0.169414 |

## Integrity and scope

Workflow and driver exited 0 with clean ownership/cleanup. The independent postcheck verified all 2,716 inherited live/frozen files, 565 new admitted live/frozen files, 1,614 evidence files, the complete output inventory, all six checkpoint identities, receipt content hash, archived byte equality and completion linkage. A separate standard-library/NumPy checker read all 1,152 raw chunks and independently reproduced 48 endpoint summaries, 60 point/interval contrasts, all gates and 96 saved replay joins. No new games or updates ran for those postchecks.

Fable 5.1 design/code reviews and independent Codex source reviews were followed by verified dispositions. The final Fable 5.1 snapshot claims review found no consequential issue; its three minor clarifications were checked against the raw accounting and gate results and incorporated here. This critique did not execute tests; the separate integrity and numerical postchecks did. The pinned simulator was verified unchanged, not rebuilt.

- [Sealed scientific receipt](../artifacts/reports/f42-sampling-diagnostic.json).
- [Full measured report](../artifacts/runs/f42-sampling-diagnostic-v1/report.json).
- [Integrity postcheck](../artifacts/reviews/f42-sampling-diagnostic-postcheck.json).
- [Independent raw-outcome check](../artifacts/reviews/f42-sampling-diagnostic-independent-claims.json).
- [Preparation/review dispositions](../artifacts/reviews/f42-sampling-diagnostic-preparation/review-dispositions.json).
- [Final claims review and verified dispositions](../artifacts/reviews/f42-sampling-diagnostic-postrun-review/dispositions.json).
- [Prior teaching-signal audit](../artifacts/reviews/f41-teaching-signal-audit-v1/DECISION.md).

Admission SHA256: `ab09966450c95c64765cbc094f01b1815c9cb2514c66599a438ef35901e34fe7`. Receipt byte SHA256: `1157b59894c835021c5ac9a8e122f2a1914d9fd2d46f52df38e0fad7ad1604b0`.

Baseline-v1 is historically familiar and excluded from F41 training. Tactical and the demonstration teacher were training components. Shared corpus/checkpoints and recurring official generation do not establish independent training replication, held-out-team distributions or public strength. Full G2/G3/G4 remain open; the blocked F35 native goal is unchanged. No promotion, publication, raw upload, public server, reserved data, cloud spending or further experiment is authorized by this result.
