# F41: completed teacher-assisted comparison

Status: completed and independently verified on October 29, 2026. All five scientific stages passed, workflow and driver exited 0 with clean ownership/cleanup, and all six seed/arm cells finished before the fixed cutoff. **The learning result is negative for this treatment package: assisted baseline-v1 win rate was lower than matched PPO-only control in every seed, and all three primary benefit gates failed.** This is a completed comparison, not a successful learning gate and not a general rejection of teacher assistance.

The single launcher started at 2026-10-29T18:29:53Z (PID 76719; driver 76756) and completion was recorded at 20:51:46.644440Z. Driver wall time on CPU was **8,513.09 seconds (2 h 21 min 53 s)**. The original authorization clock began 17:59:04Z; readiness finished 18:27:24Z, before its 18:44:04Z cap. The hard execution cutoff stayed 21:59:04Z (5:59:04 p.m. EDT). The blocked F35 native goal is unchanged. No new experiment or publication is authorized.

## Primary result and uncertainty

Each final baseline-v1 panel contains 512 games. All were terminal, with zero ties or cutoffs. Positive differences favor assistance; pp means percentage points. The predeclared gate requires cutoff-aware lower point gain at least +5 pp, approximate family-adjusted bootstrap lower bound above zero, and both final cutoff rates at most 5%. Every seed failed the first two requirements and passed the cutoff requirement.

| Seed | Control wins / rate | Assisted wins / rate | Assisted − control (pp) | Adjusted bootstrap (pp) | Bounded Hoeffding (pp) | Primary gate |
| --- | --- | --- | --- | --- | --- | --- |
| 7103 | 216/512 / 42.19% | 140/512 / 27.34% | -14.84 | [-21.68, -8.01] | [-34.18, +4.50] | failed |
| 8209 | 263/512 / 51.37% | 131/512 / 25.59% | -25.78 | [-33.20, -18.55] | [-45.12, -6.44] | failed |
| 9311 | 253/512 / 49.41% | 147/512 / 28.71% | -20.70 | [-27.15, -14.26] | [-40.04, -1.36] | failed |

All three primary contrasts are regressions under the predeclared approximate bootstrap rule. The conservative bounded interval includes zero for seed 7103; it is negative for 8209 and 9311. All 36 dependent contrasts are retained below: **11 bootstrap regressions, 25 inconclusive, zero improvements**. Baseline assisted-minus-initial regressed in all three seeds; tactical assisted-minus-control regressed in all three, and tactical assisted-minus-initial regressed for 7103 and 9311. Base-power and random contrasts were inconclusive; this does not establish noninferiority. Control-minus-initial baseline changes were −5.27, +6.84 and −1.95 pp, all inconclusive, so this result does not establish that PPO-only continuation improved.

Pairing uses common team/mechanics schedules with seat pairs clustered. The fixed bootstrap used 20,000 resamples, alpha 0.05, a three-contrast primary family and a separate 33-contrast diagnostic family. These are dependent conditional comparisons, not 36 independent replications. Since every endpoint finished, cutoff-aware point bounds coincide; there are no unresolved outcome cutoffs in this run. Sampling uncertainty remains, including the wider bounded intervals. Shared demonstrations, inherited F34 initializations and recurring development schedules limit generalization.

## Fixed treatment and qualification history

All seeds 7103, 8209 and 9311 began both arms from the same-seed F34 final parameters with identical Adam resets. Architecture, PPO optimizer budget and critic targets were unchanged. Each arm ran 256 cohorts of 1,024 selected PPO rows: 256 self-play, 256 frozen same-seed F32 and 512 tactical. Assisted training added the original 0.1 demonstration NLL. There were 2,048 planned optimizer steps per seed/arm. Additional demonstration computation and shared-trunk gradient effects are part of this treatment package and are not separately isolated. No failed F35/F36/F37 labels, engineering data or partial cells were reused.

The explicit teacher policy is `f41-revival-max-own-maxhp-v1`: an own Revival Blessing subchoice selects the legal fainted teammate with greatest cached, previously observed own maximum HP, ties by slot, without native search or RNG. Ordinary requests retain F37 authoritative legal-root filtering before the existing threshold and one sample; there is no generic fallback or repeated search. Raw responses precede validation and accepted labels require Showdown acknowledgment. **The revival heuristic fired zero times in the 480 scientific acquisition games**; its accepted boundary and label path were proved only in discarded engineering checks.

Readiness passed 77 focused checks, the pinned build and all six original collect/update preflight cells. Engineering preflight used two teacher games/44 labels, 288 local training games and six evaluation games, with 48 planned steps plus 48 recovery and 48 parity recomputations. Initial qualification failures are preserved. Later journal-counter audit and supervisor/checker revisions were verified separately; preflight is not claimed to have used every final source byte. The pinned simulator was not rebuilt. Qualification SHA256 is `a9513c5be17dcf6850bdddbba90460434c70a99140f6fe92c6c38339d7b419fe`; independent prelaunch SHA256 is `4f4a11f91825d6cb06b6b8572954084366a11b1d5da4dbd1663044bd2e2681d1`.

## Complete accounting and costs

| Measure | Completed |
| --- | --- |
| checkpoint comparisons | 18 |
| cohorts | 1,536 |
| demonstration presentations | 1,572,864 |
| evaluation games | 6,912 |
| optimizer steps | 12,288 |
| original next update recoveries | 12 |
| row presentations | 3,145,728 |
| selected rows | 1,572,864 |
| training games | 73,136 |
| sampled verification game executions | 96 |
| external teacher evaluation games | 0 |

Sampled verification freshly collected 36 training and 48 local evaluation games from the saved schedules/states, replayed 12 teacher games using recorded actions, recomputed 12 sampled updates/96 optimizer steps, and checked 18 checkpoint comparisons plus 12 original-next-update recoveries. These verification executions are additional to the planned science totals. Stochastic teacher search was not replayed.

| Scope | Games | Decision attempts | Terminal | Cutoff |
| --- | --- | --- | --- | --- |
| Teacher train | 384 | 18285 | 384 | 0 |
| Teacher probe | 96 | 5140 | 96 | 0 |
| All PPO training | 73136 | 3805919 | 73136 | 0 |
| Self-play subset of training | 12288 | 696435 | 12288 | 0 |
| Unique local evaluation | 6912 | 334447 | 6912 | 0 |

Decision counts are recorded attempts, not necessarily accepted battle actions. The 6,912 evaluation games count one shared initial panel and both final arm panels per seed exactly once. Self-play is already included in training totals. Training recorded 27,099 learner wins and 46,037 losses under its changing policies and mixed streams; evaluation recorded 3,291 wins and 3,621 losses. Both had zero true ties. Training totals by arm: control 36,720 games/1,853,946 attempts; assisted 36,416 games/1,951,973 attempts. These mixed-stream totals are descriptive, not the primary strength comparison.

| Arm / training stream | Games | Attempts | Collected rows | Selected rows | Excluded rows | Rejected selected attempts |
| --- | --- | --- | --- | --- | --- | --- |
| control / frozen_f32 | 12,152 | 624,458 | 311,611 | 196,608 | 115,003 | 93 |
| control / self_play | 6,144 | 324,485 | 324,485 | 196,608 | 127,877 | 114 |
| control / tactical | 18,424 | 905,003 | 456,366 | 393,216 | 63,150 | 159 |
| assisted / frozen_f32 | 11,888 | 640,233 | 325,684 | 196,608 | 129,076 | 50 |
| assisted / self_play | 6,144 | 371,950 | 371,950 | 196,608 | 175,342 | 88 |
| assisted / tactical | 18,384 | 939,790 | 483,708 | 393,216 | 90,492 | 109 |

Total rows: **2,273,804 collected; 1,572,864 selected; 700,940 excluded**. The existing PPO convention retains decision-attempt rows, including 613 selected rejected learner attempts (of 1,322 rejected attempts overall, 927 learner-controlled). Rows are appended before submission; rejection refreshes request legality without deleting the linked row. Complete-trajectory GAE precedes deterministic subsampling, with no extra rejection penalty in this path. These are ordinary selected PPO rows, separate from the accepted demonstration labels. Excluded counts describe deterministic row selection, not teacher rejection.

| Measured wall scope on CPU | Seconds |
| --- | --- |
| Whole driver | 8,513.09 |
| Teacher acquisition | 3,532.73 |
| Training and local evaluation | 4,826.24 |
| Collection, including all local evaluation | 4,616.47 |
| Optimizer, including compile | 118.40 |
| Checkpoint recovery updates | 0.886 |
| Demonstration probes | 1.846 |
| Sampled verification | 48.24 |

Collection measures simulation, inference and transport loops for training and local evaluation. These scopes overlap: collection, optimization, recovery and probes sit within training; verification sits within the driver. Do not add them as separate total costs. Stage wrapper times were 59.70 s fixed schedules, 3,533.66 s acquisition, 4,856.30 s training, 49.05 s verification and 2.93 s measured reporting. No CPU-core-seconds were measured. Peak training-parent RSS was **1,373.59 MiB**; worker/search memory is excluded.

## Teacher corpus, coverage and imitation

The fresh shared corpus completed 384 train games with **8,614 accepted labels** and 96 disjoint probe games with **2,437 labels**. All 480 games were terminal; all 11,051 active teacher choices yielded accepted labels, with zero rejected or illegal teacher actions. The 13,480 raw responses comprise 10,917 native legal-root choices, 134 forced requests using zero search calls, 2,429 waiting responses and zero revival choices/errors. Waiting responses are not actions and are excluded from the label acceptance denominator.

The 10,917 native audits contained 100,789 candidate options: 14,042 retained and 86,747 excluded, every recorded exclusion `below_threshold`. Exclusions occurred in 10,842 native decisions; no other legal-root exclusion reason occurred. Training labels contain 6,128 ordinary moves, 2,128 switches and 358 tera moves; probe labels contain 1,762 ordinary moves, 587 switches and 88 tera moves. All 960 journal/label file hashes and accepted-label action/request joins were checked. Summed teacher-call time was 3,179.88 s (train 2,477.21 s; probe 702.66 s); raw-response inner timers total 3,132.92 s. These nested timers differ in scope and are not added to acquisition wall time.

| Seed | Probe accuracy I / C / A (%) | Probe NLL C → A | Target mass C → A | Probe terminal MSE C → A |
| --- | --- | --- | --- | --- |
| 7103 | 34.18 / 33.48 / 38.82 | 3.1886 → 1.8558 | 0.3059 → 0.2962 | 0.1573 → 0.2208 |
| 8209 | 34.02 / 32.25 / 37.67 | 3.1124 → 1.9087 | 0.2915 → 0.2846 | 0.1446 → 0.2459 |
| 9311 | 32.50 / 34.10 / 37.34 | 2.9105 → 1.8688 | 0.3038 → 0.2900 | 0.1617 → 0.2293 |

I/C/A denote initial/control/assisted. Probe metrics above weight the same 2,437 teacher-labeled decisions; all probe rows were terminal and excluded from training. Assisted argmax agreement and NLL improved in every seed, while mean target mass fell and probe value MSE rose. Better imitation of the sampled teacher labels did not translate into better baseline-v1 play. No teacher-opponent evaluation was run, so teacher adaptation in playing strength remains unassessed. The shared corpus is one corpus, not three independent corpus replications. These diagnostics do not identify a failure mechanism.

## All 36 dependent paired-schedule contrasts

Each interval and difference below is in pp. All outcome-cutoff point intervals are degenerate because all games ended; complete unrounded values and the original cutoff-aware bounds are in the sealed measured summary and outer extraction. C−I and A−I are diagnostics; A−C baseline-v1 is the three-cell primary family, other rows use the 33-cell diagnostic family. `regression`/`inconclusive` refer to the approximate adjusted bootstrap rule, not the broader Hoeffding interval.

| Seed | Opponent | Contrast | Gain (pp) | Adjusted bootstrap (pp) | Bounded Hoeffding (pp) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 7103 | base_power | C−I | +4.69 | [-15.62, +26.56] | [-62.33, +71.70] | inconclusive |
| 7103 | base_power | A−I | -12.50 | [-35.94, +10.94] | [-79.51, +54.51] | inconclusive |
| 7103 | base_power | A−C | -17.19 | [-39.06, +7.58] | [-84.20, +49.83] | inconclusive |
| 7103 | baseline-v1 | C−I | -5.27 | [-13.28, +2.54] | [-28.97, +18.42] | inconclusive |
| 7103 | baseline-v1 | A−I | -20.12 | [-29.30, -10.77] | [-43.81, +3.58] | regression |
| 7103 | baseline-v1 | A−C | -14.84 | [-21.68, -8.01] | [-34.18, +4.50] | regression |
| 7103 | random | C−I | -3.12 | [-10.94, +0.00] | [-70.14, +63.89] | inconclusive |
| 7103 | random | A−I | -6.25 | [-17.19, +0.00] | [-73.26, +60.76] | inconclusive |
| 7103 | random | A−C | -3.12 | [-15.62, +9.38] | [-70.14, +63.89] | inconclusive |
| 7103 | tactical | C−I | +3.91 | [-13.28, +21.76] | [-43.48, +51.29] | inconclusive |
| 7103 | tactical | A−I | -19.53 | [-36.72, -3.12] | [-66.92, +27.85] | regression |
| 7103 | tactical | A−C | -23.44 | [-41.41, -7.03] | [-70.82, +23.95] | regression |
| 8209 | base_power | C−I | -3.12 | [-26.33, +20.08] | [-70.14, +63.89] | inconclusive |
| 8209 | base_power | A−I | -17.19 | [-35.94, +1.56] | [-84.20, +49.83] | inconclusive |
| 8209 | base_power | A−C | -14.06 | [-38.83, +9.38] | [-81.08, +52.95] | inconclusive |
| 8209 | baseline-v1 | C−I | +6.84 | [-1.17, +15.20] | [-16.86, +30.53] | inconclusive |
| 8209 | baseline-v1 | A−I | -18.95 | [-27.54, -9.96] | [-42.64, +4.75] | regression |
| 8209 | baseline-v1 | A−C | -25.78 | [-33.20, -18.55] | [-45.12, -6.44] | regression |
| 8209 | random | C−I | +4.69 | [+0.00, +15.39] | [-62.33, +71.70] | inconclusive |
| 8209 | random | A−I | +1.56 | [-6.25, +10.94] | [-65.45, +68.58] | inconclusive |
| 8209 | random | A−C | -3.12 | [-10.94, +0.00] | [-70.14, +63.89] | inconclusive |
| 8209 | tactical | C−I | +4.69 | [-13.16, +21.88] | [-42.70, +52.07] | inconclusive |
| 8209 | tactical | A−I | -15.62 | [-33.59, +2.34] | [-63.01, +31.76] | inconclusive |
| 8209 | tactical | A−C | -20.31 | [-38.94, -1.56] | [-67.70, +27.07] | regression |
| 9311 | base_power | C−I | -6.25 | [-20.31, +7.81] | [-73.26, +60.76] | inconclusive |
| 9311 | base_power | A−I | -20.31 | [-45.31, +0.00] | [-87.33, +46.70] | inconclusive |
| 9311 | base_power | A−C | -14.06 | [-31.25, +3.12] | [-81.08, +52.95] | inconclusive |
| 9311 | baseline-v1 | C−I | -1.95 | [-10.94, +6.84] | [-25.65, +21.74] | inconclusive |
| 9311 | baseline-v1 | A−I | -22.66 | [-31.45, -13.87] | [-46.35, +1.04] | regression |
| 9311 | baseline-v1 | A−C | -20.70 | [-27.15, -14.26] | [-40.04, -1.36] | regression |
| 9311 | random | C−I | -3.12 | [-14.06, +6.25] | [-70.14, +63.89] | inconclusive |
| 9311 | random | A−I | -1.56 | [-7.81, +0.00] | [-68.58, +65.45] | inconclusive |
| 9311 | random | A−C | +1.56 | [-9.38, +12.50] | [-65.45, +68.58] | inconclusive |
| 9311 | tactical | C−I | +2.34 | [-14.84, +20.31] | [-45.04, +49.73] | inconclusive |
| 9311 | tactical | A−I | -24.22 | [-38.28, -11.72] | [-71.60, +23.17] | regression |
| 9311 | tactical | A−C | -26.56 | [-41.41, -11.72] | [-73.95, +20.82] | regression |

## Terminal-only value and optimizer diagnostics

Values below are game-weighted endpoint means and MSE against terminal reward. Every game in these panels terminated, so all entries are terminal-only. Lower baseline value MSE coincides with lower assisted wins and lower predicted values; it does not establish a better critic or explain the regression. Teacher probe MSE, shown above, worsened under assistance. There was no direct teacher critic target; shared-trunk feedback is not separately isolated.

| Seed | Opponent | Wins I / C / A | Mean value I / C / A | Terminal MSE I / C / A |
| --- | --- | --- | --- | --- |
| 7103 | baseline-v1 | 243 / 216 / 140 | 0.4099 / 0.4751 / 0.2596 | 0.1796 / 0.1772 / 0.1499 |
| 7103 | tactical | 53 / 58 / 28 | 0.3937 / 0.4542 / 0.2278 | 0.1678 / 0.1690 / 0.1290 |
| 7103 | base_power | 52 / 55 / 44 | 0.5251 / 0.6234 / 0.4271 | 0.2284 / 0.1455 / 0.2426 |
| 7103 | random | 63 / 61 / 59 | 0.7454 / 0.8053 / 0.6860 | 0.1325 / 0.1063 / 0.1855 |
| 8209 | baseline-v1 | 228 / 263 / 131 | 0.4116 / 0.5224 / 0.2401 | 0.1663 / 0.1686 / 0.1393 |
| 8209 | tactical | 49 / 55 / 29 | 0.3856 / 0.4668 / 0.2315 | 0.1530 / 0.1559 / 0.1277 |
| 8209 | base_power | 53 / 51 / 42 | 0.5754 / 0.6447 / 0.3716 | 0.1918 / 0.1524 / 0.2685 |
| 8209 | random | 61 / 64 / 62 | 0.7342 / 0.8044 / 0.6581 | 0.1388 / 0.0775 / 0.1836 |
| 9311 | baseline-v1 | 263 / 253 / 147 | 0.4642 / 0.4536 / 0.2675 | 0.1634 / 0.1582 / 0.1516 |
| 9311 | tactical | 51 / 54 / 20 | 0.4104 / 0.4168 / 0.2182 | 0.1698 / 0.1835 / 0.0956 |
| 9311 | base_power | 58 / 54 / 45 | 0.5945 / 0.5799 / 0.4433 | 0.1923 / 0.1762 / 0.2280 |
| 9311 | random | 63 / 61 / 62 | 0.7530 / 0.7858 / 0.7243 | 0.1121 / 0.0969 / 0.1304 |

Panel sizes per endpoint are 512 baseline-v1, 128 tactical, 64 base-power and 64 random games. Training-value summaries mix changing policies/streams and are retained in raw reports; they are not endpoint strength estimates.

| Seed / arm | First-minibatch mean KL | Final-epoch minibatch mean KL | Final-epoch clip fraction |
| --- | --- | --- | --- |
| 7103 / assisted | 1.59e-10 | 0.002374 | 0.020290 |
| 7103 / control | -1.62e-10 | 0.000867 | 0.005444 |
| 8209 / assisted | 2.2e-10 | 0.002233 | 0.016617 |
| 8209 / control | -4.7e-10 | 0.000915 | 0.006355 |
| 9311 / assisted | 1.32e-10 | 0.002573 | 0.018742 |
| 9311 / control | -3.23e-10 | 0.000976 | 0.007591 |

First-minibatch clip fraction was zero in every cell. All KL/clip measurements are **pre-update minibatch descriptions**. Final-epoch averages are not full-batch post-update KL and do not establish a causal stability explanation.

## Verification and retained evidence

The exclusive outer postcheck passed: all **2,716 admitted live/frozen inputs**, **9,268 evidence files**, exact output inventories, owner hashes/timestamps/cleanup, receipt content hash and archived byte equality, counts/cells/contrasts, teacher response/accepted-label joins and completion linkage verified. A separate Codex claims review read all 2,400 evaluation/update files and reproduced all 36 point differences, 20,000-resample bootstrap intervals and bounded intervals from raw recorded outcomes. A bounded Claude Opus 5 snapshot review raised interpretation caveats; they were checked against raw results and preserved with dispositions. No new games, search or training ran for these postchecks.

- [Sealed receipt](../artifacts/reports/f41-teacher-revival.json): byte SHA256 `42efa4f93626e68bed12bea796ea9e3a28b703565ac9cb685b8f35eb05d22918`; content hash `0227d980d977c7ed16fbd3e1a51916bb24ab9a1a43d4338140f5aea68d352129`.
- [Completion record](../artifacts/reviews/f41-teacher-revival/completion.json) and [measured summary](../artifacts/reviews/f41-teacher-revival/measured-results-v1/summary.json).
- [Independent postcheck](../artifacts/reviews/f41-teacher-revival-postcheck.json): SHA256 `6263fb3811e385df4fa8ced651f2e7bbce26959aa4b2c9a47632a1a0dd041181`.
- [Raw-outcome claims review](../artifacts/reviews/f41-teacher-revival-independent-claims.json): SHA256 `5eef7f8bf87dfc398f4d43c2b7a15dc8d6a377f5e078ba93df363f17c0a405aa`.
- [Full measured extraction](../artifacts/reviews/f41-teacher-revival-results-extract.json): SHA256 `c01fccf876df529b4db970341cc173f2892e804496bcb6fa537e11ce56afdc39`.
- [Cross-model review](../artifacts/reviews/f41-teacher-revival-claims-review-v1/review.md) and [verified dispositions](../artifacts/reviews/f41-teacher-revival-claims-review-v1/dispositions.json).
- Admission SHA256 `d302552df1a0838362a2ce5460264006848cafb8f4a97d317a3d757149ccfba2`; original launch metadata remains in `artifacts/reviews/f41-teacher-revival-launch.json`.

Baseline-v1 is historically familiar but excluded from this training. Tactical, frozen F32 and the demonstration teacher are training components. This fixed treatment result does not establish held-out-team or public strength, an independent training/corpus replication, or a general conclusion about teacher assistance. Full G2/G3/G4 remain open. No promotion, public server, final reserved evaluation, cloud spending or Prime. GitHub remains public after the user correction; F41 publication and raw uploads were not authorized. Scientific work is finished and no next experiment is authorized. The heartbeat is paused; the prior blocked F35 native goal remains unchanged.
