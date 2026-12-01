# F44: a frozen pretrained specialist on our random-battle screen

F44 established real CPU inference for the frozen adapted Kakuna checkpoint, but its planned comparison failed on the 23rd candidate game. A temporary Cramorant form remained in native state after switching out and could not be matched to the authoritative roster. There is no completed candidate-versus-control comparison. This is an inference and transfer attempt, not training, a Prime pilot, or a public-strength claim.

## Candidate and controlled comparison

The candidate is **Kakuna34-f44-cpu-legal-v1**, based on upstream Metamon commit `0a00a759c9a4382a2877088d828302ec294a05a5` and Kakuna epoch 34 weights (SHA256 `7e7474d5b2ec6624afdeb29a7cf1dc5c84817d5aee8ec39c1d35a153b18df26c`). All 642 checkpoint tensors, containing 142,832,563 elements, load exactly. This count includes buffers and is not a trainable-parameter count.

The new inference constructor bypasses the unused native training/data path that blocked F43. A CPU proceed
attention implementation preserves the native 96-prior-plus-current attention graph, BF16 QKV/output boundary and 128-slot rolling cache; float32 SDPA is a disclosed numerical adaptation, with no measured CUDA FlashAttention parity claim. The real-model cached/full-prefix check covered 132 tokens, including rollover: maximum probability error 0.001388 and maximum total variation 0.001388, within the declared 0.002/0.005 tolerances. Independent explicit score/softmax/value tests separately check attention arithmetic and window boundaries.

The native parser now exposes every authoritative fainted own Revival Blessing target, leaving the choice to the policy. A narrow Recharge order conversion handles the native numeric command without collapsing native aliases. The real-model qualification also found that upstream probability clipping gives masked actions positive probability. F44 conditions the native clipped distribution on finite legal logits before a single native sample, preserving relative probabilities among legal actions. No rejected-choice fallback or resampling is allowed. These changes make the candidate explicitly adapted; they do not establish results for unmodified upstream Kakuna.

The checkpoint's vocabulary does not recognize `gen9randombattle`. The adapter preserves that actual format and player-visible information; it does not relabel the battle as OU or expose hidden opponent teams. Performance here therefore measures transfer to this local random-battle setting, not the source model's published OU benchmark.

The fixed panel is 32 new official team/mechanics families, each played in both seat orientations by the candidate and stochastic F41 control seeds 7103, 8209 and 9311: **256 games total**. All four policies face the same deterministic baseline-v1 rule. Frozen metadata admits 64 unique exact teams with zero overlap against 8,261 prior/quarantined exact team identities. This does not make species, sets, generators or opponents held out. Schedules, seeds, budgets and both seats cannot be replaced after outcomes.

## Qualification and preserved history

The final focused checks comprise 35 test methods: 18 adapter, four attention (eight expanded cases), three real-checkpoint runtime, three legal-distribution, and seven results tests. Separate native checks confirm exact AMAGO reward/previous-action/time input layout, one all-gamma draw with the final gamma selected, per-battle RNG/cache reset, and unchanged checkpoint state.

Discarded engineering used eight candidate games, 24 control games, and seven targeted engine fixture executions. The latter verified all three revival targets, Recharge, Struggle, forced switching and a Palafin-Hero switch. They include constructed teams and explicit forced-faint/PP interventions; they are engineering evidence, not performance data. Original parser-test expectation errors, the delegate's missing-pytest failure, the first constructor probe, probability-floor failure, plain-callable integration error and the initial revival verifier's mistaken active-state assertion remain preserved. Corrected revival verification reread existing accepted-action evidence without rerunning games. F43 and its receipt remain unchanged.

Cross-model reviews cover runtime/action boundaries, results/statistics, and supervisor cleanup. Review source versions and verified dispositions are retained; a review is not an executed test. The supervisor qualification uses synthetic processes, separately from battle counts.

## Interpretation and spending

All three candidate-minus-control contrasts are retained. A win scores 1, a terminal draw 0.5 and a loss 0. Administrative cutoffs retain outcome bounds [0,1]. Seat-pair family means are the bootstrap units; 20,000 shared resamples use seed 44261110 and Bonferroni adjustment for three contrasts. These are dependent development comparisons, not independent training replications. Percentile bootstrap intervals can collapse when every family difference is identical; that does not mean true uncertainty is zero.

No optimizer updates, training games, teacher acquisition, self-play training, public play, publication or cloud provisioning occur. Prime's read-only availability query still returns an authentication error; its empty result does not establish lack of capacity, price or credit eligibility. No Prime credits are spent. The old blocked F35 native goal is unchanged.

## Current status

The single scientific workflow launched on 2026-11-08 at 20:49:06 UTC and exited with code 1 at 20:49:54 UTC. It was not a deadline timeout. The engineering clock began at 20:13:41 UTC with a 90-minute cap, and qualification/admission finished within that cap. The scientific cap was one hour; elapsed time is not scientific completion.

At episode 11, first seat orientation, request 6, Jirachi had replaced Cramorant. Recorded-protocol reconstruction shows native action 5 produces `/choose switch cramorantgorging`; the authoritative own request identifies a unique, living, inactive Cramorant at party slot 5, local action 12. Native state retained `Cramorant-Gorging` and `had_name=Cramorant`. The adapter compared the generated name to the current roster name and failed during `prepare`, before another model call or submission. The persisted `last_native_attempt` belongs to the previous request's accepted switch to Jirachi; it is not a rejected action at the failing boundary. The other 12 native orders map at that boundary. This diagnosis uses recorded protocol and parser logic only, with no new battle or model inference.

The 35 focused methods and seven engine fixtures did not establish exhaustive compatibility: the Palafin form fixture did not cover this temporary-form reversion. The failure is a concrete gap in persistent roster identity across form changes. No source repair, new draw, skipped game, resumed control cell, or replacement scientific run followed it.

| Cell | Completed | Unfinished | Unstarted |
| --- | ---: | ---: | ---: |
| Adapted Kakuna | 22 | 1 | 41 |
| F41 control 7103 | 0 | 0 | 64 |
| F41 control 8209 | 0 | 0 | 64 |
| F41 control 9311 | 0 | 0 | 64 |

The completed prefix contains 20 wins, two losses, no draws and no administrative cutoffs. It was truncated by a compatibility failure and is not the planned 64-game performance estimate or evidence of superiority. The unfinished game has an unknown outcome and is distinct from a scheduled administrative cutoff. All three comparative contrasts and their intervals are absent. There are no control results to impute or compare.

The completed games contain 1,087 acknowledged decisions, including 521 native candidate decisions. The unfinished game adds nine acknowledged decisions: four candidate and five baseline. Across the attempted screen, all 1,096 decisions are acknowledged (525 candidate, 571 baseline), with 525 native inference calls and no pending or rejected submission. No Revival Blessing request occurred in these scientific games; its coverage remains the separate engineering fixture evidence.

The driver measured **48.3439 seconds of wall time on CPU**, the workflow 47.9679 seconds, and the candidate stage 46.4674 seconds. Summed model-call timing was **21.9952 seconds**, including 0.1539 seconds from the unfinished game. Collection was not separately timed for this runner. The scientific failure path did not record parent peak RSS or a final in-memory model-state hash, so neither is claimed. The frozen checkpoint file and all admitted source/qualification files remain unchanged. Earlier engineering parent peaks (candidate 1,808.44 MiB; controls 363.06 MiB) exclude workers and are not measurements of this scientific run.

All 23 started workers have successful cleanup records. The stage supervisor reported no survivors, no inspection uncertainty and no cleanup signals; an independent inspection confirmed its observed PIDs absent. This verifies observed process identities, subject to the documented polling limitation for descendants orphaned before first observation. Final supervisor qualification covered 11 synthetic processes, separately from the earlier nine-process version and preserved initial v2 deadline-classification failure. Fable reviewed the earlier supervisor version; the final corrections were inspected by the coordinator and exercised by the final synthetic checks.

Training games, self-play training, selected training rows, presentations and optimizer updates are all zero. No Prime resource was provisioned and no Prime credits were used. The requested strength comparison remains incomplete, while its failure evidence is preserved separately. The first preservation checker incorrectly expected a `reset` journal operation; the admitted transport uses `start`. That failed checker output is retained separately from the corrected read-only verification; no scientific data or execution changed.

## Recommended next step

Repair authoritative own-request synchronization across temporary form changes as a separate, bounded compatibility change, covering both observation state and persistent roster identity. Use this exact recorded boundary and a systematic set of form-change/switch/reversion contracts before allowing a new fixed screen. Update current-form observation features from authoritative state while preserving native action probabilities; resolve switch targets through a verified stable own-roster identity rather than broad name stripping or arbitrary fallback. Making the switch string legal while leaving stale observation state would be insufficient. Only a complete comparison can determine whether this pretrained starting point deserves a Prime training pilot. A faster GPU cannot fix this identity mismatch.

No next experiment, scientific restart, cloud spend or publication is authorized by F44. F43 and earlier receipts remain unchanged. Full G2/G3/G4, held-out-team performance and public strength remain open.

- [Failure receipt](../artifacts/reports/f44-metamon-runtime-failure.json).
- [Independent partial accounting](../artifacts/reviews/f44-metamon-runtime-independent-screen.json).
- [Boundary diagnosis and claims review](../artifacts/reviews/f44-metamon-runtime-claims-review.json).
- [Independent failure-preservation check](../artifacts/reviews/f44-metamon-runtime-failure-postcheck-v2.json).
