# Pokémon RL strategy and Prime compute plan

Reviewed November 9, 2026. Target: a strong **Gen 9 Random Battles** agent. Current strength is measured only against local development opponents; state of the art remains an objective.

**Choose specialist RL on authoritative Showdown, with efficient rollout collection and stronger evaluation. Use Prime as a compute provider. Give Metamon one bounded transfer test before choosing a starting policy; do not make its success a prerequisite for pursuing specialist self-play.**

The next milestone is a complete comparison that selects a credible policy and measures the cost of learning with it. It is not another teacher-assisted run, a managed language-model migration, or a comprehensive new battle-engine implementation.

## What the completed work tells us

| Evidence | Established result | Consequence |
| --- | --- | --- |
| F39 and F40 | F39 production completed; its verification workflow failed. F40 separately verified and reported the production evidence without further training. Baseline gains were +3.32, −0.20 and +0.78 percentage points; all three learning gates failed. | Preserve the workflow failure and the later scientific verification. More small continuation runs are not yet a demonstrated route to strength. |
| F41 | The fixed demonstration-loss treatment reduced baseline performance by 14.84, 25.78 and 20.70 points relative to matched controls. | Retire this treatment as the default. This result does not reject imitation learning generally. |
| Teaching audit and F42 | Coverage and representation concerns remain hypotheses. The completed 9,216-game sampling diagnostic found that greedy selection did not recover the assisted deficit. | Do not repeat the sampling diagnostic or explain the deficit simply as excessive sampling noise. |
| F43 and F44 | Adapted Kakuna now performs real CPU inference. The fixed F44 screen failed at a Cramorant form boundary after 22 completed candidate games; all 192 controls were unstarted. | Compatibility has advanced, but comparative strength is unknown. The 20 wins in that prefix are not a valid superiority result. |

F42 control policies under greedy selection scored 54.10%, 58.79% and 55.47% against baseline-v1. Those familiar-opponent results neither establish public strength nor demonstrate independent replication. See [F40](F40_VERIFICATION_REPAIR.md), [F41](F41_TEACHER_REVIVAL.md), the [teaching audit](../artifacts/reviews/f41-teaching-signal-audit-v1/DECISION.md), [F42](F42_SAMPLING_DIAGNOSTIC.md), and [F44](F44_METAMON_RUNTIME.md).

Our custom learner is small, and its tested training budgets are modest relative to successful external campaigns. That makes scale and representation plausible limitations, not identified causes. The audit also found too little endgame coverage and frequent history truncation in demonstrations. A larger model or a different teacher coefficient should not be treated as a proven cure.

## External results change the available routes

**MissingNo.Zero is the most relevant new precedent.** Its author reports Gen 9 Random Battles rank 1 on November 7, a roughly 3M-parameter PPO policy, and about 49.5M self-play games costing $350 for the final campaign. A later pipeline optimization projects a similar-sized run at roughly $90; the reported full project cost including experiments was about $2,120. These are author reports, not our reproduction. The Gen 9 rank is supported by an author screenshot rather than an archived rank-1 snapshot. Code and weights are explicitly unreleased. [Author repository](https://github.com/nickgreenquist/missingno-zero).

The technical report describes Gen 9 training with **Showdown's own simulator through poke-env**, and poke-engine for inference-time search. It does not require a JAX battle simulator. The linked report predates the latest README and reports an older Gen 9 result; its rank and cost must not be substituted for the later campaign. The useful inference is that authoritative Showdown plus an efficient learning pipeline is a credible route worth measuring here. [Technical report](https://github.com/nickgreenquist/missingno-zero/blob/main/missingno-zero.pdf).

Metamon is obtainable, but its published support emphasizes OU in generations 1–4 and 9. OU and random battles have different team distributions and information conditions. Our random-battle format is unknown to the current checkpoint's vocabulary. A successful load is therefore only the start of a transfer test. Its parser backend, tokenizer, checkpoint and observation semantics must stay aligned. A native local-server run can help diagnose integration, but shares parser code and cannot guarantee a cure for the form bug. [Metamon](https://github.com/UT-Austin-RPL/metamon), [evaluation interface](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/rl/evaluate/README.md), [pretrained configurations](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/rl/pretrained.py).

Jaxcalibur supports the specialist self-play direction but currently provides a write-up rather than a released training implementation. Foul Play is available and documents Gen 9 Random Battles; use it as a stronger opponent under a pinned search budget, with our adaptations identified explicitly. Its approximate search engine should not replace Showdown as the correctness authority. [Jaxcalibur](https://jaxcalibur.github.io/), [Foul Play](https://github.com/pmariglia/foul-play), [poke-engine limitations](https://github.com/pmariglia/poke-engine).

A further released candidate is [Chronoquazicalar](https://github.com/TurboRx/Chronoquazicalar), with public [checkpoint files](https://huggingface.co/TurboRx/Chronoquazicalar) and an explicitly random-battle target. Its reported simulated-turn counts are not competitive results. It uses a custom simulator and a nine-action policy with Tera handled separately. A bounded static inspection found an additional option, not a demonstrated stronger agent or a reason to launch another integration campaign. Keep it on the shortlist until its observation contract, mechanics fidelity and real-Showdown behavior are measured.

## Proposed next four hours

**First 60 minutes: profile the existing whole cycle.** This work is independent of the Metamon repair and informs every paid route. Separate simulation, protocol parsing, inference, batch assembly, updates and evaluation. Report useful accepted decisions per second, completed games per hour, memory, selected versus discarded rows, and end-to-end time. Use existing timers and a bounded disposable engineering workload; test batching and actor parallelism locally where feasible. Preserve production weights and historical evidence. The output should identify the dominant cost and one concrete change to measure, not a general rewrite.

**Next 90 minutes: close the specific Metamon compatibility boundary.** Use a new repair version that preserves F44. Reconstruct the saved failure without sampling a model action. Reconcile stable own-party identity and authoritative current forms in both native observations and emitted orders. Test temporary forms, switching and reversion, plus relevant duplicate-species or disguised-identity cases where supported. Only player-visible information may enter policy inputs. A name alias or broad suffix stripping is insufficient because it could fix a command while leaving the policy's observation wrong.

If this expands into general parser or learner redesign, stop the Metamon repair at the time limit. Record the remaining boundary and devote the remaining time to the existing specialist path. Metamon should not consume another open-ended prerequisite cycle. A native upstream diagnostic should answer a specific discrepancy, not start a second independently maintained stack.

**Next 60 minutes, conditional on qualification: complete one fresh fixed comparison.** Use the intended 256-game structure: 64 candidate and 64 for each of the three frozen control seeds, with common paired schedules. Declare the new schedule, cutoff treatment, policy sampling rules and exclusions before launch; never stitch the F44 prefix into it. Validate all cells and sampled recorded-action replay. This is a small screen for a substantial transfer advantage, not a decisive competitive benchmark.

Proposed selection rule: require complete valid cells, no unresolved observation/action fault, at most 5% cutoff in every cell, at least 10 percentage points of cutoff-aware lower point advantage over each control, and positive lower bounds from paired intervals adjusted across the three contrasts. Freeze the exact interval method before execution. This intentionally conservative screen may miss useful smaller gains. An inconclusive result defaults to developing the target-format specialist on Showdown; it does not establish equivalence, prove Metamon weak, authorize extra games or justify selecting a favorable seed. A positive screen makes Metamon a stronger frozen benchmark candidate; choosing it for fine-tuning additionally requires a measured training-cost probe.

**Final 30 minutes: select and specify the next pilot.** Combine the measured bottleneck and complete screen, if available. Specify the starting checkpoint, one throughput or learning hypothesis, fixed opponents, untouched evaluation schedules and a priced compute request. If no candidate has established transfer value, use the existing structured learner and collector as the reference for a stronger specialist design; do not restart the failed imitation treatment by default.

The four-hour deliverable is a throughput profile, a working comparison or an explicit integration stop, and a selected next pilot. It does not promise a new competitive agent within four hours.

## Where Prime fits and how to protect the 120 dollar budget

General rented compute can run a structured JAX or PyTorch specialist. Prime's documented hosted loop instead generates language-model completions and updates through GRPO; adopting it would require a different policy interface and training integration. The broader prime-rl project supports customization, so this is a fit decision, not a claim that PPO is impossible there. [Hosted environment model](https://docs.primeintellect.ai/hosted-training/environment-model), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl).

The October 10 [Prime handoff](PRIME_INTELLECT.md) should be read as historical. Current account authentication, credit eligibility and a concrete hardware quote remain unverified. Hosted billing counts both inference and training GPUs; general compute and managed training must not be priced interchangeably. [Current billing](https://docs.primeintellect.ai/hosted-training/billing).

For the old small-model workload, F41 spent 4,616 seconds collecting data versus 118 seconds updating the model, plus 3,533 seconds acquiring teacher games. A faster optimizer alone would barely change that cost. The larger F44 candidate spent 21.995 seconds in 525 native inference calls, about 42 ms per call, during a failed 48-second run. Its bottleneck could differ substantially. This CPU figure is not a GPU training-cost estimate, and dividing it by a parallel collector's average per-attempt time would not yield a comparable model-speed ratio. Neither profile is a rented-machine throughput benchmark.

Proposed allocation remains **$15 for a compatibility and throughput probe, $70 for one selected learning pilot, and $35 for evaluation and contingency**. Keep the latter two allocations unspent until the probe is useful. Before any paid launch, pin the workload and offer, verify which product accepts the credits, include CPU/RAM/storage costs, set a stop limit and teardown, and demonstrate checkpoint restoration. Compare dollars per million useful decisions and per completed game, not GPU model names. Prime's advertised H100 rate is $3.50/hour, but a live account offer determines the actual cost. [Compute pricing](https://www.primeintellect.ai/compute).

The $120 budget funds a useful pipeline and learning pilot. MissingNo.Zero's realized final-run cost was higher; its later $90 estimate is a projection conditional on its optimized system. That precedent motivates measuring our own cost rather than promising a comparable campaign or a world-class agent. Neither the old full accelerated-engine gate program nor proof of teacher-assisted improvement is a prerequisite for a small authoritative-Showdown compute pilot.

## The route from a pilot to competitive strength

1. **Establish a stronger anchor.** Freeze a target-format opponent panel including a fixed-iteration Foul Play variant and the existing controls. Check the variant's legal-action behavior first. Report adaptation differences and faults rather than silently treating them as losses or dropping games.
2. **Train one selected specialist.** Choose either transferred weights or a modest structured policy from the evidence. Use current and historical self-play opponents, adequate observation/history representation, and measured learning curves. The external 3M-parameter example is a capacity reference, not a justified architecture choice for our code.
3. **Measure learning before scaling.** Freeze fresh evaluation schedules, paired seats and cutoff-aware summaries; keep development and untouched confirmation panels distinct. Compare to the exact starting checkpoint and opponent budgets. Use battle performance as the criterion, not imitation accuracy or descriptive pre-update minibatch KL alone.
4. **Add search only when it wins its own comparison.** Audit hidden-information beliefs, forward-model coverage and value calibration, then compare search on/off at fixed decision costs. Policy and search strengths are separate claims.
5. **Establish external strength later.** Use broader opponents, team-generation coverage and independent confirmation. Public bot play and promotion remain separate actions. The old full G2/G3/G4 claims remain open.

## Reduce the process overhead

The measured simulator and learning infrastructure is useful. The costly pattern is repeated bespoke compatibility, reporting and sealing work without a strong target-format anchor. The [October 27 strategy review](STRATEGY_REVIEW_2026_10_27.md) already identified this risk.

For new exploratory work, reuse one runner/checker, focused boundary tests, provenance, reliable cleanup and sampled independent replay. Reserve expensive exhaustive campaigns for declared confirmation milestones. Never weaken an already admitted experiment after observing its result. Keep a current decision index outside sealed predecessors so stale F30-era roadmap text cannot conceal F40–F44 outcomes.

This review changes the proposed sequence only. It launches no experiment, spends no credits, repairs no admitted F44 file, resets no goal and publishes nothing. Historical receipts and unrelated working-tree edits remain intact.
