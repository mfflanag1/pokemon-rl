# F46: bounded local encoder optimization

The single authorized local comparison completed on November 9, 2026. **Exact behavior passed; the speed gate failed. The candidate is not enabled or selected for a paid pilot.** The original structured encoder and all production checkpoints remain unchanged. No repeat measurement, further tuning, model training campaign, external-model review, publication, or paid resource was started.

The 90-minute authorization began at 23:02:43 UTC with a hard cap at 00:32:43 UTC. The comparison finished at 23:14:09 UTC, well before the cap. Launcher wall time was **44.569 seconds on CPU**, including process startup and verification; the instrumented runner recorded 43.192 seconds. All 40 optimizer steps were disposable engineering work, not production updates. Spending was **$0**.

## What changed and what stayed exact

The additive `pokemon_fast_encoder` package reuses public type validation, move metadata, type-chart effects, HP/status, boosted stats and incoming nominal move pressure within one observation. It has no cross-request cache and introduces no new policy information. The frozen legacy prefix, typed feature layout, observable history, action sampling, collector, rejected-attempt convention and learner arithmetic remain unchanged. The typed extension's function body also matches the original AST, apart from its docstring.

Qualification passed 25 focused test methods: 12 encoder tests with multiple valid and malformed subcases, and 13 runner checks. An earlier 11-method candidate qualification also passed; a final revision preserved the reference's move-ID normalization behavior and was checked separately. These are not 36 independent tests. Three runner bookkeeping issues were found and fixed before any games: the rejected-row count field, selection annotation mutating a stored reference record, and action hashing before that annotation. Their regression coverage and final source hashes are retained.

The measured order was reference / candidate / candidate / reference, always four workers, using the same disposable F34 seed-7103 starting parameters and Adam step 4096 with the same frozen F32 opponent. The F45 schedules were deliberately repeated for engineering comparison. Each cell started from the same original state; no cell consumed another cell's updated weights.

Warmup compared both encoders directly on identical live public observations. The completed run and separate read-only checker verified exact actor inputs and outputs, masks, selected actions and log probabilities, game records, every collected training row, all selected GAE/return arrays, and complete next-update parameters, Adam moments and step. All four disposable states matched exactly. This establishes parity for the checked fixtures and workload, not every possible Pokémon state.

## Measured outcome

| Paired measurement | Reference cycle | Candidate cycle | Time reduction | Required |
| --- | ---: | ---: | ---: | ---: |
| First pair, cells 0 and 1 | 6.046 s | 6.082 s | **−0.585%** | ≥10% |
| Second pair, cells 3 and 2 | 6.533 s | 6.076 s | **+6.991%** | ≥10% |

Both pairs had to pass. Both failed. The two-cell mean was 6.290 seconds for reference and 6.079 seconds for candidate, but that descriptive mean does not replace the declared rule or establish a reliable speedup. No rerun was used to seek a better result.

Mean reference/candidate collection time was 6.187/5.982 seconds, batch assembly 0.037/0.032 seconds, optimizer work 0.065/0.065 seconds, and feature encoding 2.479/2.305 seconds. Compile warmup took 1.458 seconds separately. The candidate reduced some encoding work but did not establish the required full-cycle saving on this workload.

The cycle metric is collection + batch assembly + update. It excludes startup, warmup, evaluation, evidence serialization and cleanup. Identical instrumentation includes actor hashing and worker/memory timers. Shared-machine load and thermal effects remain possible; the two pairs do not provide a population-level confidence interval. Worker wait includes simulation, serialization, transport and scheduling, not pure simulator time.

Sampled parent RSS was 750.9–827.7 MiB for reference and 814.0–814.3 MiB for candidate; summed explicit-worker RSS was 1,468.7–1,498.1 and 1,410.8–1,491.5 MiB respectively. Both pairs passed the declared memory rule: reject only growth exceeding both 10% and 64 MiB. Sampling every 250 ms is not a continuous process-tree peak.

## Work and accounting

| Phase | Physical games | Terminal | Cutoff | Decision attempts | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Measured collection | 288 | 288 | 0 | 14,828 | 14,820 |
| Evaluation | 32 | 32 | 0 | 1,348 | 1,348 |
| Warmup, 12-turn cap | 32 | 0 | 32 | 908 | 908 |
| Total | **352** | **320** | **32** | **17,084** | **17,076** |

The 288 collection games comprise 64 self-play, 96 frozen-F32 and 128 tactical executions. These repeat fixed schedules; they are not independent competitive trials. The 40 optimizer steps comprise 32 measured steps and eight compile-warmup steps. Measured batches selected 4,096 rows and presented them 8,192 times across two epochs; compile warmup is separate.

| Measured stream, all four cells | Collected rows | Selected | Excluded |
| --- | ---: | ---: | ---: |
| Self-play | 3,252 | 1,024 | 2,228 |
| Frozen F32 | 2,344 | 1,024 | 1,320 |
| Tactical | 3,484 | 2,048 | 1,436 |
| Total | **9,080** | **4,096** | **4,984** |

Eight selected rows are rejected action attempts retained under the existing documented convention; 4,088 selected rows are accepted attempts. Their same-player GAE remains identical. Warmup produced another 680 rows excluded from measured training. No learning gate, opponent advantage or competitive-strength claim follows from these engineering repetitions.

The postcheck rehashed 2,021 bound input files and 96 run outputs, reconstructed all 4,096 selected GAE rows, and checked complete saved inventories and array equality. All 990 preexisting files captured at the start and all 1,992 original F45 profile inputs remained unchanged. All 16 recorded worker PIDs were absent after verified cleanup. Absence covers recorded identities, not hypothetical unobserved descendants.

## Decision and Prime boundary

Stop this optimization attempt. Preserve the candidate and evidence for reproducibility, while keeping the original encoder as the operational reference. The conditional paid-pilot preparation was not advanced to a launch-ready package because the retention gate failed. The next proposed hardware probe should use the unchanged qualified pipeline; it need not wait for another local optimization attempt to succeed.

Free Prime queries verified a personal balance of $119.7625 and zero pods. The refreshed exact offer at 23:09:13 UTC was a Finland Nebius CPU instance with 16 vCPUs, 64 GB RAM, and 100 GB instance disk for **$0.538/hour** total ($0.528 compute + $0.010 disk). Two billed hours at that rate would be $1.076. Availability is not a reservation, and account-specific credit restrictions were not exposed by the CLI.

A paid pilot still requires its own concrete portable payload, Linux/runtime checks, tested lifecycle supervisor and explicit spending approval. The offered image was `ubuntu_22_cuda_12`; CPU/GPU naming is not a substitute for measured compatibility. No provider-enforced total-dollar or lifetime cap was verified, so termination supervision must be prepared and disclosed. No resource was provisioned. The original native goal remains unchanged, and Claude/Fable automatic review remains disabled.

## Evidence

- [Fixed scope and cap](../artifacts/reviews/f46-encoder-optimization/PLAN.json)
- [Final encoder qualification](../artifacts/reviews/f46-encoder-optimization/qualification-v2.json)
- [Final runner qualification](../artifacts/reviews/f46-encoder-optimization/runner-qualification.json)
- [Prelaunch admission](../artifacts/reviews/f46-encoder-optimization/prelaunch.json)
- [Raw comparison report](../artifacts/runs/f46-encoder-engineering-v1/report.json)
- [Separate postcheck](../artifacts/reviews/f46-encoder-optimization/benchmark-postcheck.json)
- [Measured analysis](../artifacts/reviews/f46-encoder-optimization/analysis.json)
- [Independent result review](../artifacts/reviews/f46-encoder-optimization/independent-results-review.json)
- [Read-only Prime offer](../artifacts/reviews/f46-encoder-optimization/prime-offers-readonly.json)
- [Completion receipt](../artifacts/reports/f46-encoder-optimization.json)
