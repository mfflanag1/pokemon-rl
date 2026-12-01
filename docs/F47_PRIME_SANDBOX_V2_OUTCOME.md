# F47 Sandbox v2: failed partial probe, exported and deleted

The one explicitly approved replacement ran on Prime, passed resource admission, installed the pinned runtime and collected the first battle batch. The child probe then terminated with **SIGFPE (signal 8)**. This is a failed, incomplete engineering probe, not a completed four-versus-eight-worker comparison. Its partial results must not be stitched into another run.

The sandbox was deleted, the exported archive was verified, both local launcher processes ended, and the post-exit account check found no active sandboxes or personally owned images. The current resource-linked billing observation is **$0.01**; delayed settlement remains possible. No further instance, repair or rerun was launched.

## Execution and stopping point

The user approved one replacement up to $3, including private workload transfer, export and deletion. The launcher started at **2026-11-14 18:22:09 UTC**, with a hard cutoff of **20:22:09 UTC**. It exited with code 1 after **73.265 seconds**. Supervisor and bootstrap exit codes were also 1; the child probe's return code was -8.

The observed guest had 8 CPUs, 33,782,632,448 bytes of total guest memory reported by `/proc/meminfo`, Linux/x86_64 and glibc 2.36. Installation took **15.150 seconds**. The probe recorded Python 3.14.3, Node 25.6.1, NumPy 2.5.4, JAX/JAXlib 0.11.2, CPU execution and FP32. The historical Showdown build manifest still records its original Darwin/ARM build provenance; that is separate from the actual Linux/x86 runtime.

The last durable workload artifact is the first four-worker cell's **1,024-row batch**, with features shaped `(1024, 4224)` and action masks `(1024, 14)`. The next path performs the disposable optimizer warmup. Neither its expected-state checkpoint nor its completion record exists. There is **no native fault backtrace**, so the evidence does not identify compilation, indexing, kernel execution, hardware instructions or model numerics as the cause.

There are **zero verified completed optimizer steps or presentations**. Between zero and eight transient warmup steps remain possible. The measured optimizer pass follows the missing warmup completion records and was unstarted. Retained production weights were not changed. Rollout warmups below are battle-collection warmups, not completed optimizer warmups.

## Persisted partial accounting

| Phase / stream | Games | Decisions / accepted | Collected rows | Selected / excluded | Collection seconds |
|---|---:|---:|---:|---:|---:|
| Warmup self-play | 4 | 109 / 109 | 109 | 0 / 109 | 0.499 |
| Warmup frozen F32 | 4 | 118 / 118 | 61 | 0 / 61 | 1.932 |
| Measured self-play | 16 | 813 / 813 | 813 | 256 / 557 | 3.766 |
| Measured frozen F32 | 24 | 1,166 / 1,164 | 586 | 256 / 330 | 6.743 |
| Measured tactical | 32 | 1,728 / 1,728 | 871 | 512 / 359 | 8.621 |

Total recorded: **80 games, 3,934 decisions, 3,932 accepted decisions and 2,440 collected rows**. All 72 measured games reached terminal outcomes; all eight rollout-warmup games reached the intentional 12-turn cutoff. The measured batch selected 1,024 of 2,270 rows, excluding 1,246; the 170 rollout-warmup rows were also excluded. Measured collection took **19.130 seconds**, plus **2.431 seconds** for rollout warmup. These are collection costs, not completed update-cycle throughput. No completed memory-usage summary was saved; guest memory capacity is not process peak memory.

The frozen-F32 record includes two rejected learner switch attempts among selected rows. The inherited collector intentionally retains controlled attempts as transitions: it appends a row before submission, keeps it after rejection and links it to the next same-player row. Both choices were allowed by the original public masks; refreshed masks removed them after Showdown reported trapping. This is not, by itself, evidence of a selection bug or the SIGFPE cause. No completed measured update consumed this batch.

All evaluations were unstarted. Later cells **1/8 workers, 2/8 workers and 3/4 workers** were unstarted, as were their 216 measured training games and 24 rollout-warmup games. All 32 planned evaluation games, all 32 measured optimizer steps, repetition/capacity comparisons and the complete-result checker remain unstarted. No completed cell or throughput result is certified. The full planned totals remain 352 games, 4,096 selected rows, 8,192 measured presentations and 32 measured plus eight disposable warmup steps; the partial counts do not satisfy them.

## Preserved evidence and next decision

All **27 exported files** match the downloaded archive byte-for-byte. The archive hash matches the supervisor's recorded remote hash. The 93-check v2 qualification is reused unchanged, alongside its independent review. The v1 failure, v2 preparation, frozen payload and all 683 scientific inputs remain unchanged. No live-success claim is retroactively added to offline qualification.

The next useful investigation is a small native-crash diagnostic using the captured initial state and batch, with explicit stage markers and a native backtrace. It should require no new battle collection. Keep the intentional rejected-choice transition semantics explicit when inspecting that batch. A new diagnostic or paid resource needs its own scope and, for any spending, explicit user approval. Do not repeat the full probe blindly or modify sealed evidence. This attempt does not establish learning gains, public strength or completion of any earlier scientific goal.

- [Failure receipt](../artifacts/reports/f47-prime-cpu-sandbox-v2-runtime-failure.json)
- [Independent static diagnosis](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v2/runtime-failure-diagnosis.json)
- [Partial accounting](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v2/partial-accounting.json)
- [Independent claims review](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v2/runtime-failure-independent.json)
- [Partial archive verification](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v2/partial-export-integrity.json)
- [Resource-linked billing snapshot](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v2/billing-after-cleanup.json)
- [Prior metadata repair](F47_PRIME_SANDBOX_REPAIR_V2.md)
