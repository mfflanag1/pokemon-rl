# F43: pretrained Metamon compatibility milestone

Status: **compatibility blocked before screening** on November 6, 2026. The native Kakuna checkpoint is downloaded and verified, but it is not yet a usable drop-in player for this project's Gen 9 Random Battles environment. No checkpoint inference, new battle, optimizer update or cloud spending occurred. This is an engineering finding, not a measurement of Kakuna's playing strength and not a completed policy comparison.

## Decision

Keep the pretrained-specialist route under consideration, but do not rent training hardware or launch the planned benchmark yet. A GPU addresses one runtime requirement; it does not address the observed Revival Blessing legality gap. The next bounded prerequisite would be a separately named Random Battles compatibility adaptation, plus a supported runtime smoke test. Preserve the native candidate's identity and report any repaired candidate separately.

F42 already showed that greedy selection did not recover the teacher-assisted policy's deficit. F43 therefore investigated whether we could reuse a stronger pretrained starting point before buying more custom-model training. The compatibility findings do not establish that our current learner is stronger than Metamon, that language-model RL is preferable, or that more imitation will work.

## Intended comparison and actual outcome

The four-hour allowance began at 2026-11-06 21:38:27 UTC, ending at 2026-11-07 01:38:27 UTC. Its screening stage was conditional on faithful compatibility. The planned panel was 64 baseline-v1 games for each of Kakuna-34 and F41 control checkpoints 7103, 8209 and 9311: 256 games total, using 32 common seat-paired families per policy. All four cells remain unstarted. No schedule was selected after seeing outcomes, no OU result was substituted for Random Battles, and no failed experiment's data was reused for learning.

| Check | Observed result | Meaning |
| --- | --- | --- |
| Checkpoint download | 571,581,627 bytes; SHA256 matches the pinned Hugging Face LFS metadata | Correct artifact acquired; not inference qualification |
| Safe state-dictionary read | 642 tensor keys, 142,832,563 tensor elements; 0.1301 seconds | Serialization is readable; weights were not successfully loaded into a running agent |
| Native full initialization | Python 3.12 raises `TypeError: 'float' object cannot be interpreted as an integer` in AMAGO's trajectory-length `random.randint` call | The observed first initialization failure occurs before model construction |
| Separate native attention constructor | `Missing flash attention 2 install (pip install amago[flash])` | The unchanged Kakuna configuration has an additional local runtime dependency |
| Recorded Revival Blessing boundary | Authoritative local legal slots `[10, 11, 12]`; native definitely-valid action set empty | Concrete native Random Battles compatibility blocker |
| Random Battles format token | Actual `gen9randombattle` retained; token is native `UNKNOWN_TOKEN` (`-1`) | Transfer concern; not evidence of weak play |
| Prime read-only availability | CLI returned exit 0 but two API-unauthorized errors before an empty list | Capacity, actual price and credit eligibility remain unverified |

The isolated local host is an Apple Silicon Mac with 96 GiB RAM. CUDA is unavailable; MPS is available. Kakuna's shipped attention is FlashAttention with a 96-step causal window. AMAGO includes other attention implementations, but no CPU substitute or numerical-equivalence claim was tested here. In particular, replacing this with full-causal vanilla attention changes the computation. These results do not establish that Kakuna can never run on CPU.

## Reproducible identities

- Metamon source: `0a00a759c9a4382a2877088d828302ec294a05a5` in `artifacts/vendor/metamon-f43`.
- Checkpoint repository: `jakegrigsby/metamon`, revision `ac8e88e7da8dc2a2b85176d88f81fd8854b1445b`, `kakuna/ckpts/policy_weights/policy_epoch_34.pt`.
- Checkpoint SHA256: `7e7474d5b2ec6624afdeb29a7cf1dc5c84817d5aee8ec39c1d35a153b18df26c`.
- Isolated environment: `.venv-metamon-f43`, Python 3.12.2, torch 2.15.0, numpy 2.5.4, gymnasium 0.29.1, metamon 1.6.0.
- AMAGO 3.4.0 commit: `0974781a9096ff43df1b708312256f96fc2ab127`; poke-env 0.8.3.3 commit: `e1268d270c3f2bd32c7ff5713e01062302020579`.
- Target: `gen9randombattle` on the project's pinned Showdown commit `942cda71d14bf0618bd57991708a2e2734b6daba`.

The initial noneditable installation omitted the tokenizer JSON. Installing the pinned checkout in editable mode, as its README directs, resolved that packaging error without changing upstream source. The separate initialization TypeError and attention failure remain unresolved. The full initialization attempt used the already verified local checkpoint path and offline loading; it did not change model architecture or attention.

## Adapter and evidence boundaries

The new engineering adapter translates the existing own-seat protocol into native Metamon state, observations and action orders. It preserves unknown opponent information, missing team preview and the actual format. Native 13-action identities are mapped to the project's 14 request-slot actions using the current own request, with authoritative legality checks. Rejected choices abort; they do not trigger another draw, a generic fallback or a teacher heuristic. Request-event counts and acknowledgments prevent stale-request reuse.

The Revival Blessing finding uses existing F41 evidence read-only: `artifacts/reviews/f41-teacher-revival-preparation/teacher-boundary-v2/worker-rpc.jsonl`, line 21 (zero-based index 20), SHA256 `2f5c53541a4757645e4e45462835fc1194a066e7e5da59bec6020d20aaa3f773`. Native state recognizes the fainted own targets Noivern, Stantler and Volcarona, and potential native switch indices `[4, 5, 6]`. Native request processing nevertheless leaves `battle.available_switches` empty, so its definitely-valid filter returns no action. No new battle or stochastic teacher search was performed to reproduce this parser result. A diagnostic test that passes by recognizing this failure is not proof of Revival Blessing support.

Within the original window, all 18 focused recorded-input checks passed in 0.154 seconds. After the deadline, the already-requested review correction added a prepared-but-unselected decision guard and regression test; all 19 checks passed in 0.155 seconds at 2026-11-07 06:35:38 UTC. This later check is post-deadline engineering verification, not in-budget milestone evidence. An earlier 18-test run had one error-message regex mismatch; the intended acknowledgment rejection occurred, and the failed report is preserved beside the corrected run. A prior 15-test run passed before request-cursor checks were added. These are adapter/native-parser checks, not live model qualification. Singleton forced moves, Struggle, Recharge/Tera aliases and forme-changed switch identities are not qualified by this suite. Model KV state, action RNG, recurrence/reset behavior, actual inference throughput, full protocol acceptance and battle strength remain untested. The comparison's four policies, 256 evaluation games and all performance estimates are therefore absent rather than zero-valued results.

## Costs, review and next action

Cloud cost is $0; no resource was provisioned. The successful Prime query was read-only. The successful query output was transcribed from the tool result rather than saved as a raw command log. Its empty response must not be described as unavailable hardware. Before a future cloud pilot, the account owner needs working Prime authentication (for example through `prime login`), after which credit applicability and a concrete quote can be checked without exposing keys in chat.

The appropriate follow-up is a small compatibility repair and smoke test, not a training run: explicitly support authoritative revival choices while retaining native policy selection, use a supported Python/runtime combination, and qualify unchanged attention on compatible hardware. Only after real-model legal-action and lifecycle checks pass should the frozen 256-game screen be admitted. This handoff does not authorize that follow-up, a new experiment, spending, public play or publication.

The final preservation check passed 6,562 live/frozen hashes for 2,716 inherited F41 inputs and 565 new F42 inputs, verified both receipt archives byte-for-byte, and found the pinned Metamon checkout clean. This is an input-preservation check, not a rerun of every predecessor evidence file or scientific campaign. F41/F42 remain preserved. Full G2/G3/G4, held-out-team transfer and public strength remain open. No conclusion here changes the failed teacher-assistance history or completes the blocked earlier native goal.

The blocked evidence was available before the cutoff. Tool approval/transport interruptions delayed the final review correction and closeout; the four-hour target was not met for the final reviewed handoff. At receipt creation (2026-11-07T09:25:34.513193+00:00), elapsed wall-clock time since start was 42427.51 seconds, including interruptions and preservation checks. This is not measured active engineering time or CPU-core time. Download time was 193.90 seconds; safe tensor read was 0.1301 seconds. Inference/collection/update costs and playing-strength statistics are unavailable because those stages never ran. Memory use was not measured; 96 GiB is host capacity, not process RSS.

The cross-model snapshot review supported the stop decision and identified the lifecycle bug corrected above. Its cost estimate was $1.62047 at list prices, not a verified invoice or Prime resource charge. The source and fixture checks independently verified actionable findings; a review opinion alone is not qualification.

- [Blocked engineering receipt](../artifacts/reports/f43-metamon-compatibility.json).
- [In-window native fixture evidence](../artifacts/reviews/f43-metamon-compatibility/native-fixture-qualification-v2.json).
- [Post-deadline lifecycle verification](../artifacts/reviews/f43-metamon-compatibility/native-fixture-qualification-v3.json).
- [Predecessor preservation](../artifacts/reviews/f43-metamon-compatibility/predecessor-preservation.json).
- [Review dispositions](../artifacts/reviews/f43-metamon-compatibility/review-dispositions.json).
- [Independent receipt verification](../artifacts/reviews/f43-metamon-compatibility-postcheck.json).
