# F47 Prime CPU probe execution failure

The approved probe ended before upload or execution on November 9, 2026 (UTC November 10). One actual Prime instance was created and positively confirmed terminated. **No throughput comparison was completed.** Prime currently reports a $0.00 billing entry for that instance and the unchanged $119.7625 wallet balance. These are observed account values, not a guarantee against later billing corrections.

## Authorization and preserved scope

The user's `yes` authorized one 16-vCPU, 64-GB, 100-GB Nebius CPU instance in Finland, up to $3, registration of the existing public SSH key, and private upload of the exact prepared archive. The registered public Ed25519 key remains in the personal account; its private key was never uploaded. No private payload was uploaded.

The original approval cutoff stayed at 2026-11-10T03:37:05.988323Z. The archive, original structured encoder, F34 seed-7103 checkpoint, frozen F32 opponent, schedules, worker order 4/8/8/4, and budgets remained unchanged. The preparation handoff is a historical record and was not edited. This attempt authorizes no replacement instance or training campaign.

## What failed

The first request at 01:37:46 UTC received the installed client's HTTP-422 validation exception. No resource appeared during reconciliation, and the wallet did not change. Inspection of the current official API schema reproduced a concrete launcher defect: `envVars` was an object where the API requires an array. The original exception did not retain the server's detailed response, so that field cannot be asserted as the server's stated reason. The corrected version also used the documented sharing-field names. All original source and failed-request evidence remain preserved.

A versioned transport correction passed 38 offline checks, including the 32 lifecycle cases against the revised source and six API-contract/diagnostic checks. It kept the same single-instance authorization, workload, total budget and original cutoff; no new user reply was invented. Offline checks did not establish real provider compatibility.

The corrected creation request began at 01:48:06.514 UTC. It hit the supervisor's 20-second API bound at 01:48:26.520 UTC. Reconciliation identified the actual instance 0.472 seconds later. Thus the timeout did not cancel creation. The installed Prime client's default is 30 seconds, but the supervisor explicitly imposed 20 seconds and a wall-clock alarm. The evidence does not identify whether provider processing or response delivery caused the delay.

The supervisor immediately entered cleanup and never launched the workload. Early DELETE attempts returned errors whose detailed status/messages were not retained. Read-only observations subsequently showed DELETING and then TERMINATED. The provider's termination timestamp is 01:51:11.927 UTC; the supervisor confirmed it at 01:51:17.035 UTC and exited with code 1. A separate read-only review confirmed termination.

A second integration gap was exposed by actual provider responses: `autoRestart` was null despite a false request, and `attachedResources` included the expected 100-GB non-detachable, non-shared boot disk. The current readiness guard requires literal false and an empty attachment list. It would reject these responses even after a timely creation response. This was not the cause of the observed create timeout, and null does not establish the provider's restart policy.

The live history endpoint also returned snake_case fields where the saved OpenAPI declared camelCase. The existing history fallback would miss those termination and billing fields. Cleanup succeeded through the direct pod status instead. A subsequent independent read correctly normalized history: total billed price was $0.00, with zero active pods and zero separate disks.

## Actual work and costs

| Measure | Actual result |
| --- | --- |
| Creation requests | Two: one rejected request with no observed resource, then one timed-out request that created a resource |
| Actual instances | One, now TERMINATED |
| Corrected launcher wall duration | 192.405 seconds, including cleanup |
| Provider creation to termination | 174.909 seconds |
| Quoted active hourly price | $0.538; provisioning hourly price reported as $0.00 |
| Observed instance billing | $0.00; wallet remains $119.7625 |
| Upload, installation, runtime, evaluation | All unstarted |
| All four worker cells | Unstarted |
| Games, decisions, collected/selected/excluded rows | Zero |
| Presentations, optimizer steps, checkpoint/recovery checks | Zero |
| Terminal/cutoff outcomes | Zero games; no rates to estimate |
| Collection/update timings and workload memory | Unmeasured |

There is no cloud/local speed comparison or cost-per-million-rows estimate. Historical local timings remain unchanged. This failure says nothing about the learner's battle strength or whether Prime CPU capacity will improve throughput.

## Next decision

First repair the launcher offline using the observed provider contract. Tests should cover delayed creation responses after server-side creation, exact-identity reconciliation without a second POST, provisioning-time deletion errors, delayed terminal confirmation, the bounded instance boot disk, and unresolved restart metadata. The implementation must keep the original spending and cleanup safeguards. Do not solve a timeout by automatically retrying creation or bypassing resource checks.

Only after that integration work is concrete should another instance be proposed for explicit spending approval. No automatic rerun, cloud training, model promotion, public-server use, GitHub publication, or Claude/Fable review follows from this result. The blocked F35 native goal remains unchanged.

## Evidence

- [Preparation handoff](F47_PRIME_CPU_PROBE.md)
- [Failure receipt](../artifacts/reports/f47-prime-cpu-execution-failure.json)
- [Rejected request reconciliation](../artifacts/reviews/f47-prime-cpu-launch-records-v1/rejected-request-reconciliation.json)
- [Final supervisor state](../artifacts/reviews/f47-prime-cpu-pilot-v2/state.json)
- [Termination and billing observation](../artifacts/reviews/f47-prime-cpu-launch-records-v1/v2-termination-billing-observation.json)
- [Independent verification](../artifacts/reviews/f47-prime-cpu-postlaunch-independent.json)
