# F47: disk-metadata compatibility repair

Supervisor v7 is prepared and qualified offline. **102 focused checks passed**, actual Prime Python 3.13.5 compilation and plan validation passed, and a built-in Codex review found no unresolved issue. No replacement instance or spending occurred. The prior failed France instance and its evidence remain unchanged.

## Repair

The saved official Prime OpenAPI schema describes `AttachedResources.resourcePath` as optional, string or null. The previous exact disk-field whitelist rejected the observed `/dev/vda` field. V7 accepts absent, null or string metadata, including alternate device names. This informational value is never executed or used as a transfer destination.

All seven mandatory disk fields remain required. Exact size, `/` mount, mounted status, nondetachable/nonshared flags and stable disk identity remain checked. Unrelated extra fields still fail. The same resource dimensions, hourly price ceiling, ownership, one-POST rule, bounded empty-inventory wait and cleanup limits remain in force.

V7 also captures the actual failing `safe_pod` call using a bounded diagnostic containing allowlisted local refusal reasons and sanitized resource fields. It excludes identities, account data, IP/SSH details, arbitrary path strings, unknown field names, credentials and raw provider errors. A numeric-redaction overflow found in review was fixed; the full failure-journal test confirms the original refusal is retained for an unusually large integer.

The saved response reproduces the old metadata rejection and passes the new metadata checks. It was observed while the old instance was deleting; this fixture is not a new live successful launch and does not recover the unavailable original failing response.

## Verification

The final suite retains all 90 v6 tests and adds 12 metadata and diagnostic cases: saved-response reproduction, absent/null/alternate paths, malformed types, required fields and unsafe values, disk identity continuity, unknown fields, sensitive-data exclusion, provider-error redaction, bounded output and huge-integer handling. Initial and intermediate successful logs are preserved. The final record is `tests-final-reviewed.log`: 102 checks in 0.665 seconds.

Actual Prime-interpreter compilation and offline plan checks passed. All 37 files bound by the failed-attempt receipt and all 683 scientific input hashes still match. Only new v7 source/tests and preparation artifacts were added. No scientific replay, game, learner update, production-weight change or external-model call was made.

## Concrete next launch, pending approval

The new plan selects the same Nebius France `eu-west1` machine: **8 vCPUs, 32 GB RAM and 100 GB disk**, at **no more than $0.274/hour**, with **a $3 approval ceiling and two-hour envelope**. The full two-hour quoted estimate is $0.548; a provider hard billing cap remains unverified, and the prior explicit unknown-restart acknowledgment remains relevant.

The payload and probe are unchanged: 352 engineering games, 4,096 selected rows, 32 measured plus 8 disposable warmup optimizer steps, fixed 4/8/8/4 workers, original checkpoint resets, export and cleanup. This measures engineering throughput; it is not a new playing-strength experiment. There is no automatic resource substitution or replacement after an actual instance is created.

A free readiness query at 2026-11-12 7:15:56 p.m. EST found no currently admissible exact offer, zero active pods, zero separate disks, and a $104.8693 balance. This is a timestamped observation, not reserved capacity. A launch must freshly verify the exact offer and price; empty inventory is retried only inside the existing bounded preflight. No new approval record or clock has been created. The previous one-instance approval was consumed and is not reused.

The next decision is approval for one replacement instance under these limits. After approval, record fresh authorization times, validate the exact plan hash and absence of the exclusive v7 state directory, and use one owner/launcher. If approved inventory is absent, stay read-only and refuse rather than substituting a machine. Export evidence, confirm termination and billing, and independently check the exported workload before claiming a completed probe. Preserve any failure without automatic replacement.

[Preparation receipt](../artifacts/reports/f47-prime-cpu-metadata-repair-v7.json) · [Exact plan](../artifacts/reviews/f47-prime-cpu-metadata-repair-v7/supervisor-plan-v7.json) · [Final tests](../artifacts/reviews/f47-prime-cpu-metadata-repair-v7/tests-final-reviewed.log) · [Preserved failed attempt](F47_PRIME_CPU_FRANCE_EXECUTION.md)
