# F47 Prime CPU launcher repair

The launcher repair is complete and qualified offline. **No new instance, payload upload or paid work occurred.** Seventy focused checks pass, the actual Prime launcher interpreter compiles the code, and built-in Codex review closed both admission findings. Live installation and throughput remain untested; the previous attempt remains failed.

## What changed

Creation has a separate 120-second response allowance, while ordinary API requests retain 20-second bounds. If a response times out after server-side creation, the supervisor searches the active and historical inventories for the same unique request identity. It can continue only that same instance after complete reconciliation, without sending another creation request. Ambiguous ownership, contradictory termination history, HTTP validation failures or an exhausted deadline lead to cleanup.

The supervisor reserves 180 seconds for export and 300 seconds for termination before the resource cutoff. A failure before workload start no longer attempts an unnecessary SSH export. Cleanup-only recovery cannot create or resume work, and disappearance from a listing remains insufficient proof of termination.

The returned provider, image, CPU type, CPU count, memory and instance disk must match the fixed proposal before private upload. The exact included 100-GB root disk is allowed only when non-detachable and non-shared; extra storage, changed disk identity and incompatible fields are rejected. The CPU offer/request uses `gpuCount=1`, while the actual CPU response uses zero physical GPUs; the new checks respect that observed distinction.

History accepts the actual snake_case fields and published camelCase aliases, refusing conflicting values. Termination proof requires the exact owned identity and terminal status or a valid termination timestamp. Zero billing is preserved as zero. Safe diagnostics retain HTTP status and allowlisted validation fields without storing response bodies, credentials or exception messages.

## The unresolved provider setting

Prime returned `autoRestart: null` despite the explicit false request. Its documented API permits null but does not establish that null means disabled; no documented update route resolves it. The repaired launcher records this as **unknown**. True or missing restart metadata still causes refusal.

A future launch therefore requires fresh, explicit acknowledgment of unknown restart readback before any creation request. The approval must bind the new plan; the old approval cannot authorize it. The create request still sends false, and exact request binding and bounded local cleanup remain mandatory. This is acceptance of uncertainty for one disposable probe, not verified provider enforcement. The provider's hard billing cap and TTL also remain unverified.

The response also omits region/offer identifiers and returns null for spot/shared-disk metadata. The supervisor binds the exact fresh nonspot offer and request, validates the actual machine and non-shared boot disk, and preserves unknown readback fields accurately. It does not claim the runtime response proves region or numeric zero shared storage.

## Concrete proposal for separate approval

| Item | Prepared value |
| --- | --- |
| Resource | One Nebius CPU instance in Finland, 16 vCPU / 64 GB / 100 GB |
| Price ceiling | $0.538/hour, checked again immediately before creation |
| Budget request | Up to $3; two hours at the last quote is about $1.08 |
| Envelope | At most two hours targeted from the new creation request, with export and cleanup reserves |
| Work | Unchanged 352 engineering games, worker order 4/8/8/4, at most 600 seconds of probe execution |
| Payload | Same 33,429,260-byte private archive; no credentials or private SSH key |
| SSH registration | Existing approved public key reused; no new registration planned |
| Retry policy | One creation request and one actual instance; no replacement or automatic workload retry |
| Approval | Fresh user approval required; none has been recorded for this plan |

The plan is `artifacts/reviews/f47-prime-cpu-repair-v3/supervisor-plan.json`, SHA256 `5f429dee69f15130343dd05961c5fa9123a44db2ab303f85d3e8f16867a4a616`. The private payload SHA256 remains `ea07869beefebacc6bb81fe89788241794b430d87380c6ea2e8ae5618de259bb`. The new supervisor is local orchestration; the scientific payload and previous receipts remain unchanged.

The proposed probe retains the original structured encoder, F34 seed-7103 state and Adam step4096, frozen F32 opponent, fixed schedules, 4,096 selected rows, 8,192 measured presentations, 32 measured plus8 compile-warmup disposable optimizer steps, four checkpoint roundtrips and one original-next-update recovery. Every cell restarts the original checkpoint. It tests throughput, not playing strength.

## Validation and continuation

The 70 focused checks include the preserved lifecycle scenarios applied to v3, captured provider response fields, delayed creation after commitment, single-request reconciliation, stale-running versus terminated history, cleanup failures, permission refusal and unchanged API-request serialization. The first revision passed61 checks; review added machine validation and termination-history regressions before the final70-check run. Both versions of the review and test logs are retained.

The actual installed Prime timeout exception is recognized, and compilation with Prime's Python interpreter passes. The offline plan check makes zero API calls. One read-only GET of the already terminated instance supplied the sanitized contract fixture. No Claude/Fable calls occurred. All76 files in the preservation inventory remain unchanged.

Before any later launch, obtain the separate user approval, verify the exact plan/source/payload hashes, refresh price, personal account/key and resource inventories, and create one new exclusive approval/state record. Its clock begins with that new approved attempt; the failed attempt and blocked F35 native goal are unchanged. Run only the reviewed supervisor. On completion or failure, export available evidence, positively confirm termination, inspect billing and preserve actual results. Do not publish to GitHub or start a training campaign.

[Previous execution failure](F47_PRIME_CPU_EXECUTION.md) · [Repair receipt](../artifacts/reports/f47-prime-cpu-repair-v3.json) · [Qualification](../artifacts/reviews/f47-prime-cpu-repair-v3/qualification.json) · [Final review](../artifacts/reviews/f47-prime-cpu-repair-v3/review-final.json)
