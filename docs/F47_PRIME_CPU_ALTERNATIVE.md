# F47: available-shape alternative for the Prime CPU probe

The concrete alternative is one Nebius CPU instance in France (`eu-west1`), 8 vCPUs, 32 GB RAM and 100 GB instance disk. Prime listed it at $0.264/hour for compute plus $0.010/hour for disk: **$0.274/hour, or $0.548 for two hours**. Keep the same maximum $3 authorization request and bounded cleanup. The provider hard billing cap remains unverified; this is an estimate, not a guaranteed final bill.

The original Finland 16-vCPU shape was absent from broad, exact and cross-region queries. The France alternative appeared through both modern and legacy endpoints, but subsequently disappeared on some refreshes. Availability is intermittent and not reserved. No new instance, paid action, payload upload, game or optimizer update has occurred during this investigation.

## Why this is a usable alternative

The same workload does not require 16 CPUs or 64 GB. Saved four-worker runs used about 2.3 GiB for the sampled Python parent plus explicit Node workers. A rough unmeasured eight-worker extrapolation is about 3.74 GiB. This suggests 32 GB headroom but is not a guarantee: local Darwin/ARM measurements exclude other processes and differ from Linux/x86. Installation and remote execution still need the paid probe.

Retain the 352 engineering games, 4,096 selected rows, 40 disposable optimizer steps including warmup, fixed 4/8/8/4 worker order and original checkpoint resets. Eight workers plus the coordinator can contend on eight virtual CPUs. That is a valid throughput comparison for this 8-vCPU deployment; it says nothing directly about 16-vCPU performance or battle strength. No training campaign or production-weight change is introduced.

## Ready to execute after confirmation

Supervisor v5 admits only the exact original configuration or this exact France alternative, chosen by a hash-bound plan. It never falls back between them. Creation and runtime dimensions now come from that validated plan. Availability queries use documented cloud-ID and data-center filters; the returned provider, country, shape, image, price and requested count are still checked before creation. Restart/spot/variable-price nulls remain unknown. A contrary runtime setting, excessive quote or incompatible resource triggers refusal and cleanup.

All 83 offline checks passed: 73 retained cases and 10 France/approval/price/query/runtime cases. The first run had two inherited serialization fixtures missing dimensions that earlier source hardcoded; only the new fixture was corrected, with no assertion relaxed. Both logs remain preserved. Actual Prime-interpreter compilation and offline plan validation passed. Old v4 receipt-bound files remained unchanged. Built-in Codex only; no Claude/Fable.

**User confirmation is still needed for the changed machine and region.** The prepared proposal remains up to $3 for one probe, same private payload and existing public SSH key, with about $0.55 estimated for the full two-hour envelope. After confirmation, refresh the exact offer and account/key/resource inventories, bind that approval to the v5 plan, and launch only once if the quote remains at or below $0.274/hour. If inventory is absent, keep any rechecks read-only; do not substitute another resource or create speculative instances.

Export results before termination where possible, confirm termination and billing, then compare four/eight-worker throughput and cost with saved local measurements. Preserve failure evidence and do not automatically retry or replace an actual instance. No GitHub publication or further spending is authorized.

[Proposal receipt](../artifacts/reports/f47-prime-cpu-alternative.json) · [Exact v5 plan](../artifacts/reviews/f47-prime-cpu-availability-v1/supervisor-plan-v5.json) · [Observed offers](../artifacts/reviews/f47-prime-cpu-availability-v1/candidate-query.json) · [Memory feasibility](../artifacts/reviews/f47-prime-cpu-availability-v1/feasibility.json) · [Official availability filters](https://docs.primeintellect.ai/api-reference/availability/get-gpu-availability)
