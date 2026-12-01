# F47 Sandbox v2: provider-metadata repair

This is a separate, local repair of the cloud adapter. The v1 sandbox was deleted after an admission failure; no payload, installation, game or update ran. Its source, tests, preparation and failure receipt remain unchanged. This repair has not created another sandbox or incurred new cloud spending.

## What changes

The v1 validator mistook provider-populated `advancedConfigs` for unrequested user settings. The new adapter distinguishes the actual configuration from status metadata. It recognizes the captured amd64 architecture and default network-policy representation, checks both top-level and nested policy fields, and records a bounded summary and digest before rejecting a response.

Configuration checks retain the requested 8 vCPUs, 32 GiB RAM, 100 GiB disk, zero GPUs, exact image, ownership and 120-minute lifetime. A different architecture, custom network destinations, nonempty header rules, proxy, LAN enablement, conflicting aliases, malformed data or unknown configuration keys must stop before private upload. Unknown-field rejection is an intentional local boundary, not a claim that the provider schema is closed.

Status fields such as acknowledgment and policy generations are typed, recorded telemetry. They are not pinned to the values seen in one lifecycle response, and they do not establish that a network policy is applied inside a guest. The installed SDK distinguishes an empty allowlist, which blocks internet access, from an empty denylist, which blocks no destinations. Tests cover those meanings separately.

## Evidence and limits

The primary regression evidence is the actual architecture/network dictionary returned by the terminated v1 sandbox, plus a later sanitized GET containing 20 selected resource-contract fields. These are later readbacks, not an archived full initial POST response and not proof of a running guest. Lifecycle fixtures use the observed metadata rather than just echoing the create request; simulated state changes are explicitly synthetic.

The previous 44 passing checks and review missed this integration boundary. Their history remains intact. The separate v2 qualification passed **93 unique checks** (44 inherited lifecycle checks and 49 new metadata checks) in **1.800 seconds**, using the actual Prime Python 3.13.5 environment and prime-sandboxes 0.5.8. Python compilation and bootstrap shell syntax also passed. The first v2 test run had one fixture-construction error: a selected-field capture was incorrectly treated as a complete SDK Sandbox model. Only that test was corrected; its original failure log remains preserved and the implementation and captured evidence did not change.

Root separately confirmed that the actual captured terminated GET passes v2 resource validation and that the proposed plan validates offline. Independent built-in Codex review found no open material issue and bound 21 files. It confirmed that 45 existing functions are unchanged; the four existing functions changed concern metadata validation, safe observations, recording admitted metadata and distinguishing v2 recovery state. Creation, transfer, deadline, cleanup and cost logic remain unchanged. No Claude/Fable or other external-model review was used.

Final supervisor SHA256: `8fea949c8c543bc8e10841b5693399998b84b6e892afe973d91f98b3d252eae2`. Proposed plan SHA256: `d9087e7ff6b928a70f69f6251e88b3f3f77c1355c63412d5bff6d725e65e39fe`. These checks qualify a local repair; a real guest and completed probe remain unverified.

## Fixed workload and proposed retry

A future approved execution would use the same private payload, pinned runtime, original F34 state and worker sequence 4, 8, 8, 4. It remains a 352-game engineering probe with 4,096 selected rows, 8,192 measured presentations and 32 measured optimizer steps plus eight disposable warmup steps. It measures throughput, memory and deployment cost; it does not establish stronger battle performance or change retained production weights.

The proposed replacement is still one CPU Sandbox at the published $0.58/hour, approximately $1.16 for two hours of runtime. Requested total authorization is up to $3 including associated-charge contingency. Prime selects the region. The local deadline, provider lifetime request, one-create rule, once-only workload marker, full export, independent result check and owned-resource deletion remain required. Provider timeout is not a verified total-dollar cap; live guest compatibility, export and actual billing are still unproven.

The previous approval covered one sandbox, and that resource was created and deleted. A new explicit spending approval must bind this revised source/plan and a fresh execution window before another instance. The user's instruction to proceed authorizes this local repair; it is not silently broadened into another paid attempt. No old scientific goal clock is reset.

## Records

- [New proposed plan](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2/sandbox-plan-v2.json)
- [Repair receipt](../artifacts/reports/f47-prime-cpu-sandbox-repair-v2.json)
- [Qualification](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2/qualification.json)
- [Independent review](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2/independent-review.json)
- [Post-seal integrity check](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2-postcheck.json)
- [Metadata contract review](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2/metadata-contract-review.json)
- [Captured response fixture](../artifacts/reviews/f47-prime-cpu-sandbox-repair-v2/provider-readback-fixture.json)
- [V1 failure](F47_PRIME_SANDBOX_ADMISSION.md)
- [Published Sandbox rates](https://docs.primeintellect.ai/sandboxes/overview)
