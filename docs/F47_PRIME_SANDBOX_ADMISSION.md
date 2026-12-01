# F47 Sandbox v1: admission failure before workload

The single explicitly approved Sandbox attempt failed before payload upload or execution. The resource was created and then deleted. No throughput result or new learning result exists. This is a local adapter validation defect: the supervisor treated any nonempty provider `advancedConfigs` response as an unexpected user configuration.

## Actual outcome

The November 14 user approval covered one Prime CPU Sandbox, private transfer of the unchanged fixed probe, a two-hour envelope and up to $3 including associated-charge contingency. The separate execution admission was recorded at 17:35:14 UTC, with a hard deadline of 19:35:14 UTC. It did not reset a prior scientific goal. No replacement was started and the original frozen preparation, payload, source and tests remain unchanged.

The launcher ran for **11.002766 seconds** and exited with code 1. One creation request produced sandbox `e25lmdhjzwgkvxh972nly64l`. Its returned CPU, RAM, disk, GPU count, image and lifetime matched the request: 8 vCPUs, 32 GiB, 100 GiB, zero GPUs, the pinned amd64 Python image and 120 minutes. The last admitted observation was PENDING. Guest runtime compatibility was never tested.

The supervisor rejected the response at 17:35:19 UTC with `Unexpected sandbox configuration`, requested deletion, and confirmed TERMINATED. A separate read-only account check confirmed the terminal resource, zero active sandboxes, zero personal images and exited local launcher/supervisor processes. The provider creation and termination timestamps imply roughly 0.845 seconds between creation and termination; this is lifecycle metadata, not measured billable runtime.

All four workload cells—**4, 8, 8, 4 workers**—are unstarted. Actual payload uploads, installations, training/evaluation/warmup games, decisions, terminals, cutoffs, collected/selected/excluded rows, PPO presentations, optimizer updates, checkpoint comparisons and next-update recoveries are **zero**. There is no output export because nothing was uploaded or executed.

## Why it failed

The source requires each optional configuration field, including `advancedConfigs`, to be `None` or `{}`. Prime populated that field with two pieces of provider metadata:

- `vm_arch: amd64`.
- `vmEgressPolicy`: null rules/allowlist/denylist/proxy, `accepted: true`, `lanEnabled: false`, generation 0 and appliedGeneration -1.

The later GET response reproduced the same guard failure. Its exact metadata hash agrees with the independently recorded readback. The original POST's full optional metadata was not archived, so the precise initial values are not retrospectively asserted; the initial error and later reproducible rejected field are preserved separately.

The installed Sandbox SDK explicitly permits extra fields in `AdvancedConfigs`; its CLI also knows about `vmEgressPolicy` and removes it from the human-facing details display. Our empty-only assertion was inconsistent with this existing provider-client behavior. This does not show wrong CPU resources, a learner failure, or a need to relax the fixed scientific probe.

The 44 focused tests passed against their fixtures, but the fake create response echoed our request and did not model server-populated metadata. They therefore missed this integration boundary. Schema/CLI inspection could have exposed it before launch. The tests and earlier review remain preserved as historical evidence, not relabeled as complete integration validation.

## Cost and preservation

At 17:37:38 UTC, the complete available wallet history contained 15 billing rows and no row for this sandbox. No new billing row appeared; the wallet remained $103.9528. **Observed attributed charge: $0 as of that check**, not a guarantee that later billing cannot settle. No personal image remained. Global wallet movement must not be attributed to this probe without resource linkage.

The failure receipt binds the approved plan, user authorization, persistent launcher, final state/journal, account and billing checks, exact metadata, independent diagnosis and this handoff. Preparation evidence and all 683 scientific inputs are checked unchanged. Post-seal verification lives outside the launch-record directory.

## Next technical step

A future adapter revision should distinguish requested configuration from provider-generated architecture/network metadata. Validate the exact compatible architecture and approved network-policy semantics, keep rejecting unknown or material changes, and add the actual returned shape as a regression fixture. Do not simply skip `advancedConfigs` validation. That is a proposed repair, not a completed repair or authorization for another paid instance.

## Evidence

- [Failure receipt](../artifacts/reports/f47-prime-cpu-sandbox-v1-admission-failure.json)
- [Independent failure review](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v1/admission-failure-independent.json)
- [Configuration diagnosis](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v1/configuration-diagnosis.json)
- [Exact returned architecture and policy](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v1/advanced-configs-exact.json)
- [Independent deletion/account check](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v1/postexit-account-verification.json)
- [Billing observation](../artifacts/reviews/f47-prime-cpu-sandbox-launch-records-v1/billing-after-cleanup.json)
- [Frozen preparation handoff](F47_PRIME_SANDBOX_ROUTE.md)
