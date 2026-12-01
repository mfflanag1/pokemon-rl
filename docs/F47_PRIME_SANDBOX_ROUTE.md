# F47: use a Prime CPU Sandbox for the fixed throughput probe

The alternative is prepared and awaits specific spending approval. **44 unique focused lifecycle tests passed** under both the project Python 3.14 and the actual Prime Python 3.13.5 interpreter (the same checks, not 88 unique tests), followed by independent source review, offline compilation/plan checks, and successful read-only calls through the final adapter. These checks establish local readiness, not a successful cloud run. No sandbox has been created or charged by this task, and no private payload has been uploaded. The completed v8 attempt remains an admission failure with zero resources created; its plan, state and receipt remain unchanged.

## Decision and evidence

Switch the proposed execution product from the exact Nebius France pod to one Prime CPU Sandbox. The November 14 read-only diagnostic found six CPU offers, but the approved Nebius 8-vCPU/32-GB France offer was absent from broad and exact modern queries and from the legacy inventory. This does not establish a local query bug or a lack of all Prime CPU capacity.

DataCrunch listed an 8-vCPU/32-GB machine in Finland at $0.096/hour plus $0.0274/hour for 100 GB disk. However, its CPU/RAM pricing metadata is null, and its runtime disk/restart schema has not been qualified. Sandbox is the more direct route: the installed Prime SDK provides explicit virtual resources, API commands and file transfer, and a documented lifetime timeout. That removes dependence on registered-key SSH and on the exact supplier's stock. It is a new runtime product, not a guarantee of available capacity or faster execution.

The account's read-only checks passed: personal context, sandbox read/write permission, sufficient CPU/concurrency limits, and zero active sandboxes. The general wallet showed $103.9528 at 16:56:46 UTC. Category-specific sandbox credits were zero; official billing documentation says category grants are consumed before ordinary wallet balance, so this run would use paid balance. Other account activity exists, so a wallet change alone must never be attributed to this probe.

## Concrete proposed run

- One `amd64` CPU microVM with 8 vCPUs, 32 GiB memory, 100 GiB disk and zero GPUs. Prime selects its sandbox region; the proposal does not retain a France location requirement.
- Public Docker Hub base image `python@sha256:815dd89cd46d15d8677cb9ab1101450d5af2a103c2735577ade547b1735416ab`, independently resolved as Linux/amd64 Python 3.11.18 on Bookworm. Base Python only runs the unchanged installer; the learner still uses pinned CPython 3.14.3, Node 25.6.1 and the original hashed wheels.
- Provider lifetime request 120 minutes, with a separate two-hour local envelope, 180-second export reserve and 300-second cleanup reserve. The existing 2,500-second bootstrap and 600-second probe limits remain fixed.
- Published CPU/memory/disk rates total **$0.58/hour**, or **$1.16 for a full two hours**, through December 22, 2026. Proposed total authorization remains **at most $3**. Runtime estimates are distinct from any image/storage/transfer charges and actual attributed billing.
- No custom image push, checkpoint, persistent volume, public port, tunnel, new model training campaign or second instance.

The full Python Bookworm image includes the buildpack environment expected by the frozen installer. The supervisor must still verify Linux/x86_64, allocated resources, tools and certificates inside the actual guest before uploading the private workload. It must fail and clean up if these differ; static image inspection is not live proof.

Public Docker Hub image conversion is expected to be a platform-owned cache, based on the image API ownership contract. No personal image exists in the preflight inventory. An explicit billing exemption for automatic first-launch conversion was not found, so the $3 authorization includes contingency and final resource-linked billing and personal-image inventory checks. Do not create or delete platform images manually.

## Qualification

The new supervisor uses the installed Prime Sandbox SDK only for guest commands and file transfer; one raw control-plane request creates the resource. The test suite uses fake cloud responses and local shell/archive fixtures. It covers exact approval binding, changed resources, ambiguous creation, duplicate workload prevention, failed exports, secret suppression, archive traversal, deadline exhaustion and termination after a late laptop wake. Review found and resolved two cleanup timing errors. No historical qualification campaign or Pokémon game was rerun.

The final source is `38612d6b500d05b03e16c1d6ef492cbe599216661c1a7d52cd55af1a5729a41f`; the plan is `34bd1045bf200fa187701237818e42cd49b8042e7486ea8513d2f7cdc40105ec`. The source fails before launch if either bound input changes. Approval clocks require explicit UTC. Provider timestamps that omit a timezone are interpreted as UTC and marked as such in readback evidence; this is a compatibility assumption, not a proven provider timestamp contract. Exact owner, random unique name and resource ID remain required.

## Workload and interpretation

The existing 33,429,260-byte archive is unchanged, SHA256 `ea07869beefebacc6bb81fe89788241794b430d87380c6ea2e8ae5618de259bb`. All 683 scientific input hashes passed an independent unchanged-file check. The runner plan remains `e9c6d511054f6cf40243562910b60849ea4a998fe40e89016b617546a59ecf51`.

Run the original four cells in order **4, 8, 8, 4 workers**, resetting each to the same F34 seed-7103 state and Adam counter. Required totals remain 352 physical games, 4,096 selected rows, 8,192 measured presentations, 32 measured optimizer steps plus eight disposable warmup steps. No retained production weights change. The result measures deployment throughput, memory and cost, not Pokémon playing strength or an independent training replication.

Compare pooled selected rows per training-cycle second against the local four-worker reference, 165.210645 rows/second. Report installation, collection, batch assembly, update, evaluation and cleanup separately. Report actual billed cost separately from recurring per-million-row estimates. Virtual CPUs are not a guarantee of dedicated physical cores or equivalent CPU architecture performance.

## Ownership and completion

A new plan and explicit approval must bind the exact supervisor, image, account, payload, cost and deadlines. One durable creation intent and idempotency key precede a single create request. Reconcile ambiguous creation by the saved identity; never replace an instance automatically. A persistent guest launch marker prevents repeating the workload after an ambiguous command response. Recovery may export and delete, but may not create or resume training.

Export the complete output and logs, verify archive paths and hashes locally, and run the existing `prime-cpu-probe.py check` on the exported directory with an exclusive outer check output. Delete the owned sandbox on success or failure and confirm terminal state. Provider timeout is documented behavior, not an experimentally verified guarantee or a total-dollar billing cap. A created resource without complete valid output is a preserved failure, not a completed probe.

Only after the engineering result is valid should it inform which compute arrangement deserves a separately approved training experiment.

## Evidence

- [Prepared plan](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/sandbox-plan-v1.json)
- [Preparation receipt](../artifacts/reports/f47-prime-cpu-sandbox-preparation.json)
- [44-test qualification](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/qualification.json)
- [Final adapter account check](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/root-readonly-adapter-check.json)
- [Independent source review](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/independent-review.json)

- [Route decision](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/route-decision.json)
- [Image identity](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/image-pin.json)
- [Static compatibility review](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/compatibility-review.json)
- [Unchanged scientific inputs](../artifacts/reviews/f47-prime-cpu-sandbox-preparation/unchanged-inputs-before.json)
- [Preserved v8 failure](F47_PRIME_CPU_V8_ADMISSION.md)
- [Prime Sandbox rates and limits](https://docs.primeintellect.ai/sandboxes/overview)
- [Prime lifecycle and timeout contract](https://docs.primeintellect.ai/sandboxes/lifecycle)

Fresh approval is required because the user's prior approval selected one exact Nebius France machine at no more than $0.274/hour, and the user explicitly asked to check before spending. This prepared alternative changes the product and hourly ceiling. The prior approval is not rewritten or broadened.
