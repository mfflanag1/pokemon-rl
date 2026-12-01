# F47 — prepared Prime CPU throughput probe

Preparation completed November 9, 2026 (local evening; evidence timestamps are UTC November 10). **No cloud resource, registration, upload or paid work has occurred.** The user requested approval before any spend. This document proposes one disposable engineering probe; it does not authorize a new training campaign or reset the blocked F35 native goal.

The next useful question is whether rented CPU capacity improves the actual simulator–collector–learner pipeline enough to justify a larger Prime proposal. F46 preserved numerical behavior but missed its encoder speed-retention gate. F47 therefore uses the **original structured encoder**, original F34 seed-7103 parameters and Adam state at step 4096, and the frozen same-seed F32 opponent. Nothing from failed teacher attempts or the rejected fast encoder is substituted.

## Concrete proposal

| Item | Prepared value |
|---|---|
| Provider and location | Nebius through Prime, Finland `eu-north1` |
| Shape | `cpu-d3_16vcpu-64gb`: 16 vCPU, 64 GB RAM, 100 GB instance disk |
| API type | `CPU_NODE`; `gpuCount=1` is its API convention, with no GPU memory |
| Offered image | `ubuntu_22_cuda_12`; image name does not make this GPU training |
| Hourly ceiling | $0.538 including instance disk: $0.528 compute + $0.010 disk |
| Requested budget | Up to $3 for this single probe; two hours at the quote is $1.076 |
| Execution envelope | Target deletion within 7,200 seconds from creation request; no more than 600 seconds of probe execution, 1,800 seconds for installation, and reserved export/cleanup time |
| Storage | No separate persistent disks |
| Account | Personal, no sharing, no automatic restart, one creation request, no replacements |
| Payload | 33,429,260-byte private archive, 3,386 allowlisted files, 192,830,542 uncompressed bytes |

The latest saved account query reports **$119.7625** and **zero pods**. The exact CPU offer appeared in one read-only query and was absent from the subsequent query. Availability is not reserved. Before creation the supervisor must find the exact offer, image, dimensions and price ceiling again; it will not substitute another provider, region or shape.

**The $3 request is an operational spending authorization, not a verified provider-enforced dollar cap.** Provider TTL and total-dollar enforcement have not been established. Local supervision targets deletion within the envelope, but cleanup retries can continue for five minutes and a host/API outage can require manual cleanup. Transfer charges and credit restrictions/expiry are not exposed by the checked responses. Do not describe the two-hour estimate as a guaranteed final bill. Prime documents that terminated instance data is lost, so evidence export precedes deletion where possible: [Prime FAQ](https://docs.primeintellect.ai/faq).

## Fixed engineering workload

Worker order is **4, 8, 8, 4**, using the unchanged F45 schedules. Each cell restarts from the same original checkpoint; disposable updates never become production weights.

| Quantity | Total |
|---|---:|
| Physical games | 352 |
| Training games | 288: 64 self-play, 96 frozen-F32, 128 tactical |
| Evaluation games | 32 baseline-v1 |
| Warmup games | 32 |
| Selected rows | 4,096: 1,024 self-play, 1,024 frozen-F32, 2,048 tactical |
| Measured presentations | 8,192 |
| Measured optimizer steps | 32 |
| Compile-warmup optimizer steps | 8 |
| Total disposable optimizer steps | 40 |
| Checkpoint roundtrips | 4 |
| Original-versus-restored next-update recovery | 1, reusing the compile warmup |

Same-capacity repetitions must match games, all collected rows, selected batches and complete parameter/Adam state exactly. Cross-capacity differences are reported explicitly. This does not require bit identity with macOS/ARM training. The probe retains original terminal/cutoff and selected-rejected-attempt accounting; it does not silently change the collector.

Report each cell's collection, assembly and update time; startup, compilation, evaluation, installation and export separately; selected rows/second and accepted decisions/second; stream-level games/decisions/terminal/cutoff/row accounting; sampled parent and explicit Node-worker memory; differences between capacities; total billed cost and confirmed termination. Memory is not a complete process-tree measurement. Pre-update minibatch KL/clip remains descriptive. Two repeated engineering cells per capacity do not establish broad performance uncertainty or playing strength.

Use the measured results to compare 4 versus 8 workers and the existing local original-pipeline timings, then estimate recurring cost per million selected rows with cold-start cost shown separately. A faster remote collector could justify a later, separately approved training proposal. An unhelpful result should stop that spending path. This probe itself tests no new learning hypothesis and supports no world-class, held-out-team or public-ladder claim.

## Prepared payload and runtime

- Archive: `artifacts/payloads/f47-prime-cpu-v1.tar.gz`, SHA256 `ea07869beefebacc6bb81fe89788241794b430d87380c6ea2e8ae5618de259bb`.
- Manifest: `artifacts/reviews/f47-prime-cpu-preparation/payload-manifest.json`, SHA256 `b3aeae5982bca01a37d110f029da5cd7618cc5744a72a56b349f331e812d80f8`.
- Supervisor plan: `artifacts/reviews/f47-prime-cpu-preparation/supervisor-plan.json`, SHA256 `00baeabb1f43b643e282e5d1255d22dadbb809f9cae9a75fb0166bb4cfb1b4d3`.
- Runner plan: `artifacts/reviews/f47-prime-cpu-preparation/probe-prepared/plan.json`, SHA256 `e9c6d511054f6cf40243562910b60849ea4a998fe40e89016b617546a59ecf51`.

The allowlist includes original Python/Node code and contracts, required F34/F32 receipts/reports/checkpoints, F17 catalog, F45 schedules, exact prebuilt Showdown distribution and pure-JS dependencies. Only public vendor Git objects/index identity are carried, with fresh credential-free Git configuration. No main repository history, local virtualenv, Prime credentials, SSH keys, `.env` files, failed-run data or unrelated raw run archives are included. Private key material remains local during any future SSH operation.

The bootstrap pins standard CPython 3.14.3, Node 25.6.1 and all 11 exact Linux wheel hashes. Official Python/Node archives were downloaded into temporary local storage, verified and inspected without execution or installation. JAX/JAXlib remain 0.11.2, NumPy 2.5.4, CPU FP32. The original Showdown build receipt still describes its historical Darwin/ARM build; exact source/dist/PRNG bytes are preserved, and the probe separately records actual Linux runtime metadata. **Linux installation and execution have not yet been tested.** They are the first part of the proposed paid probe.

## Verification completed

- **58 focused offline tests passed:** 15 runner, 11 bootstrap/payload, 32 supervisor. Real provider calls and SSH execution are forbidden by the lifecycle tests. Fake updates are not scientific optimizer steps.
- Built-in Codex reviews checked payload/runner interfaces and lifecycle failure paths, including missing approval, price drift, duplicate approval reuse, ambiguous creation, wrong ownership, missing SSH registration, export failure, timeout and termination retries. No Claude/Fable calls occurred.
- Clean temporary extraction verified all 3,386 payload file hashes/modes, all 683 prepared input hashes, the pinned clean simulator build, and the original checkpoint loaders. The loaded Adam step was 4096 and state hash was `d5149fe8339cad1161af42d8056fe67819b0038967f145d0a245d5fbd71d4820`. This took 3.09 seconds locally, with zero games and zero optimizer steps.
- The initial extraction fixture failed because Python's `data` tar filter changed read-only Git-object permissions. That failure remains in `payload-smoke.json`. The corrected local extraction preserved verified regular-entry modes and passed in `payload-smoke-v2.json`; payload and runtime sources did not change.
- All **991 pre-existing files** in the initial preservation inventory remained unchanged. No predecessor campaigns or unrelated regressions were rerun.

## Remaining approval and launch procedure

Prime's saved CLI key path `/Users/maxf/.ssh/id_rsa` does not exist. The existing `/Users/maxf/.ssh/id_ed25519` pair is usable as the explicit local path, but the account currently has **zero registered public SSH keys**. Only public key material and private-file existence were inspected. Public fingerprint: `SHA256:emCcGHsevrNbDthS1DlTNjp8ujPkbTFqXhspEiC9P9k`.

The final permission request must cover **up to $3**, registering that existing **public** SSH key, and privately uploading the exact archive for this one CPU probe. No approval file exists. Do not treat this handoff, its plan or earlier “Proceed” messages as spending approval.

After explicit approval:

1. Reverify all receipt, payload, supervisor and plan hashes. Read current offers, wallet, pods and registered keys. If the exact offer is missing or exceeds $0.538/hour, perform no paid creation.
2. If still necessary, register only the approved public key through the documented `POST /api/v1/ssh_keys/` body `{name, publicKey}`. Record the mutation separately. Read back and require an exact personal-primary match; no implicit primary-key replacement. The supervisor itself only reads registration state.
3. Create an exclusive approval record referencing the actual user reply and exact supervisor-plan hash. Required fields include `user_approved`, `private_payload_upload_approved`, `acknowledge_no_provider_hard_cap`, purpose, maximum $3, approved UTC time, launch expiry and absolute hard deadline. Bind no more than the prepared two-hour envelope; do not backdate or invent consent.
4. Launch the sole supervisor persistently under macOS `caffeinate`, using `/Users/maxf/.local/share/uv/tools/prime/bin/python3`. Its exclusive state directory is `artifacts/reviews/f47-prime-cpu-pilot-v1`; do not precreate it. Use the script's `launch --plan ... --approval ... --state-dir ...` interface. It performs the final free readiness checks before its single paid POST.
5. Preserve logs and export the complete probe output. On success, failure or cutoff, require confirmed termination of the exact owned pod. If interrupted, `recover` is cleanup-only: it never creates, restarts or resumes work. Never infer termination from a 404 or quiet log.
6. Validate exported hashes/counts and reports, reconcile billing and account resources, and deliver measured throughput/cost results. If required reports are absent, preserve actual partial results and diagnose; do not retry the scientific workload automatically.

The supervisor uses a unique per-pod known-hosts file: first connection uses SSH trust-on-first-use and subsequent connections require the recorded key. It disables inherited SSH configuration, forwarding and agent authentication. API credentials stay in the local installed Prime client. Remote commands and their child process groups are bounded; only actual provider termination ends billing.

No public server, reserved data, new teacher corpus, model promotion, GitHub publication or further experiment is authorized by this preparation. Existing scientific limitations and the user's external-model review opt-out remain in force.
