# F47 v7: SSH execution failure and verified cleanup

The single approved replacement instance was provisioned and passed the repaired runtime metadata checks. **SSH authentication failed on the first remote command, before payload upload or scientific execution.** The instance is terminated, cleanup is independently verified, and the failure evidence is preserved. The throughput probe remains incomplete.

## Execution and scope

The fresh user reply authorized one Nebius France `eu-west1` CPU instance: 8 vCPUs, 32 GB RAM, 100 GB disk, at no more than $0.274/hour and $3 total, for the unchanged 352-game engineering probe. The new approval was recorded at 2026-11-12 7:24:19.651269 p.m. EST, with a 15-minute launch window and 9:24:19.651269 p.m. EST hard stop. The consumed v6 approval was not reused.

The 102-test v7 qualification, actual Prime-interpreter compilation, source/plan hashes and built-in Codex review were reused unchanged. Two empty inventory reads were followed by the exact approved offer. One creation POST was sent at 00:24:56.589447 UTC November 13. Instance `168886bc68d24b358acda7af534db957` was bound; machine dimensions, boot disk and price passed runtime checks. No replacement, source patch, budget extension or next experiment was attempted.

At 00:26:24 UTC, the supervisor entered the transport stage. Its first SSH `mkdir` command reached the server and recorded the host key, then returned `Permission denied (publickey)`. Both payload-copy commands and the bootstrap follow that first command in source, so they were never reached. Cleanup attempted an evidence export, which also failed SSH authentication, then deleted the instance.

The `workload_started: true` state field means entry into `SSHTransport.run`; it does not establish that the probe or even installation began. There is no workload log or exported run report. All four fixed cells (4/8/8/4 workers) remain unstarted: **zero payload uploads, installations, games, decisions, collected/selected/excluded rows, presentations, learner updates, checkpoint comparisons and next-update recoveries.** The planned 352 games, 4,096 selected rows and 40 disposable optimizer steps were not run. All 683 scientific input hashes and 20 preparation-bound file hashes remain unchanged.

## Diagnosis and limits

The transport log directly establishes public-key authentication refusal. A separate local, noninteractive `ssh-keygen` check with an empty passphrase failed with a classified passphrase-required error. No private-key contents, passphrase or raw key-tool stderr were persisted. The supervisor uses `BatchMode=yes`, ignores SSH configuration with `-F /dev/null`, explicitly sets `IdentityAgent=none`, and omits agent variables from its subprocess environment. The current local environment also lacks an agent socket.

This establishes a local readiness defect: the selected key cannot be unlocked through the launcher's configured authentication path. It should have been caught before creating a paid resource. It does not prove that key unlocking was the sole cause of the server's refusal; remote key deployment, username or server policy were not independently verified before deletion. The first key-consistency record's `local_private_public_match: false` resulted from a failed derivation process, **not a proven mismatching key**; the follow-up diagnostic correctly records the match as unverified.

The metadata repair itself passed on the actual instance. The key issue is a separate integration failure. The next repair should establish noninteractive signing locally before any paid launch: use an appropriately unlocked local agent without agent forwarding, or a dedicated per-probe key with restrictive permissions and explicitly approved public-key registration. Preserve the user's existing encrypted key. Never request a private key or passphrase in chat. The next step is local authentication readiness work; this consumed one-instance authorization does not authorize another resource.

## Cleanup and measured charge

The supervisor finished with exit code 1 after **146.478725 seconds**. Independent API history records creation at `2026-11-13T00:25:11.764000` and termination at `2026-11-13T00:27:08.092000`: **116.328 seconds** between provider timestamps. Those timestamp strings have no explicit timezone. The journal confirms termination at 00:27:10.593504 UTC; both launcher and supervisor exited. Independent queries found **zero active pods and zero separate disks**.

The matching compute billing row explicitly reports **`amount_usd: 0.0002`**, with no grant coverage. The wallet fell from **$104.8693 to $104.8691**, consistent with that charge. The history field `totalBilledPrice` contains `2.0`, but its unit is not labeled USD in the saved schema; it must not be reported as $2. The explicit USD billing row is the cost evidence. These are observed current charges; later billing adjustments remain possible.

No throughput, memory, training-cost-per-row or playing-strength result exists from this attempt. No remote scientific checker was run because there is no exported run. The blocked F35 goal remains unchanged. No GitHub publication, public server, new experiment or external-model call occurred.

[Failure receipt](../artifacts/reports/f47-prime-cpu-v7-execution-failure.json) · [Transport log](../artifacts/reviews/f47-prime-cpu-pilot-v7/transport.log) · [Local key diagnostic](../artifacts/reviews/f47-prime-cpu-launch-records-v7/noninteractive-key-diagnostic.json) · [Termination verification](../artifacts/reviews/f47-prime-cpu-launch-records-v7/termination-billing-independent.json) · [USD billing evidence](../artifacts/reviews/f47-prime-cpu-launch-records-v7/billing-usd-reconciliation.json)
