# F47 v8: local SSH agent repair

The local authentication defect is repaired and verified. Supervisor v8 uses the already-unlocked selected key in the macOS SSH agent. **122 focused checks passed**, and a detached check under the actual Prime Python interpreter proved local signing without inherited agent settings. No paid resource, payload upload or scientific work was started. Remote server acceptance remains unverified.

## What changed

V7 disabled agent access while selecting an encrypted private key, so its first remote command failed before either upload. Its terminated instance and failure receipt remain unchanged. Local inspection now found the matching key already loaded in the user's agent; no new key, public-key registration, passphrase change or access to private-key contents was needed.

V8 binds the public companion's hash and an explicit canonical agent socket in the plan. It requires a current-user-owned Unix socket and runs a noninteractive `ssh-add -T` signing-and-verification check, limited to five seconds and the remaining launch deadline. The proof receives only the selected socket and the no-askpass setting. Public bytes and socket identity are rechecked afterward; command output is discarded. The gate runs before creation intent and again immediately before the only creation POST, followed by approval/deadline revalidation. If the second proof fails before the POST, unsent creation intent is cleared; there is no false claim that an instance might have been created.

SSH and SCP select the public companion and explicit agent. `IdentitiesOnly=yes`, `BatchMode=yes`, `ForwardAgent=no`, isolated SSH configuration and per-attempt host-key checking remain enabled. No private-key fallback or agent forwarding is introduced. Recovery and deletion never require a working agent; an export failure cannot suppress cleanup.

This uses documented OpenSSH behavior: [`ssh-add -T`](https://man.openbsd.org/ssh-add#T) tests signing and verification for the selected public key; [`IdentityAgent` and `IdentityFile`](https://man.openbsd.org/ssh_config#IdentityAgent) select an explicit agent and its corresponding identity. A local proof establishes usable signing at that time. It does not establish the cloud server's key installation, username, authentication policy or future availability of the agent.

## Verification

The 122 checks comprise 102 retained v7 cases, with synthetic agent admission and the intended SSH option expectation adapted in new fixtures, plus 20 new authentication cases. These cover missing or wrong sockets, changed public bytes or socket identity, failed signing, timeout, deadline expiry, secret-output suppression, direct creation admission, zero-POST refusal and recovery without SSH. Historical source and tests were not edited. The final recorded run passed in 0.738 seconds.

Separate real local checks passed under Prime's Python 3.13.5: source/test compilation; the detached CLI's `check` mode with no inherited `SSH_AUTH_SOCK`; actual agent sign/verify; and `ssh -G` inspection of effective configuration. SSH and SCP both select the same public identity and agent. The configuration check makes no remote connection. A built-in Codex review found no material issue; it did not rerun the suite or use external models.

The 27 files bound by the preceding execution-failure receipt and all 683 scientific input hashes were verified unchanged. The payload, runner, seeds, checkpoint resets, four 4/8/8/4-worker cells and fixed 352-game probe remain unchanged. This repair produces no throughput or playing-strength result. The prior $0.0002 observed charge belongs to v7; this preparation creates no new paid resource.

## Prepared next attempt

The v8 plan still selects only Nebius France `eu-west1`, `cpu-d3_8vcpu-32gb`: **8 vCPUs, 32 GB RAM, 100 GB disk, at no more than $0.274/hour**, with the same **$3 approval ceiling and two-hour envelope**. The full two-hour quoted compute estimate is $0.548. Provider-enforced total billing and shutdown guarantees remain unverified; local cleanup and the prior billing caveats still apply. No machine substitution or replacement after an actual instance is authorized.

The latest timestamped free inventory observation is in `free-readiness-final.json`; it does not reserve capacity. The selected public key remains registered as the personal primary key, and no key registration was changed. The bound socket is session-dependent: if it disappears or the key becomes unavailable, local admission must fail before spending. A changed socket requires a newly checked and bound plan, not an ambient-agent fallback.

**Fresh user approval is required before another paid attempt**, as requested by the user. No new approval record or launch clock exists. After approval, use exactly one fresh v8 state directory and launcher; recheck agent signing, registration, empty inventory, exact offer and price before creation. Preserve failures, export any actual results, and independently confirm termination and explicit USD billing. Do not infer remote success from this local repair or automatically replace a failed instance.

[Preparation receipt](../artifacts/reports/f47-prime-cpu-ssh-repair-v8.json) · [Bound v8 plan](../artifacts/reviews/f47-prime-cpu-ssh-repair-v8/supervisor-plan-v8.json) · [Local authentication evidence](../artifacts/reviews/f47-prime-cpu-ssh-repair-v8/local-auth-and-build-check.json) · [Final test record](../artifacts/reviews/f47-prime-cpu-ssh-repair-v8/tests-final.log) · [Preserved v7 failure](F47_PRIME_CPU_SSH_EXECUTION.md)
