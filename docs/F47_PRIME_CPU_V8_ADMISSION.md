# F47 v8: approved launch stopped at offer availability

The approved v8 attempt stopped before provisioning because the live offer query returned an empty inventory throughout the fixed two-minute admission budget. **No instance was created, no payload was uploaded, no work ran and no probe spend occurred.** The throughput probe remains incomplete. This is an availability refusal, not a new observed SSH or learning failure.

## Authorization and execution

The user explicitly replied “yes approved,” to one replacement probe on the exact Nebius France `eu-west1` machine, 8 vCPUs / 32 GB RAM / 100 GB disk, at no more than $0.274/hour and $3 total, with the same two-hour envelope and automatic cleanup. Fresh approval was recorded on November 14, 2026 at **11:32:00.336256 a.m. EST**. It bound the prepared v8 plan, a 15-minute launch window and a **1:32:00.336256 p.m. EST** hard deadline. The historical v7 authorization was not reused.

The 122-check qualification and actual Prime-interpreter local authentication checks were reused unchanged. A fresh actual agent sign/verify passed and Prime's read-only registration check still matched the selected personal primary public key. Independent admission verified the preparation receipt, identical archive, 26 bound files, all 683 scientific inputs and absence of the exclusive v8 state directory. The account had no active pods or separate disks before launch.

One persistent launcher started at **11:32:59.567323 a.m. EST**, PID 38294; its supervisor was PID 38295. The supervisor recorded **22 empty-offer observations**, then refused with `Exact offer remained unavailable within read-only admission budget`. The launcher exited with code 1 at **11:34:59.908859 a.m. EST**, after **120.310490 seconds**. No second launcher, retry after exit, machine substitution, budget extension or source change was made.

## What did and did not run

The durable state has `create_intent: false`, no pod ID and no workload-start marker. The journal contains no creation request. All four fixed worker cells, **4/8/8/4**, remain unstarted. Counts are zero for installations, games, decisions, collected/selected/excluded rows, presentations, optimizer steps, checkpoint comparisons and next-update recoveries. The fixed 352-game payload and original states were not used remotely.

The earlier local authentication repair is still qualified, and its fresh signing proof passed. Remote SSH acceptance remains unverified because there was no server to connect to. No exported-workload checker was run because no exported workload exists. No throughput, memory or playing-strength result can be claimed.

## Account and evidence

Independent post-exit queries found **zero active pods, zero separate disks and no current or historical instance matching this attempt's unique name**. Both launcher and supervisor had exited. The wallet remained **$104.3027 before and after**. Probe spend is **$0**, supported by no creation POST or billable resource, not by assigning units to historical provider billing fields.

The state's `termination_confirmed: true` means the no-creation cleanup path completed; it does not mean an instance was created and then deleted. All 26 preparation-bound files and 683 scientific hashes remain unchanged. A separate built-in Codex review checked the failure interpretation. No external-model call, publication, new key registration or new scientific experiment occurred.

The outstanding blocker is an admissible exact offer. This stopped attempt is preserved and must not be restarted or rewritten. No unused budget was used to select another machine or silently extend the availability polling. Any subsequent action must preserve the user's one-instance scope and original spending constraints; the current record does not authorize an additional experiment.

[Admission-failure receipt](../artifacts/reports/f47-prime-cpu-v8-admission-failure.json) · [Post-exit account verification](../artifacts/reviews/f47-prime-cpu-launch-records-v8/postexit-account-verification.json) · [Independent review](../artifacts/reviews/f47-prime-cpu-launch-records-v8/admission-failure-independent.json) · [Qualified SSH repair](F47_PRIME_CPU_SSH_REPAIR.md)
