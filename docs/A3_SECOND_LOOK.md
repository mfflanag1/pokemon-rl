# A3 · Does a second look at close calls beat fixed 2x at equal search time? (2,048 fresh pairs, Prime)

**Do not advance.** First look 2x160 ms (the review proposed 2x150; a Docker test measured close calls on 20% of searched decisions, so the first look was raised to keep the mean at about 400 ms). If the runner-up legal action has at least 75% of the leader's search mass, a second 2x200 ms look on freshly sampled opposing sets; each action's share of mass is averaged over the two looks and the top one is played. The result counts as equal-budget only if the challenger's mean Maxcalibur decision time is within 5% of the current arm's. Proposed in docs/STRATEGY_REVIEW_2026_11_24.md.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 2058–2028 | 50.2% | 48.9%–51.8% | 510 ms |
| challenger (`pokemon_second_look`) | 2134–1947 | 52.1% | 50.7%–53.9% | 521 ms |

Gain of challenger over current: **+1.6%** (conservative paired 95% -0.3% to +4.1%).

## Design

- 2048 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 89 min. Mean decision time: Maxcalibur 510 ms, Foul Play 525 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison.

## Reading (24 Nov)

- **Verdict under the rules fixed beforehand: unresolved.** The card's rule says do not advance, because the gain's lower bound (−0.3) is below 0. The rule-out line in `docs/STRATEGY_REVIEW_2026_11_24.md` §4 needs the gain's upper bound below +1.5, and it is +4.1. As fixed there, there is no extension.
- **Size.** +1.6 points (+2.2 on complete pairs), inside the review's predicted +1 to +3. At this size, power for a true +2 was about 50%.
- **Equal budget held.**
  - Second looks fired on 22.5% of searched decisions (32,795 of 145,978).
  - Mean configured search was 410 ms against the incumbent's 400, and mean decision time was 521 ms against 510 (+2.1%), inside the 5% rule.
  - Foul Play took 525 ms per decision in both arms.
  - The 16-pair probe L3 had measured 21.9% and 408 ms.
- **Against Foul Play.** The second-look arm's lower bound clears 50% (50.7%). The current arm ran 50.2% here against A2's 53.0% on the same sandbox type; the intervals overlap.
- **Completeness.** 8,168 of 8,192 games replay to the same outcome under the pinned Showdown here (`verification.json`). The other 24 (9 current, 15 challenger; 0.3%) were stopped by Foul Play errors (illegal actions, one rejected command), as in A2. One 240-turn administrative cutoff replays unfinished at turn 240, as recorded.
- **Cost.** About $8.22 for 8 arm64 sandboxes (16 vCPU) over 89 minutes, against a $15 cap. The probe cost about $0.10.
- **What next.** Following the review, single-knob search tuning stops here. Making the second look the default is a judgment call: its point estimate is positive and it costs no extra time, but it did not pass the rule.

## Files

- Run: `artifacts/runs/arena-a3-second-look/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
