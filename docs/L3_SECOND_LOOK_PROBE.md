# L3 · Second look: trigger rate and decision time on Prime (probe)

**Do not advance.** Engineering probe for A3. First look 2x160 ms (the review proposed 2x150; a Docker test measured close calls on 20% of searched decisions, so the first look was raised to keep the mean at about 400 ms). If the runner-up legal action has at least 75% of the leader's search mass, a second 2x200 ms look on freshly sampled opposing sets; each action's share of mass is averaged over the two looks and the top one is played. The result counts as equal-budget only if the challenger's mean Maxcalibur decision time is within 5% of the current arm's. Proposed in docs/STRATEGY_REVIEW_2026_11_24.md.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 18–13 | 56.2% | 43.8%–68.8% | 500 ms |
| challenger (`pokemon_second_look`) | 16–16 | 50.0% | 34.4%–65.6% | 500 ms |

Gain of challenger over current: **-9.4%** (conservative paired 95% -31.2% to +15.6%).

## Design

- 16 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 5 min. Mean decision time: Maxcalibur 500 ms, Foul Play 508 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison.

## Files

- Run: `artifacts/runs/arena-l3-second-look-probe/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
