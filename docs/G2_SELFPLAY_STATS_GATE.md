# G2 · Do levels and stats lift the self-play policy past 10% against Foul Play? (256 fresh pairs, paired with G1)

**Do not advance.** Second gate for the Pikapro self-play learner, after G1 failed (9.6%, 95% 7.2-13.7%). The checkpoint after a further 10M self-play games (run-2026-11-24c) started from G1's network, with 102 new inputs: level and the six stats per row (own real, foe estimated from species and level), speed order, and expected damage and knock-out flags for both actives' moves and the foe's STAB hit on each own Pokemon (python/pokemon_selfplay_features.py, --features matchup+stats). Arms: the G1 checkpoint and the new one, each playing alone (highest-probability legal action) on the same fresh seat-swapped pairs against pinned Foul Play, so the gain is paired. Rule fixed before the run finished: pass if the new policy's lower 95% bound exceeds 10% and its gain over G1's checkpoint has a lower bound above 0. Run locally with the trainer stopped; record load.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| g1 (`pokemon_selfplay_policy_g1`) | 45–466 | 8.8% | 6.4%–11.5% | 1 ms |
| stats (`pokemon_selfplay_policy`) | 58–454 | 11.3% | 8.8%–14.1% | 2 ms |

Gain of stats over g1: **+2.3%** (conservative paired 95% -1.2% to +6.1%).

## Design

- 256 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 10% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 42 min. Mean decision time: Maxcalibur 1 ms, Foul Play 682 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison; load average while playing 14–111 (1-minute).

## Reading (24 Nov, 23:50)

- **Fail under the rule fixed before the run.** The new policy's lower bound is 8.8% (needs above 10%), and its paired gain's lower bound is −1.2 (needs above 0).
- **Levels and stats help a little.** The gain is +2.3 points (conservative 95% −1.2 to +6.1). The new policy, at 11.3%, is the best learned policy in this project, but not clearly better than G1's.
- **Consistency.** G1's checkpoint scored 8.8% here, against 9.6% in G1 on different pairs.
- **Load: the absolute rates are flattered.** Other sessions' jobs started during the gate: the math-discovery `exhaust`, `skewrr`, `treescan` and `marked_tail.py` jobs, plus a Commodities dataset refresh. The 1-minute load average went from 14 at the start to 70–111 for most of the run. Foul Play averaged 682 ms per decision, against 589 ms in G1 and 557 ms idle, so its timed search got less done in both arms. The arms are interleaved on the same pairs, so the gain is still a fair comparison.
- **Habits.** Both arms switch on about 27% of decisions. The new policy Terastallizes on turn 1 in 16% of games and never in 3%.
- **Replays.** 1,023 of 1,024 games replay to the same outcome under the pinned Showdown here. The other was stopped by a Foul Play error. No trapped-switch refusals, so the bridge fix held.
- **What it says.** Two gates in, the policy alone sits at about 9–11% against Foul Play. Adding information moved it a couple of points, and 10M more games moved it little. MissingNo.Zero's 66.7% for its policy alone used a much richer encoder and network, and about 50M games. Closing that gap takes a different network, not more hand-made features.

## Files

- Run: `artifacts/runs/arena-g2-selfplay-stats-gate/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
