# L2 · Does a card run on Prime sandboxes, and what does it cost?

**Do not advance.** Engineering probe, not a strength test: the current bot and the Tera-value build against pinned Foul Play on 16 fresh pairs, split across 2 Prime arm64 sandboxes (16 vCPU, 32 GiB), copied back and scored here. Measures dollars per 1,000 games and decision times on sandbox CPUs.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 19–13 | 59.4% | 43.8%–75.0% | 502 ms |
| challenger (`pokemon_tera_option`) | 21–11 | 65.6% | 50.0%–81.2% | 506 ms |

Gain of challenger over current: **+6.2%** (conservative paired 95% -12.5% to +28.1%).

## Design

- 16 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 5 min. Mean decision time: Maxcalibur 502 ms, Foul Play 510 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison.

## Files

- Run: `artifacts/runs/arena-l2-prime-probe/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
