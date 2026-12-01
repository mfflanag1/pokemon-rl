# L1 · Does the match stack run on Linux in shards?

**Do not advance.** Engineering check, not a strength test: the current bot and the Tera-value build against pinned Foul Play on 4 fresh pairs, split across 2 local Linux (arm64) containers with the explicit Linux pin, copied back and scored here.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 4–4 | 50.0% | 12.5%–87.5% | 466 ms |
| challenger (`pokemon_tera_option`) | 5–3 | 62.5% | 25.0%–100.0% | 465 ms |

Gain of challenger over current: **+12.5%** (conservative paired 95% +0.0% to +37.5%).

## Design

- 4 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 4 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 2 min. Mean decision time: Maxcalibur 466 ms, Foul Play 468 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison.

## Files

- Run: `artifacts/runs/arena-l1-linux-stack-check/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
