# A1 · Does F74's Tera value hold on a fresh panel?

**Do not advance.** F74's leaf-value change: unused Tera is worth 25 extra evaluation units for a side with four or more Pokémon left. F74 measured +3.9 points (95% −3.5 to +11.3) on 128 pairs; this repeats it on 128 fresh pairs, as F74's own rule required before claiming an edge.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 115–138 | 44.9% | 39.8%–51.6% | 448 ms |
| challenger (`pokemon_tera_option`) | 120–135 | 46.9% | 41.8%–52.3% | 448 ms |

Gain of challenger over current: **+0.8%** (conservative paired 95% -5.1% to +8.2%).

## Design

- 128 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 44 min.

## Files

- Run: `artifacts/runs/arena-a1-tera-value-fresh-panel/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
