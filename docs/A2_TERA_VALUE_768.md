# A2 · Does F74's Tera value hold at ±3 points? (768 fresh pairs, Prime)

**Do not advance.** F74's leaf-value change (unused Tera worth 25 extra evaluation units for a side with four or more Pokémon left) against the current bot, on 768 fresh pairs: about 1,536 games per arm, enough for a paired interval of roughly ±3 points. F74 and A1 pooled gave +3.0 (95% −1.8 to +7.7) over 253 pairs. Played on 8 Prime arm64 sandboxes (16 vCPU, 32 GiB, 8 games at a time each), so absolute win rates are on sandbox CPUs; the gain is a like-for-like comparison.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| current (`pokemon_battle_worker`) | 814–719 | 53.0% | 50.8%–55.4% | 513 ms |
| challenger (`pokemon_tera_option`) | 796–733 | 51.8% | 49.6%–54.4% | 514 ms |

Gain of challenger over current: **-1.4%** (conservative paired 95% -4.3% to +2.1%).

## Design

- 768 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 50% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 36 min. Mean decision time: Maxcalibur 513 ms, Foul Play 526 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison.

## Files

- Run: `artifacts/runs/arena-a2-tera-value-768/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
