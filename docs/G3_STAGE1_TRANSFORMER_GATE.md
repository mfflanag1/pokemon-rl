# G3 · Does the Stage 1 structured transformer reach 30% against Foul Play by 20M games? (256 fresh pairs, paired with G2)

**Advance.** Pre-registered Stage 1 gate (docs/HANDOFF_2026_11_28.md §5.4). A structured pre-RMSNorm bidirectional transformer (~8.5M params) with learned embeddings for species, moves, items, abilities, types and status, matchup/damage features, 16 vectorized turn-delta event tokens, and auxiliary hidden-information prediction heads (opponent item, ability, Tera type, moves, species) trained from scratch via self-play PPO + GAE + zero-avoiding KL for 20M games on Google Colab GPU. Arms: G2's 1.2M-param MLP checkpoint (g2-policy-10166.npz, 11.3% in G2) and the Stage 1 transformer checkpoint, each playing alone (highest-probability legal action, no search) on the same 256 fresh seat-swapped pairs against pinned Foul Play (200 ms budget). Pass rule fixed before any Stage 1 training: advance to Stage 2 (50-100M scale) if the transformer's lower 95% bound against Foul Play exceeds 30% AND its paired gain over G2 has a lower 95% bound above 0. Run on a quiet machine (or Prime CPU fleet) with load recorded.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| g2 (`pokemon_selfplay_policy_g2`) | 59–453 | 11.5% | 9.0%–14.3% | 2 ms |
| transformer (`pokemon_stage1_policy`) | 206–305 | 40.2% | 36.1%–44.7% | 5 ms |

Gain of transformer over g2: **+28.7%** (conservative paired 95% +23.8% to +33.8%).

## Design

- 256 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 30% and its gain's lower bound exceeds +0%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 37 min. Mean decision time: Maxcalibur 2 ms, Foul Play 558 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison; load average while playing 9–18 (1-minute).

## Files

- Run: `artifacts/runs/arena-g3-stage1-transformer-gate/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
