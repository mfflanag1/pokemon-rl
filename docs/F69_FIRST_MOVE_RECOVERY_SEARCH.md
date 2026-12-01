# Search time on the first move after a replacement

**Keep normal 2× search for the first move after Maxcalibur replaces its first fainted Pokémon while behind.** Switching to 4× just for that decision changed 21 of 244 actions (8.6%) and added 441 ms on average. The estimated change in win probability across all 244 positions was **−0.31 percentage points**, with a team-paired 95% interval of **−1.58 to +0.92 points**.

| Search for this decision | Mean decision time | Wins in the 84 continuations per budget from disagreement positions |
| --- | ---: | ---: |
| Normal 2× | 615 ms | 37/84 |
| Deeper 4× | 1,056 ms | 34/84 |

In 17 of the 21 disagreements the searches chose different non-Tera moves. In two, the deeper choice used Terastallization where normal search did not. One changed a move to a switch, and one changed the switch target.

The test restored the original, accepted replacement in each [first-deficit position](F68_RECOVERY_SEARCH.md), then stopped at Maxcalibur’s first ordinary turn with a pending choice. Both searches saw the same player-visible history. The candidate could choose any legal move, Terastallize, or switch as permitted by that request. All 244 positions were reconstructed. For the 223 identical actions, changing the search budget had zero action effect by construction.

For each disagreement, four matched pairs of continuations faced the same recorded simultaneous Foul Play action. Both players resumed 2× search on subsequent decisions. Each pair shared mechanics and per-request Python seeds; native search retains internal randomness. Only 4× won in 13 pairs, only 2× won in 16, and the winner was the same in 55. All 168 branch games ended naturally. The uncertainty interval resamples source team pairs within each panel and gives every focal position equal weight.

The run took 15 minutes 29 seconds on local CPU. Paid spend was $0.

[Plan](../artifacts/runs/f69-first-move-recovery-search-v1/plan.json) · [Measured results](../artifacts/runs/f69-first-move-recovery-search-v1/summary.json) · [Replay verification](../artifacts/runs/f69-first-move-recovery-search-v1/verification.json)
