# Does one deeper replacement search help Maxcalibur recover?

**Keep the normal 2× search on the first replacement after falling behind.** Moving to 4× for that decision changed the chosen Pokémon in 14 of 244 positions (5.7%). Across all 244 positions the estimated win-rate gain was **+0.10 percentage points**, with a team-paired 95% interval of **−1.21 to +1.45 points**. The deeper decision took an extra **442 ms** on average.

| Focal search | Mean decision time | Wins on the 56 matched continuations where the replacement differed |
| --- | ---: | ---: |
| Normal 2× | 624 ms | 19/56 |
| Deeper 4× | 1,065 ms | 20/56 |

Four matched continuations per changed position gave 12 pairs in which only the deeper choice won, 11 in which only the normal choice won, and 33 with the same winner. All 112 branch games finished naturally. The 230 positions with identical submitted actions contribute zero to the paired difference by construction. The win counts above apply only to the 14 disagreement positions.

## What the test measured

The sample included all 244 early deficits in the [first-knockout audit](F67_FIRST_KNOCKOUT_AUDIT.md), including eventual wins and losses. In every case the first pending Maxcalibur request after the observed deficit was a replacement. Each policy received only its own player history. The recorded actions restored the battle and each bot’s accepted-choice memory. Maxcalibur then made two fresh choices from the same position and focal Python seed, with 400 or 800 ms of configured search across sampled worlds.

For differing choices, the simultaneous opponent action (if any) was held fixed. Each pair used a fresh common mechanics seed and matched per-request Python seeds. Both bots resumed normal 2× search immediately after the fork. Native search retains internal randomness. The estimate averages the four differences within each position, gives all 244 positions equal weight, and resamples whole source team pairs within each panel in 20,000 bootstrap draws. It describes these sampled choices and replacement positions. The following attacking turn was outside this test.

The run took 15 minutes 28 seconds on local CPU. Paid spend was $0.

[Fixed plan](../artifacts/runs/f68-recovery-search-v1/plan.json) · [Results and uncertainty](../artifacts/runs/f68-recovery-search-v1/summary.json) · [Position and continuation replay checks](../artifacts/runs/f68-recovery-search-v1/verification.json)
