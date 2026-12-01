# Does taking the highest-ranked legal move help against Foul Play?

Maxcalibur won **148/256 (57.8%)** with the highest-ranked legal move and **135/256 (52.7%)** with weighted sampling. That is 13 additional wins, or **+5.1 percentage points**. The approximate 95% interval for the difference was **−2.0 to +11.7 points**. Keep the highest-ranked move as the local default. The size and direction of its advantage remain uncertain.

| Maxcalibur selection rule | First seat W–L | Second seat W–L | Total W–L | Mean active decision |
| --- | --- | --- | --- | --- |
| Highest-ranked (F64) | 68–60 | 80–48 | 148–108 | 539 ms |
| Weighted sampling (F65) | 66–62 | 69–59 | 135–121 | 528 ms |

Weighted sampling chose an action other than the highest-ranked one on **1,025 of 8,892 searches (11.5%)**. On the 1,912 searches with multiple distinct retained legal actions, the two rules differed 53.6% of the time. These counts describe positions visited by the sampling bot. They cannot identify which individual decisions improved a battle outcome.

Across the matched games, 51 went from losses with sampling to wins with the highest-ranked rule, while 38 went the other way. The comparison uses the same 128 development team pairs, both seats, initial mechanics and search seeds, pinned opponent, legal-action handling and 2× search budgets as F64. Native search uses internal randomness and a time limit. The interval resamples whole team pairs 20,000 times, keeping both seats and both rules together. These data are compatible with move selection explaining some of the F64 result, but also with little or no benefit from the choice rule.

All 256 new games reached a natural finish. The new match took 21 minutes 15 seconds on local CPU. Paid spend was $0.

[Paired match results](../artifacts/runs/f65-weighted-selection-v1/report.json) · [Replay verification](../artifacts/runs/f65-weighted-selection-v1/verification.json) · [Original highest-ranked results](F64_EQUAL_BUDGET_FOUL_PLAY.md)
