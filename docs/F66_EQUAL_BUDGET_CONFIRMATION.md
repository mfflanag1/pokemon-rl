# Does the equal-budget edge over Foul Play repeat?

**The fresh panel did not confirm an edge.** Maxcalibur won 123 of 255 finished games (48.2%) against pinned Foul Play. On turn 22 of the remaining game, Foul Play returned an action outside the legal mask. Counting that unresolved game either way gives a win rate of 48.0%–48.4% across the full schedule.

| Equal 2× search | Maxcalibur W–L | Unresolved | Win rate on schedule | Team-paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original F64 panel | 148–108 | 0 | 57.8% | 52.7%–62.9% |
| Fresh F66 panel | 123–132 | 1 | 48.0%–48.4% | 42.2%–54.3% |
| Both panels | 271–240 | 1 | 52.9%–53.1% | 49.0%–56.8% |

Both players received 400 ms of configured search per searched decision. The fresh panel used 128 new Gen 9 Random Battle development team pairs, with both seats played on each. Maxcalibur went 66–61 with one unresolved game in the first seat and 57–71 in the second. Mean active decision times were 535 ms for Maxcalibur and 537 ms for Foul Play. The new match took 22 minutes 18 seconds on local CPU. Paid spend was $0.

The rule recorded before play required the fresh panel’s lower 95% bound to exceed 50%. Both the fresh and combined intervals include 50%. The combined interval uses 20,000 bootstrap draws, resampling whole pairs within each panel and allowing either outcome for the interruption. These results support describing the current default as competitive with the pinned opponent at equal search time. A consistent advantage remains unestablished.

The move-selection question from F65 is separate. Using F65’s observed standard deviation of 0.396 in the paired difference, a two-sided normal approximation at the 5% significance level gives about 493 fresh team pairs for 80% power to detect a five-percentage-point difference. With both policies and both seats, that is 1,972 games, or roughly 2.7 local hours at the measured F64/F65 throughput. This run tested the playing bot’s matchup directly.

[Fresh schedule and confirmation rule](../artifacts/runs/f66-confirm-equal-2x-foul-play-v1/plan.json) · [Fresh results](../artifacts/runs/f66-confirm-equal-2x-foul-play-v1/report.json) · [Replay verification](../artifacts/runs/f66-confirm-equal-2x-foul-play-v1/verification.json) · [Original panel](F64_EQUAL_BUDGET_FOUL_PLAY.md)
