# Fixed 2× Maxcalibur versus Foul Play

Maxcalibur won **147 of 255 finished games (57.6%)** against the original pinned Foul Play adapter in local Gen 9 Random Battles. One of the 256 scheduled games was interrupted. Across the full schedule, the win rate is **57.4%–57.8%** under the two possible win/loss assignments. The approximate 95% interval, resampling whole team pairs and allowing for the interruption, is **52.3%–62.9%**.

| Maxcalibur seat | Wins | Losses | Unresolved |
| --- | ---: | ---: | ---: |
| First | 78 | 50 | 0 |
| Second | 69 | 58 | 1 |
| Total | 147 | 108 | 1 |

Both bots played both teams in each of 128 fresh development team pairs, using the same mechanics seed for the two games. Maxcalibur swept 32 pairs, split 83 and lost both games on 12. On the remaining pair it lost the first game. In the return game, Foul Play divided by zero visits while selecting its move on turn 25. That game remains unresolved. There were no ties or turn-limit cutoffs. The interval uses 20,000 bootstrap samples, keeping the two seats together.

Maxcalibur took the highest-ranked retained legal action with 400 ms of configured search per searched decision. The Foul Play adapter at commit `8f541f8` used its original selection rule with 200 ms. Both used the same underlying search engine. Mean active decision time was 552 ms for Maxcalibur and 339 ms for Foul Play across eight concurrent local games. Match wall time was 17 minutes 35 seconds and paid compute cost was $0.

The result supports an advantage over this opponent at these settings. Measuring the gain from doubling search alone would require a 1× Maxcalibur arm on the same teams. [Earlier F49 head-to-head](F49_SEARCH_MATCH.md) · [Fixed schedule](../artifacts/runs/f62-fixed-2x-foul-play-v1/plan.json) · [Match results](../artifacts/runs/f62-fixed-2x-foul-play-v1/report.json) · [Recorded-action replay check](../artifacts/runs/f62-fixed-2x-foul-play-v1/verification.json)
