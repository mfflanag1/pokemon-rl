# Maxcalibur versus Foul Play at equal 2× search

**Maxcalibur won 148 of 256 games (57.8%)** against pinned Foul Play on 128 fresh local Gen 9 Random Battle team pairs. The approximate 95% interval was **52.7%–62.9%**, resampling whole team pairs 20,000 times. Every game ended naturally.

| Maxcalibur seat | Wins | Losses | Win rate |
| --- | ---: | ---: | ---: |
| First | 68 | 60 | 53.1% |
| Second | 80 | 48 | 62.5% |

Both bots played both teams on each matchup with the same battle mechanics seed. Each searched decision had a 400 ms configured budget across sampled worlds. Mean active decision times were 539 ms for Maxcalibur (8,725 decisions) and 538 ms for Foul Play (8,836 decisions). Wall time for the match was 20 minutes 50 seconds with eight local games in parallel. Paid spend was $0.

The current Maxcalibur configuration beat the pinned opponent at equal search time on this panel. Both use the Foul Play search engine. Maxcalibur uses its own legal-action handling and chooses the retained legal action with the highest search weight. This matchup tests those policies together. The earlier 2× versus 1× result came from different teams, so subtracting the two win rates would not measure how much doubling Foul Play’s budget helped.

[Schedule and opponent version](../artifacts/runs/f64-equal-2x-foul-play-v1/plan.json) · [Game results and paired interval](../artifacts/runs/f64-equal-2x-foul-play-v1/report.json) · [Recorded-action replay verification](../artifacts/runs/f64-equal-2x-foul-play-v1/verification.json)
