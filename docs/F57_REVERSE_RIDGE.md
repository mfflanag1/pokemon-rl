# F57 · Reversing the 13-signal model on fresh teams

**The reversed model won 120 games and lost 136 against ordinary search (46.9%).** The 95% interval for its win rate was 42.6%–51.2%, resampling whole team pairs. The result falls short of the predeclared criterion for superiority. Keep search alone as the default for these decisions.

## What the match tested

In F56, attacks selected by the 13-signal model did worse than the attacks it declined in a held-out set of replayed positions. That observation suggested reversing its recommendations. For this prospective test, we reconstructed the original coefficients from the same 98 training positions on 48 team pairs. Before playing, we checked all 13 live inputs, scores and recommendations against all 193 recorded F56 positions. The largest absolute score difference was below 0.000000000001 and all recommendations matched.

Both bots used the same local search and budget. When search ranked a switch first and a direct damaging attack had at least 75% of its weighted visit share, the candidate consulted the frozen model. It took the highest-ranked qualifying attack if the original model recommended switching, and kept the original switch if the model recommended attacking. Otherwise it played the ordinary search choice. Qualifying attacks included legal Tera variants and excluded pivot moves.

## Results

Each bot played both seats on 128 fresh Gen 9 Random Battle development team pairs, using matched mechanics seeds within each pair. The primary endpoint counted every scheduled game. All 256 ended naturally.

| Measure | Result |
| --- | ---: |
| Candidate wins as player 1 / player 2 | 60 / 60 |
| Team pairs won twice / split / lost twice | 11 / 98 / 19 |
| Search-ranked switches on candidate move requests | 1,080 |
| Switches with a qualifying close attack | 176 |
| Reversed model attacked / kept the switch | 118 / 58 |
| Games with at least one override | 96 |
| Attacks using Terastallization on an override | 5 |

The estimated win rate was 3.1 percentage points below even, with a paired 95% interval from 7.4 points below to 1.2 points above even. The unfavorable ranking seen in F56 did not translate into a demonstrated whole-game advantage from reversing it. This comparison covers one local search opponent and budget.

All 256 outcomes reproduced in separate Showdown replays using recorded actions. A separate audit recomputed the live inputs and all 176 eligible recommendations from the candidate’s observations. Match wall time was 17 minutes 25 seconds. Paid spend was $0.

[Fixed plan](../artifacts/runs/f57-reverse-ridge-v1/plan.json) · [Frozen model](../artifacts/runs/f57-reverse-ridge-v1/model.json) · [Per-game results](../artifacts/runs/f57-reverse-ridge-v1/report.json) · [Verified match results](../artifacts/runs/f57-reverse-ridge-v1/verification.json) · [Decision audit](../artifacts/runs/f57-reverse-ridge-v1/policy-audit.json)
