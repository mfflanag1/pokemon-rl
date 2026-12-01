# F55 · Attacking when search narrowly prefers a switch

The direct-attack rule won **121 of 256 games (47.3%)** against unmodified search on fresh development teams. The 95% interval for its win rate was **42.2%–52.3%**, resampling the 128 whole team pairs. Search alone won more games, and the interval includes an even match. Keep search alone as the default.

## Match design

Both bots used the same local search implementation and budget, with 200 ms of configured search across sampled worlds on each searched request. The control chose the highest-ranked legal action. When a switch ranked first, the candidate took the highest-ranked legal direct attack with at least 75% of the switch’s world-weighted search visit share. Legal Terastallized attacks qualified. Status and pivot moves did not qualify. Without a qualifying attack, the candidate played the top choice.

The schedule paired 256 fresh development teams into 128 matchups. Each bot played each side once, using the same teams and mechanics seed for the two games. Search itself includes stochastic choices. The primary endpoint was the win rate across all scheduled games. The interval uses 20,000 bootstrap samples of whole matchups.

## Outcomes

| Measure | Result |
| --- | ---: |
| Candidate wins as player 1 / player 2 | 67 / 54 |
| Team pairs where the candidate won both / split / lost both | 19 / 83 / 26 |
| Ties / turn-limit cutoffs | 0 / 0 |
| Switches ranked first on candidate searched move requests | 1,059 |
| Switches replaced with direct attacks | 193 (18.2%) |
| Games with at least one replacement | 125 of 256 |
| Replacements using Terastallization | 4 |
| Candidate / control decisions | 8,980 / 8,913 |

Every recorded game replayed to the same outcome in local Showdown. The verifier checked the actions against the recorded search rankings and legal moves from the replay. Match wall time was 22 minutes 58 seconds. Paid spend was $0.

The result measures the effect of using this rule throughout a battle. It does not determine which individual attacks improved a position or how the rule performs against other opponents.

[Fixed schedule and rule](../artifacts/runs/f55-close-attack-v1/plan.json) · [Per-game outcomes](../artifacts/runs/f55-close-attack-v1/report.json) · [Replay verification and uncertainty](../artifacts/runs/f55-close-attack-v1/verification.json)
