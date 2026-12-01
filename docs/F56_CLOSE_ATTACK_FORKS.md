# F56 · When does a close attack beat the original switch?

Staying in won 170 of 386 paired trials. Switching won 171. The estimated attack advantage was **−0.3 percentage points** (team-pair bootstrap 95% interval **−5.4 to +5.1**). The pre-choice rules we tested did not identify a group with a reproducible advantage for attacking. Keep the original search choice as the default in these positions.

## The 193 decisions

We recovered all 193 F55 overrides from 125 games on 96 team pairs. Each position was replayed with the recorded attack and the exact switch search had ranked first. The opponent made its original simultaneous choice in both branches. From the next request onward both bots used ordinary top-ranked search. We ran each pair twice, once with the original mechanics seed at the fork and once with a fresh matched seed. Native search remains stochastic.

Across 386 matched pairs, only the attack branch won 46 times, only the switch branch won 47 times, and both branches produced the same winner 293 times. The original mechanics repeat produced 79 attack wins and 87 switch wins. The fresh repeat produced 91 and 84. All 772 branches finished naturally and their recorded actions reproduced their outcomes in an independent local Showdown replay. The local fork run took 28 minutes 52 seconds. Paid spend was $0.

## What the bot could know before choosing

The inputs included the attack’s search weight relative to the switch, HP of both active Pokémon, predicted damage and fraction of remaining HP threatened, attack priority, the matchup value of the proposed switch, hazards, boosts, turn number and forecasts of opposing setup or recovery. Features came from the acting player's observation, public priors and the bot's own search. The opponent's actual choice and subsequent battle events were used only to replay or score the branches.

Before running the branches we assigned 48 entire team pairs (98 positions) to training and 48 other pairs (95 positions) to evaluation. Both seats, every decision from the same teams and both repeats stayed together. The primary test selected one simple threshold on training data and compared the attack advantage above and below that rule on the untouched team pairs. Across 56 eligible splits, training favored attacking when the prior model gave the opponent more than a **24.1%** chance of choosing a setup or recovery move. Setup includes field moves such as hazards and screens.

| Held-out positions | Positions | Only attack won | Only switch won | Same winner | Attack win-rate advantage (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule recommended attack | 23 | 6 | 6 | 34 | 0.0 points (−12.9 to +11.9) |
| Rule recommended switch | 72 | 20 | 11 | 113 | +6.3 points (−3.3 to +16.7) |

The difference between those two advantages was **−6.3 points** (−23.3 to +10.2). Following the rule across the entire held-out set gained **0.0 points** over always taking the original switch (−3.2 to +2.7).

## Other pre-choice tests

| Selector | Evaluation | Flagged | Attack advantage in flagged positions | Attack advantage in unflagged positions | Policy gain over always switching (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: |
| Regularized model combining 13 signals | 95 held-out positions | 25 | −14.0 points | +11.4 points | −3.7 points (−7.4 to −1.0) |
| Frozen F54 damage and recovery forecast | All 193 positions, unseen by F54 | 42 | −3.6 points | +0.7 points | −0.8 points (−2.9 to +1.3) |

The combined model selected worse attacks on these teams. Its flagged-minus-unflagged difference was −25.4 points (−42.9 to −11.2). Reversing it after seeing this result would create a new rule requiring fresh validation. The 95% intervals are pointwise and resample whole team pairs; only the simple threshold comparison was primary.

These are effects of changing **one decision** at positions reached by the F55 attack policy against this local opponent. They do not measure the win rate of deploying a new selector throughout a full battle. The separate full-game F55 result was 121 wins and 135 losses for the blanket attack rule.

[Fixed replay and analysis plan](../artifacts/runs/f56-close-attack-forks-v1/plan.json) · [Position-level results and intervals](../artifacts/runs/f56-close-attack-forks-v1/analysis.json) · [Independent replay check](../artifacts/runs/f56-close-attack-forks-v1/replay.json) · [Original F55 tournament](F55_CLOSE_ATTACK.md)
