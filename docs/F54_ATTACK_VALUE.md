# F54 · Can Maxcalibur tell when staying in is worth the attack?

**The bot could distinguish harder hits from softer ones. It could not reliably tell which attacks were worth giving up a switch, and it did not beat search alone.** In 256 fresh Gen 9 Random Battles, the attack-value bot won 121 and lost 135 (47.3%, approximate team-pair 95% interval 42.6%–51.6%). The bots traded seats on each of 128 fresh team pairs. The candidate swept 14, split 93 and lost both games on 21. All games ended naturally.

## The decision test

Search preferred a switch but shortlisted a direct damaging attack in 190 positions. Using only pre-choice player information, the model overrode search 31 times in 28 games. We replayed every override and a fixed hash sample of 48 of the 159 declined attacks. At each position the two actions faced the same recorded opposing choice. Both branches continued under ordinary search with matched starting mechanics seeds, twice per position.

| Fresh positions | Predicted attack advantage | Attack alone won | Switch alone won | Same winner | Measured attack advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 where the model chose to attack | +6.7 points | 9 | 3 | 50 | +9.7 points (95% interval −1.7 to +21.0) |
| 48 where it chose to switch | −7.1 points | 17 | 8 | 71 | +9.4 points (−1.1 to +19.8) |

The **difference between those measured advantages was just +0.3 percentage points**, with a 95% interval of −15.3 to +16.4. The replays provide no convincing evidence that the model selected the more valuable attacks. Their positive estimates in both groups do warrant a simpler comparison. A rule that takes the highest-ranked direct attack whenever search considers it close to the switch would test whether the shortlist already carries most of the signal.

## Damage and recovery

The model forecast direct HP loss in the first exchange. In the 19 sampled positions where it predicted at least 25% of the opponent’s maximum HP, the attack dealt **35.9%** on average. In the other 60 positions, it dealt **17.6%**. Weighting the two sampling groups back to their live frequencies, mean absolute error was **15.7 HP percentage points**, compared with 18.0 for the historical mean and 16.7 for the uncalibrated damage heuristic. The improvement over the historical mean was 2.3 points (95% interval 0.9–3.6). Individual damage predictions still carried substantial uncertainty.

The opponent chose recovery in 11 sampled positions, giving 22 paired replays. Recovery resolved on both branches in 19, on neither branch in two, and **only on the switch branch in one**. In that last replay, Hydreigon’s Dark Pulse flinched Blissey out of Soft-Boiled. Attacking won and switching lost. In the repeat, Dark Pulse dealt the same 17% damage, Blissey healed, and both continuations lost. Across the 19 pairs where both recovery choices resolved, the opponent still ended the first exchange an average of **26.6 percentage points lower in HP** after the attack. Chipping through healing was common here. Preventing the heal outright was rare.

## Setup and limits

The model learned from 130 historical switch-preferred positions with paired terminal outcomes (81 F52 positions and 49 F53 overrides). It used a public damage approximation calibrated to observed direct hits, the specific switch-in’s prospects relative to staying, HP, search weights, the F53 setup forecast and a recovery forecast fitted on 15,370 historical pre-choice observations. Damage predictions used to train the value model were generated out of fold by historical team family. Recovery denial entered as a proxy combining pressure on remaining HP and predicted recovery probability. Its scarcity limits what can be learned about denial itself.

Before the live match we froze the model, the two-point predicted terminal-gain threshold and the replay sampling rule. Both sides used the F51 highest-search-mass policy, the same one-thread 100 ms search setting and the same legal-action handling. Only the candidate could replace the switch with the highest-ranked retained direct attack. The measurement compares this rule on fresh development teams against this search opponent. Each branch uses the original mechanics RNG or a fresh paired seed. Native search also has unseeded randomness. Intervals resample original team pairs, preserving paired positions and repeats.

All 256 recorded matches and all 316 branch continuations independently reproduced their outcomes in local Showdown. The match took **17 minutes 35 seconds** and the counterfactual experiment took **9 minutes 40 seconds**. Paid spend was **$0**. Keep search alone as the working default.

[Fixed plan](../artifacts/runs/f54-attack-value-v1/plan.json) · [Frozen model](../artifacts/runs/f54-attack-value-v1/model.json) · [Match verification](../artifacts/runs/f54-attack-value-v1/verification.json) · [Position-level replay results](../artifacts/runs/f54-attack-value-v1/forks/analysis.json) · [Branch verification](../artifacts/runs/f54-attack-value-v1/fork-replay.json)
