# F52 · When is staying in worth it?

Across all 134 F51 switch-versus-move disagreements, staying won **99/268** continuations and switching won **107/268**. Staying changed a loss into a win in 36 paired replays. Switching did so in 44. The other 188 pairs had the same winner. The estimated stay-minus-switch difference was **−3.0 percentage points**, with a team-pair bootstrap 95% interval of **−8.8 to +2.9**. Keep the search default. These replays suggest looking at what a switch lets the opponent accomplish for free.

## Decisions that changed both repeats

Three positions produced two wins after staying and two losses after switching. In all three the opponent spent the turn on a non-damaging move. The HP changes here come from the replay with the original mechanics seed.

| Position | What staying bought |
| --- | --- |
| Golduck vs. Sawsbuck, turn 11 | Sawsbuck used Swords Dance in both branches. Hydro Pump left it at 62% after boosting. Switching to Cyclizar let it boost at full HP. |
| Inteleon vs. Florges, turn 13 | Scald brought Florges from 54% to 18% before it used Wish. It ended the turn at 24% with Leftovers. After a switch to Bellossom, it ended at 60% with the same Wish pending. |
| Ursaring vs. Hippowdon, turn 2 | Hippowdon set Stealth Rock either way. Earthquake brought it from 70% to 48%. Switching to Magearna conceded the turn without dealing damage. |

Five positions went the other way on both repeats. For example, Revavroom was at 9% and used High Horsepower against Klefki. In the original-seed replay, staying to set Spikes cost Klefki, and Revavroom fainted to its own Life Orb recoil anyway. Switching to Sceptile absorbed the hit, preserved Klefki and still removed Revavroom. Switching won both repeats. The low-HP opponent alone was a poor reason to stay.

## How far the pattern travels

The final three columns count matched replays, two per position. “Stay only” means the bot won after staying and lost after switching. Rows overlap.

| Condition | Positions | Stay only | Switch only | Same winner |
| --- | ---: | ---: | ---: | ---: |
| All disagreements | 134 | 36 | 44 | 188 |
| Neural policy recommended staying | 102 | 28 | 30 | 146 |
| Neural policy recommended switching | 32 | 8 | 14 | 42 |
| Own active at or below one-third HP | 29 | 7 | 4 | 47 |
| Opposing active at or below one-third HP | 24 | 3 | 10 | 35 |
| Staying used a direct damaging move | 95 | 25 | 32 | 133 |
| Staying used a status move | 37 | 11 | 11 | 52 |
| Staying used U-turn | 2 | 0 | 1 | 3 |

An exploratory breakdown of the 95 direct-damage positions puts the examples in context. When the opponent actually chose a status move, attacking in place won exclusively 10 times and switching won exclusively nine times (26 positions, 33 unchanged). When the opponent chose a damaging move, those counts were 12 and 22 (64 positions, 94 unchanged). The remaining five positions involved an opposing switch. We examined this split after seeing the three examples. The opposing choice was known to the replay analyst and hidden from the player at decision time. A live policy would have to predict it from public information.

## What was replayed

All 134 forks came from 85 F51 games spanning 57 original team pairs. Every branch reproduced the accepted game prefix and both player-specific protocol streams up to the decision, ignoring wall-clock timestamp lines. The alternative was the specific switch or move that the two original rankings disagreed about. Both branches faced the same recorded opposing action. Both players then used the F51 highest-search-mass policy with its original 100 ms setting and seat-specific observation histories.

Each position used the original mechanics RNG state once and a second fixed mechanics seed once. Paired branches shared the starting RNG state and Python search seeds. Divergent actions can consume random draws differently. The native Rust search also uses unseeded randomness and a wall-clock budget. Two repeats provide examples and a paired estimate across this panel, with limited precision for an individual position. The two repeats separately favored switching by 3.7 and 2.2 points.

All **536** continuations ended naturally. A separate Showdown pass replayed every saved action and verified the fork actions, matching starting RNG, immediate events and terminal rewards. The local batch took **30 minutes** and used **$0 in paid compute**. Intervals resample original team pairs and preserve both repeats and all positions from each sampled pair. Subgroup intervals are exploratory and unadjusted.

[Position-level outcomes and immediate battle logs](../artifacts/runs/f52-switch-forks-v1/analysis.json) · [Exploratory opponent-move breakdown](../artifacts/runs/f52-switch-forks-v1/opponent-move-analysis.json) · [Matched replay plan](../artifacts/runs/f52-switch-forks-v1/plan.json) · [Replay verification](../artifacts/runs/f52-switch-forks-v1/verification.json) · [F51 scorecard](F51_SEARCH_RANKING_MATCH.md)
