# F53 · Can Maxcalibur predict a free setup or recovery turn?

**Yes, against the local top-search-mass opponent. Acting on the forecast with this attack override did not beat search alone.** The predictor recognized 22 of 31 target moves on eligible turns. The bot using it won 116 of 256 games (45.3%). The approximate 95% interval across 128 fresh team pairs was 41.0%–50.0%. All games ended naturally and their action records reproduced their outcomes in a separate local Showdown replay.

## What the predictor knew

A regularized logistic model used the acting player's current observation: the active species, visible HP and boosts, revealed opposing moves, items and abilities, own options, field conditions and turn number. Public Gen 9 random-battle set frequencies estimated whether the opposing species could carry each move class, conditioning on moves already shown. It saw the opponent's chosen action only as a historical training label or, on fresh games, when scoring the recorded forecast.

The target was a declared list of non-damaging stat boosts, field setup (including hazards and screens), or recovery (including Wish). Other status moves such as Protect and Toxic were outside the target. A prediction concerns the opponent's simultaneous choice. Successful execution and whether attacking improves the eventual outcome are separate measurements.

The model was fitted on 5,748 decisions across 96 F50/F51 team pairs. A separate 32 pairs supplied 1,855 calibration decisions, including 50 eligible switch opportunities. Before any fresh play, the alert threshold was fixed at 22.55%, the upper quartile of those eligible forecasts. On a forecast above or equal to the threshold, if search ranked a switch first and retained a direct damaging move among its close choices, the bot selected the highest-search-mass qualifying attack. Pivot moves were excluded. All other choices followed the same search rule as the control. Both sides ran the same Foul Play engine with the 100 ms search setting.

## Forecast results

| Fresh panel | All scored decisions | Eligible switch decisions |
| --- | ---: | ---: |
| Decisions | 7,767 | 178 |
| Opponent chose a target move | 1,443 (18.6%) | 31 (17.4%) |
| Alerts that correctly predicted the target | 787/1,852 (42.5%) | 22/49 (44.9%) |
| Targets captured | 54.5% | 71.0% |
| Brier score, full predictor (lower is better) | 0.1294 | 0.1184 |
| Brier score, public set availability alone | 0.1351 | 0.1291 |
| Brier score, constant training prevalence | 0.1513 | 0.1439 |
| AUROC, full predictor | 0.777 | 0.834 |

On eligible turns below the threshold the target occurred 9/129 times (7.0%). The 22 correct alerts included 13 stat boosts, eight recovery choices and one field setup. The public resolution check counted 20 of those 22 as taking effect. For Wish that check counts placement, before subsequent healing. Across all forecasts the full model assigned 15.5% probability on average while 18.6% of moves were targets, so its probabilities ran low on this panel.

Across all decisions the predictor improved Brier score over the public-set-only baseline by 0.0057 (team-pair bootstrap 95% interval 0.0017–0.0096). On the smaller eligible subset the estimate also favored the full predictor, with an interval crossing zero. This tests recurring local opponent behavior on fresh development teams. Transfer to human players or other bots is open.

## Battle outcomes and matched replays

The candidate changed 49 decisions in 42 games. It swept 12 team pairs, split 92 and lost both games on 24. Because unseeded native search can vary even with the same budget, the full-match deficit cannot be attributed to those 49 decisions individually.

Every override was tested twice from its original position, playing both the selected attack and search's preferred switch. The opposing action, initial game state, and starting mechanics seed matched within each pair. Both players followed ordinary highest-mass search for the continuation. One repeat used the original mechanics RNG and one used a fresh fixed seed. Native search retains wall-time and unseeded randomness.

| Opponent's actual choice | Positions | Attack alone won | Switch alone won | Same winner | Attack minus switch, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All overrides | 49 | 11 | 13 | 74 | −2.0 (−15.0 to +9.8) |
| Setup or recovery as forecast | 22 | 8 | 5 | 31 | +6.8 (−11.9 to +26.2) |
| Other choice | 27 | 3 | 8 | 43 | −9.3 (−22.2 to +3.7) |

All 196 branch continuations ended naturally. These intervals resample original team pairs and keep both repeats for a position together. The correct-forecast subset hints that attacking can exploit some free turns, but most matched pairs still ended with the same winner.

**Decision.** Keep highest-mass search as the playing default. Retain the forecast as a diagnostic. A useful candidate for a later test would estimate how much the available attack actually gains over the switch even when the opponent sets up. The present evidence does not justify paid scaling.

The fresh match took 19 minutes 37 seconds on local CPU. The branch experiment took another 6 minutes 43 seconds. Paid compute cost was $0.

[Fixed match plan](../artifacts/runs/f53-free-turn-v1/plan.json) · [Frozen predictor and move classes](../artifacts/runs/f53-free-turn-v1/model.json) · [Verified forecast and battle metrics](../artifacts/runs/f53-free-turn-v1/verification.json) · [Showdown replay check](../artifacts/runs/f53-free-turn-v1/replay-check.json) · [All 49 paired positions](../artifacts/runs/f53-free-turn-v1/overrides/analysis.json)
