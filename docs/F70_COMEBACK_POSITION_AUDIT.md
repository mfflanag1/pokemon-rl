# Were Maxcalibur’s early deficits harder on the fresh panel?

The six visible position features predicted a **2.4 percentage-point** drop in comeback rate. The observed drop was **12.4 points**. The forecast also struggled to rank individual games on the fresh panel, so it offers little basis for changing how the bot plays from behind.

| First move after the recorded replacement | Original F64 | Fresh F66 |
| --- | ---: | ---: |
| Early deficits | 123 | 121 |
| Eventual wins | 61 (49.6%) | 45 (37.2%) |
| Mean forecast from the F64 model | 49.6% | 47.2% |

On F66, positions the forecast rated easiest produced 12 wins in 30 games (40.0%, versus 62.0% predicted). The hardest produced 17 wins in 49 games (34.7%, versus 35.2% predicted). The model ranked a randomly chosen win above a randomly chosen loss only 52.1% of the time, counting ties as half. Its Brier score, the mean squared probability error, was 0.2543. Always predicting F64’s 49.6% comeback rate scored 0.2490; lower is better.

There was some observable change in difficulty. The opposing active Pokémon averaged 55.9% remaining HP on F66 versus 52.1% on F64. The strongest legal non-Tera damage estimate averaged 84.2% of its remaining HP versus 87.7%, after capping individual estimates at 100%. Those estimates use the project’s damage heuristic. Unrevealed opponent sets and future choices were unavailable.

## Method and limits

The audit replayed each recorded game up to the verified F69 decision, stopping before either player's action on that turn. It joined the final win or loss only after extracting features. The logistic model used six inputs: the balance of visible HP damage across both teams, opposing active HP, the opponent’s largest positive Attack/Special Attack/Speed stage, entry-hazard layer balance, unspent Terastallization balance, and the best legal non-Tera damage estimate as a share of the opponent’s remaining HP. Opposing bench HP used the last observed condition. No hidden team members contributed observed damage. The fit standardized inputs on F64 and used a fixed ridge penalty of 4 on the slopes.

The observed F66 win rate was 10.0 points below its forecast. A team-pair bootstrap interval for observed minus predicted ran from **−22.7 to +2.4 points**. Each of 4,000 draws resampled whole team pairs separately within F64 and F66, refitting on F64 only. F66 labels did not enter the fit, though the overall panel result was already known when the audit was designed. Unmeasured team matchups, later decisions and sampling variation remain possible explanations.

Paid spend was $0. [Position features](../artifacts/reviews/f70-comeback-position-v1/features.json) · [Model, diagnostics and uncertainty](../artifacts/reviews/f70-comeback-position-v1/report.json) · [First-move search experiment](F69_FIRST_MOVE_RECOVERY_SEARCH.md)
