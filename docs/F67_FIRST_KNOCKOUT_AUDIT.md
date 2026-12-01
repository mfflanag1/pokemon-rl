# Where the equal-budget Foul Play result changed

Maxcalibur came out ahead on the first turn with a faint in **126 of 256 games on each panel**. What changed was how often it won from there, especially after falling behind.

| Maxcalibur after the first turn with a faint | Original F64 wins / finished | Fresh F66 wins / finished |
| --- | ---: | ---: |
| Ahead | 82/126 (65.1%) | 75/125 (60.0%) |
| Behind | 61/123 (49.6%) | 45/121 (37.2%) |
| Even trade | 5/7 | 3/9 |

The one interrupted F66 game was an early lead. It is included in the 126 leads and excluded from the conversion denominator. “Ahead” means the opponent had more Pokémon faint on the first turn with any faint. Both players’ public faint messages agreed in all 512 replays. Grouping by turn keeps a same-turn trade together, regardless of the order in which Showdown announced the faints.

Comebacks declined in both seats. In seat one, Maxcalibur went from 28/60 to 25/62 after falling behind (46.7% to 40.3%). In seat two it went from 33/63 to 20/59 (52.4% to 33.9%). Lead conversion followed a different pattern: it improved in seat one (39/65 to 40/61) and declined in seat two (43/61 to 35/64).

The win rate across finished games fell 9.58 percentage points. A symmetric decomposition assigns +0.03 points to the changing frequencies of leads, deficits and trades and −9.61 points to changing win rates within those categories. This describes where the results differed. The same bot played both panels, and two one-Pokémon deficits can leave very different teams, HP totals and matchups.

For a follow-up, the replay index identifies all **244 games** where Maxcalibur first fell behind, including the 106 it ultimately won. The first actionable decision after that deficit is a useful point to compare ordinary play with a single deeper search under matched continuations. Using wins and losses avoids selecting positions by their eventual result.

[Game-level replay index](../artifacts/reviews/f67-first-knockout-v1/games.json) · [Counts by panel and seat](../artifacts/reviews/f67-first-knockout-v1/summary.json) · [Equal-budget confirmation](F66_EQUAL_BUDGET_CONFIRMATION.md)
