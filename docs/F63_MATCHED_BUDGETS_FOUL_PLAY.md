# What doubling Maxcalibur’s search bought against Foul Play

**Doubling search gained about 8 percentage points against pinned Foul Play on the same teams.** The new 1× run finished 127–129. The earlier 2× run finished 147–108 with one unresolved game. On the full 256-game schedule, the gain was **7.8–8.2 percentage points**, with a team-paired 95% bootstrap interval of **+0.8 to +14.8 points**.

| Maxcalibur | First seat W–L | Second seat W–L | Win rate on the schedule | Mean active decision |
| --- | --- | --- | --- | --- |
| 1× | 64–64 | 63–65 | 49.6% | 338 ms |
| 2× | 78–50 | 69–58, one unresolved | 57.4–57.8% | 552 ms |

On the 255 team-and-seat matchups with two finished games, Maxcalibur won 57 at 2× that it lost at 1×, and lost 37 at 2× that it won at 1×. The other 161 had the same winner. Foul Play’s division-by-zero interruption in the remaining 2× game accounts for the range in the point estimate.

Both budgets used the same highest-ranked legal action rule, pinned opponent, 128 team pairs, mechanics seeds and per-seat search seeds. Native search uses a wall-clock budget and internal randomness. Both seats and both budgets stayed together in each of 20,000 bootstrap samples. These are the original F62 development matchups, so the estimate measures the budget change against this opponent on that panel.

Doubling configured search from 200 to 400 ms added 214 ms (63%) to the mean active decision. Foul Play averaged 340 ms in the 1× run and 339 ms in the 2× run. The 1× arm took 13 minutes 55 seconds on local CPU with eight games in parallel. Paid spend was $0.

[Matched schedule](../artifacts/runs/f63-matched-1x-foul-play-v1/plan.json) · [Paired comparison](../artifacts/runs/f63-matched-1x-foul-play-v1/report.json) · [1× replay verification](../artifacts/runs/f63-matched-1x-foul-play-v1/verification.json) · [2× scorecard and replay](F62_FIXED_2X_FOUL_PLAY.md)
