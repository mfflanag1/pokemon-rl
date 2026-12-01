# F61 · Adaptive search versus a fixed 2× budget

Adaptive search beat the current 1× bot **280–232 (54.69%)**. Fixed 2× beat the same opponent **267–245 (52.15%)**. Adaptive gained **2.54 percentage points** over fixed 2× in their scores against 1×. The 95% paired interval for that difference was **−2.54 to +7.42 points**. The panel supports an adaptive advantage over 1× but leaves the comparison with fixed 2× open.

| Challenger against 1× | Win rate (95% interval) | Mean active decision | Median | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 54.69% (50.78–58.59%) | 649 ms | 400 ms | 1,525 ms |
| Fixed 2× | 52.15% (48.24–56.25%) | 603 ms | 595 ms | 728 ms |

The current bot averaged 388 ms in each match. Adaptive used 46 ms more per decision on average than fixed 2× (+7.6%). Its median was 195 ms faster, but its 95th percentile was 797 ms slower. Fixed 2× remains the simpler choice at this budget if consistent response time matters.

## What was tested

Each challenger played both seats against current search on the same 256 fresh Gen 9 Random Battle development team pairs. The schedule excluded previous panels. Both games of a pair used the same ordered teams and mechanics seed; candidate and opponent saw only their own player protocol. All policies took the legal move with the largest search weight. Active-decision latency includes the full choice request and response. Eight local games ran concurrently, with one search thread per bot.

Adaptive began with the ordinary search. If the runner-up distinct legal action had at least 0.728013919771467 times the leading action's search weight, the bot ran a fresh 4× search from the same decision and submitted its choice. The trigger came from the F60 training split before the match. A triggered decision cost 200 ms plus 800 ms of configured search across sampled worlds. Fixed 2× used 400 ms on every searched decision.

The trigger fired on 4,431 of 17,541 searched decisions (25.26%). The second search changed 2,035 choices (45.93% of triggers) across 492 games. The resulting mean configured budget per searched decision was **402.1 ms** for adaptive and **400.0 ms** for fixed. The measured latency includes running the second search from scratch.

The primary contrast was the difference between the challengers' scores against the common opponent. Both seats and both challengers stayed together in each of 20,000 bootstrap resamples of whole team pairs. All 1,024 games reached terminal outcomes. Independent local Showdown replays verified outcomes, source game logs, legal rankings, trigger decisions and search budgets. Match wall time was 80 minutes 14 seconds. Paid spend was $0.

[Fixed schedule and comparison](../artifacts/runs/f61-adaptive-budget-v1/plan.json) · [Game outcomes](../artifacts/runs/f61-adaptive-budget-v1/report.json) · [Verified scores, timings and paired contrast](../artifacts/runs/f61-adaptive-budget-v1/verification.json)
