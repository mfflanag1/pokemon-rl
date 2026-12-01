# F59 · Fourfold search budget on 384 fresh team pairs

**The edge held.** The longer-search bot won **422–346 (54.95%)** against the current bot. Its win rate was **4.95 percentage points above even**, with a team-paired 95% interval for the edge of **+1.69 to +8.20 points**. The new panel alone passed the predeclared requirement that the lower confidence limit exceed 50% win rate. The original 128-pair pilot measured 55.08%.

## Match and decision cost

The 768 games used 384 fresh Gen 9 Random Battle development matchups. Each bot played both teams in every matchup with a common mechanics seed across seats. All 768 team keys were distinct and passed the existing schedule exclusions, including the original F58 panel. The same bot implementation, top-ranked legal action selection, one search thread and eight concurrent games were used as in F58. The configured search time across sampled worlds was 200 ms for the current bot and 800 ms for the challenger on every searched request.

The challenger won 214 of 384 games as player one and 208 of 384 as player two. It swept 99 pairs, split 224 and lost both games on 61. All games ended naturally. The 95% interval resampled whole team pairs 20,000 times. The earlier pilot contributed zero games to this estimate.

| Decision metric | Current search | 4× search |
| --- | ---: | ---: |
| Active decisions | 27,381 | 27,301 |
| Mean active latency | 353 ms | 992 ms |
| Median active latency | 354 ms | 1,008 ms |
| 95th percentile active latency | 425 ms | 1,079 ms |
| Mean latency on searched decisions | 363 ms | 1,013 ms |

The average additional latency was **638 ms per active decision (2.81× total latency)** under this local load. This includes the bot request and response, including forced choices, and excludes startup, simulator steps and feedback. Match wall time was **1 hour 18 minutes 58 seconds**. Paid spend was **$0**.

## Teacher decision

The result supports using 4× search as the teacher in a small local distillation comparison. The open question is how many extra battles the student can win at its intended fast decision budget. Evaluate that on fresh full games against a frozen opponent; move agreement alone cannot answer it.

Separate Showdown replays reproduced all 768 outcomes and checked legal choices, rankings, budgets and event hashes.

[Fixed schedule and criterion](../artifacts/runs/f59-search-budget-confirmation-v1/plan.json) · [Full match report](../artifacts/runs/f59-search-budget-confirmation-v1/report.json) · [Verified results and timings](../artifacts/runs/f59-search-budget-confirmation-v1/verification.json) · [Original pilot](F58_SEARCH_BUDGET.md)
