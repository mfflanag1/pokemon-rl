# F58 · Does four times the search budget improve Maxcalibur?

Longer search won **141 of 256 games (55.1%)** against the current bot. Its observed advantage over even play was **5.1 percentage points**, with a team-paired 95% interval from **−0.4 to +10.5 points**. The direction favors longer search, but the interval includes zero. Against each other the bots' win shares were 55.1% and 44.9%, a 10.2-point gap. Transfer to another opponent requires a separate comparison.

## Match

Both bots ran the same frozen highest-ranked legal search policy on local Gen 9 Random Battles. The longer-search bot played each seat on each of 128 fresh development team pairs. Both games in a pair used the same ordered teams and mechanics seed. The sole policy setting change was from 100 to 400 ms. On every searched decision this gave 200 versus 800 ms of configured search summed across sampled worlds. Each bot used one search thread, with eight games running concurrently.

Longer search won 68/128 times in seat one and 73/128 in seat two. It swept 32 pairs, split 77 and lost both games on 19. All games ended naturally. The win-rate interval resamples whole team pairs 20,000 times. Its lower limit of 49.6% falls below the prespecified 50% superiority threshold.

## Decision latency

| Active decision metric | Current bot | 4× search |
| --- | ---: | ---: |
| Decisions | 9,586 | 9,588 |
| Mean | 388 ms | 1,030 ms |
| Median | 376 ms | 1,031 ms |
| 95th percentile | 513 ms | 1,166 ms |
| Decisions that invoked search | 9,372 | 9,400 |
| Mean among searched decisions | 396 ms | 1,050 ms |

The longer budget added **642 ms per active decision**, or **2.65×** the current latency. On decisions that invoked search it added 654 ms. Timing covers the caller's round trip to the bot, including forced choices in the all-active summary. It excludes waiting for the other seat, startup, simulator steps and feedback. The timing applies to this local machine under the recorded concurrent load.

Separate local Showdown replays reproduced all 256 outcomes. The checker also verified legal choices against the logged rankings, the search budgets, event hashes and the latency summaries. Match wall time was 29 minutes 31 seconds. Paid spend was $0.

[Fixed schedule and settings](../artifacts/runs/f58-search-budget-v1/plan.json) · [Per-game outcomes](../artifacts/runs/f58-search-budget-v1/report.json) · [Verified results and timings](../artifacts/runs/f58-search-budget-v1/verification.json)
