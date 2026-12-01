# F50 · Does the learned policy improve Foul Play search?

The hybrid won 72 of 128 local Gen 9 Random Battles against the same search bot with neural tie-breaking switched off. Its 56.25% win rate had an approximate 95% team-pair bootstrap interval of 49.22% to 63.28%. This is a promising result for the hybrid. Even play remains compatible with these data.

## What played

Both sides used the F49 Maxcalibur search-only configuration, including the F41 legal-root adapter, accepted-action handling, Revival Blessing rule, one search thread and a 100 ms setting (200 ms configured across sampled worlds per searched decision). Each side saw only its own player information. The hybrid used one frozen unassisted F41 checkpoint, selected before play by taking the lowest seed, 7103. The baseline sampled from the surviving native search choices with their existing weights.

When multiple moves reached 75% of the highest legal search mass, the hybrid chose the one with the highest probability under the frozen model. Exact probability ties kept the native draw when possible, then used native mass order. We recorded the native draw before each override so the decision could be checked afterward.

## What happened

| Measure | Hybrid | Search only |
| --- | ---: | ---: |
| Wins from seat one | 39/64 | 31/64 |
| Wins from seat two | 33/64 | 25/64 |
| Total wins | 72/128 | 56/128 |
| Active decisions | 4,304 | 4,326 |
| Mean decision time | 298.3 ms | 296.4 ms |

Each bot played both seats on 64 fresh development team pairs with matched mechanics seeds. The hybrid swept 16 pairs, split 40 and lost both games on eight. All games ended naturally. The uncertainty interval resamples whole team pairs. The match took 11 minutes 18 seconds on local CPU with four games running concurrently and cost $0 in paid compute.

Of 4,210 hybrid searches, 946 retained several choices. The learned policy changed the sampled action on 550 of those turns (58.1%), or 12.8% of all hybrid decisions. Among those 946 opportunities, the model chose a move tied for the highest search mass 451 times. The original draw did so 424 times. Encoding and inference together took 4.86 seconds, averaging 1.15 ms over 4,210 calls. The observed difference in total mean response time was 1.95 ms and includes variable search time.

A separate checker recomputed all 128 outcomes and the paired interval, checked seat ownership and accepted actions, and reproduced every logged neural probability vector from the saved player observation and frozen checkpoint.

## Decision

Keep search-only as the reference and retain the hybrid as a challenger. Test whether the model’s *ranking* adds value by playing it against a bot that deterministically picks the highest-mass legal search move. Use fresh seat-swapped teams and the same search budget. This comparison would separate the learned ranking from the benefit of switching away from weighted sampling. F50 measured one checkpoint against one local search opponent. Its win rate belongs to the assembled hybrid, and public ladder strength remains unmeasured.

[Match report](../artifacts/runs/f50-neural-search-tiebreak-v1/report.json) · [Fixed schedule and checkpoint](../artifacts/runs/f50-neural-search-tiebreak-v1/plan.json) · [Checker](../scripts/check-hybrid-search.py) · [Earlier search-only comparison](F49_SEARCH_MATCH.md)
