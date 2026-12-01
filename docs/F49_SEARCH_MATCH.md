# F49 · Two-searcher scorecard

Search-only Maxcalibur won **70 of 128 games (54.7%)** against the original pinned Foul Play adapter in local Gen 9 Random Battles. Both players controlled both teams in each of 64 fresh development matchups. Every game ended naturally. The approximate 95% interval across team pairs was **48.4%–60.9%**, consistent with even play.

| Measure | Search-only Maxcalibur | Pinned Foul Play |
| --- | ---: | ---: |
| Wins | 70 | 58 |
| Wins from seat one | 34 | 28 |
| Wins from seat two | 36 | 30 |
| Decisions | 4,685 | 4,732 |
| Mean response time per active decision | 285.0 ms | 285.6 ms |

Maxcalibur swept 12 team pairs, split 46 and lost both games on six. The match took 46 minutes 16 seconds on one local machine and used $0 in paid compute.

Both players used the pinned Foul Play engine, local set priors, one search thread and the 100 ms search setting, amounting to 200 ms of configured search across sampled worlds on each searched decision. They ran sequentially in separate processes and received only their own player protocol. Maxcalibur used the F41 legality-aware adapter with accepted-action feedback and its Revival Blessing rule. Maxcalibur skipped search on 108 decisions. Timings include decision-call overhead. No neural checkpoint participated. The result supports a competitive assembled bot at this budget. Public ladder strength, a consistent advantage, and a learned contribution remain open.

On **1,055 of 4,577** Maxcalibur searches, more than one legal candidate survived the native selection threshold. These are concrete opportunities for a neural tie-breaker. A matched switch-on/switch-off comparison on fresh team pairs can measure its contribution while keeping search and legal-action handling identical.

The checker recomputed all terminal outcomes, both seats, source game-log hashes, per-side protocol ownership, decision timings and paired bootstrap bounds from the saved records. [Run report](../artifacts/runs/f49-search-match-v1/report.json) · [Schedule and settings](../artifacts/runs/f49-search-match-v1/plan.json) · [Match runner](../scripts/run-search-match.py) · [Checker](../scripts/check-search-match.py)
