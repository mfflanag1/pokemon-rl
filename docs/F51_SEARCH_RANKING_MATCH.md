# F51 · Can the learned policy rank close search choices better?

The F50 hybrid won **62 of 128 games (48.4%)** against a bot that always took Foul Play search’s highest-ranked legal move. The approximate 95% bootstrap interval was **40.6%–56.3%**, resampling the 64 team pairs. This panel gives us no measured advantage for adding the frozen neural policy. It leaves room for a modest benefit or harm.

| Local Gen 9 Random Battles | Neural ranking | Highest search mass |
| --- | ---: | ---: |
| Total wins | 62 | 66 |
| Wins in the first seat | 30/64 | 32/64 |
| Wins in the second seat | 32/64 | 34/64 |
| Decisions | 4,471 | 4,456 |
| Mean response time | 303.4 ms | 302.8 ms |

Each bot played both teams in every matchup. The hybrid swept 13 pairs, split 36 and lost both games on 15. All 128 games ended naturally. The match took 12 minutes 4 seconds on local CPU with four games in parallel and $0 in paid compute.

## The choice that changed

Both bots used the same Foul Play engine, legal-action handling, one search thread and 100 ms search setting. Search combines the share of visits a move receives across sampled hidden states into a weight, called its search mass. The comparator took the legal choice with the most mass, breaking exact ties in the original search ordering. The hybrid used F50’s frozen unassisted F41 checkpoint (seed 7103) to rank the legal moves with at least 75% of the highest mass. The matchup generator excluded the previous F50 team keys and used the existing development and quarantine checks.

Of 4,354 hybrid searches, 1,037 left multiple candidates. The neural ranking selected a different action from the comparator’s rule **558 times (53.8% of those opportunities)**. On 102 occasions search favored switching and the hybrid used a move, including Terastallization. The reverse happened 32 times. Both counts describe the hybrid’s own positions. Individual action effects would require playing both continuations from the same position.

The checker reproduced the neural probabilities from each saved player observation and verified that the comparator chose the highest-ranked move on all 4,351 of its searches. It also checked submissions, both seats, terminal scores, the paired interval and game-log hashes.

## Decision

Use highest search mass as the working baseline. F50’s hybrid won 72/128 against weighted sampling on a different schedule. F51’s 62/128 against deterministic search gives little reason to spend on scaling this tie-breaker. The two panels do not directly compare deterministic search with weighted sampling. A focused follow-up would replay the switch-versus-attack disagreements, comparing both continuations with matched randomness and equal search budgets.

[Fixed schedule and settings](../artifacts/runs/f51-search-ranking-match-v1/plan.json) · [Game results](../artifacts/runs/f51-search-ranking-match-v1/report.json) · [Verification](../artifacts/runs/f51-search-ranking-match-v1/verification.json) · [F50 scorecard](F50_NEURAL_SEARCH_TIEBREAK.md)
