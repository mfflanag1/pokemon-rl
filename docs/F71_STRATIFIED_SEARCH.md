# Can better coverage of hidden Pokémon sets beat Foul Play at equal search time?

Keep the current fixed 2× Maxcalibur. The challenger won 276 of 511 completed games against pinned Foul Play (54.0%). It broke 50% on both development panels, but won only five more games overall than the incumbent on the same schedules. The pooled interval for the gain spans −4.7 to +6.6 percentage points. Its mean decision also took 78 ms longer.

| Development panel | Incumbent W–L | Challenger W–L | Challenger win rate on full schedule | Paired gain in percentage points |
| --- | ---: | ---: | ---: | ---: |
| F64 | 148–108 | 139–117 | 54.3% | −3.5 |
| F66 | 123–132 | 137–118 | 53.5–53.9% | +5.1 to +5.9 |
| Combined | 271–240 | 276–235 | 53.9–54.1% | +0.8 to +1.2 |

Each panel contained 128 Gen 9 Random Battle team pairs. Maxcalibur played both seats against the pinned original Foul Play. The challenger reused the incumbents’ team pairs, mechanics seeds and search seed assignments to make the comparison sensitive to the policy change. The incumbent results were previously recorded. These were two known development panels. The predeclared rule required an improvement on each, plus pooled lower 95% bounds above zero for the gain and above 50% for the win rate. The challenger missed all three conditions and did not advance to fresh teams.

The pooled 95% interval for the challenger's score was 49.8–58.2%. The incumbent's previously measured interval was 49.0–56.8%. For the paired gain, 20,000 bootstrap draws resampled whole team pairs within each panel, keeping both seats and both variants together. The bounds allow either result in each interrupted game. Each variant had one interruption on F66. In the new match, Foul Play returned an illegal action on turn 8 of pair 93 with Maxcalibur in seat one. No games reached the administrative turn limit. Independent Showdown replays reproduced the recorded outcomes and the interrupted prefix across all 512 new games.

## What the challenger changed

Maxcalibur normally builds two or four plausible versions of the opposing team per decision. Its independent draws can repeat the active Pokémon’s set. The challenger sorted the compatible sets and spread its draws across equal slices of their cumulative probability using a shared random offset. Shuffling the assignments preserved the original probability of each set in each simulated world. Frequently used sets could still appear more than once. The challenger used the original bench generator and chose the legal action with the largest aggregate share of search visits.

A separate audit on 256 opening leads calculated the exact chance that four draws covered the actual hidden set, given only the opposing species and level. Coverage rose from 53.8% to 66.5%. Averaged over the true moves of each lead, individual move coverage rose from 95.2% to 97.2%. The hidden sets supplied the answer key for the audit only. In the actual match, the challenger sampled multiple distinct sets on 13,211 of 14,127 searched decisions where multiple sets were compatible (93.5%). Covering more possibilities did not establish a win-rate gain.

Both sides used one search thread and 400 ms of configured native search per searched decision. Mean active-decision latency including forced actions was 615 ms for the challenger, 537 ms for Foul Play in the same match and 537 ms for the incumbent in its recorded matches. Eight games ran concurrently. The new match took 44 minutes 21 seconds on local CPU. The discarded engineering game and the separate lead audit contributed no match scores. Paid spend was $0.

## Next experiment

Profile the incumbent’s native tree search on a fixed set of opening, middle and late positions. Record tree visits per millisecond and end-to-end decision latency separately. A previous fresh comparison found that fourfold search time beat normal search in 54.95% of games, making search efficiency a candidate for improvement. It does not establish that a smaller throughput gain will transfer. Use the profile to choose one native bottleneck. Test any faster build on identical positions and then against pinned Foul Play and the incumbent on fresh seat-swapped teams. Keep the same one-thread, 400 ms native budget, and use the incumbent's measured latency as a guardrail.

[Fixed plan](../artifacts/runs/f71-stratified-search-v1/plan.json) · [Matched results and timings](../artifacts/runs/f71-stratified-search-v1/summary.json) · [F64 replay](../artifacts/runs/f71-stratified-search-v1/f64-equal-2x-foul-play-v1/verification.json) · [F66 replay](../artifacts/runs/f71-stratified-search-v1/f66-confirm-equal-2x-foul-play-v1/verification.json) · [Opening-set coverage](../artifacts/reviews/f71-set-coverage-v1/report.json) · [Incumbent confirmation](F66_EQUAL_BUDGET_CONFIRMATION.md) · [Longer-search confirmation](F59_SEARCH_BUDGET_CONFIRMATION.md)
