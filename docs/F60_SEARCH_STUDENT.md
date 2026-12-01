# F60 · How much of the longer-search edge can a small student keep?

**The student kept normal decision speed and showed no positive share of the teacher’s edge.** Against the current 1× bot, the student scored 47.1–47.3%. The 4× teacher scored 57.0% against that same opponent on the same 256 fresh team pairs, with seats swapped in both matches.

| Against current search | Wins | Losses | Unresolved | Scheduled win rate (team-paired 95% interval) | Mean active decision |
| --- | ---: | ---: | ---: | --- | ---: |
| Student at 1× search | 241 | 270 | 1 | 47.07–47.27% (43.36–50.98%) | 358 ms |
| Teacher at 4× search | 292 | 220 | 0 | 57.03% (53.13–60.94%) | 992 ms |

The current bot averaged 355 ms in both matches. Student decisions took 2.94 ms longer on average (+0.83%), including inference and the bot request/response. The student's median was 358 ms and its 95th percentile was 426 ms.

## Retained edge

We defined an edge as the score against current search minus 50%. This panel measured a teacher edge of +7.03 percentage points and a student edge between −2.93 and −2.73 points. Dividing gives a signed retention estimate between −42% and −39%. A negative estimate means the student finished below even as the teacher finished above it. The approximate paired 95% Fieller interval for retention spans −135% to +15%, including the uncertainty from the unfinished game.

On the shared pairs the student trailed the teacher by 9.77–9.96 points, with a paired 95% interval for student minus teacher of −15.43 to −4.30. These are differences in scores against a common opponent. Both matches used the same 256 team pairs, both seats and matched starting mechanics. None of the 512 team keys appeared in the teacher training or validation panels. Native search retains stochastic variation.

## The student

We used 1,024 previously played F58/F59 games. At up to 12 deterministically sampled searched requests per game, we reconstructed the teacher seat’s view and generated a new ordinary-budget search. Its sampled-world visit shares, scores, disagreement between worlds and action descriptors supplied the student inputs. The training targets combined the 4× teacher's legal search visit distribution (65%) and its top action (35%). The opposing player's hidden information and the observed game result were excluded from the inputs and targets.

The student was a 1,296-parameter neural network with one shared 24-unit hidden layer. It learned an adjustment to the log visit share of each legal candidate returned by 1× search. We fit on 9,834 examples from 410 team pairs and selected epoch 17 by validation loss on 2,446 examples from 102 other pairs. On validation, cross-entropy improved from 1.206 to 1.172, while top-action agreement was 75.0% for the student and 75.3% for ordinary search. In the live match it changed 690 choices across 362 games.

## Verification and interruption

A local extractor initially passed a keyword-only argument positionally. It stopped before producing any examples. We retained the error logs, corrected the call and then collected the complete dataset. The match later paused when the current bot's native damage inference raised `Invalid PokemonMoveIndex: 4` on turn 39 in the student match for team pair 179, with the student in seat one. The original unfinished game was preserved and counted at both score extremes. The same frozen bots finished the unplayed schedule. All 1,023 terminal outcomes reproduced in independent local Showdown replays. The checker also verified the interrupted game up to its last recorded frame, legal choices, student scores and search budgets.

Elapsed local match time was 83 minutes 6 seconds including interruption handling. Data collection took 10 minutes 58 seconds and the fit took about 3 seconds. Paid spend was $0. Keep ordinary search as the fast playing bot. The teacher remains stronger on this opponent; this student did not establish a playing-strength gain from distillation.

[Training metrics](../artifacts/runs/f60-search-student-v1/training.json) · [Frozen student](../artifacts/runs/f60-search-student-v1/model.json) · [Fixed evaluation plan](../artifacts/runs/f60-search-student-v1/plan.json) · [Verified match scores and timing](../artifacts/runs/f60-search-student-v1/verification.json) · [Paired edge-retention estimates](../artifacts/runs/f60-search-student-v1/retention.json) · [Interrupted game record](../artifacts/runs/f60-search-student-v1/student/179-p1/result.json)
