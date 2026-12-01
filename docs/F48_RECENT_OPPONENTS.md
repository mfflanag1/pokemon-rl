# F48 · Recent opponents in local self-play

The question is whether reallocating half the selected training rows to games against earlier versions of the learner improves performance against Foul Play. The reference is the same amount of additional PPO training with the original opponent mix. Both arms continue each of the three F41 unassisted checkpoints (7103, 8209 and 9311), including optimizer state. The prior Foul Play result of 11 wins in 192 games describes those starting policies. The head-to-head comparison of the two new arms uses fresh games. [Incumbent results](../artifacts/reviews/f41-control-foul-play-local-v1/RESULTS.md)

| Selected rows per cohort | Control | Challenger |
| --- | ---: | ---: |
| Current self-play | 256 | 256 |
| Frozen same-seed F32 | 256 | 256 |
| Tactical opponent | 512 | 0 |
| Frozen versions of the current learner | 0 | 512 |

Each seed and arm receives 256 new cohorts, 262,144 selected rows, two presentations per row and 2,048 optimizer steps. The challenger’s pool starts with the same-seed F41 control. Snapshots from the challenger become available after 64, 128 and 192 new cohorts. Only the learning side contributes rows in that stream. The original architecture, PPO update, game rules and information available to each player carry forward. The experiment uses the local CPU.

## Evaluation and decision

Both final arms use F42 greedy selection against the original pinned Foul Play opponent and against baseline-v1. All six checkpoints play the same 32 fresh Foul Play team matchups in both seats (384 games). Baseline-v1 uses 256 other fresh matchups in both seats (3,072 games). Team pairs are the resampling unit, and the shared pair is kept together across arms and seeds.

Before observing any continuation results, we interpret “roughly five percentage points” as a pooled challenger advantage of at least 5.0 points against Foul Play, with a positive difference on at least two of the three seeds. We interpret “holds up against baseline-v1” as a pooled decline of at most 5.0 points, and will report each seed separately. For an unresolved outcome, the conservative comparison assigns the challenger its lowest possible score and the control its highest. The intervals describe sampling uncertainty. Passing the point criteria warrants a fresh confirmation before scaling. Paid compute is outside this run.

## Outcome

The challenger missed the five-point Foul Play threshold. It scored 11 wins and 181 losses in 192 scheduled games. The control scored 7 wins and 183 losses, with two unresolved. Assigning those two games either result puts the pooled gain between 1.04 and 2.08 percentage points. The approximate team-paired 95% interval spans −2.60 to +5.21 points. Two seeds improved on the scheduled panel. Baseline-v1 changed by +0.46 points (857 versus 850 wins out of 1,536 per arm).

Both unresolved games occurred in the 9311 control. In one, Foul Play selected an illegal Revival Blessing target on turn 38. In the other, it selected a Tera action on turn 9 when the authoritative mask permitted only the ordinary move. Both raw records are retained. All six training runs finished their equal budgets, and all 48 sampled snapshot decisions reproduced. Training and both evaluation stages took about 2 hours 17 minutes on local CPU, with $0 paid compute. [Verified results](../artifacts/reviews/f48-recent-opponents/RESULTS.md) · [Revival turn](../artifacts/runs/f48-recent-opponents-evaluation-v1/foul-play/9311/control/004-p1/result.json) · [Tera turn](../artifacts/runs/f48-recent-opponents-evaluation-v1/foul-play/9311/control/023-p1/result.json)

A follow-up count from the public battle logs identifies a set of losses worth inspecting. In 63 challenger games, only Foul Play lost a Pokémon on the first turn with a faint. Maxcalibur still lost 55 of those games and won 8. The control lost 56 of its 59 analogous games. Losing a Pokémon first can be a deliberate sacrifice, and this statistic alone does not establish that either side had a strategically winning position. The next diagnostic can use those saved turns to compare switch, attack and Tera choices after the first knockout. [Public-log counts](../artifacts/reviews/f48-recent-opponents-diagnostics/first_faints.json)
