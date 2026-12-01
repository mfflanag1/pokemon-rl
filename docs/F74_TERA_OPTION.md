# Does keeping Tera available longer beat Foul Play?

The challenger won 135 of 256 games (52.7%) against pinned Foul Play. The current F73 build won 125 of 256 (48.8%) on the same teams and seats. The estimated improvement was 3.9 percentage points, with a team-paired 95% interval from −3.5 to +11.3 points. Keep F73 as the default. F74 missed both predeclared thresholds for advancement.

| Fresh development panel | Wins–losses | Win rate (paired 95% interval) | Wins in P1 / P2 | Mean Maxcalibur decision |
|---|---:|---:|---:|---:|
| Current F73 | 125–131 | 48.8% (43.0–54.7%) | 66 / 59 | 443.8 ms |
| F74 with extra value for unspent Tera | 135–121 | 52.7% (47.3–58.2%) | 72 / 63 | 443.6 ms |

## How the replays motivated the change

In F73's earlier verified panel, Maxcalibur Terastallized by turn five in 40 of its 128 losses and 24 of its 127 wins. The one interrupted game was excluded from that comparison. Getting into trouble early could cause both early Tera and a later loss.

F74 adds 25 evaluation units for a side that still has Tera available and at least four Pokémon alive. Search applies the rule symmetrically to both sides of a simulated position. It can still choose Tera on turn one. The search configuration, policy for selecting the root move and Foul Play opponent were held fixed. An engineering check compared the old and new evaluator on 5,184 constructed variants of 36 positions. An initial fixture needed positive maximum HP for its synthetic surviving Pokémon. The corrected fixture passed. [Replay audit](../artifacts/reviews/f74-replay-policy-v1/tera-audit.json) · [Native change](../artifacts/reviews/f74-replay-policy-v1/early-tera-value.patch)

The incentive changed play. The current bot used Tera by turn five in 70/256 games (27.3%), versus 42/256 (16.4%) for the challenger. The number of games ending with Tera unused rose from 23 to 30. The net gain of ten wins can still arise from variation across pairs and stochastic searches.

## Match design and verification

Both builds played the same 128 fresh official Gen 9 Random Battle team pairs from both seats, against the same Foul Play commit. All 256 team keys were distinct from those on the 18 named historical panels. We interleaved the four games for each pair, with eight games running concurrently. Both sides had one search thread and a configured 400 ms native budget on searched choices. Mean wall time across legal decisions includes forced choices and wall-clock overhead. Foul Play averaged 557.3 ms in the control games and 556.8 ms in the challenger games.

All 512 games ended naturally with wins or losses. The simulator replayed the recorded actions and checked teams, seeds and outcomes for every game. Native stochastic searches were run during the original matches. Intervals used 20,000 bootstrap samples of whole team pairs, retaining both seats and both builds together. The rule fixed before the games required the challenger's lower bound against Foul Play to exceed 50% and the lower bound for improvement over F73 to exceed zero. These are development opponents and schedules. Public ladder strength remains open. [Plan](../artifacts/runs/f74-tera-option-match-v1/plan.json) · [Independent scorecard](../artifacts/reviews/f74-replay-policy-v1/scorecard.json) · [Current replay check](../artifacts/runs/f74-tera-option-match-v1/current/verification.json) · [Challenger replay check](../artifacts/runs/f74-tera-option-match-v1/challenger/verification.json)

## Watch the difference

Open the [offline replay desk](../artifacts/reviews/f74-replay-policy-v1/replay-desk.html). It contains the original 256 F73 games and all 512 fresh games. Choose a panel, team pair and seat, play or scrub through turns, jump to a Tera or knockout, and inspect the public Showdown log. **Compare same seat** switches between the two fresh games while keeping the same turn where available. Two bookmarks under the turn log show the first scheduled example in each direction in which early Tera was delayed and the winner changed.

- Pair 008, P1. The current bot used Water Tera on Golduck on turn five and lost. The challenger used Poison Tera on Banette on turn 15 and won.
- Pair 003, P2. The current bot used Ground Tera on Araquanid on turn four and won. The challenger used Dark Tera on Drifblim on turn 16 and lost.

Other decisions can diverge between the two games. To isolate the immediate Tera choice, take **all eligible early-Tera positions** in a fixed source panel, restore the same decision, and compare the same attack with and without Tera. Use matched continuation seeds, give both branches identical subsequent search, keep uncertainties grouped by team pair, and reserve fresh teams for the eventual policy test. This is the next local experiment I recommend.

## Prime and local RL

The eight-game-concurrent CPU match took 39 minutes 25 seconds, about 780 games/hour before replay checking. At that rate a 5,120-game comparison would take roughly 6.6 local hours. For this search workload, Prime becomes worth testing when independent panels or large-scale position replay exceed the available local window and a target Linux CPU build passes one end-to-end game and replay. Compare dollars per 1,000 verified games at the same per-decision budget. For a learned policy, first verify one rollout, terminal reward, actual weight update and artifact export on the target stack. A prior Linux probe collected a batch but failed before it verified an optimizer update. [F47 outcome](F47_PRIME_SANDBOX_V2_OUTCOME.md)

The [local Verifiers environment](../environments/maxcalibur_local/README.md) takes legal battle actions against a fixed tactical opponent. Its SDK validation passed setup for eight tasks. Scripted tests exercised seat swapping, reproducibility, invalid replies and unresolved episodes. Two further games used the real SDK runner and a loopback scripted endpoint, recording 45 legal decisions and terminal rewards. A hosted training run would require packaging the pinned simulator and measuring real learner throughput. Paid spend was $0. [Prime environments](https://docs.primeintellect.ai/verifiers/environments) · [Prime training](https://docs.primeintellect.ai/verifiers/training)
