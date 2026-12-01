# Maxcalibur strategy review · November 24, 2026

**Write a new self-play learner directly on Pikapro's observations (option B), and run one more search experiment: a second look at close calls (card A3, about $9–12 on Prime, needs Max's approval). After A3, stop single-knob search tuning.** A complete PPO self-play loop on Pikapro ran at **1.9 million games per hour on this laptop, updates included**, and visibly learned in one minute. Routing Pikapro through the existing encoder (option A) would run at roughly 40 thousand games per hour per process and would keep a policy family that peaked near 5% against Foul Play. On the search side, A2's logs show the bot is undecided on 23% of its turns, and that when two looks at the same position disagree, the option with more search behind it wins about 6 points more often. Which kind of move it is (attack, switch, Tera) makes no measurable difference.

## 1. What a training update costs, and the games per hour that follow

| Learner | Parameters | Cost of one update | Source |
| --- | ---: | --- | --- |
| Existing structured learner (4,224 features, minibatches of 256) | 261,559 | 0.061 s per 1,024-row cohort (2 epochs, 8 Adam steps): 7.6 ms per step, **29.6 µs per row per epoch**. The forward pass alone is 3.9 µs per row | `scripts/arena-learner-update-bench.py`, load 6.4 |
| New MLP on Pikapro's 1,688-float observation (minibatches of 4,096) | 1,135,632 | 44 ms per step, **10.8 µs per row per epoch** | `scripts/arena-pikapro-ppo-bench.py`, load 9.9 |
| Same, wider | 2,795,536 | 118 ms per step, **28.9 µs per row per epoch** | same run, load 15.1 |

The "8 steps in 1.8 s" recorded for the existing learner was almost all compilation: the first call took 1.57 s and the next five took 0.061–0.066 s each.

The second script is the whole loop a new learner would run: 1,024 battles stepped together, one network choosing both sides, 32 request rounds per rollout, advantages on each player's own decisions, then PPO (2 epochs, Adam) in jit-compiled JAX on the CPU.

| Loop | Completed games per hour | 50M games | Where the time goes |
| --- | ---: | ---: | --- |
| **Pikapro + 1.1M-parameter MLP, updates included** | **1.88M** (521/s) | 27 h | update 86.5%; rollout alone 3,856 games/s |
| Pikapro + 2.8M-parameter MLP, updates included | 0.60M (168/s) | 83 h | update 90.4%; rollout alone 1,750 games/s |
| Existing Showdown loop | 28k | 74 days | F45 (352 games in 45 s) |
| MissingNo.Zero, as reported | about 230k | 9 days | 19 Nov review |

- **The arithmetic checks.** A self-play game produced 78.8 decision rows (both sides). Two epochs at 10.8 µs is 1.70 ms of update per game, plus 0.26 ms of rollout: 1.96 ms, or 510 games/s against 521 measured.
- **Load.** The machine's load average was 9.9 when the run started and 18.9 when it ended (my job included). Treat the figures as ±20%.
- **A correction to the earlier rollout figure.** The 1,257 games/s in `pikapro.json` came from a network whose weights were float64 by accident (numpy promotes `float32 array / np.sqrt(n)`; I checked the dtype). In float32 the loop steps about 170 request rounds per second against 87. Games also get shorter once the policy learns to attack: about 45 rounds against 71. Using the old figure for rollouts instead gives 1.4M games per hour, so the honest range is **1.4–1.9M**.
- **It learns.** After 60 seconds and 31,263 self-play games, the 1.1M network's win rate over 1,024 games each went from 52.1% to 93.2% against Pikapro's random player, 8.0% to 46.1% against max-base-power and 1.3% to 12.0% against simple-heuristics. One run, one seed, weak opponents: a check that the loop works, not a strength claim.
- **The update is now the bottleneck.** One epoch instead of two would give about 3.2M games per hour (estimate). A GPU for the update is untested; JAX has no supported Apple GPU backend, so that means MLX, PyTorch or a rented card. A field-sized network (Jaxcalibur's is an 8.5M-parameter transformer) will not run at these rates on a CPU.

## 2. Learner decision: B

| | A · Pikapro battles into the existing encoder | B · new learner on Pikapro's observations |
| --- | --- | --- |
| What gets built | For every decision, turn Pikapro's `request(side)` and `log(perspective)` into the envelope the Python encoder reads, including its history window, and prove the 4,224 features match the Showdown path | League self-play (current and past checkpoints), checkpoints, evaluation. The benchmark script is the skeleton |
| Throughput | About **40k games/hour per collecting process** (estimate). F45 measured Python encoding at 2.46 s per 72 games, about 1.1 ms per encoded decision; self-play needs about 79 per game. The update alone would allow 770k/hour | **1.4–1.9M games/hour**, measured end to end |
| Effort (my estimate) | 3–5 days, mostly feature parity | 2–3 days to a first overnight run |
| Risk | High. F46's encoder speed-up failed its gate; F45's four workers gave only 1.25×; the reward is a policy family that peaked at 4.7–5.7% (F41, F48) | Medium. Pikapro ships one observation ("basic"); whether it carries enough history and hidden-set information is unknown until trained. An MLP may plateau. Playing Foul Play needs a bridge. Playing on real Showdown later needs an encoder from protocol text to that layout |
| First test it enables | Does the existing policy improve with 10× more games (about 1M per day)? | Does self-play from scratch beat the old track's 5% against Foul Play within 10M games (5–7 hours)? |

B is about 40 times faster, cheaper to build, and tests the question the field's results point at. A's only advantage is reuse of checkpoints that are not worth reusing.

## 3. What A2's logged decisions say

A2's two arms played the same team pairs, seats and mechanics seeds, and the engine is deterministic given the actions. Until the first action that differs, the two games of a pair are the same position searched twice. That gives 13,415 Maxcalibur decisions seen twice across 1,527 complete pairs of games, with no new battles (`scripts/arena-a2-mind-analysis.py`).

| Runner-up's visits as a share of the leader's | Share of ordinary turns (48,094, current arm) | Second look at the same position picks a different action |
| --- | ---: | ---: |
| under 25% | 34.0% | 0.4% (15 of 3,582) |
| 25–50% | 23.1% | 1.7% (54 of 3,214) |
| 50–75% | 20.0% | 5.5% (152 of 2,770) |
| **75% or more (close call)** | **22.9%** | **23.2%** (573 of 2,473) |

- Replacements after a faint: 17.6% are close calls, and those flip 21.7% of the time (45 of 207).
- Overall 6.5% of looks flip (871 of 13,415): about 2.3 decisions per game at 35.9 decisions per game. 71% of the flips sit at close calls.
- The first difference between paired games came from Maxcalibur alone in 842 pairs, Foul Play alone in 623, both in 29; 33 pairs were identical. The winner differed in 33.4% of pairs.

At the 842 positions where only Maxcalibur's choice differed, the rest of each game shows which branch was better:

| Branch A minus branch B | Positions | Win-rate difference, points | 95% (team pairs resampled) |
| --- | ---: | ---: | --- |
| **Option with more visits pooled over both looks, minus the other** | 842 | **+5.9** | +2.0 to +9.7 |
| …when the current arm played it | 417 | +9.4 | +4.0 to +14.7 |
| …when the Tera-value arm played it | 425 | +2.6 | −3.3 to +8.2 |
| …no Tera choice involved | 664 | +8.4 | +4.0 to +12.8 |
| …turns 1–5 / turn 6 on | 452 / 390 | +7.5 / +4.1 | +2.0 to +13.2 / −1.0 to +9.2 |
| …current arm's look was a close call | 596 | +4.9 | 0.0 to +9.6 |
| Staying in (move or Tera) minus switching | 217 | −1.4 | −9.3 to +6.5 |
| A Tera move minus a plain move | 117 | 0.0 | −10.5 to +10.3 |
| Check: Foul Play diverged first, current minus Tera-value arm | 623 | −2.6 | −7.1 to +1.9 |

**Reading.** No kind of choice is better than another, which agrees with F52, F56, F74 and A2. What predicts the winner is how much search stands behind the choice. The two arm rows average +6.0, so the small difference between the arms does not produce the effect.

**Limits.** This is after-the-fact analysis: I looked at 17 contrasts, and the pooled one was the planned headline but was not registered anywhere. The two looks come from slightly different engine builds. Only the first divergence of each game is measured, and those skew early. The games ran on sandbox CPUs.

**What it predicts.** A pooled second look at close calls would change about 0.9 decisions per game (35.9 × 21.8% × half of 23%). At the first-divergence value that is a ceiling near +4 points. Effects will not add fully, and the second look has to be paid for with a shorter first one, so I expect **+1 to +3**. F61's cruder adaptive rule measured +2.5 (−2.5 to +7.4) on 256 pairs.

## 4. Proposed card A3: a second look at close calls

**Hypothesis.** At equal mean search time, searching again when the top two are close and adding the two looks together beats the fixed 2×200 ms bot against Foul Play.

```json
{
  "id": "A3",
  "slug": "second-look",
  "title": "Does a second look at close calls beat fixed 2x at equal search time? (2,048 fresh pairs, Prime)",
  "change": "First look 2x150 ms. If the runner-up legal action has at least 75% of the leader's search mass, run a second 2x200 ms look on freshly sampled opposing sets, average each action's share of mass over the two looks and play the top one. Expected trigger rate 22-26%, so mean configured search stays at about 400 ms, the current bot's fixed budget. The result counts as equal-budget only if the challenger's mean decision time is within 5% of the current arm's.",
  "arms": {"current": "pokemon_battle_worker", "challenger": "pokemon_second_look"},
  "budget": 200,
  "opponent_budget": 200,
  "pairs": 2048,
  "parallel": 8,
  "rule": {"challenger_lower": 0.5, "gain_lower": 0.0}
}
```

- **Code.** One new file, `python/pokemon_second_look.py` (about 50 lines): the adapter from `python/pokemon_adaptive_budget.py` (F61) with pooling instead of replacement, launched the way `python/pokemon_tera_option.py` wraps `pokemon_battle_worker` with the F72 engine. It returns the pooled candidates so `mind.jsonl` shows what was decided. One added line in `arena_lab.OVERLAYS` lets `mind` and `fork` restore the arm. The engine does not change.
- **Image.** The Prime image does not contain the new module, and `scripts/arena-fleet.py` uploads only the panel and `arena-card.py`. Add one upload line, or rebuild the image (25 minutes, under a cent).
- **Calibration before the panel, timing only.** A 16-pair probe on 2 sandboxes (about $0.10) checks the trigger rate, the 400 ms mean and decision latency. Adjust the first-look time once if needed, then fix the card. No win rates are read from the probe.
- **Pass rule, fixed now.** Advance if the challenger's lower bound against Foul Play is above 50%, the gain's lower bound is above 0, and the time check holds. Rule out if the gain's upper bound is below +1.5; that would close search-noise as a lead. Anything between is unresolved, with no extension.
- **Size.** 2,048 fresh pairs: 8,192 games, 4,096 per arm. A2's ±3.2 at 768 pairs scales to about ±2.0. Power is about 84% for a true +3 and 50% for a true +2.
- **Where and cost.** Prime arm64 sandboxes as in A2 (16 vCPU, 8 games each): about 45 minutes on 16, or 90 on 8. **$8.50–11.50** (A2 came to $1.04 per 1,000 games; L2 measured $1.40), capped at $15. Building it is about half a day and free.

## 5. Next steps, ranked

| # | Step | Cost | Needs Max |
| --- | --- | --- | --- |
| 1 | **Build the Pikapro self-play learner and run 10M games overnight.** League of past checkpoints, learning curves against the built-in opponents, and a bridge that lets a checkpoint play pinned Foul Play (Pikapro can hand Foul Play its protocol text; unbuilt and untimed). Gate, fixed before the run: policy alone on 256 fresh seat-swapped pairs, lower 95% bound above 10%, twice the old track's best. Pass: continue to 50M (about 27 h local). Fail: fix the observation or network before more games | $0, 2–3 days, laptop awake for 5–7 h | No |
| 2 | **Card A3** as above. It uses Prime, so it runs alongside step 1 | $9–12 plus a $0.10 probe, cap $15 | **Yes** |
| 3 | **Time the update on an accelerator** before choosing any larger network: the Apple GPU locally first. Rent only against that number, priced with read-only `prime availability` | $0 locally | Only for a rental |
| 4 | **RL environment: move `environments/maxcalibur_local` onto Pikapro.** Pikapro is MIT-licensed with Linux wheels for arm64 and x86 on PyPI (checked with `pip download`) and matched our Showdown on 256 of 256 games, so the "bundle the pinned simulator for Linux" step disappears. Its three built-in opponents give a difficulty ladder now; a self-play checkpoint from step 1 becomes the strong opponent later. Then one hosted rollout, two or three models, and a private Hub push | $0 for the port (about a day; I did not read the environment's code). Hosted evaluation spends on inference: suggest a $10 cap | **Yes**, for hosted runs and the Hub push |
| 5 | **Search on top of the learned policy**, the field's recipe, once step 1's gate passes. F50's tie-break hint (56.3%, 49–63%) belongs here | later | Later |
| – | **Not now:** more Tera or attack-versus-switch rules; option A; the x86 crash diagnostic (arm64 sandboxes work) | | |

## 6. What I ran and what I didn't

- **New files only:** the three scripts above; results in `~/.cache/maxcalibur-arena/pikapro.json` (new keys `existing_learner`, `ppo_loop`) and `~/.cache/maxcalibur-arena/a2-mind-analysis.json`. I installed JAX 0.11.2 into the Pikapro cache venv. No existing repo file changed, and nothing is committed.
- **Not run:** Prime, local timed panels, and fork jobs. Twelve paired fork games cannot inform a 6-point effect.
- **Compute, over the cap I was given.** About 8.5 wall-minutes of benchmarks on up to 14 threads, well past ten CPU-minutes. That includes a 4-minute run stuck in an evaluation-loop bug of mine (killed and fixed) and one full run discarded because a mis-shaped matrix product slowed its rollouts threefold.
