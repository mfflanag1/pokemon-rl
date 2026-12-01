# G1 · Does the 10M-game self-play policy beat 10% against Foul Play? (256 fresh pairs)

**Do not advance.** Gate for the Pikapro self-play learner (docs/STRATEGY_REVIEW_2026_11_24.md, step 1): the checkpoint after about 10M self-play games (scripts/selfplay-train.py, run-2026-11-24b, basic observation plus 30 matchup features (python/pokemon_selfplay_features.py; run-2026-11-24a without them plateaued at max-base-power level and was stopped at 984k games)) plays alone, without search, through python/pokemon_selfplay_policy.py (highest-probability legal action). Rule fixed before the run finished: pass if the lower 95% bound of its win rate against pinned Foul Play exceeds 10%, twice the old learned track's best (F41/F48). Pass: continue to 50M games. Fail: fix the observation or network before more games. Run locally with the trainer stopped; Foul Play's wall-clock search weakens under load, which would flatter the policy, so record load.

| Arm | W–L | Win rate | Paired 95% | Mean decision |
|---|---:|---:|---:|---:|
| policy (`pokemon_selfplay_policy`) | 49–456 | 9.6% | 7.2%–13.7% | 1 ms |

## Design

- 256 fresh development team pairs, each played from both seats by every arm against pinned Foul Play (commit `8f541f80f91f`); no team appears in an earlier panel.
- Search: Maxcalibur `budget=200` (2×200 ms), Foul Play `budget=200`; 8 games at a time.
- Rule fixed before the games: advance if the last arm's lower bound exceeds 10%.
- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].
- Wall time: 18 min. Mean decision time: Maxcalibur 1 ms, Foul Play 589 ms (F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; arms are interleaved, so the gain stays a fair comparison; load average while playing 11–50 (1-minute).

## Reading (24 Nov)

- **Fail under the rule fixed before the run.** The lower bound is 7.2%, below the 10% gate. The pre-registered branch is to fix the observation or the network before more games.
- **It still beats the old learned track.** 9.6% point, and its lower bound (7.2%) is above the old track's best of 4.7–5.7% (F41, F48). That came from 10M self-play games in about 5 hours on this laptop, with no search.
- **Habits** (505 complete games, from `mind.jsonl`):
  - It Terastallizes on turn 1 in 14% of games, by turn 3 in 25%, and never in 7%.
  - Switches are 26.8% of its decisions, against Foul Play's 23.3%.
  - Its top action averages 91% probability.
  - Its wins run longer than its losses (26.7 turns against 21.3).
- **Unresolved (7).**
  - 4 were the policy switching while trapped. Each foe was Gothitelle (Shadow Tag) or Dugtrio (Arena Trap). Showdown's request only flags `maybeTrapped` there, and the runner ends a game on any refused choice. The bridge now drops switches when a request is `trapped` or `maybeTrapped`; the bridge test passes, 4/4 games verified.
  - 3 were Foul Play errors.
  - 505 of 512 games replay to the same outcome under the pinned Showdown here.
- **Load.** The 1-minute load average was 11–50, falling after the trainer stopped (real use was about 3 of 14 cores at the start). Foul Play averaged 589 ms per decision against 557 ms idle in F74, so it ran its full search and any flattering is small.
- **Self-play curve.** Against simple heuristics, 64–67% from 4M to 10M games; against max base power, 90–93%. Training longer on this observation looks unlikely to pay.
- **What the network can't see:** level (65–100 in Random Battles), stats (so speed order and bulk), species, ability, item and Tera type. That is the observation fix the branch points to.

## Files

- Run: `artifacts/runs/arena-g1-selfplay-policy-gate/` (card.json, plan.json, report.json, one folder per arm).
- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).
- Watch any game in the Arena's Theater (Rex: Cmd+; then p).
