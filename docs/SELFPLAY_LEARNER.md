# Self-play learner on Pikapro · November 24, 2026

**A plain MLP trained by self-play on Pikapro's "basic" observation stops at max-base-power level, however long it trains. Appending 30 matchup numbers computed from that same observation (type effectiveness, STAB and effective power, for each move and each switch-in) lifts it from 47% to 86% against max-base-power and from 12% to 49% against simple-heuristics within 194k games.** The 10M-game run (`run-2026-11-24b`) now trains with them. Gate G1 then decides whether the policy alone clears 10% against pinned Foul Play. That is step 1 of `docs/STRATEGY_REVIEW_2026_11_24.md` (option B).

## What was built

| Piece | File | What it does |
| --- | --- | --- |
| Trainer | `scripts/selfplay-train.py` | PPO self-play. One network chooses for both players in 1,024 Pikapro battles stepped together. GAE runs on each player's own decisions. A JAX update (2 epochs, minibatches of 4,096, Adam). In 25% of battles a past checkpoint plays seat 1 (league), and only the learner's own decisions are trained on. Writes `metrics.jsonl`, `evals.jsonl` (win rate against Pikapro's three built-in players, 1,024 battles each), checkpoints and `latest.npz`. `--opponent` swaps self-play for a built-in player or a mixture; `--resume` continues a run |
| Matchup features | `python/pokemon_selfplay_features.py` | 30 numbers from the basic vector, in numpy (7 ms per 2,048 rows): own active's 4 moves against the foe's active (log2 effectiveness, STAB, effective power); for each own row, its best effective power against the foe's active, the foe's worst STAB type against it, and the foe's best known move against it. The Gen 9 chart is read from the pinned Showdown. Unit-checked on hand-built positions (4×, neutral, ½×, immunity, status moves, no foe active) |
| Bridge to Foul Play | `python/pokemon_selfplay_policy.py` | A checkpoint as a match-runner arm. It re-executes under the Pikapro venv, feeds each side's Showdown protocol into `pikapro.rl.ChannelSession` (same observation and mask as training, plus the features when the checkpoint has them), and plays the highest-probability legal action. Every decision cross-checks the action mapping against the session's own `/choose` text. Its probabilities go to `mind.jsonl`, so the Arena's bot's-mind view shows them |
| Arena | `research-rex/arena` Prime tab | A self-play card: games so far, games per hour, a win-rate sparkline per built-in player |

Bridge tests: two 4-game local panels against pinned Foul Play, one without features and one with them. Both had no interruptions, and all 8 games replay to the same outcome under the pinned Showdown (`scripts/arena-verify.py`). The policy made 87 decisions in the first panel, including 20 switches and 4 Tera moves. Both checkpoints lost all their games, as expected this early.

## The plateau and the fix

| Run | Games | random | max base power | simple heuristics |
| --- | ---: | ---: | ---: | ---: |
| Untrained | 0 | 50% | 8% | 1–2% |
| `run-2026-11-24a`, basic observation, self-play | 159k | 93.6% | 46.8% | 10.4% |
| same | 496k | 93.6% | 49.1% | 12.2% |
| same | 844k | 94.7% | 48.8% | 11.9% |
| same, greedy (top action) instead of sampled | 851k | 88.8% | 46.0% | 11.3% |
| Basic observation, trained **against simple heuristics** instead of itself | 106k | 91.2% | 47.7% | 10.0% |
| **Basic + matchup features, self-play** | **194k** | **98.2%** | **86.1%** | **48.7%** |

Win rates are from 1,024 battles per opponent (512 for the run against simple heuristics), with sampled actions unless noted. Training metrics showed no collapse: entropy fell from 2.07 to 0.91 and approximate KL stayed at 0.003–0.006.

- **Why it stalled.** The basic vector has each Pokémon's HP, status, boosts and types, and each known move's type, base power, category and PP. It has no level, stats, species, ability or item, and it leaves type interactions for the network to work out from one-hot codes. Training directly against the opponent it lost to didn't help either, which ruled out self-play dynamics.
- **What the features add.** No new information, only the type arithmetic made explicit. The jump says a 1.1M-parameter MLP wasn't learning that arithmetic from about a million games.
- **Still missing.** Levels (65–100 in Random Battles) and stats, so speed order, damage rolls and bulk are invisible. Those come from the request (own side) and from `|switch|` details plus the set prior (foe side). Pikapro's `BattleView` has them, but only through Python per battle. That is the next observation step if the gate fails.
- `run-2026-11-24a` was stopped at 984k games (latest checkpoint kept; `--resume` continues it).

## Throughput

On this laptop, 8 threads at low priority, with other jobs loading the machine:
- **2.0–2.5M self-play games per hour** with the features, against 2.4–2.7M without them.
- The features add about 0.2 s to a 1.2 s iteration.
- The update is still most of the time.

## Gate G1, fixed before the run finished

Card `G1-selfplay-policy-gate` (`~/.local/state/research-rex/arena/cards/`):
- The 10M-game checkpoint plays alone, with no search, on 256 fresh seat-swapped pairs against pinned Foul Play.
- **Pass:** the lower 95% bound of its win rate is above 10%, twice the old learned track's best (F41/F48). Then continue to 50M games.
- **Fail:** fix the observation (levels and stats next) or the network before more games.
- It runs locally with the trainer stopped, because Foul Play's wall-clock search weakens under load and would flatter the policy.

## Status (24 Nov, 15:20)

- `run-2026-11-24b` finished: **10,000,638 games** in 10,039 iterations, about 5 hours.
  - Final evaluation: random 98.9%, max base power 90.4%, simple heuristics 63.6%.
  - The simple-heuristics curve sat at 64–67% from 4M games on.
- **Gate G1: fail.** Policy alone against pinned Foul Play: 49–456, **9.6% (paired 95% 7.2–13.7%)** on 256 fresh pairs, against a required lower bound of 10%. That is still about twice the old learned track's best (4.7–5.7%). See `docs/G1_SELFPLAY_POLICY_GATE.md`.
- Checkpoint used: `~/.cache/maxcalibur-arena/selfplay/g1-policy-iter-10039.npz` (sha256 `4ef83444…`).
- Bridge fix after G1: switches are dropped when the request says `trapped` or `maybeTrapped`.
- **Next, per the branch fixed beforehand:** add what the network can't see (levels and stats first) before more games.

## Levels and stats (24 Nov, 16:00)

- **What was added.** `--features matchup+stats` appends 102 numbers built from Pikapro's per-battle view (`StatFeatures`, `static_rows`, `StaticCache` in `python/pokemon_selfplay_features.py`):
  - level and the six stats for every row: own stats real, a foe's estimated from species and level;
  - speed order, with boosts and paralysis;
  - expected damage share and a knock-out flag for each of own active's moves;
  - the foe active's best known move against own active;
  - the foe's STAB hit on each own row.
- **Checks.**
  - Foe estimates against the other player's real team (1,294 Pokémon): level, HP, Defense, Special Attack, Special Defense and Speed exact; Attack exact in 67% (special attackers carry 0 Attack).
  - The cache matches a fresh read of the view for 98.6% of battle–player pairs after 120 random rounds. The rest are most likely form changes and Illusion reveals.
  - Features are symmetric in self-play: mean speed ratio 0.00.
  - Pikapro reuses one `Step` object, so the cache refreshes on every call, never by object identity. That bug was caught by the cache check.
- **Cost.** About 1.6M games per hour, against about 2.0M with matchup features alone.
- **Early signal.**
  - From scratch with the new features, at equal games against simple heuristics: 45.4% at 100k (run B 44.6%), and 53.0% at 185k (run B 49.7% at 208k). Slightly ahead, nothing like the matchup jump.
  - Simple heuristics barely plays around speed, so the gate is against Foul Play.
- **Run.** `run-2026-11-24c` starts from G1's network (`--init-from`; new inputs at zero weight). Its first evaluation reproduces G1's network exactly (98.9 / 90.4 / 63.6). It runs for 10M more games, about 6 hours.
- **Gate G2, fixed before the result.** The G1 checkpoint (`pokemon_selfplay_policy_g1`) and the new one play the same 256 fresh pairs against Foul Play. Pass if the new policy's lower bound exceeds 10% and its paired gain over G1 has a lower bound above 0.

## Watching the network play (24 Nov, 18:45)

Training battles exist only in Pikapro's memory, so `scripts/selfplay-showcase.py` (Rex window "self-play showcase") plays one game a minute with the newest checkpoint. It uses the top action every time and rotates opponents: itself, simple heuristics, max base power.

It saves each game under `~/.cache/maxcalibur-arena/selfplay/showcase/<id>/`, keeping the newest 60:
- `log.txt`, the spectator's Showdown log, rebuilt with `pikapro.rl.replay`;
- `game.json`, the summary;
- `mind.jsonl`, the network's top choices and their probabilities at each decision.

In the Arena:
- **Live** lists the newest games first whenever no card game is playing, and `w` opens the newest one in the Theater.
- **Theater** has the source "Self-play · showcase games", with boards, a timeline and the bot's-mind view (`m`, showing the network's probabilities). Forks stay off for these games.

## Gate G2 (24 Nov, 23:50)

- `run-2026-11-24c` finished: 10,000,964 games on top of G1's network. Its final evaluation: random 98.6%, max base power 92.6%, simple heuristics 69.7%. Simple heuristics sat at 68–71% from about 2M games on, against 64–67% without levels and stats.
- **G2: fail.**
  - On the same 256 fresh pairs against Foul Play, G1's checkpoint scored 8.8% (6.4–11.5) and the new one **11.3% (8.8–14.1)**.
  - The gain is +2.3 points (conservative −1.2 to +6.1).
  - Other jobs pushed the load average to 70–111, which weakened Foul Play in both arms equally.
  - Write-up: `docs/G2_SELFPLAY_STATS_GATE.md`. Checkpoint: `~/.cache/maxcalibur-arena/selfplay/g2-policy-10166.npz` (sha256 `c087d12f…`).
- **Where the learner stands.** About 10% against Foul Play with no search, roughly twice the old track. The next real step up is a different network (an encoder over Pokémon and moves with learned species embeddings, more games, an accelerator), or using this policy inside search.
