"""Prototype & benchmark Stage 1 structured token encoding paths on Pikapro 0.2.0.

Measures exact wall-clock cost (us/decision and projected games/hour ceiling) across:
  0. Baseline: VecEnv + current Featurizer("matchup+stats") (StaticCache)
  1. Naive BattleView every step: full token IDs + stats extracted via env.view(i, p)
  2. Incremental BattleView + Battle.arrays() aux targets: refresh view on episode reset / reveal events
  3. Vectorized BattlePool.state(): single Rust call returning (N, 2, 6, 52) + (N, 2, 21) + (N, 12) int32
     tensors (own tokens + masked foe tokens + omniscient aux hidden-info targets, zero Python per-battle loops)

Also inspects pikapro's Battle.events(player) schema for Stage 1's 16-event history tokens.

Usage:
    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/bench-token-encoder.py [--n 1024] [--rounds 32] [--threads 8]
"""
from pathlib import Path
import argparse
import os
import sys
import time

import numpy as np
import pikapro
from pikapro import rl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pokemon_selfplay_features import Features, StatFeatures, StaticCache  # noqa: E402

FORMAT = "gen9randombattle"


def build_vocabs():
    vocabs = {}
    for table in ("species", "moves", "items", "abilities"):
        names = pikapro.names(table, FORMAT)
        vocabs[table] = {name: idx + 1 for idx, name in enumerate(names)}  # 0 = unknown / unrevealed / none
    return vocabs


def inspect_events():
    env = rl.VecEnv(FORMAT, n=2, threads=1, seed=42, opponent="external", masks="joint", autoreset="same_step")
    step = env.reset()
    rng = np.random.default_rng(42)
    for _ in range(8):
        logits = np.where(step.masks, rng.random(step.masks.shape), -1e9)
        step = env.step(logits.argmax(-1))
    b = env.battle(0)
    t0, t1 = pikapro.random_team(FORMAT, seed=1), pikapro.random_team(FORMAT, seed=2)
    sb = pikapro.Battle(FORMAT, [t0, t1], seed=1)
    print(f"VecEnv Battle.event_count={b.event_count} (log=False inside VecEnv/BattlePool); "
          f"standalone Battle.event_count={sb.event_count} (sample: {sb.events()[:3]})")


def extract_view_tokens(view, vocabs):
    """Extract structured int32 IDs for 12 pokemon (own 6 + foe 6) from one BattleView."""
    sp_v, mv_v, it_v, ab_v = vocabs["species"], vocabs["moves"], vocabs["items"], vocabs["abilities"]
    ids = np.zeros((12, 8), np.int32)  # species, item, ability, move0..3, tera
    for p in view.team.values():
        if p.row is None:
            continue
        r = p.row
        ids[r, 0] = sp_v.get(p.species or "", 0)
        ids[r, 1] = it_v.get(p.item or "", 0)
        ids[r, 2] = ab_v.get(p.ability or "", 0)
        for j, mname in enumerate(list(p.moves)[:4]):
            ids[r, 3 + j] = mv_v.get(mname, 0)
    for q in view.opponent_team.values():
        if q.row is None:
            continue
        r = 6 + q.row
        ids[r, 0] = sp_v.get(q.species or "", 0)
        ids[r, 1] = 0 if q.item in (None, "", "unknown_item") else it_v.get(q.item, 0)
        ids[r, 2] = ab_v.get(q.ability or "", 0)
        for j, mname in enumerate(list(q.moves)[:4]):
            ids[r, 3 + j] = mv_v.get(mname, 0)
    return ids


def warmup(env, step, rng, rounds):
    for _ in range(rounds):
        acts = np.where(step.masks, rng.random(step.masks.shape), -1e9).argmax(-1)
        step = env.step(acts)
    return step


def bench_baseline(n, rounds, threads, warm):
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=1, opponent="external", masks="joint", autoreset="same_step")
    cols = env.observation["columns"]
    matchup, stats, cache = Features(cols), StatFeatures(cols), StaticCache(env)
    rng = np.random.default_rng(1)
    step = warmup(env, env.reset(), rng, warm)
    _ = np.concatenate([matchup(step.obs), stats(step.obs, cache.update(step))], -1)
    ref0 = cache.refreshed

    t0 = time.perf_counter()
    battles, decisions = 0, 0
    for _ in range(rounds):
        decisions += int(step.needs_action.sum())
        acts = np.where(step.masks, rng.random(step.masks.shape), -1e9).argmax(-1)
        step = env.step(acts)
        _ = np.concatenate([matchup(step.obs), stats(step.obs, cache.update(step))], -1)
        battles += int(step.done.sum())
    dt = time.perf_counter() - t0
    return dt, battles, decisions, cache.refreshed - ref0


def bench_naive_view(n, rounds, threads, vocabs, warm):
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=1, opponent="external", masks="joint", autoreset="same_step")
    rng = np.random.default_rng(1)
    step = warmup(env, env.reset(), rng, warm)
    out = np.zeros((n, 2, 12, 8), np.int32)

    t0 = time.perf_counter()
    battles, decisions = 0, 0
    for _ in range(rounds):
        decisions += int(step.needs_action.sum())
        acts = np.where(step.masks, rng.random(step.masks.shape), -1e9).argmax(-1)
        step = env.step(acts)
        for i in range(n):
            out[i, 0] = extract_view_tokens(env.view(i, 0), vocabs)
            out[i, 1] = extract_view_tokens(env.view(i, 1), vocabs)
        battles += int(step.done.sum())
    dt = time.perf_counter() - t0
    return dt, battles, decisions


def bench_incremental_view_plus_arrays(n, rounds, threads, vocabs, warm):
    """Refresh BattleView only on episode reset or newly revealed foe mon/move; pull omniscient
    Battle.arrays() only on episode reset for static ground-truth opponent hidden sets."""
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=1, opponent="external", masks="joint", autoreset="same_step")
    cols = env.observation["columns"]
    ix = {c: i for i, c in enumerate(cols)}
    foe_present_ix = np.array([ix[f"foe{k}.present"] for k in range(6)])
    foe_move_known_ix = np.array([[ix[f"foe{k}.move{m}_known"] for m in range(4)] for k in range(6)])
    rng = np.random.default_rng(1)
    step = warmup(env, env.reset(), rng, warm)

    tok = np.zeros((n, 2, 12, 8), np.int32)
    true_sets = np.zeros((n, 2, 6, len(pikapro.POKEMON_COLUMNS)), np.int32)
    seen_mon = np.zeros((n, 2, 6), bool)
    seen_mv = np.zeros((n, 2, 6, 4), bool)

    for i in range(n):
        true_sets[i] = env.battle(i).arrays()[0]
        tok[i, 0] = extract_view_tokens(env.view(i, 0), vocabs)
        tok[i, 1] = extract_view_tokens(env.view(i, 1), vocabs)
    seen_mon[:] = step.obs[..., foe_present_ix] > 0
    seen_mv[:] = step.obs[..., foe_move_known_ix] > 0

    t0 = time.perf_counter()
    battles, decisions, view_calls = 0, 0, 0
    for _ in range(rounds):
        decisions += int(step.needs_action.sum())
        acts = np.where(step.masks, rng.random(step.masks.shape), -1e9).argmax(-1)
        step = env.step(acts)
        done = np.asarray(step.done, bool)
        pres = step.obs[..., foe_present_ix] > 0
        mvs = step.obs[..., foe_move_known_ix] > 0
        need_view = done[:, None] | (pres & ~seen_mon).any(-1) | (mvs & ~seen_mv).any((-1, -2))
        for i in np.flatnonzero(done):
            true_sets[i] = env.battle(int(i)).arrays()[0]
        for i, p in zip(*np.nonzero(need_view)):
            tok[i, p] = extract_view_tokens(env.view(int(i), int(p)), vocabs)
            view_calls += 1
        seen_mon[need_view] = pres[need_view]
        seen_mv[need_view] = mvs[need_view]
        battles += int(done.sum())
    dt = time.perf_counter() - t0
    return dt, battles, decisions, view_calls


def bench_battlepool_state(n, rounds, threads, warm):
    """Single vectorized Rust call BattlePool.state() returning full (N, 2, 6, 52), (N, 2, 21), (N, 12) int32
    + pure vectorized NumPy partial-observability masking for opponent hidden state."""
    pool = pikapro.BattlePool(FORMAT, "sets", n=n, threads=threads, seed=1, autoreset="same_step")
    pool.reset()
    for _ in range(warm):
        pool.step(pool.sample_random("choice"))

    c = {name: i for i, name in enumerate(pikapro.POKEMON_COLUMNS)}
    act_col = c["active_slot"]
    mv_cols = np.array([c[f"move{k}"] for k in range(1, 5)])
    pp_cols = np.array([c[f"move{k}_pp"] for k in range(1, 5)])
    maxpp_cols = np.array([c[f"move{k}_max_pp"] for k in range(1, 5)])
    tera_col, terad_col = c["tera_type"], c["terastallized"]
    item_col, abil_col, last_mv_col = c["item"], c["ability"], c["last_move"]

    foe_seen = np.zeros((n, 2, 6), bool)
    foe_mv_seen = np.zeros((n, 2, 6, 4), bool)
    ep_prev = np.asarray(pool.episodes()).copy()

    t0 = time.perf_counter()
    battles, decisions = 0, 0
    for _ in range(rounds):
        masks = pool.masks()
        decisions += int(masks.any(-1).sum())
        acts = pool.sample_random("choice")
        pool.step(acts)
        ep_now = np.asarray(pool.episodes())
        done = ep_now != ep_prev
        battles += int(((ep_now - ep_prev) // n).sum())
        ep_prev = ep_now.copy()
        pokes, sides, field = pool.state()  # (n, 2, 6, 52), (n, 2, 21), (n, 12) int32
        foe_seen[done] = False
        foe_mv_seen[done] = False
        opp = pokes[:, ::-1]  # perspective p sees opponent at 1-p: shape (n, 2, 6, 52)
        foe_seen |= (opp[..., act_col] >= 0)
        used_pp = opp[..., pp_cols] < opp[..., maxpp_cols]
        used_last = (opp[..., mv_cols] == opp[..., last_mv_col:last_mv_col + 1]) & (opp[..., last_mv_col:last_mv_col + 1] > 0)
        foe_mv_seen |= used_pp | used_last
        masked_opp = np.where(foe_seen[..., None], opp, 0)
        masked_opp[..., mv_cols] = np.where(foe_mv_seen, masked_opp[..., mv_cols], 0)
        masked_opp[..., tera_col] = np.where(masked_opp[..., terad_col] > 0, masked_opp[..., tera_col], 0)
        masked_opp[..., item_col] = 0
        masked_opp[..., abil_col] = 0
        _ = (pokes, masked_opp, sides, field)
    dt = time.perf_counter() - t0
    return dt, battles, decisions


def report(name, dt, battles, decisions, extra=""):
    us_dec = dt / max(decisions, 1) * 1e6
    gph_meas = battles / dt * 3600 if dt > 0 else 0
    gph_79 = (decisions / 79.0) / dt * 3600 if dt > 0 else 0  # at 79 decisions/self-play game (learned policy length)
    print(f"{name:40s} | {dt:6.3f}s | {us_dec:6.1f} us/dec | {gph_79/1e6:5.2f}M g/h (@79dec) | {gph_meas/1e6:5.2f}M g/h (rand) {extra}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=80)
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    a = ap.parse_args()

    vocabs = build_vocabs()
    print(f"Config: n={a.n}, rounds={a.rounds}, warmup={a.warmup}, threads={a.threads}, "
          f"host CPUs={os.cpu_count()}, load={os.getloadavg()[0]:.1f}")
    print("Vocabs:", {k: len(v) for k, v in vocabs.items()})
    inspect_events()
    print()

    dt, b, d, ref = bench_baseline(a.n, a.rounds, a.threads, a.warmup)
    report("0. Baseline VecEnv + matchup+stats", dt, b, d, f"(refreshes={ref})")

    naive_r = min(a.rounds, 4)
    dt, b, d = bench_naive_view(a.n, naive_r, a.threads, vocabs, a.warmup)
    report(f"1. Naive BattleView every step ({naive_r}r)", dt, b, d)

    dt, b, d, vc = bench_incremental_view_plus_arrays(a.n, a.rounds, a.threads, vocabs, a.warmup)
    report("2. Incremental View + Battle.arrays()", dt, b, d, f"(views={vc})")

    dt, b, d = bench_battlepool_state(a.n, a.rounds, a.threads, a.warmup)
    report("3. BattlePool.state() vectorized Rust", dt, b, d)


if __name__ == "__main__":
    main()
