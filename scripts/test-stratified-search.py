"""F71: a single fixed candidate on both prior equal-budget schedules."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from hashlib import sha256
import importlib
import time

import numpy as np

match = importlib.import_module("match-fixed-2x-foul-play")
base = match.RUN.parent
out = base/"f71-stratified-search-v1"
panels = ["f64-equal-2x-foul-play-v1", "f66-confirm-equal-2x-foul-play-v1"]
read, save = match.schedule.read, match.schedule.save
policies = {**match.POLICIES, "maxcalibur": ("pokemon_stratified_search", 200),
            "foul_play": ("pokemon_external_benchmark.foul_play", 200)}


def bounds(rows):
    raw = np.array([g["score"] for g in rows], dtype=float).reshape(128, 2)
    return np.array([np.nan_to_num(raw, nan=v).mean(axis=1) for v in (0, 1)])


def summarize(totals, draws):
    lo, hi = totals
    return dict(point=[lo.mean(), hi.mean()],
                ci=[np.quantile(draws[0], .025), np.quantile(draws[1], .975)])


def metrics(rows):
    wins = sum(r["score"] == 1 for r in rows)
    counts = Counter(r["score"] for r in rows)
    timing = {}
    for p in policies:
        timing[p] = (1000*sum(r["decision_seconds"].get(p,0) for r in rows)
                     / sum(r["decision_counts"].get(p,0) for r in rows))
    return dict(wins=wins, losses=counts[0], ties=counts[.5], unresolved=counts[None], mean_ms=timing)


def main():
    references, families, old_keys = {}, {}, set()
    commit = read(match.ROOT/"packages/external-benchmark/pin.json")["foul_play"]["commit"]
    out.mkdir(exist_ok=False)
    for panel in panels:
        folder = base/panel
        assert read(folder/"verification.json")["gamesReplayed"] == 256
        original = read(folder/"plan.json")
        assert original["opponent_commit"] == commit
        assert original["policies"] == {"maxcalibur":["pokemon_search_top_mass",200],
                                        "foul_play":["pokemon_external_benchmark.foul_play",200]}
        keys = {t["team_key"] for f in original["families"] for t in f["teams"]}
        assert len(keys) == 256 and old_keys.isdisjoint(keys)
        old_keys.update(keys)
        families[panel] = original["families"]
        references[panel] = read(folder/"report.json")["games"]
        (out/panel).mkdir()
        save(out/panel/"plan.json", {**original, "policies":policies, "matched_source":panel,
             "reference_sha256":{s:sha256((folder/s).read_bytes()).hexdigest()
                                 for s in ("plan.json","report.json","verification.json")}})
    save(out/"plan.json", dict(panels=panels, policies=policies,
         candidate_sha256=sha256((match.ROOT/"python/pokemon_stratified_search.py").read_bytes()).hexdigest(),
         primary="Win rate against pinned Foul Play, and paired improvement over current Maxcalibur against the same opponent.",
         advance="Positive lower-point improvement and lower-point score above 50% on each panel, pooled 95% lower bounds above 0 improvement and 50% score. Confirm on fresh teams before changing the default.",
         uncertainty="20,000 whole-team-pair draws, paired across policy variants and stratified by panel. Unresolved scores bounded on [0,1].",
         cost="Same number of worlds and native search time per world; verify active decision latency separately."))
    jobs = [(p, families[p][i], s) for i in range(128) for p in panels for s in match.SIDES]
    def play(job):
        p,f,s = job
        return p, match.game((f,s), output_dir=out/p, policies=policies, search_namespace=p)
    rows = {p:[] for p in panels}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(p,row) in enumerate(pool.map(play,jobs),1):
            rows[p].append(row)
            if i%64 == 0:
                print(i, "of 512 games accounted for",flush=True)
    wall = time.monotonic()-started
    rng = np.random.default_rng(71001)
    pooled = {k:[] for k in ("score","gain")}
    samples = {k:[] for k in pooled}
    result = {}
    for p, r in rows.items():
        old = references[p]
        assert [(x["episode"],x["candidate"]) for x in r] == [(x["episode"],x["candidate"]) for x in old]
        score = bounds(r)
        diff = score - bounds(old)[::-1]
        idx = rng.integers(128, size=(20000,128))
        stats = {}
        for k, values in [("score",score),("gain",diff)]:
            boots = values[:,idx].mean(axis=2)
            stats[k] = summarize(values, boots)
            pooled[k].append(values)
            samples[k].append(boots)
        result[p] = {**stats, "candidate":metrics(r), "incumbent":metrics(old)}
        save(out/p/"report.json", dict(games=r, score_bounds=stats["score"]["point"], paired_95=stats["score"]["ci"]))
    combined = {k:summarize(np.hstack(pooled[k]), np.mean(samples[k],axis=0)) for k in pooled}
    advances = all(result[p]["gain"]["point"][0] > 0 and result[p]["score"]["point"][0] > .5 for p in panels)
    advances = advances and combined["gain"]["ci"][0] > 0 and combined["score"]["ci"][0] > .5
    summary = dict(panels=result, pooled=combined, advance_to_fresh=bool(advances), seconds=wall)
    save(out/"summary.json",summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()
