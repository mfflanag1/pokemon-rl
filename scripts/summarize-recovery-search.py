"""Bound paired first-deficit action effects, clustering both seats of each team pair."""
from collections import Counter
import json
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", default="f68-recovery-search-v1")
    root = Path(__file__).resolve().parents[1] / "artifacts/runs" / parser.parse_args().run
    plan = json.loads((root/"plan.json").read_bytes())
    report = json.loads((root/"report.json").read_bytes())
    rows = report["cases"]
    panels = sorted({r["panel"] for r in rows})
    # Columns: target positions, changed positions, lower/upper sum of score changes.
    groups = {p: np.zeros((128, 4)) for p in panels}
    results = {b: Counter() for b in ("200", "400")}
    paired = Counter()
    phases = Counter()
    time_diffs = []
    elapsed = {b: [] for b in results}
    for r in rows:
        group = groups[r["panel"]][r["episode"]]
        group[0] += 1
        if "error" in r:
            group[2:] += [-1, 1]
            continue
        choices = r["choices"]
        for b in elapsed:
            elapsed[b].append(choices[b]["seconds"])
        time_diffs.append(choices["400"]["seconds"] - choices["200"]["seconds"])
        diff = choices["400"]["action"] != choices["200"]["action"]
        phases[(r["phase"], diff)] += 1
        if not diff:
            assert not r["branches"]
            continue
        group[1] += 1
        by_key = {(x["rep"], x["budget"]): x["score"] for x in r["branches"]}
        assert len(by_key) == 2*plan["repeats"]
        lo = hi = 0
        for rep in range(plan["repeats"]):
            a, b = (by_key[rep, k] for k in results)
            for k, score in zip(results, (a, b)):
                results[k]["unresolved" if score is None else {1:"win", 0:"loss", .5:"tie"}[score]] += 1
            if a is None or b is None:
                paired["unresolved"] += 1
            else:
                paired["deep_wins_only" if b>a else "normal_wins_only" if a>b else "same_score"] += 1
            lo += (0 if b is None else b) - (1 if a is None else a)
            hi += (1 if b is None else b) - (0 if a is None else a)
        group[2:] += np.array([lo, hi])/plan["repeats"]
    total = sum(g.sum(axis=0) for g in groups.values())
    rng = np.random.default_rng(68001)
    boot = sum(g[rng.integers(len(g), size=(20000, len(g)))].sum(axis=1) for g in groups.values())
    interval = [np.quantile(boot[:, i]/boot[:, 0], q) for i, q in [(2,.025), (3,.975)]]
    summary = dict(eligible=int(total[0]), changed=int(total[1]), unresolved_focal=sum("error" in r for r in rows),
                   normal_and_deep_results=results, paired_continuations=paired,
                   effect_bounds=(total[2:]/total[0]).tolist(), paired_95=interval,
                   panel_effect_bounds={p:(g[:,2:].sum(axis=0)/g[:,0].sum()).tolist() for p,g in groups.items()},
                   phases={f"{phase}_{'changed' if changed else 'same'}": n for (phase, changed), n in phases.items()},
                   mean_choice_ms={b:1000*np.mean(v) for b,v in elapsed.items()},
                   mean_added_ms=1000*np.mean(time_diffs), wall_seconds=report["wall_seconds"])
    with (root/"summary.json").open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
