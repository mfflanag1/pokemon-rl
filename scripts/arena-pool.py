"""Pool two-arm panels that test the same pair of builds on different fresh teams.

    .venv/bin/python scripts/arena-pool.py RUN [RUN…]     e.g. f74-tera-option-match-v1 arena-a1-tera-value-fresh-panel

Each run needs current/ and challenger/ arms. Prints each panel's gain and the pooled gain, with 95%
intervals from 20,000 bootstrap draws of whole team pairs (within each panel), challenger minus current.
"""
from pathlib import Path
import json
import sys

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "artifacts/runs"


def pair_scores(arm: Path):
    plan = json.loads((arm / "plan.json").read_text())
    out = []
    for f in plan["families"]:
        row = []
        for seat in ("p1", "p2"):
            try:
                row.append(json.loads((arm / f"{f['episode']:03}-{seat}" / "result.json").read_text())["score"])
            except (OSError, KeyError, ValueError):
                row.append(None)
        out.append(row)
    return np.array([[np.nan if s is None else s for s in r] for r in out], dtype=float)


def main(runs):
    rng = np.random.default_rng(76001)
    pooled_c, pooled_x = [], []
    for name in runs:
        cur, chal = pair_scores(RUNS / name / "current"), pair_scores(RUNS / name / "challenger")
        keep = ~(np.isnan(cur).any(axis=1) | np.isnan(chal).any(axis=1))
        cur, chal = cur[keep].mean(axis=1), chal[keep].mean(axis=1)
        draws = rng.integers(len(cur), size=(20000, len(cur)))
        gain = chal[draws].mean(axis=1) - cur[draws].mean(axis=1)
        print(f"{name}: {keep.sum()} pairs · current {cur.mean():.1%} · challenger {chal.mean():.1%} · "
              f"gain {chal.mean() - cur.mean():+.1%} (95% {np.quantile(gain, .025):+.1%} to {np.quantile(gain, .975):+.1%})")
        pooled_c.append(cur)
        pooled_x.append(chal)
    if len(runs) > 1:
        # resample pairs within each panel, then pool, so each panel keeps its size
        gains = []
        for _ in range(20000):                 # same pair draws for both arms: the comparison stays paired
            idx = [rng.integers(len(p), size=len(p)) for p in pooled_c]
            c = np.concatenate([p[i] for p, i in zip(pooled_c, idx)])
            x = np.concatenate([p[i] for p, i in zip(pooled_x, idx)])
            gains.append(x.mean() - c.mean())
        c_all, x_all = np.concatenate(pooled_c), np.concatenate(pooled_x)
        print(f"pooled: {len(c_all)} pairs · current {c_all.mean():.1%} · challenger {x_all.mean():.1%} · "
              f"gain {x_all.mean() - c_all.mean():+.1%} (95% {np.quantile(gains, .025):+.1%} to {np.quantile(gains, .975):+.1%})")


if __name__ == "__main__":
    main(sys.argv[1:] or ["f74-tera-option-match-v1"])
