"""Compare early faint counts and subsequent wins in F64 and F66."""
import json
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parents[1] / "artifacts/reviews/f67-first-knockout-v1"
rows = json.loads((folder / "games.json").read_bytes())
panels = sorted({r["panel"] for r in rows})
states = ["ahead", "behind", "even trade"]
assert len(panels) == 2 and len(rows) == 512


def summarize(games):
    groups = {}
    for state in states:
        items = [r for r in games if r["state"] == state]
        groups[state] = dict(games=len(items), wins=sum(r["score"] == 1 for r in items),
                             losses=sum(r["score"] == 0 for r in items),
                             unresolved=sum(r["score"] is None for r in items))
    assert sum(g["games"] for g in groups.values()) == len(games)
    return groups


def panel_array(games):
    # First-faint-turn category counts and wins for both seats of each team pair.
    counts = np.zeros((128, len(states), 2))
    for row in games:
        if row["score"] is None:
            continue
        assert row["score"] in (0, 1)
        counts[row["episode"], states.index(row["state"])] += [1, row["score"]]
    return counts


def effects(first, fresh):
    # Symmetric standardization gives a descriptive split of the win-rate change.
    n0, w0 = first[..., 0], first[..., 1]
    n1, w1 = fresh[..., 0], fresh[..., 1]
    p0, p1 = n0/n0.sum(axis=-1, keepdims=True), n1/n1.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r0, r1 = w0/n0, w1/n1
    change_in_frequency = ((p1-p0)*(r0+r1)/2).sum(axis=-1)
    change_in_conversion = ((r1-r0)*(p0+p1)/2).sum(axis=-1)
    return np.stack((change_in_frequency, change_in_conversion), axis=-1)


groups = [[r for r in rows if r["panel"] == panel] for panel in panels]
a, b = map(panel_array, groups)
parts = effects(a.sum(axis=0), b.sum(axis=0))
rng = np.random.default_rng(67001)
draws = [v[rng.integers(128, size=(20000, 128))].sum(axis=1) for v in (a, b)]
sample = effects(*draws)
valid = np.isfinite(sample).all(axis=1)
observed = [sum(r["score"] == 1 for r in g)/sum(r["score"] is not None for r in g) for g in groups]
np.testing.assert_allclose(sum(parts), observed[1]-observed[0])
summary = dict(panels={p: {"all": summarize(g), **{
    seat: summarize([r for r in g if r["candidate"] == seat]) for seat in ("p1", "p2")}}
    for p, g in zip(panels, groups)}, completed_game_rate_change=observed[1]-observed[0],
    frequency_then_conversion=parts.tolist(),
    paired_bootstrap_percentiles=np.quantile(sample[valid], [.025, .975], axis=0).tolist(),
    valid_draws=int(sum(valid)))
with (folder / "summary.json").open("x") as out:
    json.dump(summary, out, indent=2)
print(json.dumps(summary))
