"""Where is Maxcalibur's search undecided? A read-only pass over card A2's logged decisions.

    python3 scripts/arena-a2-mind-analysis.py [--out RESULT.json]

A2's two arms (current, Tera value) played the same 768 team pairs, seats and mechanics seeds,
and the engine is deterministic given the actions. So until the first action that differs,
the two games of a pair are the same position seen twice: every Maxcalibur decision up to
that point is a test-retest of its timed search. This script reports
1. how often the bot's top two candidates are close (runner-up within 75% of the top);
2. how often the same position gets a different action on the second look, by margin;
3. at the first Maxcalibur-only divergence, which branch went on to win (by kind of choice,
   and whether the option with more visits pooled over both looks did better).
No battles are played. Intervals: 5,000 bootstrap draws of whole team pairs.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[1] / "artifacts/runs/arena-a2-tera-value-768"
ARMS = ("current", "challenger")


def load(arm, name):
    d = ROOT / arm / name
    try:
        res = json.loads((d / "result.json").read_text())
        acts = [json.loads(x) for x in (d / "actions.jsonl").read_text().splitlines() if x.strip()]
        mind = {}
        for x in (d / "mind.jsonl").read_text().splitlines():
            r = json.loads(x)
            if r["policy"] == "maxcalibur":
                mind[r["request_id"]] = r
    except FileNotFoundError:
        return None
    return res, acts, mind


def kind(choice):
    return "switch" if choice.startswith("switch ") else "tera" if choice.endswith("-tera") else "move"


def margin(row):
    c = row.get("candidates") or []
    return c[1][2] / c[0][2] if len(c) > 1 and c[0][2] > 0 else 0.0


def bucket(r):
    return "<0.25" if r < .25 else "0.25-0.50" if r < .5 else "0.50-0.75" if r < .75 else ">=0.75 (close)"


def situation(row):
    kinds = {kind(c[0]) for c in row.get("candidates") or []}
    return "forced/single" if len(row.get("candidates") or []) < 2 else "replacement" if kinds == {"switch"} else "turn"


def boot(rows, draws=5000, seed=1):
    """rows: (team pair, value). Mean and 95% interval, resampling whole team pairs."""
    by = defaultdict(list)
    for key, v in rows:
        by[key].append(v)
    keys = list(by)
    if not keys:
        return None
    mean = sum(v for _, v in rows) / len(rows)
    rng = random.Random(seed)
    sums = [(sum(by[k]), len(by[k])) for k in keys]
    out = []
    for _ in range(draws):
        s = n = 0
        for _ in keys:
            a, b = sums[rng.randrange(len(sums))]
            s += a
            n += b
        out.append(s / n)
    out.sort()
    return dict(n=len(rows), mean=round(100 * mean, 1), lo=round(100 * out[int(.025 * draws)], 1),
                hi=round(100 * out[int(.975 * draws)], 1))


def main():
    names = sorted(p.name for p in (ROOT / "current").iterdir() if p.is_dir() and (ROOT / "challenger" / p.name).is_dir())
    describe = Counter()            # (situation, bucket) over the current arm's decisions
    top2 = Counter()                # kinds of the top two candidates in close calls on ordinary turns
    retest = defaultdict(lambda: [0, 0])   # (situation, bucket) -> [looks, flips]
    retest_turn = defaultdict(lambda: [0, 0])
    first = Counter()               # who diverged first
    flips = []                      # one record per Maxcalibur-only first divergence
    baseline = []                   # Foul Play-only first divergences: arm difference should be ~0
    outcome_diff = [0, 0]
    close_by_result = defaultdict(lambda: [0, 0])
    pairs_used = 0
    for name in names:
        a, b = load("current", name), load("challenger", name)
        if not a or not b:
            continue
        for row in a[2].values():
            sit = situation(row)
            describe[sit, bucket(margin(row))] += 1
            if sit == "turn" and margin(row) >= .75:
                top2[" vs ".join(sorted((kind(row["candidates"][0][0]), kind(row["candidates"][1][0]))))] += 1
                close_by_result[a[0].get("score")][0] += 1
            if sit == "turn":
                close_by_result[a[0].get("score")][1] += 1
        if any((r[0].get("outcome") or {}).get("kind") != "terminal" for r in (a, b)):
            continue
        pairs_used += 1
        seat = a[0]["candidate"]
        foe = "p2" if seat == "p1" else "p1"
        team = name.split("-")[0]
        sa, sb = a[0]["score"], b[0]["score"]
        outcome_diff[0] += 1
        outcome_diff[1] += sa != sb
        for i in range(max(len(a[1]), len(b[1]))):
            if i >= len(a[1]) or i >= len(b[1]):
                first["one game ended (same actions so far)"] += 1
                break
            xa, xb = a[1][i]["actions"], b[1][i]["actions"]
            ra, rb = a[2].get(a[1][i]["request_ids"].get(seat)), b[2].get(b[1][i]["request_ids"].get(seat))
            mine, theirs = xa.get(seat) != xb.get(seat), xa.get(foe) != xb.get(foe)
            if seat in xa and seat in xb and ra and rb:
                key = situation(ra), bucket(margin(ra))
                retest[key][0] += 1
                retest[key][1] += mine
                t = "turn 1" if ra["turn"] <= 1 else "turns 2-5" if ra["turn"] <= 5 else "turns 6-15" if ra["turn"] <= 15 else "turn 16+"
                retest_turn[t][0] += 1
                retest_turn[t][1] += mine
            if not (mine or theirs):
                continue
            first["Maxcalibur only" if mine and not theirs else "Foul Play only" if theirs and not mine else "both"] += 1
            if theirs and not mine:
                baseline.append((team, sa - sb))
            if mine and not theirs and ra and rb:
                share = [{c[1]: c[2] for c in r["candidates"]} for r in (ra, rb)]
                pa, pb = xa[seat], xb[seat]
                pooled = [sum(s.get(p, 0.) for s in share) / 2 for p in (pa, pb)]
                flips.append(dict(team=team, turn=ra["turn"], sit=situation(ra), kinds=(kind(ra["decision"]), kind(rb["decision"])),
                                  choices=(ra["decision"], rb["decision"]), scores=(sa, sb), pooled=pooled,
                                  margins=(margin(ra), margin(rb))))
            break
        else:
            first["identical games"] += 1

    def contrast(pick, rows=None):
        """pick(flip) -> index (0 current, 1 challenger) of the branch counted as 'A', or None to skip."""
        vals = []
        for f in rows or flips:
            k = pick(f)
            if k is not None:
                vals.append((f["team"], f["scores"][k] - f["scores"][1 - k]))
        return boot(vals)

    def has(x, y):
        return lambda f: None if set(f["kinds"]) != {x, y} or x == y else f["kinds"].index(x)

    total = sum(describe.values())
    out = dict(
        pairs=pairs_used, games_per_arm=len(names),
        decisions_current_arm=total,
        decision_mix={f"{s} | {m}": n for (s, m), n in sorted(describe.items())},
        close_share_on_turns=round(sum(n for (s, m), n in describe.items() if s == "turn" and m.startswith(">=")) /
                                   max(1, sum(n for (s, _), n in describe.items() if s == "turn")), 4),
        close_share_on_replacements=round(sum(n for (s, m), n in describe.items() if s == "replacement" and m.startswith(">=")) /
                                          max(1, sum(n for (s, _), n in describe.items() if s == "replacement")), 4),
        close_calls_top2_kinds=dict(top2.most_common()),
        close_share_by_result={str(k): round(v[0] / max(1, v[1]), 4) for k, v in close_by_result.items()},
        paired_games_with_different_winner=round(outcome_diff[1] / max(1, outcome_diff[0]), 4),
        first_divergence=dict(first),
        retest={f"{s} | {m}": dict(looks=v[0], flips=v[1], flip_rate=round(v[1] / max(1, v[0]), 4)) for (s, m), v in sorted(retest.items())},
        retest_by_turn={k: dict(looks=v[0], flips=v[1], flip_rate=round(v[1] / max(1, v[0]), 4)) for k, v in retest_turn.items()},
        retest_all=dict(looks=sum(v[0] for v in retest.values()), flips=sum(v[1] for v in retest.values())),
        flips=len(flips),
        flip_kinds=dict(Counter(" vs ".join(sorted(f["kinds"])) for f in flips).most_common()),
        flip_turns=dict(Counter("turn 1" if f["turn"] <= 1 else "turns 2-5" if f["turn"] <= 5 else "turns 6-15" if f["turn"] <= 15 else "turn 16+" for f in flips)),
        flip_was_close_in_either_look=round(sum(max(f["margins"]) >= .75 for f in flips) / max(1, len(flips)), 4),
        contrasts={
            "Foul Play-only divergences: current minus challenger (noise baseline)": boot(baseline),
            "Maxcalibur-only divergences: current minus challenger": contrast(lambda f: 0),
            "pooled favourite minus the other pick": contrast(lambda f: None if f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            # Checks on the line above: the arms differ (Tera value), so split by which arm held the favourite.
            "pooled favourite, when the current arm played it": contrast(lambda f: 0 if f["pooled"][0] > f["pooled"][1] else None),
            "pooled favourite, when the Tera-value arm played it": contrast(lambda f: 1 if f["pooled"][1] > f["pooled"][0] else None),
            "pooled favourite, no Tera choice involved": contrast(
                lambda f: None if "tera" in f["kinds"] or f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            "pooled favourite, turns 1-5": contrast(
                lambda f: None if f["turn"] > 5 or f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            "pooled favourite, turn 6+": contrast(
                lambda f: None if f["turn"] <= 5 or f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            "pooled favourite, current arm's look was a close call (the proposed trigger)": contrast(
                lambda f: None if f["margins"][0] < .75 or f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            "pooled favourite, clear (pooled share ratio < 0.75)": contrast(
                lambda f: None if min(f["pooled"]) >= .75 * max(f["pooled"]) else int(f["pooled"][1] > f["pooled"][0])),
            "pooled favourite, near tie (ratio >= 0.75)": contrast(
                lambda f: None if min(f["pooled"]) < .75 * max(f["pooled"]) or f["pooled"][0] == f["pooled"][1] else int(f["pooled"][1] > f["pooled"][0])),
            "move minus switch (ordinary turns)": contrast(has("move", "switch")),
            "tera minus plain move": contrast(has("tera", "move")),
            "tera minus switch": contrast(has("tera", "switch")),
            "stay (move or tera) minus switch": contrast(lambda f: None if f["sit"] != "turn" or (f["kinds"][0] == "switch") == (f["kinds"][1] == "switch")
                                                          else int(f["kinds"][0] == "switch")),
            "stay minus switch, turns 1-5": contrast(lambda f: None if f["turn"] > 5 or f["sit"] != "turn" or (f["kinds"][0] == "switch") == (f["kinds"][1] == "switch")
                                                      else int(f["kinds"][0] == "switch")),
            "stay minus switch, turn 6+": contrast(lambda f: None if f["turn"] <= 5 or f["sit"] != "turn" or (f["kinds"][0] == "switch") == (f["kinds"][1] == "switch")
                                                    else int(f["kinds"][0] == "switch")),
        },
        examples=[dict(team=f["team"], turn=f["turn"], choices=f["choices"], scores=f["scores"],
                       pooled=[round(p, 3) for p in f["pooled"]]) for f in flips[:8]],
    )
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
