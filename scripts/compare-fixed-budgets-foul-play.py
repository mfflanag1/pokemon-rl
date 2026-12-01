"""Run the matched 1× arm on the F62 schedule and compare both search budgets."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import importlib
import time
import argparse

import numpy as np

match = importlib.import_module("match-fixed-2x-foul-play")
read, save = match.schedule.read, match.schedule.save


def score_limits(rows):
    scores = np.array([r["score"] for r in rows], dtype=float).reshape(match.PAIRS, 2)
    return [np.nan_to_num(scores, nan=v).mean(axis=1) for v in (0, 1)]


def main():
    parser = argparse.ArgumentParser(description="Matched Maxcalibur comparisons against pinned Foul Play")
    parser.add_argument("--weighted-selection", action="store_true",
                        help="compare weighted selection to top-ranked selection on the F64 equal-budget panel")
    weighted = parser.parse_args().weighted_selection
    source = match.RUN.with_name("f64-equal-2x-foul-play-v1") if weighted else match.RUN
    output = source.with_name("f65-weighted-selection-v1" if weighted else "f63-matched-1x-foul-play-v1")
    plan = read(source / "plan.json")
    reference = read(source / "report.json")
    assert read(source / "verification.json")["gamesReplayed"] == 2 * match.PAIRS
    assert plan["opponent_commit"] == read(match.ROOT/"packages/external-benchmark/pin.json")["foul_play"]["commit"]
    expected = {k: list(v) for k, v in match.POLICIES.items()}
    if weighted:
        expected["foul_play"][1] = 200
    assert plan["policies"] == expected
    variant = ["pokemon_teacher_revival.teacher", 200] if weighted else [expected["maxcalibur"][0], 100]
    policies = {**plan["policies"], "maxcalibur": variant}
    jobs = [(f, s) for f in plan["families"] for s in match.SIDES]
    assert [(f["episode"], s) for f, s in jobs] == [(r["episode"], r["candidate"]) for r in reference["games"]]
    assert len(jobs) == 2 * match.PAIRS
    output.mkdir(exist_ok=False)
    hashes = {p: hashlib.sha256((source/p).read_bytes()).hexdigest()
              for p in ("plan.json", "report.json", "verification.json")}
    save(output / "plan.json", {**plan, "policies": policies, "reference_sha256": hashes,
         "search_seed_namespace": source.name,
         "contrast": ("Top-ranked minus weighted selection, both at 2x against 2x original Foul Play."
                      if weighted else "2x minus 1x against original Foul Play.")
                     + " Resample both seats and both conditions together."})
    play = partial(match.game, output_dir=output, policies=policies, search_namespace=source.name)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=plan["parallel_games"]) as pool:
        rows = []
        for row in pool.map(play, jobs):
            rows.append(row)
            if len(rows) % 64 == 0:
                print(f"{len(rows)} / {len(jobs)} games accounted for", flush=True)
    wall = time.monotonic() - start
    lo1, hi1 = score_limits(rows)
    lo2, hi2 = score_limits(reference["games"])
    draws = np.random.default_rng(63001).integers(match.PAIRS, size=(20000, match.PAIRS))

    def interval(low, high):
        return [np.quantile(low[draws].mean(axis=1), .025),
                np.quantile(high[draws].mean(axis=1), .975)]

    save(output / "report.json", dict(games=rows, wall_seconds=wall,
         score_bounds=[lo1.mean(), hi1.mean()], paired_95=interval(lo1, hi1),
         difference_bounds=[(lo2 - hi1).mean(), (hi2 - lo1).mean()],
         difference_paired_95=interval(lo2 - hi1, hi2 - lo1)))


if __name__ == "__main__":
    main()
