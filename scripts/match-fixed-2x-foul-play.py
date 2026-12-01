"""One fixed, seat-swapped local panel against the pinned original Foul Play."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from collections import Counter
from functools import partial
import argparse
import importlib
import json
from pathlib import Path
import time

import numpy as np
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker, ROOT

schedule = importlib.import_module("run-free-turn")
RUN = ROOT / "artifacts/runs/f62-fixed-2x-foul-play-v1"
SIDES = ("p1", "p2")
POLICIES = {"maxcalibur": ("pokemon_search_top_mass", 200),
            "foul_play": ("pokemon_external_benchmark.foul_play", 100)}
ENGINE = "packages/search-match/worker.mjs"
PAIRS = 128


def game(job, *, output_dir=RUN, policies=POLICIES, search_namespace=RUN.name):
    family, candidate = job
    episode = family["episode"]
    folder = output_dir / f"{episode:03}-{candidate}"
    folder.mkdir()
    row = dict(episode=episode, candidate=candidate, score=None, outcome=None,
               decision_counts=Counter(), decision_seconds=Counter())
    with ExitStack() as stack:
        def worker(name, command):
            return stack.enter_context(JsonWorker(command, folder / f"{name}.stderr"))

        engine = worker("showdown", ["node", ENGINE])
        bots = {}
        for side in SIDES:
            policy = "maxcalibur" if side == candidate else "foul_play"
            module, budget = policies[policy]
            bots[side] = worker(policy, [str(ROOT / ".venv-f34-external/bin/python"), "-m", module])
            bots[side].request("start", side=side, search_time_ms=budget,
                               seed=derived_seed(search_namespace, "search", episode, side))
        frame = engine.request("start", seed=family["seed"], episode=episode)
        assert frame["provenance"]["teams"] == family["teams"]
        assert frame["provenance"]["seed"] == family["mechanics_seed"]
        with (folder / "actions.jsonl").open("x") as log:
            for _ in range(2000):
                seats = frame["seats"]
                if not frame["outcome"] and all(s["turn"] >= 240 and s["phase"] == "move" for s in seats.values()):
                    frame = engine.request("cutoff")
                if frame["outcome"]:
                    row["outcome"] = frame["outcome"]
                    if row["outcome"]["kind"] == "terminal":
                        row["score"] = row["outcome"]["rewards"][candidate]
                    break
                actions, ids = {}, {}
                for side, seat in seats.items():
                    env = seat["input"]
                    assert env["side"] == side
                    policy = "maxcalibur" if side == candidate else "foul_play"
                    args = dict(input=env)
                    if side == candidate:
                        args.update(legal_mask=seat["mask"], request_id=env["request_id"])
                    start = time.perf_counter()
                    try:
                        reply = bots[side].request("choose", **args)
                    except (RuntimeError, TimeoutError) as exc:
                        row["interruption"] = dict(policy=policy, turn=seat["turn"], error=str(exc))
                        break
                    elapsed = time.perf_counter() - start
                    if not env["pending"]:
                        assert reply == {"waiting": True}
                        continue
                    action = reply["action"]
                    assert reply["request_id"] == env["request_id"]
                    if type(action) is not int or not 0 <= action < len(seat["mask"]) or not seat["mask"][action]:
                        row["interruption"] = dict(policy=policy, turn=seat["turn"], error=f"illegal action {action}")
                        break
                    budget = policies[policy][1]
                    assert reply["search_time_ms"] == budget
                    if side == candidate and reply["selection"]["kind"] == "native-legal-root":
                        audit = reply["selection"]["audit"]
                        retained = audit["retained"]
                        top = max(retained, key=lambda entry: entry["mass"])["action"]
                        if policies["maxcalibur"][0] == "pokemon_teacher_revival.teacher":
                            assert "sampled_before_max" not in audit and action == audit["decision_action"]
                            assert any(r["action"] == action and r["choice"] == audit["decision"] for r in retained)
                            choices = row.setdefault("selection_counts", Counter())
                            choices["searched"] += 1
                            choices["multiple_actions"] += len({r["action"] for r in retained}) > 1
                            choices["different_from_top"] += action != top
                        else:
                            assert action == top
                        if policies["maxcalibur"][0] == "pokemon_stratified_search":
                            sample = reply["sampling"]
                            assert 0 <= sample["distinct"] <= min(sample["compatible"], sample["worlds"])
                            assert sample["worlds"] == reply["sampled_worlds"]
                            stats = row.setdefault("active_set_sampling", Counter())
                            stats["searches"] += 1
                            stats["worlds"] += sample["worlds"]
                            stats["multiple_compatible"] += sample["compatible"] > 1
                            stats["multiple_sampled"] += sample["distinct"] > 1
                    forced = side == candidate and reply["selection"]["kind"] != "native-legal-root"
                    assert reply["configured_search_total_ms"] == (0 if forced else 2 * budget)
                    actions[side], ids[side] = action, env["request_id"]
                    row["decision_counts"][policy] += 1
                    row["decision_seconds"][policy] += elapsed
                if "interruption" in row:
                    break
                frame = engine.request("step", actions=actions, request_ids=ids)
                print(json.dumps(dict(actions=actions, request_ids=ids)), file=log)
                if not all(r["accepted"] for r in frame["submitted"]):
                    row["interruption"] = dict(error="Showdown rejected a choice", submitted=frame["submitted"])
                    break
                assert {r["side"]: r["action"] for r in frame["submitted"]} == actions
                if candidate in actions:
                    bots[candidate].request("feedback", request_id=ids[candidate], accepted=True)
            else:
                row["interruption"] = dict(error="Decision frame cap")
    schedule.save(folder / "result.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--equal-budget", action="store_true",
                       help="run the F64 panel with fixed 2× search for both bots")
    panel.add_argument("--confirm-equal-budget", action="store_true",
                       help="repeat the equal-budget comparison on the fresh F66 panel")
    args = parser.parse_args()
    output = RUN
    policies = POLICIES.copy()
    if args.equal_budget or args.confirm_equal_budget:
        output = RUN.with_name("f64-equal-2x-foul-play-v1")
        policies["foul_play"] = (POLICIES["foul_play"][0], POLICIES["maxcalibur"][1])
        schedule.HISTORICAL = [*schedule.HISTORICAL, RUN.name, "f63-matched-1x-foul-play-v1"]
    confirmation = {}
    if args.confirm_equal_budget:
        reference = schedule.read(output / "plan.json")
        assert reference["policies"] == {k: list(v) for k, v in policies.items()}
        assert reference["opponent_commit"] == schedule.read(
            ROOT / "packages/external-benchmark/pin.json")["foul_play"]["commit"]
        schedule.HISTORICAL += [output.name, "f65-weighted-selection-v1"]
        confirmation = dict(reference=output.name, confirmation_rule=(
            "Use this fresh panel alone. Confirm an edge if the lower paired 95% bound exceeds 0.5."))
        output = RUN.with_name("f66-confirm-equal-2x-foul-play-v1")
    schedule.N, schedule.NS = PAIRS, output.name
    schedule.HISTORICAL = [*schedule.HISTORICAL, "f53-free-turn-v1", "f54-attack-value-v1",
                           "f55-close-attack-v1", "f57-reverse-ridge-v1", "f58-search-budget-v1",
                           "f59-search-budget-confirmation-v1", "f60-search-student-v1", "f61-adaptive-budget-v1"]
    families = schedule.schedule()
    output.mkdir(exist_ok=False)
    schedule.save(output / "plan.json", dict(families=families, policies=policies,
                  opponent_commit=schedule.read(ROOT/"packages/external-benchmark/pin.json")["foul_play"]["commit"],
                  cutoff_turn=240, parallel_games=8, unresolved="Bound every missing score on [0,1].",
                  interval="20,000 percentile bootstrap draws resampling whole team pairs.", **confirmation))
    jobs = [(family, seat) for family in families for seat in SIDES]
    play = partial(game, output_dir=output, policies=policies, search_namespace=output.name)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = []
        for row in pool.map(play, jobs):
            rows.append(row)
            if len(rows) % 32 == 0:
                print(f"{len(rows)} / {len(jobs)} games accounted for", flush=True)
    scores = np.array([row["score"] for row in rows], dtype=float).reshape(PAIRS, 2)
    low = np.nan_to_num(scores, nan=0).mean(axis=1)
    high = np.nan_to_num(scores, nan=1).mean(axis=1)
    draws = np.random.default_rng(62001).integers(PAIRS, size=(20000, PAIRS))
    report = dict(games=rows, wall_seconds=time.monotonic()-start,
                  score_bounds=[low.mean(), high.mean()],
                  paired_95=[np.quantile(low[draws].mean(axis=1), .025),
                             np.quantile(high[draws].mean(axis=1), .975)])
    schedule.save(output / "report.json", report)


if __name__ == "__main__":
    main()
