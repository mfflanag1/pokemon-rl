"""Evaluate the six final recent-opponent checkpoints on shared local, seat-balanced panels."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from pokemon_external_benchmark.engineering import run_game
from pokemon_full.learner import parameter_hash
from pokemon_full_train.learning import derived_seed
from pokemon_full_train.storage import ROOT, atomic_json, digest
from pokemon_sampling_diagnostic.actor import batched_actor
from pokemon_sampling_diagnostic.collector import Pool
from pokemon_sampling_diagnostic.common import SEEDS, read
from pokemon_sampling_diagnostic.preparation import catalog
from pokemon_structured_policy.checkpoint import load
from pokemon_structured_policy.common import state_hash

ARMS = ("control", "challenger")
SIDES = ("p1", "p2")
CELLS = tuple((seed, arm) for seed in SEEDS for arm in ARMS)
PAIR_COUNTS = {"foul-play": 32, "baseline-v1": 256}
NS = "f48-recent-opponents-local-evaluation-v1"
PIN = ROOT / "packages/external-benchmark/pin.json"
SOURCE = Path(__file__).resolve()


def ensure_document(path, value):
    """A resumed stage must have exactly the same inputs as its first launch."""
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Stored plan differs: {path}")
    else:
        atomic_json(path, value)


def previous_teams():
    keys = set(read(ROOT / "contracts/policy-reset-v1/external.json")["quarantined_team_keys"])
    for name in ("f41-teacher-revival/fixed-schedules-v1", "f42-sampling-diagnostic-preparation/schedules"):
        with (ROOT / "artifacts/reviews" / name / "team-identities.jsonl").open() as stream:
            for line in stream:
                keys.update(t["team_key"] for t in json.loads(line)["teams"])
    prior = read(ROOT / "artifacts/runs/f41-control-foul-play-local-v1/plan.json")
    keys.update(t["team_key"] for family in prior["families"] for t in family["teams"])
    for seed in SEEDS:
        old = read(ROOT / "artifacts/runs/f34-external-final-v1" / str(seed) / "result.json")
        keys.update(t["team_key"] for g in old["games"] for t in g["provenance"]["teams"])
    return keys


def prepare(output):
    forbidden = previous_teams()
    panels = {}
    for name, count in PAIR_COUNTS.items():
        team_seed = derived_seed(NS, "teams", name)
        jobs = [dict(seed=team_seed, episode=i, split="development", swap=False) for i in range(count)]
        proc = subprocess.run(
            ["node", "packages/teacher-assisted/schedules.mjs"],
            cwd=ROOT,
            text=True,
            input=json.dumps(jobs),
            capture_output=True,
            check=True,
        )
        families = [json.loads(line) for line in proc.stdout.splitlines()]
        if len(families) != count:
            raise ValueError("Unexpected schedule length")
        for requested, family in zip(jobs, families):
            if any(family[k] != v for k, v in requested.items()) or len(family["teams"]) != 2:
                raise ValueError("Schedule coordinate mismatch")
            for team in family["teams"]:
                if team["partition"] != "development" or team["team_key"] in forbidden:
                    raise ValueError("Team overlap or invalid partition; no resampling")
                forbidden.add(team["team_key"])
        panels[name] = families
    ensure_document(
        output / "schedules.json",
        {
            "namespace": NS,
            "source_sha256": digest(SOURCE),
            "pin_sha256": digest(PIN),
            "showdown_commit": read(ROOT / "showdown.pin.json")["commit"],
            "greedy_actor_sha256": digest(ROOT / "python/pokemon_sampling_diagnostic/actor.py"),
            "panels": panels,
        },
    )
    print(f"Fixed development families: {PAIR_COUNTS}", flush=True)


def checkpoints(training):
    plan_sha = digest(training / "plan.json")
    if not (training / "report.json").is_file():
        raise ValueError("Missing final training report")
    params, identities = {}, {}
    for seed, arm in CELLS:
        cell = training / str(seed) / arm
        folder = cell / "checkpoints/512"
        weights, adam, _ = load(folder, {"input_hash": plan_sha, "arm": arm, "seed": seed, "cohorts": 512})
        results = read(cell / "result.json")
        pointer_hash = digest(folder / "latest.json")
        if (
            int(adam[2]) != 4096
            or parameter_hash(weights) != results["final_parameter_hash"]
            or state_hash(weights, adam) != results["final_state_hash"]
            or pointer_hash != results["checkpoint_pointer_sha256"]
        ):
            raise ValueError(f"Final model mismatch: {seed}/{arm}")
        params[(seed, arm)] = weights
        identities[f"{seed}/{arm}"] = {
            "parameter_hash": results["final_parameter_hash"],
            "state_hash": results["final_state_hash"],
            "checkpoint_pointer_sha256": pointer_hash,
            "checkpoint_sha256": read(folder / "latest.json")["sha256"],
            "result_sha256": digest(cell / "result.json"),
        }
    return params, identities


def outcome_row(seed, arm, family, side, result, proof, reference, failed=False):
    if proof is not None:
        if (
            proof["teams"] != family["teams"]
            or proof["seed"] != family["mechanics_seed"]
            or proof["split"] != "development"
            or proof["swap"]
            or proof["reference_commit"] != reference
        ):
            raise ValueError("Observed seat/team/mechanics differ from fixed plan")
    elif not failed:
        raise ValueError("Missing provenance")
    if failed:
        label, score = "failed", None
    elif result["kind"] == "terminal":
        score = result["rewards"][side]
        label = {0: "loss", 0.5: "tie", 1: "win"}[score]
    elif result["kind"] == "administrative_cutoff":
        label, score = "cutoff", None
    else:
        raise ValueError("Unexpected outcome")
    return {
        "seed": seed,
        "arm": arm,
        "family": family["episode"],
        "learner_side": side,
        "outcome": label,
        "score": score,
        "turns": result.get("turns") if result else None,
    }


def foul_play(plan, root, params, cat):
    for i, family in enumerate(plan["families"]):
        seed_order = SEEDS[i % 3 :] + SEEDS[: i % 3]
        for s_index, seed in enumerate(seed_order):
            # Interleave arms by seat and alternate which arm is scheduled first.
            for side_index, side in enumerate(SIDES):
                other = SIDES[1 - side_index]
                fp_seed = derived_seed(NS, "original-pinned-foul-play", i, side)
                order = ARMS if (i + s_index + side_index) % 2 == 0 else tuple(reversed(ARMS))
                for arm in order:
                    folder = root / str(seed) / arm / f"{i:03d}-{side}"
                    path = folder / "result.json"
                    if not path.exists():
                        if folder.exists():
                            raise ValueError(f"Unfinished raw game requires inspection: {folder}")

                        def choose(player, index, history):
                            return batched_actor(
                                params[seed, arm], [player], [history], [0], [index], 2, cat, "greedy"
                            )[0][2]

                        try:
                            run_game(
                                folder,
                                run_seed=family["seed"],
                                episode_index=i,
                                swap=False,
                                external_side=other,
                                search_time_ms=100,
                                fp_seed=fp_seed,
                                max_turns=240,
                                learner=choose,
                                learner_uses_history=True,
                                purpose=NS,
                            )
                        except Exception:
                            if not path.is_file() or read(path).get("status") != "failed":
                                raise
                    game = read(path)
                    expected = {
                        "episode_index": i,
                        "run_seed": family["seed"],
                        "swap": False,
                        "external_side": other,
                        "fp_seed": fp_seed,
                        "purpose": NS,
                        "search_time_ms": 100,
                        "max_turns": 240,
                        "parallelism": 1,
                        "search_threads": 1,
                    }
                    if any(game[k] != v for k, v in expected.items()) or game["status"] not in (
                        "completed",
                        "failed",
                    ):
                        raise ValueError(f"Invalid saved Foul Play record: {path}")
                    failed = game["status"] == "failed"
                    row = outcome_row(
                        seed,
                        arm,
                        family,
                        side,
                        game["outcome"],
                        game.get("provenance"),
                        plan["showdown_commit"],
                        failed,
                    )
                    decisions = sum(len(step["actions"]) for step in game["steps"])
                    row.update(
                        decisions=decisions,
                        learner_decisions=sum(side in step["actions"] for step in game["steps"]),
                        rejected_attempts=sum(game["rejected_actions"].values()),
                        result_path=str(path.relative_to(root)),
                        result_sha256=digest(path),
                        game_index=None,
                        seconds=game["seconds"],
                    )
                    if failed:
                        row["error"] = game["error"]
                        print(f"Unresolved game {seed}/{arm}/{i}/{side}: {game['error']}", flush=True)
                    yield row


def baseline(plan, root, params, cat):
    families = plan["families"]
    for seed, arm in CELLS:
        cell = root / str(seed) / arm
        with Pool(cell / "workers", 8, cat, "greedy", time.time() + 3600 * 24) as pool:
            for first in range(0, len(families), 8):
                chunk = families[first : first + 8]
                specs = [
                    dict(
                        seed=f["seed"],
                        episode=f["episode"],
                        max_turns=240,
                        split="development",
                        swap=False,
                        opponent="baseline-v1",
                        learner_side=side,
                        actor_seed=derived_seed(NS, "baseline-v1", "actor"),
                    )
                    for f in chunk
                    for side in SIDES
                ]
                path = cell / f"chunk-{first:03d}.json"
                if not path.exists():
                    results, profile = pool.collect(params[seed, arm], specs)
                    if any(rows for rows, _ in results) or len(results) != len(specs):
                        raise ValueError("Unexpected games or learner rows in baseline panel")
                    atomic_json(path, {"specs": specs, "games": [g for _, g in results], "profile": profile})
                data = read(path)
                if specs != data["specs"] or len(data["games"]) != len(specs):
                    raise ValueError("Saved baseline schedules differ")
                raw_hash = digest(path)
                for j, (spec, game) in enumerate(zip(specs, data["games"])):
                    if any(
                        game[k] != spec[k] for k in ("episode", "swap", "learner_side", "opponent", "split")
                    ):
                        raise ValueError("Baseline seat/episode mismatch")
                    row = outcome_row(
                        seed,
                        arm,
                        chunk[j // 2],
                        spec["learner_side"],
                        game["outcome"],
                        game["provenance"],
                        plan["showdown_commit"],
                    )
                    row.update(
                        decisions=game["decisions"],
                        learner_decisions=len(game["actor_trace"]),
                        rejected_attempts=len(game["rejected_attempts"]),
                        result_path=str(path.relative_to(root)),
                        result_sha256=raw_hash,
                        game_index=j,
                    )
                    yield row


def summary(rows):
    counts = Counter(r["outcome"] for r in rows)
    bounds = np.asarray([[0.0, 1.0] if r["score"] is None else [r["score"], r["score"]] for r in rows])
    families = np.array([r["family"] for r in rows])
    grouped = np.array([bounds[families == i].mean(axis=0) for i in np.unique(families)])
    draws = np.random.default_rng(20261119).integers(len(grouped), size=(20000, len(grouped)))
    # Compute each endpoint separately to bound memory on the 256-family panel.
    interval = [
        float(np.quantile(grouped[:, k][draws].mean(axis=1), q)) for k, q in enumerate((0.025, 0.975))
    ]
    return {
        "outcomes": dict(counts),
        "games": len(rows),
        "team_pairs": len(grouped),
        "score_bounds": grouped.mean(axis=0).tolist(),
        "paired_bootstrap_95": interval,
        "decisions": sum(r["decisions"] for r in rows),
        "learner_decisions": sum(r["learner_decisions"] for r in rows),
        "rejected_attempts": sum(r["rejected_attempts"] for r in rows),
    }


def evaluate(name, training, output):
    started = time.monotonic()
    schedule_path = output / "schedules.json"
    fixed = read(schedule_path)
    if (
        digest(SOURCE) != fixed["source_sha256"]
        or digest(PIN) != fixed["pin_sha256"]
        or digest(ROOT / "python/pokemon_sampling_diagnostic/actor.py") != fixed["greedy_actor_sha256"]
        or fixed["showdown_commit"] != read(ROOT / "showdown.pin.json")["commit"]
    ):
        raise ValueError("Prepared evaluation implementation changed")
    params, identities = checkpoints(training)
    cat = catalog()
    stage = output / name
    stage.mkdir(parents=True, exist_ok=True)
    plan = {
        "opponent": name,
        "families": fixed["panels"][name],
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "namespace": NS,
        "policy": "F42 greedy",
        "showdown_commit": fixed["showdown_commit"],
        "schedules_sha256": digest(schedule_path),
        "training_plan_sha256": digest(training / "plan.json"),
        "training_report_sha256": digest(training / "report.json"),
        "checkpoints": identities,
        "expected_games": len(CELLS) * 2 * PAIR_COUNTS[name],
        "turn_cap": 240,
        "raw_pin_sha256": fixed["pin_sha256"],
        "search_time_ms": 100 if name == "foul-play" else None,
        "simultaneous_games": 1 if name == "foul-play" else 8,
    }
    ensure_document(stage / "plan.json", plan)
    if (stage / "report.json").exists():
        report = read(stage / "report.json")
        if report["plan_sha256"] != digest(stage / "plan.json") or report["games_sha256"] != digest(
            stage / "games.jsonl"
        ):
            raise ValueError("Existing report linkage mismatch")
        print(f"{name}: verified existing report; no games launched", flush=True)
        return
    fn = foul_play if name == "foul-play" else baseline
    rows = []
    ledger = stage / "games.jsonl"
    tmp = ledger.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as f:
        for row in fn(plan, stage, params, cat):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 12 == 0 or len(rows) == plan["expected_games"]:
                f.flush()
                elapsed = time.monotonic() - started
                atomic_json(
                    stage / "progress.json",
                    {
                        "games": len(rows),
                        "target": plan["expected_games"],
                        "elapsed_seconds_this_invocation": elapsed,
                        "last_coordinate": [row[k] for k in ("seed", "arm", "family", "learner_side")],
                    },
                )
                if len(rows) % 48 == 0:
                    print(f"{name}: {len(rows)}/{plan['expected_games']} scheduled games", flush=True)
    coords = {(r["seed"], r["arm"], r["family"], r["learner_side"]) for r in rows}
    if len(coords) != plan["expected_games"] or len(rows) != len(coords):
        raise ValueError("Evaluation inventory mismatch")
    os.replace(tmp, ledger)
    groups = {
        arm: {
            "pooled": summary([r for r in rows if r["arm"] == arm]),
            "seeds": {
                str(seed): summary([r for r in rows if r["arm"] == arm and r["seed"] == seed])
                for seed in SEEDS
            },
        }
        for arm in ARMS
    }
    report = {
        "status": "complete" if all(r["outcome"] != "failed" for r in rows) else "panel_with_failed_games",
        "opponent": name,
        "games": len(rows),
        "plan_sha256": digest(stage / "plan.json"),
        "games_sha256": digest(ledger),
        "elapsed_seconds_this_invocation": time.monotonic() - started,
        "arms": groups,
    }
    atomic_json(stage / "report.json", report)
    print(f"{name}: {report['status']}, {len(rows)} games", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *PAIR_COUNTS))
    parser.add_argument(
        "--training", type=Path, default=ROOT / "artifacts/runs/f48-recent-opponents-training-v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/runs/f48-recent-opponents-evaluation-v1"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    with (output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            prepare(output)
        else:
            evaluate(args.stage, args.training.resolve(), output)


if __name__ == "__main__":
    main()
