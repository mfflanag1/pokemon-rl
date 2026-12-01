"""Arena lab (Rex): a game's decisions, the bots' minds at one of them, and paired position forks. Local CPU.

    .venv-f34-external/bin/python python/arena_lab.py decisions ROOT GAME
    .venv-f34-external/bin/python python/arena_lab.py mind ROOT GAME STEP [SEED]
    .venv-f34-external/bin/python python/arena_lab.py fork JOB.json

ROOT is a match arm (a folder with plan.json and NNN-pX game folders); STEP indexes
the game's actions.jsonl. `mind` restores the position and asks Maxcalibur (its own
engine build) for its root candidates, and asks Foul Play what it would play in
Maxcalibur's seat. `fork` plays the rest of the game from STEP once per branch and
continuation seed; branches share each seed, so a difference isolates the choice.
Every fork game is written like a match game (actions.jsonl, result.json, plus
fork.json and game.json) so the Theater can replay it.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import uuid

from pokemon_teacher_runtime.transport import JsonWorker, ROOT

SIDES = ("p1", "p2")
PY = str(ROOT / ".venv-f34-external/bin/python")
REVIEWS = ROOT / "artifacts/reviews"
OVERLAYS = {"pokemon_battle_worker": REVIEWS / "f72-search-profile-v1/candidate",
            "pokemon_tera_option": REVIEWS / "f74-replay-policy-v1/candidate",
            "pokemon_second_look": REVIEWS / "f72-search-profile-v1/candidate"}
SCRATCH = Path.home() / ".cache/maxcalibur-arena/lab"


def read(path):
    return json.loads(Path(path).read_text())


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def integer(*parts):
    return int(digest(*parts)[:8], 16)


def arm(root):
    """(plan, maxcalibur module, budget) for a match arm."""
    root = Path(root)
    plan = read(root / "plan.json")
    policies = plan.get("policies") or read(root.parent / "plan.json").get("policies") or {}
    module, budget = (policies.get("maxcalibur") or ["pokemon_battle_worker", 200])[:2]
    return plan, module, budget


def game(root, name):
    root = Path(root)
    folder = root / name
    meta = folder / "game.json"
    plan, module, budget = arm(root)
    if meta.exists():
        g = read(meta)
        family, episode = g["family"], g["episode"]
    else:
        episode = int(name.split("-")[0])
        family = plan["families"][episode]
    records = [json.loads(l) for l in (folder / "actions.jsonl").read_text().splitlines() if l.strip()]
    return dict(root=root, name=name, side=name.split("-")[1], episode=episode, family=family,
                records=records, module=module, budget=budget)


def engine(stack, folder):
    return stack.enter_context(JsonWorker(["node", "packages/search-match/fork-worker.mjs"], folder / "engine.stderr"))


def bot(stack, folder, label, overlay, side, candidate, budget, seed, history):
    worker = stack.enter_context(JsonWorker([PY, str(ROOT / "python/arena_bot.py"), str(overlay) if overlay else "-"],
                                            folder / f"{label}.stderr", timeout=120))
    ack = worker.request("start", side=side, candidate=candidate, budget=budget, seed=seed, history=history)
    assert ack["restored"] == len(history)
    return worker


def prefix(g, eng, upto):
    """Replay the first `upto` recorded steps; return the frame before step `upto` and both seats' histories."""
    frame = eng.request("start", episode=g["episode"], seed=g["family"]["seed"])
    assert frame["provenance"]["teams"] == g["family"]["teams"]
    history = {s: [] for s in SIDES}
    for command in g["records"][:upto]:
        for s in SIDES:
            history[s].append((frame["seats"][s], command["actions"].get(s)))
        frame = eng.request("step", **command)
    return frame, history


def decisions(root, name):
    g = game(root, name)
    folder = SCRATCH / uuid.uuid4().hex
    out = []
    try:
        with ExitStack() as stack:
            eng = engine(stack, folder)
            frame = eng.request("start", episode=g["episode"], seed=g["family"]["seed"])
            for i, command in enumerate(g["records"]):
                seat = frame["seats"][g["side"]]
                out.append(dict(step=i, turn=seat["turn"], phase=seat["phase"], pending=seat["input"]["pending"],
                                actions=command["actions"]))
                frame = eng.request("step", **command)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return dict(game=name, side=g["side"], module=g["module"], decisions=out)


def mind(root, name, step, seed=0):
    g = game(root, name)
    side = g["side"]
    folder = SCRATCH / uuid.uuid4().hex
    started = time.perf_counter()
    try:
        with ExitStack() as stack:
            eng = engine(stack, folder)
            frame, history = prefix(g, eng, step)
            seat = frame["seats"][side]
            if not seat["input"]["pending"]:
                raise ValueError("Maxcalibur has no decision at this step")
            choose_seed = integer("mind", name, step, seed)
            jobs = {"maxcalibur": (OVERLAYS.get(g["module"]), True), "foul_play": (None, False)}

            def ask(label):
                overlay, candidate = jobs[label]
                b = bot(stack, folder, label, overlay, side, candidate, g["budget"], integer(label, name, seed),
                        history[side])
                return b.request("choose", seat=seat, seed=choose_seed)
            with ThreadPoolExecutor(2) as pool:
                replies = dict(zip(jobs, pool.map(ask, jobs)))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    recorded = g["records"][step]["actions"]
    labels = {c["action"]: c["choice"] for c in replies["maxcalibur"]["mind"]["candidates"] if c.get("action") is not None}
    return dict(game=name, step=step, turn=seat["turn"], phase=seat["phase"], side=side, module=g["module"],
                engine=str(OVERLAYS.get(g["module"]) or "default"), recorded=recorded.get(side),
                recorded_label=labels.get(recorded.get(side)), opponent_action=recorded.get("p2" if side == "p1" else "p1"),
                maxcalibur=replies["maxcalibur"], foul_play_in_seat=replies["foul_play"],
                seconds=time.perf_counter() - started)


def continuation(g, step, action, k, shared, folder):
    side = g["side"]
    folder.mkdir(parents=True)
    mechanics = "sodium," + digest(shared, "mechanics", k)
    (folder / "game.json").write_text(json.dumps(dict(episode=g["episode"], family=g["family"], source=str(g["root"]),
                                                      source_game=g["name"], step=step, candidate=side)))
    (folder / "fork.json").write_text(json.dumps(dict(at=step, seed=mechanics)))
    log = (folder / "actions.jsonl").open("x")
    for command in g["records"][:step]:
        print(json.dumps(command), file=log)
    log.flush()
    with ExitStack() as stack:
        stack.callback(log.close)
        eng = engine(stack, folder)
        frame, history = prefix(g, eng, step)
        assert eng.request("fork", seed=mechanics)["after"] == mechanics
        actions = {**g["records"][step]["actions"], side: action}
        for s in SIDES:
            history[s].append((frame["seats"][s], actions.get(s)))

        def step_with(actions):
            ids = {s: frame["seats"][s]["input"]["request_id"] for s in actions}
            cmd = dict(actions=actions, request_ids=ids)
            nxt = eng.request("step", **cmd)
            if not all(r["accepted"] for r in nxt["submitted"]):
                raise RuntimeError("Showdown rejected a choice")
            print(json.dumps(cmd), file=log)
            log.flush()
            return nxt
        frame = step_with(actions)
        bots = {s: bot(stack, folder, "maxcalibur" if s == side else "foul_play",
                       OVERLAYS.get(g["module"]) if s == side else None, s, s == side, g["budget"],
                       integer(shared, k, s), history[s]) for s in SIDES}
        for _ in range(2000):
            if not frame["outcome"] and all(v["phase"] == "move" and v["turn"] >= 240 for v in frame["seats"].values()):
                frame = eng.request("cutoff")
            if frame["outcome"]:
                out = frame["outcome"]
                return dict(outcome=out, score=out["rewards"][side] if out["kind"] == "terminal" else None)
            actions = {}
            for s in SIDES:
                v = frame["seats"][s]
                choice = bots[s].request("choose", seat=v, seed=integer(shared, k, s, v["turn"], v["input"]["request_id"]))
                if v["input"]["pending"]:
                    actions[s] = choice["action"]
            frame = step_with(actions)
    raise RuntimeError("Decision frame limit")


def fork(job_path):
    job_path = Path(job_path)
    job = read(job_path)
    out = job_path.parent
    g = game(job["root"], job["game"])
    shared = job["id"]
    tasks = [(b, k) for k in range(job["seeds"]) for b in job["branches"]]
    if not (out / "plan.json").exists():          # lets `mind` and the Theater treat the fork like a match arm
        (out / "plan.json").write_text(json.dumps(dict(policies={"maxcalibur": [g["module"], g["budget"]]},
                                                       fork_of=str(g["root"]), game=g["name"], step=job["step"])))
    progress = out / "progress.jsonl"
    started = time.time()

    def run(task):
        b, k = task
        folder = out / f"{b['key']}-{k:02}"
        try:
            row = continuation(g, job["step"], b["action"], k, shared, folder)
        except Exception as exc:  # recorded, never fatal to the other branches
            row = dict(outcome=None, score=None, error=repr(exc))
        row.update(branch=b["key"], seed=k, game=folder.name)
        (folder / "result.json").write_text(json.dumps(row))
        with progress.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        return row
    with ThreadPoolExecutor(job.get("parallel", 6)) as pool:
        rows = list(pool.map(run, tasks))
    summary = dict(job=job, elapsed=time.time() - started, branches={})
    for b in job["branches"]:
        scores = [r["score"] for r in rows if r["branch"] == b["key"] and r["score"] is not None]
        summary["branches"][b["key"]] = dict(label=b["label"], action=b["action"], wins=sum(scores), n=len(scores))
    if len(job["branches"]) == 2:
        a, c = (b["key"] for b in job["branches"])
        by = {(r["branch"], r["seed"]): r["score"] for r in rows}
        diffs = [by[(c, k)] - by[(a, k)] for k in range(job["seeds"])
                 if by.get((a, k)) is not None and by.get((c, k)) is not None]
        summary["paired"] = dict(n=len(diffs), mean=sum(diffs) / len(diffs) if diffs else None,
                                 flips_up=sum(d > 0 for d in diffs), flips_down=sum(d < 0 for d in diffs))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    op, *args = sys.argv[1:]
    if op == "decisions":
        result = decisions(*args)
    elif op == "mind":
        result = mind(args[0], args[1], int(args[2]), int(args[3]) if len(args) > 3 else 0)
    elif op == "fork":
        result = fork(args[0])
    else:
        raise SystemExit(__doc__)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
