"""Compare one 4× vs 2× decision after a first-knockout deficit, then resume 2×."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import hashlib
import json
import time

from pokemon_teacher_runtime.transport import JsonWorker, ROOT

OUT = ROOT / "artifacts/runs/f68-recovery-search-v1"
INDEX = ROOT / "artifacts/reviews/f67-first-knockout-v1/games.json"
SIDES = ("p1", "p2")
REPEATS = 4


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, allow_nan=False)


def seed(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def integer(*parts):
    return int(seed(*parts)[:8], 16)


def prefix(case, family, records, engine, after_replacement=None):
    frame = engine.request("start", episode=case["episode"], seed=family["seed"])
    assert frame["provenance"]["teams"] == family["teams"] and frame["provenance"]["seed"] == family["mechanics_seed"]
    side = case["candidate"]
    history = {s: [] for s in SIDES}
    turn = 0
    own = opposing = 0
    for i, command in enumerate(records):
        seat = frame["seats"][side]
        for msg in seat["input"]["protocol"]:
            if msg.startswith("|turn|"):
                turn = int(msg[6:])
            if msg.startswith("|faint|"):
                assert turn >= case["turn"]
                if msg.startswith("|faint|" + side):
                    own += 1
                else:
                    opposing += 1
        if seat["input"]["pending"]:
            if after_replacement is None and own > opposing:
                return i, frame, history
            if i == after_replacement:
                assert own > opposing and seat["phase"] == "replace" and command["actions"][side] >= 8
            if after_replacement is not None and i > after_replacement and seat["phase"] == "move":
                return i, frame, history
        for s in SIDES:
            history[s].append((frame["seats"][s], command["actions"].get(s)))
        frame = engine.request("step", **command)
        assert {r["side"]: r["action"] for r in frame["submitted"] if r["accepted"]} == command["actions"]
    raise ValueError("No actionable request during the first deficit")


def engine_worker(stack, folder):
    return stack.enter_context(JsonWorker(["node", "packages/search-match/fork-worker.mjs"], folder/"engine.stderr"))


def bot_worker(stack, folder, side, case, history, budget, shared):
    worker = stack.enter_context(JsonWorker([str(ROOT/".venv-f34-external/bin/python"), "-m",
        "pokemon_recovery_fork"], folder / f"{side}-{budget}.stderr"))
    ack = worker.request("start", side=side, candidate=side == case["candidate"], budget=budget,
                         seed=integer(shared, side), history=history)
    assert ack["restored"] == len(history)
    return worker


def step(engine, frame, actions):
    ids = {s: frame["seats"][s]["input"]["request_id"] for s in actions}
    cmd = dict(actions=actions, request_ids=ids)
    frame = engine.request("step", **cmd)
    assert {r["side"]: r["action"] for r in frame["submitted"] if r["accepted"]} == actions
    return frame, cmd


def continuation(case, family, records, index, focal_action, shared, folder, after_replacement=None):
    folder.mkdir()
    side = case["candidate"]
    mechanics = "sodium," + seed(shared, "mechanics")
    with ExitStack() as stack:
        engine = engine_worker(stack, folder)
        i, frame, histories = prefix(case, family, records, engine, after_replacement)
        assert i == index
        assert engine.request("fork", seed=mechanics)["after"] == mechanics
        actions = {**records[i]["actions"], side: focal_action}
        for s in SIDES:
            histories[s].append((frame["seats"][s], actions.get(s)))
        frame, cmd = step(engine, frame, actions)
        bots = {s: bot_worker(stack, folder, s, case, histories[s], 200, shared) for s in SIDES}
        with (folder/"actions.jsonl").open("x") as log:
            print(json.dumps(cmd), file=log)
            for _ in range(2000):
                if not frame["outcome"] and all(s["phase"] == "move" and s["turn"] >= 240 for s in frame["seats"].values()):
                    frame = engine.request("cutoff")
                if frame["outcome"]:
                    out = frame["outcome"]
                    return dict(outcome=out, score=out["rewards"][side] if out["kind"] == "terminal" else None)
                actions = {}
                for s in SIDES:
                    v = frame["seats"][s]
                    choice = bots[s].request("choose", seat=v, seed=integer(shared, s, v["turn"], v["input"]["request_id"]))
                    if v["input"]["pending"]:
                        actions[s] = choice["action"]
                    else:
                        assert choice == {"waiting": True}
                frame, cmd = step(engine, frame, actions)
                print(json.dumps(cmd), file=log)
    raise RuntimeError("Decision frame limit")


def compare(job):
    case, family, output, after_replacement = job
    panel, episode, side = case["panel"], case["episode"], case["candidate"]
    name = f"{panel[:3]}-{episode:03}-{side}"
    folder = output/name
    folder.mkdir()
    source = ROOT/"artifacts/runs"/panel/f"{episode:03}-{side}"/"actions.jsonl"
    records = [json.loads(line) for line in source.read_text().splitlines()]
    row = dict(id=name, panel=panel, episode=episode, candidate=side,
               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), branches=[])
    try:
        with ExitStack() as stack:
            i, frame, histories = prefix(case, family, records, engine_worker(stack, folder), after_replacement)
            v = frame["seats"][side]
            row.update(index=i, turn=v["turn"], phase=v["phase"], legal_count=sum(v["mask"]),
                       recorded_action=records[i]["actions"][side])
            choices = {}
            namespace = name if after_replacement is None else "next-move-" + name
            for budget in (200, 400):
                bot = bot_worker(stack, folder, side, case, histories[side], budget, namespace)
                before = time.perf_counter()
                choice = bot.request("choose", seat=v, seed=integer(namespace, "focal"))
                choices[str(budget)] = dict(**choice, seconds=time.perf_counter()-before)
            row["choices"] = choices
        if choices["200"]["action"] != choices["400"]["action"]:
            for rep in range(REPEATS):
                shared = f"{namespace}-{rep}"
                for budget, choice in choices.items():
                    dest = folder/f"{rep}-{budget}"
                    try:
                        result = continuation(case, family, records, i, choice["action"], shared, dest, after_replacement)
                    except (RuntimeError, TimeoutError) as exc:
                        result = dict(score=None, error=str(exc))
                    row["branches"].append(dict(rep=rep, budget=budget, **result))
    except (RuntimeError, TimeoutError, ValueError) as exc:
        row["error"] = str(exc)
    save(folder/"result.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--next-move", action="store_true",
                        help="hold the recorded replacement fixed and test the first following move-phase request")
    args = parser.parse_args()
    cases = [c for c in read(INDEX) if c["state"] == "behind"]
    assert len(cases) == 244
    families = {p: read(ROOT/"artifacts/runs"/p/"plan.json")["families"] for p in {c["panel"] for c in cases}}
    output = OUT
    anchors = {}
    focus = "First pending Maxcalibur request with observed net faint deficit."
    if args.next_move:
        assert read(OUT/"verification.json")["positions"] == len(cases)
        for r in read(OUT/"report.json")["cases"]:
            assert r["phase"] == "replace" and r["recorded_action"] >= 8
            anchors[(r["panel"], r["episode"], r["candidate"])] = r["index"]
        assert len(anchors) == len(cases)
        output = OUT.with_name("f69-first-move-recovery-search-v1")
        focus = "First pending move-phase request following the verified recorded first-deficit replacement."
    output.mkdir(exist_ok=False)
    save(output/"plan.json", dict(cases=cases, repeats=REPEATS, focal_setting_ms=[200,400],
        next_move=args.next_move, continuation_setting_ms=200, focus=focus,
        pairing="Fresh common focal Python seed. Fixed simultaneous recorded Foul Play action. Same-action contrast zero. "
                "Four paired mechanics and per-request Python seeds per changed case; native search remains stochastic.",
        analysis="Average within case, then equal case weights. Bootstrap whole source team pairs within panel. "
                 "Bound unresolved branch scores on [0,1]; unreconstructed case contrasts on [-1,1]."))
    start = time.monotonic()
    jobs = [(c, families[c["panel"]][c["episode"]], output,
             anchors[c["panel"], c["episode"], c["candidate"]] if args.next_move else None) for c in cases]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(compare, jobs))
    save(output/"report.json", dict(cases=rows, wall_seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
