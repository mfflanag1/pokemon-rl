"""Profile equal-budget Maxcalibur on replayed player observations and saved native worlds."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/reviews/f72-search-profile-v1"
SOURCE = ROOT / "artifacts/runs/f59-search-budget-confirmation-v1"

def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)

def fixtures(families=range(12)):
    cases = []
    for family in families:
        side = "p1" if family % 2 == 0 else "p2"
        folder = SOURCE / f"{family:02}-{side}"
        raw = (folder / "events.jsonl").read_bytes()
        assert sha256(raw).hexdigest() == json.loads((folder / "result.json").read_bytes())["events_sha256"]
        history, eligible = [], []
        for line in raw.splitlines():
            event = json.loads(line)
            if "frame" in event:
                seat = event["frame"]["seats"][side]
            elif event["side"] == side:
                reply = event["reply"]
                choice = None
                if "action" in reply:
                    choice = dict(action=reply["action"], decision=reply["decision"], kind=reply["selection"]["kind"])
                    if seat["phase"] == "move" and choice["kind"] == "native-legal-root":
                        eligible.append(len(history))
                history.append(dict(seat=seat, choice=choice))
        assert len(eligible) >= 3
        for phase, index in zip(("opening", "middle", "late"), (eligible[0],eligible[len(eligible)//2],eligible[-1])):
            cases.append(dict(family=family, side=side, phase=phase, turn=history[index]["seat"]["turn"],
                seed=72000+len(cases), history=history[:index], seat=history[index]["seat"]))
    return cases

def worker():
    import random
    from pokemon_fork_search import ingest_accepted
    from pokemon_search_top_mass import legal, select_top_mass
    from pokemon_teacher_revival.teacher import AcceptedTeacher
    from fp.search import main as native
    legal.select_legal_from_mcts_results = select_top_mass
    convert = native.battle_to_poke_engine_state
    worlds = []
    def capture(b):
        state = convert(b)
        worlds.append(state.to_string())
        return state
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "load":
            c = cmd["case"]
            teacher = AcceptedTeacher(c["side"], 200, c["seed"])
            for entry in c["history"]:
                ingest_accepted(teacher.adapter, entry)
            random.seed(c["seed"])
            seat = c["seat"]
            worlds.clear()
            native.battle_to_poke_engine_state = capture if cmd["capture"] else convert
            result = {}
        elif cmd["op"] == "choose":
            result = teacher.choose(seat["input"], seat["mask"], seat["input"]["request_id"])
            assert result["configured_search_total_ms"] == 400
        elif cmd["op"] == "worlds":
            result = list(worlds)
        else:
            break
        print(json.dumps(dict(id=cmd["id"],ok=True,data=result)), flush=True)

def capture_positions():
    from pokemon_teacher_runtime.transport import JsonWorker
    OUT.mkdir(exist_ok=False)
    positions = fixtures()
    save(OUT/"plan.json", dict(families=list(range(12)), source=SOURCE.name,
        positions="First, middle and last searched ordinary move per game, alternating seats by family.",
        benchmark="Interleave stock and candidate on the exact serialized worlds, alternating order across repetitions. One thread; 400 ms per position. Bootstrap whole games.",
        gate="Advance only if the lower paired 95% bound for the relative pooled visit-rate gain exceeds zero on a separate timed pass and measured end-to-end decision latency does not increase."))
    save(OUT/"requests.json",positions)
    rows = []
    with JsonWorker([sys.executable,__file__,"worker"],OUT/"capture.stderr") as w:
        for case in positions:
            w.request("load",case=case,capture=True)
            reply = w.request("choose")
            worlds = w.request("worlds")
            assert len(worlds) == reply["sampled_worlds"]
            visits = [x["total_visits"] for x in reply["selection"]["audit"]["worlds"]]
            assert len(visits) == len(worlds) and all(v>0 for v in visits)
            info = {k:case[k] for k in ("family","side","phase","turn","seed")}
            rows.append(dict(**info,ms=reply["per_world_ms"],worlds=worlds,visits=visits))
    save(OUT/"worlds.json",rows)

def profile_native():
    from poke_engine import State, monte_carlo_tree_search
    rows = json.loads((OUT/"worlds.json").read_bytes())
    save(OUT/"profile-pid.json", dict(pid=os.getpid()))
    for row in rows:
        for serialized in row["worlds"]:
            result = monte_carlo_tree_search(State.from_string(serialized), row["ms"], threads=1)
            assert result.total_visits > 0

if __name__ == "__main__":
    {"capture":capture_positions,"worker":worker,"native":profile_native}[sys.argv[1]]()
