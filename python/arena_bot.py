"""Arena lab bot: restore Maxcalibur or Foul Play at a recorded decision, then choose with its full search audit.

    .venv-f34-external/bin/python python/arena_bot.py OVERLAY|-      (JSON lines, like pokemon_recovery_fork)

OVERLAY is a directory holding a private native engine build (F72's for the
current bot, F74's for the Tera-value challenger), put first on sys.path before
anything imports poke_engine; "-" keeps the default engine (Foul Play's).

    {"op":"start","side":"p1","candidate":true,"budget":200,"seed":7,"history":[[seat, action], ...]}
    {"op":"choose","seat":{...},"seed":123}  -> action, decision, and for Maxcalibur its root candidates
"""
import json
import random
import sys
import traceback

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] != "-":
    sys.path.insert(0, sys.argv[1])

from pokemon_recovery_fork import ingest, restore  # noqa: E402
from pokemon_search_top_mass import legal, select_top_mass  # noqa: E402
from pokemon_external_benchmark.foul_play import FoulPlayAdapter  # noqa: E402
from pokemon_teacher_revival.teacher import RevivalFoulPlayAdapter  # noqa: E402


def mind(reply):
    """The root candidates search weighed, best first: choice, legal action, share of visits."""
    sel = reply.get("selection") or {}
    audit = sel.get("audit") or {}
    rows = audit.get("candidates") or []
    total = sum(r.get("mass", 0) for r in rows) or 1.0
    return {"kind": sel.get("kind"), "worlds": len(audit.get("worlds") or []),
            "candidates": [{"choice": r.get("choice"), "action": r.get("action"),
                            "share": r.get("mass", 0) / total} for r in rows]}


def main():
    legal.select_legal_from_mcts_results = select_top_mass
    import poke_engine.poke_engine as engine
    bot = candidate = None
    for line in sys.stdin:
        cmd = json.loads(line)
        try:
            if cmd["op"] == "start":
                candidate = cmd["candidate"]
                cls = RevivalFoulPlayAdapter if candidate else FoulPlayAdapter
                bot = cls(cmd["side"], cmd["budget"], cmd["seed"])
                restore(bot, cmd["history"], candidate)
                data = {"restored": len(cmd["history"]), "engine": engine.__file__}
            elif cmd["op"] == "choose":
                seat = cmd["seat"]
                ingest(bot, seat, candidate)
                if bot.pending:
                    random.seed(cmd["seed"])
                    reply = bot.choose()
                    assert seat["mask"][reply["action"]], "illegal action"
                    data = {"action": reply["action"], "decision": reply.get("decision"),
                            "ms": reply.get("configured_search_total_ms")}
                    if candidate:
                        data["mind"] = mind(reply)
                else:
                    data = {"waiting": True}
            else:
                raise ValueError("Unknown operation")
            out = {"ok": True, "data": data}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            out = {"ok": False, "error": repr(exc)}
        print(json.dumps({"id": cmd["id"], **out}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
