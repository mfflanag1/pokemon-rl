"""Play one offline Gen 9 Random Battle with Maxcalibur against the 1× reference."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pokemon_teacher_runtime.transport import JsonWorker


def play(seed, multiplier, log_dir):
    budgets = {"p1": 100 * multiplier, "p2": 100}
    searches = dict.fromkeys(budgets, 0)
    decisions = dict.fromkeys(budgets, 0)
    with ExitStack() as stack:
        def worker(name, command):
            return stack.enter_context(JsonWorker(command, log_dir / f"{name}.stderr"))

        engine = worker("showdown", ["node", "packages/search-match/worker.mjs"])
        bots = {}
        for index, (side, budget) in enumerate(budgets.items()):
            bots[side] = worker(side, [str(ROOT / ".venv-f34-external/bin/python"),
                                       "-m", "pokemon_search_top_mass"])
            bots[side].request("start", side=side, search_time_ms=budget, seed=seed ^ index)
        frame = engine.request("start", seed=seed, episode=0)
        for _ in range(2000):
            seats = frame["seats"]
            if not frame["outcome"] and all(s["phase"] == "move" and s["turn"] >= 240
                                            for s in seats.values()):
                frame = engine.request("cutoff")
            if frame["outcome"]:
                return {"seed": seed, "outcome": frame["outcome"], "players": {
                    side: {"multiplier": budget // 100, "configured_ms_per_search": 2 * budget,
                           "searches": searches[side], "accepted_decisions": decisions[side]}
                    for side, budget in budgets.items()}}

            actions, ids = {}, {}
            for side, bot in bots.items():
                seat = seats[side]
                env = seat["input"]
                reply = bot.request("choose", input=env, legal_mask=seat["mask"],
                                    request_id=env["request_id"])
                if not env["pending"]:
                    if reply != {"waiting": True}:
                        raise RuntimeError(f"Unexpected choice from waiting player {side}")
                    continue
                action = reply["action"]
                searched = reply["selection"]["kind"] == "native-legal-root"
                if (reply["request_id"] != env["request_id"] or
                        not 0 <= action < len(seat["mask"]) or not seat["mask"][action]):
                    raise RuntimeError(f"Invalid choice from {side}")
                if (reply["search_time_ms"] != budgets[side] or
                        reply["configured_search_total_ms"] != (2 * budgets[side] if searched else 0)):
                    raise RuntimeError(f"Unexpected search budget from {side}")
                searches[side] += int(searched)
                actions[side], ids[side] = action, env["request_id"]

            frame = engine.request("step", actions=actions, request_ids=ids)
            submitted = frame["submitted"]
            if ({r["side"]: (r["action"], r["request_id"]) for r in submitted if r["accepted"]}
                    != {s: (actions[s], ids[s]) for s in actions} or len(submitted) != len(actions)):
                raise RuntimeError("Showdown did not acknowledge the submitted choices")
            for row in submitted:
                bots[row["side"]].request("feedback", request_id=row["request_id"], accepted=True)
                decisions[row["side"]] += 1
        raise RuntimeError("Exceeded 2,000 decision frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(1, 2, 4), default=2,
                        help="fixed search multiplier for Maxcalibur (p1), default 2")
    parser.add_argument("--seed", type=int, help="unsigned 32-bit team and mechanics seed")
    args = parser.parse_args()
    seed = secrets.randbits(32) if args.seed is None else args.seed
    if not 0 <= seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    with tempfile.TemporaryDirectory(prefix="maxcalibur-play-") as folder:
        try:
            result = play(seed, args.budget, Path(folder))
        except Exception:
            print(f"Failed game seed {seed}", file=sys.stderr)
            for log in sorted(Path(folder).glob("*.stderr")):
                tail = log.read_bytes()[-2000:].decode(errors="replace").strip()
                if tail:
                    print(f"{log.stem}: {tail}", file=sys.stderr)
            raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
