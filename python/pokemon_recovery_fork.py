"""Restore accepted local choices and resume the same Maxcalibur or Foul Play policy."""
from copy import deepcopy
import json
import random
import sys
import traceback

from pokemon_external_benchmark.foul_play import FoulPlayAdapter, decision_to_action
from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_legality.teacher import singleton_decision
from pokemon_teacher_revival.teacher import RevivalFoulPlayAdapter
from fp.battle.state import LastUsedMove
from fp.modes.base import format_decision


def ingest(bot, seat, candidate):
    env = seat["input"]
    if candidate:
        bot.set_request_legality(seat["mask"], env["request_id"])
    bot.ingest(env)


def restore(bot, history, candidate):
    for seat, action in history:
        ingest(bot, seat, candidate)
        assert bot.pending == (action is not None)
        if action is None:
            continue
        assert seat["mask"][action]
        battle = deepcopy(bot.battle)
        battle.user.update_from_request_json(battle.request_json)
        revival = any(p.get("reviving") for p in battle.request_json["side"]["pokemon"])
        if not (revival and candidate):
            move = singleton_decision(battle, action)
            wire = format_decision(battle, move)
            assert decision_to_action(wire, battle.request_json) == action
            bot.battle.user.last_selected_move = LastUsedMove(
                bot.battle.user.active.name, move.removesuffix("-tera").removesuffix("-mega"), bot.battle.turn)
        bot.last_decided_request = bot.request_count


def main():
    legal.select_legal_from_mcts_results = select_top_mass
    for line in sys.stdin:
        cmd = json.loads(line)
        try:
            if cmd["op"] == "start":
                candidate = cmd["candidate"]
                cls = RevivalFoulPlayAdapter if candidate else FoulPlayAdapter
                bot = cls(cmd["side"], cmd["budget"], cmd["seed"])
                restore(bot, cmd["history"], candidate)
                result = {"restored": len(cmd["history"])}
            elif cmd["op"] == "choose":
                seat = cmd["seat"]
                ingest(bot, seat, candidate)
                if bot.pending:
                    random.seed(cmd["seed"])
                    reply = bot.choose()
                    action = reply["action"]
                    assert reply["request_id"] == seat["input"]["request_id"]
                    assert 0 <= action < len(seat["mask"]) and seat["mask"][action], f"illegal action {action}"
                    ms = reply["configured_search_total_ms"]
                    if candidate and reply["selection"]["kind"] == "native-legal-root":
                        assert action == max(reply["selection"]["audit"]["retained"],
                                             key=lambda r: r["mass"])["action"]
                    assert ms == (0 if candidate and reply["selection"]["kind"] != "native-legal-root"
                                  else 2 * bot.search_time_ms)
                    result = dict(action=action, decision=reply["decision"], ms=ms)
                else:
                    result = {"waiting": True}
            else:
                raise ValueError("Unknown operation")
            response = dict(ok=True, data=result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = dict(ok=False, error=repr(exc))
        print(json.dumps(dict(id=cmd["id"], **response)), flush=True)


if __name__ == "__main__":
    main()
