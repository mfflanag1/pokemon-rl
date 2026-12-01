"""Showcase games for the Arena: the self-play network's latest checkpoint, played out where you can watch.

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/selfplay-showcase.py [--every 60] [--keep 60]

Training battles live only in Pikapro's memory (hundreds a second), so nothing in them can be watched.
Every --every seconds this loads the newest run's latest.npz and plays one game in Pikapro with it: against
itself, then simple_heuristics, then max_base_power, in turn, choosing the highest-probability legal action.
It records the game (VecEnv record=True), rebuilds it with pikapro.rl.replay and saves, under
~/.cache/maxcalibur-arena/selfplay/showcase/<id>/:

    log.txt     the spectator's Showdown protocol (what the Arena's Theater draws)
    game.json   checkpoint, opponent, learner's side, result, turns
    mind.jsonl  the learner's top choices and their probabilities at every decision, in the card runner's
                format, so the Theater's bot's-mind view (m) shows what the network weighed

It keeps the newest --keep games. One game takes well under a second, so the CPU cost is negligible.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import time

import numpy as np
from pikapro import rl

ROOT = Path(__file__).resolve().parents[1]
SELFPLAY = Path.home() / ".cache/maxcalibur-arena/selfplay"
OUT = SELFPLAY / "showcase"
OPPONENTS = ("external", "simple_heuristics", "max_base_power")
LABEL = {"external": "itself", "simple_heuristics": "simple heuristics", "max_base_power": "max base power"}

spec = importlib.util.spec_from_file_location("selfplay_train", ROOT / "scripts/selfplay-train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
TABLE = rl.action_table(train.FORMAT)


def newest_checkpoint():
    runs = sorted(SELFPLAY.glob("run-*/latest.npz"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def choice_label(view, action):
    """Pikapro action index -> the card runner's choice label ('moonblast', 'moonblast-tera', 'switch florges')."""
    kind = TABLE["kind"][action]
    if kind == 0:
        moves = list(view.active_pokemon.moves) if view.active_pokemon else []
        slot = int(TABLE["move_slot"][action])
        name = moves[slot] if slot < len(moves) else f"move{slot + 1}"
        return name + ("-tera" if TABLE["gimmick"][action] > 0 else "")
    if kind == 1:
        row = int(TABLE["switch"][action])
        species = next((p.species for p in view.team.values() if p.row == row), f"row{row}")
        return "switch " + species
    return "pass"


def play(params, kind, opponent, seed):
    env = rl.VecEnv(train.FORMAT, n=1, threads=1, seed=seed, opponent=opponent, masks="joint", record=True)
    fz = train.Featurizer(kind, env)
    step = env.reset()
    mind, request_id = [], 0
    while True:
        x = fz(step)
        logits, _ = train.net(params, x.reshape(-1, x.shape[-1]), np)
        logits = np.where(step.masks.reshape(-1, step.masks.shape[-1]), logits, -1e9).reshape(*step.masks.shape)
        actions = logits.argmax(-1)
        if step.needs_action[0, 0]:
            request_id += 1
            view = env.view(0, 0)
            z = logits[0, 0] - logits[0, 0].max()
            p = np.where(step.masks[0, 0], np.exp(z), 0)
            p /= p.sum()
            top = [int(i) for i in np.argsort(-p)[:6] if p[i] > 0.001]
            mind.append(dict(policy="maxcalibur", side="p1", request_id=request_id, turn=int(view.turn),
                             action=int(actions[0, 0]), decision=choice_label(view, int(actions[0, 0])),
                             candidates=[[choice_label(view, i), i, round(float(p[i]), 5)] for i in top]))
        step = env.step(actions)
        if step.done[0]:
            winner = int(step.winner[0])
            break
    battle = rl.replay(train.FORMAT, env.record(0))
    log = battle.log("spectator")
    lines = log.splitlines() if isinstance(log, str) else list(log)
    turns = max((int(l.split("|")[2]) for l in lines if l.startswith("|turn|")), default=0)
    return lines, mind, winner, turns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=60, help="seconds between games")
    ap.add_argument("--keep", type=int, default=60)
    ap.add_argument("--once", action="store_true", help="play one game of each opponent and exit")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        ckpt = newest_checkpoint()
        if ckpt is None:
            time.sleep(a.every)
            continue
        params, meta = train.load(ckpt)
        opponent = OPPONENTS[n % len(OPPONENTS)]
        seed = int(time.time() * 1000) % 2**31
        lines, mind, winner, turns = play(params, meta.get("features", "none"), opponent, seed)
        gid = f"{time.strftime('%Y%m%d-%H%M%S')}-{n:04d}-p1"
        folder = OUT / gid
        folder.mkdir()
        (folder / "log.txt").write_text("\n".join(lines) + "\n")
        (folder / "mind.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mind))
        (folder / "game.json").write_text(json.dumps(dict(
            id=gid, run=ckpt.parent.name, iteration=meta.get("iteration"), games=meta.get("games"),
            features=meta.get("features"), opponent=opponent, opponent_label=LABEL[opponent], learner_side="p1",
            winner_side={0: "p1", 1: "p2"}.get(winner), score={0: 1, 1: 0}.get(winner), turns=turns, seed=seed,
            t=time.time()), indent=1))
        print(f"{gid}: {ckpt.parent.name} iteration {meta.get('iteration')} vs {LABEL[opponent]}: "
              f"{'won' if winner == 0 else 'lost' if winner == 1 else 'tie'} in {turns} turns", flush=True)
        for old in sorted(p for p in OUT.iterdir() if p.is_dir())[:-a.keep]:
            shutil.rmtree(old, ignore_errors=True)
        n += 1
        if a.once and n >= len(OPPONENTS):
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
