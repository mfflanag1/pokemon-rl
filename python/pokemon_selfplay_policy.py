"""A Pikapro self-play checkpoint as a match-runner arm (the bridge in docs/STRATEGY_REVIEW_2026_11_24.md, step 1).

The match runner starts arms as `.venv-f34-external/bin/python -m MODULE`; that venv has no numpy or
Pikapro, so this module re-executes itself under the Pikapro venv. It speaks the runner's worker
protocol (start / choose / feedback / close). Each `choose` carries the side's new Showdown protocol
lines since the last one; they go into a pikapro.rl.ChannelSession, which gives the same "basic"
observation and joint mask the trainer (scripts/selfplay-train.py) used. The network's highest-
probability legal action is played (no search). Its probabilities go in the reply's audit, so
mind.jsonl and the Arena's bot's-mind view show what the network weighed.

Checkpoints trained with --features matchup get the same 30 matchup numbers appended
(python/pokemon_selfplay_features.py), read from the checkpoint's meta. The checkpoint is $MAXCALIBUR_POLICY (an .npz written by selfplay-train.py), by default
~/.cache/maxcalibur-arena/selfplay/policy.npz. No team is passed to the session (the runner doesn't
give arms their team), so natures are unknown to it; everything a request shows is known.
"""
from pathlib import Path
import json
import os
import re
import sys
import time

VENV = Path.home() / ".cache/maxcalibur-arena/pikapro-venv"
VENV_PYTHON = VENV / "bin/python"
if __name__ == "__main__" and Path(sys.prefix).resolve() != VENV.resolve():   # both venvs share one interpreter binary
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve())])

import numpy as np  # noqa: E402
from pikapro import rl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pokemon_selfplay_features import Features, StatFeatures, static_rows  # noqa: E402

POLICY = Path(os.environ.get("MAXCALIBUR_POLICY", Path.home() / ".cache/maxcalibur-arena/selfplay/policy.npz"))


def load(path):
    z = np.load(path, allow_pickle=False)
    k = sum(1 for name in z.files if name.startswith("w"))
    return [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(k)], json.loads(str(z["meta"]))


def probabilities(params, obs, mask):
    *trunk, policy, _ = params
    x = obs
    for w, b in trunk:
        x = np.maximum(x @ w + b, 0)
    logits = np.where(mask, x @ policy[0] + policy[1], -1e9)
    p = np.exp(logits - logits.max())
    return p / p.sum()


def runner_action(text, request):
    """Showdown /choose text -> the runner's 14-action index (moves 0-3, Tera moves 4-7, switch to
    team position k -> 7 + k)."""
    tokens = text.split()
    if tokens[0] == "switch" and len(tokens) == 2:
        return 7 + int(tokens[1])
    if tokens[0] == "move" and len(tokens) in (2, 3) and (len(tokens) == 2 or tokens[2] == "terastallize"):
        tera = 4 if len(tokens) == 3 else 0
        if tokens[1].isdigit():
            return int(tokens[1]) - 1 + tera
        moves = [re.sub(r"[^a-z0-9]", "", m["id"].lower()) for m in request["active"][0]["moves"]]
        return moves.index(re.sub(r"[^a-z0-9]", "", tokens[1].lower())) + tera
    raise ValueError(f"Unsupported choice {text!r}")


TABLE = rl.action_table("gen9randombattle")      # kind (0 move, 1 switch), move_slot, gimmick (Tera), switch (own row)


def index_action(i, request, rows):
    """A Pikapro action index -> (runner index, label), without answering the session. With
    switch_by="row", switch k sends in own row k: the k-th Pokemon of the battle's first request."""
    if TABLE["kind"][i] == 0:
        slot, tera = int(TABLE["move_slot"][i]), bool(TABLE["gimmick"][i] > 0)
        return slot + 4 * tera, request["active"][0]["moves"][slot]["id"] + ("-tera" if tera else "")
    if TABLE["kind"][i] == 1:
        ident = rows[int(TABLE["switch"][i])]
        position = [p["ident"] for p in request["side"]["pokemon"]].index(ident)
        return 8 + position, "switch " + ident.split(": ", 1)[1]
    raise ValueError(f"Unsupported action kind {TABLE['kind'][i]} at index {i}")


def serve():
    params, meta = load(POLICY)
    session = budget = None
    request = rows = None
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        if op == "start" and session is None:
            budget, request, rows = cmd["search_time_ms"], None, None
            session = rl.ChannelSession("gen9randombattle", masks="joint")
            cols, kind = session.observation["columns"], meta.get("features", "none")
            matchup = Features(cols) if kind in ("matchup", "matchup+stats") else None
            stats = StatFeatures(cols) if kind == "matchup+stats" else None

            def feat(o):
                x = matchup(o[None])[0] if matchup else o
                if stats:                                       # same numbers the trainer's cache gives
                    x = np.concatenate([x, stats(o[None], static_rows(session.view)[None])[0]])
                return x
            data = {"started": True, "policy": str(POLICY), "checkpoint": meta}
        elif op == "close":
            session = None
            data = {"closed": True}
        elif op == "choose" and session is not None:
            env = cmd["input"]
            for text in env["protocol"]:
                if text.startswith("|request|") and text[9:].strip():
                    request = json.loads(text[9:])
                    if rows is None and "side" in request:
                        rows = [p["ident"] for p in request["side"]["pokemon"]]
                session.feed(text)
            if not env["pending"]:
                data = {"waiting": True}
            else:
                started = time.perf_counter()
                if not session.needs_action:
                    raise ValueError(f"Session has no decision at request {env['request_id']} ({session.error})")
                mask = np.asarray(session.mask, bool)
                active = (request.get("active") or [{}])[0]
                if active.get("trapped") or active.get("maybeTrapped"):
                    # Shadow Tag / Arena Trap / Magnet Pull: Showdown refuses the switch and the match runner
                    # ends the game on any refused choice (G1 lost 4 games this way), so don't offer one.
                    stay = mask & (TABLE["kind"][: len(mask)] != 1)
                    if stay.any():
                        mask = stay
                p = probabilities(params, feat(session.obs), mask)
                best = int(np.argmax(p))
                text = session.choice(best)                 # answers the session's request: call once
                action = runner_action(text, request)
                if index_action(best, request, rows)[0] != action:   # checks the row mapping used for the candidates
                    raise ValueError(f"Row mapping disagrees with the session: {text!r} -> {action}")
                if not cmd["legal_mask"][action]:
                    raise ValueError(f"Policy choice {text!r} -> {action} is not in the runner's legal mask")
                candidates = []
                for i in np.argsort(-p)[:6]:
                    if mask[i] and p[i] > 0.001:
                        a, label = index_action(int(i), request, rows)
                        candidates.append(dict(choice=label, action=a, mass=float(p[i])))
                data = {"action": action, "decision": text, "command": "/choose " + text,
                        "request_id": env["request_id"], "seconds": time.perf_counter() - started,
                        "search_time_ms": budget, "sampled_worlds": 0, "per_world_ms": 0,
                        "configured_search_total_ms": 0, "teacher_policy": "selfplay-mlp",
                        "selection": {"kind": "policy", "legal_mask": cmd["legal_mask"],
                                      "request_id": env["request_id"], "search_calls": 0,
                                      "audit": {"candidates": candidates}}}
        elif op == "feedback" and session is not None:
            data = {"recorded": True, "accepted": cmd["accepted"]}
        else:
            raise ValueError("Unexpected command or inactive battle")
        print(json.dumps(dict(id=cmd["id"], ok=True, data=data), allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
