"""Stage 1 structured transformer checkpoint as a match-runner arm (for Gate G3 against pinned Foul Play).

Re-executes under the Pikapro venv (which has JAX + Pikapro), speaks the match runner's JSON worker protocol
(start / choose / feedback / close), feeds each side's Showdown protocol into pikapro.rl.ChannelSession
with switch_by="position", encodes into the exact 33-token representation used in training
(python/pokemon_stage1_encoder.py), and plays the highest-probability legal action with mind.jsonl audit.

Checkpoint path: $MAXCALIBUR_STAGE1_POLICY (default ~/.cache/maxcalibur-arena/selfplay/stage1-policy.npz).
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import re
import sys
import time

VENV = Path.home() / ".cache/maxcalibur-arena/pikapro-venv"
VENV_PYTHON = VENV / "bin/python"
if __name__ == "__main__" and Path(sys.prefix).resolve() != VENV.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve())])

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from pikapro import rl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pokemon_stage1_encoder import ChannelSessionEncoder, FORMAT  # noqa: E402

POLICY = Path(os.environ.get(
    "MAXCALIBUR_STAGE1_POLICY",
    Path.home() / ".cache/maxcalibur-arena/selfplay/stage1-policy.npz",
))
TABLE = rl.action_table(FORMAT)


def load_numpy_checkpoint(path: Path) -> tuple[dict, dict]:
    """Load Stage 1 transformer weights into nested NumPy dicts without importing JAX."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    n_layers = int(meta["model_cfg"]["n_layers"])
    emb, proj, heads = {}, {}, {}
    blocks = [{} for _ in range(n_layers)]
    for key in z.files:
        if key == "meta":
            continue
        arr = np.ascontiguousarray(z[key], dtype=np.float32)
        parts = key.split(".")
        root = parts[0]
        if root == "emb":
            emb[parts[1]] = arr
        elif root == "proj":
            if len(parts) == 2:
                proj[parts[1]] = arr
            else:
                proj.setdefault(parts[1], {})[parts[2]] = arr
        elif root == "blocks":
            blk = blocks[int(parts[1])]
            if len(parts) == 3:
                blk[parts[2]] = arr
            else:
                blk.setdefault(parts[2], {})[parts[3]] = arr
        elif root == "heads":
            if len(parts) == 2:
                heads[parts[1]] = arr
            else:
                heads.setdefault(parts[1], {})[parts[2]] = arr
    return {"emb": emb, "proj": proj, "blocks": blocks, "heads": heads}, meta


def _rms_norm_np(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    inv = np.float32(1.0) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6))
    return x * inv * g


def _lin_np(x: np.ndarray, layer: dict) -> np.ndarray:
    y = x @ layer["w"]
    return y + layer["b"] if "b" in layer else y


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-60.0), np.float32(60.0))))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def forward_numpy(params: dict, obs: dict, n_heads: int) -> tuple[np.ndarray, float]:
    """Single-example (B=1) pure-NumPy forward pass matching pokemon_stage1_model.forward()."""
    emb, proj = params["emb"], params["proj"]

    f_ids = obs["field_ids"][0]
    f_in = np.concatenate([emb["weather"][f_ids[0]], emb["terrain"][f_ids[1]], obs["field_cont"][0]], axis=-1)
    tok_field = _lin_np(f_in, proj["field"])[None, :]  # (1, D)

    m_ids = obs["mon_ids"][0]  # (12, 11)
    m_in = np.concatenate([
        emb["species"][m_ids[:, 0]],
        emb["types"][m_ids[:, 1]],
        emb["types"][m_ids[:, 2]],
        emb["types"][m_ids[:, 3]],
        emb["abilities"][m_ids[:, 4]],
        emb["items"][m_ids[:, 5]],
        emb["status"][m_ids[:, 6]],
        emb["moves"][m_ids[:, 7]],
        emb["moves"][m_ids[:, 8]],
        emb["moves"][m_ids[:, 9]],
        emb["moves"][m_ids[:, 10]],
        obs["mon_cont"][0],
    ], axis=-1)
    tok_own = _lin_np(m_in[:6], proj["own_mon"])   # (6, D)
    tok_foe = _lin_np(m_in[6:], proj["foe_mon"])   # (6, D)

    mv_in = np.concatenate([emb["moves"][obs["move_ids"][0]], obs["move_cont"][0]], axis=-1)
    tok_move = _lin_np(mv_in, proj["move"])        # (4, D)

    e_ids = obs["ev_ids"][0]  # (16, 4)
    ev_in = np.concatenate([
        emb["event_kinds"][e_ids[:, 0]],
        emb["species"][e_ids[:, 1]],
        emb["species"][e_ids[:, 2]],
        emb["moves"][e_ids[:, 3]],
        obs["ev_cont"][0],
    ], axis=-1)
    tok_ev = _lin_np(ev_in, proj["event"])         # (16, D)

    x = np.concatenate([tok_field, tok_own, tok_foe, tok_move, tok_ev], axis=0) + proj["pos"]  # (33, D)
    L, D = x.shape
    hd = D // n_heads
    inv_sqrt_hd = np.float32(1.0 / np.sqrt(hd))

    for blk in params["blocks"]:
        h = _rms_norm_np(x, blk["n1"])
        qkv = (h @ blk["qkv"]["w"]).reshape(L, 3, n_heads, hd)
        q = np.transpose(qkv[:, 0], (1, 0, 2))  # (H, L, hd)
        k = np.transpose(qkv[:, 1], (1, 0, 2))
        v = np.transpose(qkv[:, 2], (1, 0, 2))
        attn = _softmax_np(np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_hd, axis=-1)
        out = np.transpose(np.matmul(attn, v), (1, 0, 2)).reshape(L, D)
        x = x + out @ blk["wo"]["w"]

        h2 = _rms_norm_np(x, blk["n2"])
        ff = _silu_np(h2 @ blk["w_gate"]["w"]) * (h2 @ blk["w_up"]["w"])
        x = x + ff @ blk["w_down"]["w"]

    heads = params["heads"]
    x = _rms_norm_np(x, heads["norm"])
    h_field, h_own, h_foe, h_moves = x[0], x[1:7], x[7:13], x[13:17]

    move_logits = _lin_np(h_moves, heads["move_act"]).reshape(8)
    switch_logits = _lin_np(h_own, heads["switch_act"])[:, 0]
    pass_logit = _lin_np(h_field, heads["pass_act"])
    logits = np.concatenate([move_logits, switch_logits, pass_logit], axis=-1)  # (15,)

    ctx = np.concatenate([h_field, h_own[0], h_foe[0]], axis=-1)
    value = float(_lin_np(_silu_np(_lin_np(ctx, heads["val_h"])), heads["val_o"])[0])
    return logits, value


def runner_action(text: str, request: dict) -> int:
    """Showdown /choose text -> match runner's 14-action index (moves 0-3, Tera 4-7, switch k -> 7+k)."""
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


def index_action(i: int, request: dict) -> tuple[int, str]:
    """Pikapro position-switched action index (0..14) -> (runner index, label)."""
    if TABLE["kind"][i] == 0:
        slot, tera = int(TABLE["move_slot"][i]), bool(TABLE["gimmick"][i] > 0)
        return slot + 4 * tera, request["active"][0]["moves"][slot]["id"] + ("-tera" if tera else "")
    if TABLE["kind"][i] == 1:
        pos = int(TABLE["switch"][i])  # 0-based position in request["side"]["pokemon"]
        ident = request["side"]["pokemon"][pos]["ident"]
        return 8 + pos, "switch " + ident.split(": ", 1)[1]
    raise ValueError(f"Unsupported action kind {TABLE['kind'][i]} at index {i}")


def serve():
    params, meta = load_numpy_checkpoint(POLICY)
    n_heads = int(meta["model_cfg"]["n_heads"])

    session = enc = budget = request = own_side = None
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        if op == "start" and session is None:
            budget, request, own_side = cmd["search_time_ms"], None, None
            session = rl.ChannelSession(FORMAT, masks="joint", switch_by="position")
            enc = ChannelSessionEncoder()
            data = {"started": True, "policy": str(POLICY), "checkpoint": meta}
        elif op == "close":
            session = enc = None
            data = {"closed": True}
        elif op == "choose" and session is not None:
            env = cmd["input"]
            own_side = env.get("side", own_side)
            enc.observe_protocol(env["protocol"], own_side or "p1")
            for text in env["protocol"]:
                if text.startswith("|request|") and text[9:].strip():
                    request = json.loads(text[9:])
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
                    stay = mask & (TABLE["kind"][: len(mask)] != 1)
                    if stay.any():
                        mask = stay
                obs = enc.encode(session.view, request, mask)
                logits, val = forward_numpy(params, obs, n_heads)
                masked = np.where(mask, logits, np.float32(-1e9))
                p = _softmax_np(masked, axis=-1).astype(np.float32)
                best = int(np.argmax(p))
                text = session.choice(best)
                action = runner_action(text, request)
                if index_action(best, request)[0] != action:
                    raise ValueError(f"Position mapping disagrees with session: {text!r} -> {action}")
                if not cmd["legal_mask"][action]:
                    raise ValueError(f"Policy choice {text!r} -> {action} is not in runner legal_mask")
                candidates = []
                for idx in np.argsort(-p)[:6]:
                    if mask[idx] and p[idx] > 0.001:
                        a, label = index_action(int(idx), request)
                        candidates.append(dict(choice=label, action=a, mass=float(p[idx])))
                data = {
                    "action": action, "decision": text, "command": "/choose " + text,
                    "request_id": env["request_id"], "seconds": time.perf_counter() - started,
                    "search_time_ms": budget, "sampled_worlds": 0, "per_world_ms": 0,
                    "configured_search_total_ms": 0, "teacher_policy": "stage1-transformer",
                    "selection": {
                        "kind": "policy", "legal_mask": cmd["legal_mask"],
                        "request_id": env["request_id"], "search_calls": 0,
                        "audit": {"candidates": candidates, "value": float(val)},
                    },
                }
        elif op == "feedback" and session is not None:
            data = {"recorded": True, "accepted": cmd["accepted"]}
        else:
            raise ValueError("Unexpected command or inactive battle")
        print(json.dumps(dict(id=cmd["id"], ok=True, data=data), allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
