"""Verification suite for Maxcalibur Stage 1 (encoder, transformer, zero leakage, bridge parity, resume).

Usage:
    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/test-stage1.py
"""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pikapro
from pikapro import rl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from pokemon_stage1_encoder import (  # noqa: E402
    BattlePoolStateEncoder,
    ChannelSessionEncoder,
    FORMAT,
    _MV_COLS,
    _PC,
)
from pokemon_stage1_model import PRESETS, count_params, forward, init_params, load_checkpoint  # noqa: E402
import pokemon_stage1_policy as bridge  # noqa: E402

OBS_KEYS = ("field_ids", "field_cont", "mon_ids", "mon_cont", "move_ids", "move_cont", "ev_ids", "ev_cont")


def test_param_counts():
    print("=== 1. Parameter counts ===")
    for name, cfg in PRESETS.items():
        n = count_params(init_params(cfg, seed=0))
        print(f"  preset={name:6s}: {n:>10,} params  ({cfg})")
    base_n = count_params(init_params(PRESETS["base"], seed=0))
    assert 7_000_000 <= base_n <= 10_000_000, f"Expected base ~8.5M params, got {base_n:,}"


def test_zero_hidden_info_leakage():
    print("=== 2. Adversarial zero hidden-information leakage test ===")
    n = 16
    pool = pikapro.BattlePool(FORMAT, "sets", n=n, seed=77, threads=2, autoreset="same_step")
    pool.reset()
    pokes, sides, field = pool.state()
    masks = np.asarray(pool.masks("choice"), bool)
    reqs = np.asarray(pool.requests(), np.int8)

    enc1 = BattlePoolStateEncoder(n)
    obs1 = enc1.encode(pokes, sides, field, masks, reqs, done=None, return_aux=True)

    # Mutate EVERY hidden field of player 1's team (which player 0 must NOT see on Turn 1!):
    # - unrevealed bench slots 1..5 (entire row: species, moves, stats, hp, level, etc.)
    # - active slot 0's hidden item, ability, un-Tera'd tera_type, all 4 unrevealed moves, and atk IV
    pokes_mut = pokes.copy()
    pokes_mut[:, 1, 1:, :] = 0
    pokes_mut[:, 1, 1:, _PC["id"]] = np.arange(1, 6)[None, :]
    pokes_mut[:, 1, 1:, _PC["species"]] = 42
    pokes_mut[:, 1, 0, _PC["item"]] = 123
    pokes_mut[:, 1, 0, _PC["ability"]] = 77
    pokes_mut[:, 1, 0, _PC["tera_type"]] = 15
    pokes_mut[:, 1, 0, _PC["atk"]] = 999
    for col in _MV_COLS:
        pokes_mut[:, 1, 0, col] = 333

    enc2 = BattlePoolStateEncoder(n)
    obs2 = enc2.encode(pokes_mut, sides, field, masks, reqs, done=None, return_aux=True)

    # Check player 0's encoded observation is BIT-FOR-BIT identical
    for k in OBS_KEYS:
        diff = np.max(np.abs(obs1[k][:, 0] - obs2[k][:, 0]))
        assert diff == 0, f"LEAK DETECTED in {k}: max diff = {diff}"

    # Verify model logits and values for player 0 are BIT-FOR-BIT identical
    cfg = PRESETS["small"]
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), init_params(cfg, seed=3))
    o1 = {k: jnp.asarray(obs1[k][:, 0]) for k in OBS_KEYS}
    o2 = {k: jnp.asarray(obs2[k][:, 0]) for k in OBS_KEYS}
    l1, v1 = forward(params, o1, cfg["n_heads"], with_aux=False)
    l2, v2 = forward(params, o2, cfg["n_heads"], with_aux=False)
    ldiff = float(jnp.max(jnp.abs(l1 - l2)))
    vdiff = float(jnp.max(jnp.abs(v1 - v2)))
    assert ldiff == 0.0 and vdiff == 0.0, f"Model output leak: logits={ldiff}, value={vdiff}"

    # Verify auxiliary targets DID reflect the real hidden values (not zeroed!)
    assert np.any(obs1["aux_opp_item"][:, 0, 0] != obs2["aux_opp_item"][:, 0, 0]), "Aux item target should reflect true hidden item!"
    assert np.any(obs1["aux_opp_ability"][:, 0, 0] != obs2["aux_opp_ability"][:, 0, 0]), "Aux ability target should reflect true hidden ability!"
    print(f"  PASS: logits max_abs_diff={ldiff:.1f}, value max_abs_diff={vdiff:.1f}; aux targets live & aligned.")


def test_channel_session_bridge():
    print("=== 3. ChannelSession bridge parity & full-game legality test ===")
    # 3a. Exact bit-for-bit parity on a fresh Gen 9 Randbats battle between BattlePoolStateEncoder & ChannelSessionEncoder
    rt = pikapro.RandomTeams(FORMAT, "sets")
    p0, p1 = rt.pair(101)
    bp = pikapro.Battle(FORMAT, [p0, p1], seed=101, log=True)
    sp = rl.ChannelSession(FORMAT, masks="joint", switch_by="position")
    for line in bp.log(0):
        sp.feed(line)
    rj = bp.request_json(0)
    sp.feed("|request|" + rj)
    req0 = json.loads(rj)
    mask0 = np.asarray(sp.mask, bool)
    c_obs = ChannelSessionEncoder().encode(sp.view, req0, mask0)
    pa, sa, fa = bp.arrays()
    masks_p = np.zeros((1, 2, 15), bool)
    masks_p[0, 0] = mask0
    reqs_p = np.array([[pikapro.REQUEST_CODES.index(bp.request_kind(0)),
                        pikapro.REQUEST_CODES.index(bp.request_kind(1))]], np.int8)
    b_obs = BattlePoolStateEncoder(1).encode(pa[None], sa[None], fa[None], masks_p, reqs_p, return_aux=False)
    for k in ("field_ids", "mon_ids", "move_ids"):
        assert np.array_equal(b_obs[k][0, 0], c_obs[k][0]), f"ID parity mismatch in {k}"
    for k in ("field_cont", "mon_cont", "move_cont"):
        diff = float(np.max(np.abs(b_obs[k][0, 0] - c_obs[k][0])))
        assert diff < 1e-5, f"Float parity mismatch in {k}: {diff}"

    # 3b. Full-game legality + action mapping test
    cfg = PRESETS["small"]
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), init_params(cfg, seed=9))
    t0, t1 = rt.pair(202)
    b = pikapro.Battle(FORMAT, [t0, t1], seed=101, log=True)
    sessions = [rl.ChannelSession(FORMAT, masks="joint", switch_by="position") for _ in range(2)]
    encs = [ChannelSessionEncoder(), ChannelSessionEncoder()]
    cursors = [0, 0]
    decisions = 0

    while not b.over and decisions < 200:
        for side in (0, 1):
            new_log = b.log(side, start=cursors[side])
            cursors[side] += len(new_log)
            encs[side].observe_protocol(new_log, f"p{side + 1}")
            for line in new_log:
                sessions[side].feed(line)
            if b.request_kind(side) != "wait":
                req_json = b.request_json(side)
                req = json.loads(req_json)
                sessions[side].feed("|request|" + req_json)
                assert sessions[side].needs_action, f"session {side} missing needs_action"
                mask = np.asarray(sessions[side].mask, bool)
                active = (req.get("active") or [{}])[0]
                if active.get("trapped") or active.get("maybeTrapped"):
                    stay = mask & (bridge.TABLE["kind"][: len(mask)] != 1)
                    if stay.any():
                        mask = stay
                obs = encs[side].encode(sessions[side].view, req, mask)
                logits, val = forward(params, {k: jnp.asarray(v) for k, v in obs.items()}, cfg["n_heads"], with_aux=False)
                masked = np.where(mask, np.asarray(logits[0]), -1e9)
                best = int(np.argmax(masked))
                choice_text = sessions[side].choice(best)
                ra = bridge.runner_action(choice_text, req)
                ia, _lbl = bridge.index_action(best, req)
                assert ra == ia, f"Action mismatch: runner={ra} vs index_action={ia} for {choice_text!r}"
                turn_before = b.turn
                resolved = b.submit(side, choice_text)
                assert resolved or b.over or b.request_kind(side) == "wait" or b.turn > turn_before, (
                    f"Battle did not accept choice {choice_text!r}"
                )
                decisions += 1
    assert decisions > 10, f"Too few decisions: {decisions}"
    print(f"  PASS: played {decisions} legal decisions through ChannelSessionEncoder (over={b.over}, winner={b.winner}).")


def test_trainer_and_resume():
    print("=== 4. Stage 1 trainer + aux loss + Drive resume test ===")
    tmp = Path("/tmp/maxcalibur-stage1-test")
    if tmp.exists():
        shutil.rmtree(tmp)
    py = sys.executable
    script = str(ROOT / "scripts/selfplay-train-transformer.py")
    base = [
        py, script, str(tmp),
        "--preset", "small", "--n", "32", "--rounds", "8", "--minibatch", "128",
        "--eval-n", "8", "--eval-every", "2", "--snapshot-every", "2", "--save-every", "1",
        "--threads", "2", "--minutes", "3",
    ]
    subprocess.run(base + ["--games", "12"], check=True)
    st1 = json.loads(str(np.load(tmp / "trainer_state.npz", allow_pickle=False)["meta"]))
    m1 = [json.loads(l) for l in (tmp / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(m1) >= 1 and np.isfinite(m1[-1]["aux_loss"]) and np.isfinite(m1[-1]["kl_unif"])

    subprocess.run(base + ["--resume", "--games", str(st1["games"] + 12)], check=True)
    st2 = json.loads(str(np.load(tmp / "trainer_state.npz", allow_pickle=False)["meta"]))
    assert st2["iteration"] > st1["iteration"]
    assert st2["adam_t"] > st1["adam_t"]
    assert st2["resume_count"] == 1
    assert st2["env_seed"] != st1["env_seed"]
    p, meta = load_checkpoint(tmp / "latest.npz")
    assert meta["arch"] == "stage1-transformer" and count_params(p) > 1_000_000
    print(f"  PASS: iter {st1['iteration']}->{st2['iteration']}, adam_t {st1['adam_t']}->{st2['adam_t']}, "
          f"aux_loss={m1[-1]['aux_loss']:.3f}, kl_unif={m1[-1]['kl_unif']:.4f}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    test_param_counts()
    test_zero_hidden_info_leakage()
    test_channel_session_bridge()
    test_trainer_and_resume()
    print("\nALL STAGE 1 TESTS PASSED.")
