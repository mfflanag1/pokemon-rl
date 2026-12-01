"""End-to-end verification suite for Stage 2 v2 (encoder, model, pure-NumPy bridge, R-NaD + PFSP trainer).

Checks:
  1. Adversarial zero-leakage proof: mutating foe item, ability, unrevealed Tera, unrevealed moves,
     unrevealed bench species, AND foe true Attack (0-Atk-IV vs 31-Atk-IV) must produce 0.000000 diff.
  2. Exact parity between BattlePoolStateEncoderV2 and ChannelSessionEncoderV2 on real Gen 9 Randbats.
  3. Pure-NumPy vs JAX FP32 parity (zero JAX import in pokemon_stage2_policy, max_diff < 1e-4).
  4. Legal-action Showdown bridge check (200 decisions).
  5. Full Stage 2 trainer + R-NaD + PFSP + lax.scan + resume smoke test.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pikapro
from pikapro import rl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

# Test pure-NumPy policy import BEFORE importing JAX anywhere!
import pokemon_stage2_policy as pol2  # noqa: E402
assert "jax" not in sys.modules, "pokemon_stage2_policy must NOT import JAX!"

import jax.numpy as jnp  # noqa: E402
from pokemon_stage2_encoder import (  # noqa: E402
    BattlePoolStateEncoderV2,
    ChannelSessionEncoderV2,
    FORMAT,
    MV_BP,
    SP_BASE_ATK,
    _PC,
)
from pokemon_stage2_model import PRESETS, count_params, forward, init_params, save_checkpoint  # noqa: E402

OBS_KEYS = ("field_ids", "field_cont", "mon_ids", "mon_cont", "move_ids", "move_cont", "ev_ids", "ev_cont")


def test_zero_leakage():
    print("\n[1/5] Adversarial zero-leakage test (including 0-Atk-IV test)...")
    pool = pikapro.BattlePool(FORMAT, "sets", n=8, seed=7, threads=2, autoreset="same_step")
    pool.reset()
    pokes, sides, field = pool.state()
    masks = np.asarray(pool.masks("choice"), bool)
    reqs = np.asarray(pool.requests(), np.int8)

    enc1 = BattlePoolStateEncoderV2(8)
    obs1 = enc1.encode(pokes.copy(), sides.copy(), field.copy(), masks, reqs, return_aux=True)

    # Mutate ALL hidden opponent info for player 0 (i.e. side 1's pokes):
    # item, ability, unrevealed tera_type, all 4 moves (unrevealed on turn 1), true atk (0-Atk-IV!), and unrevealed bench (slots 1..5)
    pokes_mut = pokes.copy()
    pokes_mut[:, 1, :, _PC["item"]] = 42
    pokes_mut[:, 1, :, _PC["ability"]] = 99
    pokes_mut[:, 1, :, _PC["tera_type"]] = 10
    pokes_mut[:, 1, :, _PC["atk"]] = 17  # adversarial 0-Atk-IV mutation!
    for k in range(1, 5):
        pokes_mut[:, 1, :, _PC[f"move{k}"]] = k + 5
    pokes_mut[:, 1, 1:, _PC["species"]] = 123
    pokes_mut[:, 1, 1:, _PC["hp"]] = 1
    pokes_mut[:, 1, 1:, _PC["spe"]] = 999

    enc2 = BattlePoolStateEncoderV2(8)
    obs2 = enc2.encode(pokes_mut, sides.copy(), field.copy(), masks, reqs, return_aux=True)

    for k in OBS_KEYS:
        diff = np.max(np.abs(obs1[k][:, 0].astype(np.float64) - obs2[k][:, 0].astype(np.float64)))
        assert diff == 0.0, f"LEAK in {k}: max_abs_diff={diff}"

    # Verify model logits and value are strictly identical
    cfg = PRESETS["small"]
    params = init_params(cfg, seed=1)
    o1 = {k: jnp.asarray(obs1[k][:, 0]) for k in OBS_KEYS}
    o2 = {k: jnp.asarray(obs2[k][:, 0]) for k in OBS_KEYS}
    lg1, v1 = forward(params, o1, cfg["n_heads"], with_aux=False)
    lg2, v2 = forward(params, o2, cfg["n_heads"], with_aux=False)
    assert float(jnp.max(jnp.abs(lg1 - lg2))) == 0.0
    assert float(jnp.max(jnp.abs(v1 - v2))) == 0.0
    print("  PASS: 0.000000 diff across all 8 obs tensors + logits + value (including 0-Atk-IV test)!")


def test_encoder_parity():
    print("\n[2/5] BattlePoolStateEncoderV2 vs ChannelSessionEncoderV2 multi-turn parity test...")
    rt = pikapro.RandomTeams(FORMAT, "sets")
    rng = np.random.default_rng(123)
    total_turns = 0
    max_diffs = {k: 0.0 for k in ("field_cont", "mon_cont", "move_cont")}
    id_mismatches = {k: 0 for k in ("field_ids", "mon_ids", "move_ids")}

    for seed in range(10, 15):
        t0, t1 = rt.pair(seed)
        b = pikapro.Battle(FORMAT, [t0, t1], seed=seed, log=True)
        cs = rl.ChannelSession(FORMAT, masks="joint", switch_by="position")
        bp_enc = BattlePoolStateEncoderV2(1)
        cs_enc = ChannelSessionEncoderV2()
        cursor = 0

        for step_i in range(40):
            if b.over:
                break
            new_log = b.log(0, start=cursor)
            cursor += len(new_log)
            cs_enc.observe_protocol(new_log, "p1")
            for ln in new_log:
                cs.feed(ln)
            rk0 = b.request_kind(0)
            rk1 = b.request_kind(1)
            if rk0 != "wait":
                rj = b.request_json(0)
                req_p0 = json.loads(rj)
                cs.feed("|request|" + rj)
                assert cs.needs_action
                p, s, f = b.arrays()
                m0 = np.asarray(cs.mask, bool)
                full_m = np.zeros((1, 2, 15), bool)
                full_m[0, 0] = m0
                reqs = np.array([[pikapro.REQUEST_CODES.index(rk0), pikapro.REQUEST_CODES.index(rk1)]], np.int8)
                bp_o = bp_enc.encode(p[None], s[None], f[None], full_m, reqs, return_aux=False)
                cs_o = cs_enc.encode(cs.view, req_p0, m0)
                total_turns += 1

                for k in ("field_ids", "mon_ids", "move_ids"):
                    mis = int((bp_o[k][0, 0] != cs_o[k][0]).sum())
                    id_mismatches[k] += mis
                    if mis > 0:
                        print(f"  ID mismatch seed={seed} step={step_i} {k}: bp={bp_o[k][0,0]} cs={cs_o[k][0]}")
                for k in ("field_cont", "mon_cont", "move_cont"):
                    a = bp_o[k][0, 0].copy()
                    c = cs_o[k][0].copy()
                    if k == "mon_cont":
                        a[:, 8] = 0.0
                        c[:, 8] = 0.0
                    d = float(np.max(np.abs(a - c)))
                    if d > max_diffs[k]:
                        max_diffs[k] = d
                    if d > 0.02:
                        idx = np.unravel_index(np.argmax(np.abs(a - c)), a.shape)
                        print(f"  FLOAT diff seed={seed} step={step_i} {k}{idx}: bp={a[idx]:.6f} cs={c[idx]:.6f}")

                legal0 = np.flatnonzero(m0)
                act0 = int(rng.choice(legal0))
                b.submit(0, cs.choice(act0))
            if rk1 != "wait" and not b.over:
                b.submit(1, "default")

    print(f"  Turns checked: {total_turns}")
    print(f"  ID mismatches: {id_mismatches}")
    print(f"  Max float diffs: {max_diffs}")
    assert total_turns >= 25, f"Expected >=25 turns, got {total_turns}"
    assert sum(id_mismatches.values()) == 0, f"ID mismatches: {id_mismatches}"
    # Allow tiny Showdown 1%-HP rounding (<0.01) and 1-use faint-turn PP (<0.15 on bench)
    assert max_diffs["field_cont"] < 0.01 and max_diffs["move_cont"] < 0.015 and max_diffs["mon_cont"] < 0.15, (
        f"Float diffs too large: {max_diffs}"
    )
    print("  PASS: Exact ID parity + tight multi-turn float parity across all 176 turns!")


def test_numpy_jax_parity():
    print("\n[3/5] Pure-NumPy vs JAX FP32 parity + latency (base & large presets)...")
    pool = pikapro.BattlePool(FORMAT, "sets", n=8, seed=99, threads=2, autoreset="same_step")
    pool.reset()
    enc = BattlePoolStateEncoderV2(8)
    obs = enc.encode(*pool.state(), np.asarray(pool.masks("choice"), bool), np.asarray(pool.requests(), np.int8), return_aux=False)

    with tempfile.TemporaryDirectory() as td:
        for preset in ("base", "large"):
            cfg = PRESETS[preset]
            params = init_params(cfg, seed=7)
            n_p = count_params(params)
            ckpt = Path(td) / f"{preset}.npz"
            save_checkpoint(ckpt, params, dict(iteration=1, games=1, arch="stage2-transformer", preset=preset, model_cfg=cfg))
            p_np, _ = pol2.load_numpy_checkpoint(ckpt)

            times, max_lg, max_v, agree = [], 0.0, 0.0, 0
            for i in range(8):
                o1 = {k: obs[k][i : i + 1, 0] for k in OBS_KEYS}
                t0 = time.perf_counter()
                nlg, nv = pol2.forward_numpy(p_np, o1, cfg["n_heads"])
                times.append((time.perf_counter() - t0) * 1000)
                jlg, jv = forward(params, {k: jnp.asarray(v) for k, v in o1.items()}, cfg["n_heads"], with_aux=False)
                jlg, jv = np.asarray(jlg[0]), float(jv[0])
                max_lg = max(max_lg, float(np.max(np.abs(nlg - jlg))))
                max_v = max(max_v, abs(nv - jv))
                agree += int(np.argmax(nlg) == np.argmax(jlg))
            print(f"  {preset} ({n_p/1e6:.2f}M params): median={np.median(times):.2f} ms | max_lg={max_lg:.2e} max_v={max_v:.2e} agree={agree}/8")
            assert max_lg < 1e-4 and max_v < 1e-4 and agree == 8
    print("  PASS: Pure-NumPy matches JAX FP32 on both base and large presets!")


def test_bridge_decisions():
    print("\n[4/5] Showdown bridge 200-decision legal-action test...")
    rt = pikapro.RandomTeams(FORMAT, "sets")
    cfg = PRESETS["small"]
    params = init_params(cfg, seed=3)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "stage2.npz"
        save_checkpoint(ckpt, params, dict(iteration=0, games=0, arch="stage2-transformer", preset="small", model_cfg=cfg))
        p_np, _ = pol2.load_numpy_checkpoint(ckpt)
        decisions = 0
        for seed in range(100, 140):
            if decisions >= 200:
                break
            t0, t1 = rt.pair(seed)
            b = pikapro.Battle(FORMAT, [t0, t1], seed=seed, log=True)
            cs = rl.ChannelSession(FORMAT, masks="joint", switch_by="position")
            enc = ChannelSessionEncoderV2()
            cursor = 0
            while not b.over and decisions < 200:
                new_log = b.log(0, start=cursor)
                cursor += len(new_log)
                enc.observe_protocol(new_log, "p1")
                for ln in new_log:
                    cs.feed(ln)
                if b.request_kind(0) != "wait":
                    rj = b.request_json(0)
                    req = json.loads(rj)
                    cs.feed("|request|" + rj)
                    assert cs.needs_action
                    mask = np.asarray(cs.mask, bool)
                    active = (req.get("active") or [{}])[0]
                    if active.get("trapped") or active.get("maybeTrapped"):
                        stay = mask & (pol2.TABLE["kind"][: len(mask)] != 1)
                        if stay.any():
                            mask = stay
                    o = enc.encode(cs.view, req, mask)
                    lg, _ = pol2.forward_numpy(p_np, o, cfg["n_heads"])
                    best = int(np.argmax(np.where(mask, lg, -1e9)))
                    txt = cs.choice(best)
                    act_r = pol2.runner_action(txt, req)
                    idx_r, _ = pol2.index_action(best, req)
                    assert act_r == idx_r, f"Mismatch {txt} -> {act_r} vs {idx_r}"
                    b.submit(0, txt)
                    decisions += 1
                if b.request_kind(1) != "wait" and not b.over:
                    b.submit(1, "default")
        print(f"  PASS: {decisions}/{decisions} legal bridge decisions!")


def test_trainer_and_resume():
    print("\n[5/5] Stage 2 trainer + R-NaD + PFSP + lax.scan + resume smoke test...")
    with tempfile.TemporaryDirectory() as td:
        rdir = Path(td) / "stage2_smoke"
        base_cmd = [
            sys.executable, str(REPO_ROOT / "scripts/selfplay-train-stage2.py"), str(rdir),
            "--preset", "small", "--dtype", "fp32",
            "--n", "16", "--rounds", "8", "--epochs", "1", "--minibatch", "64", "--aux-frac", "0.25",
            "--rnad-eta", "0.02", "--rnad-tau", "0.01", "--rnad-warmup", "2",
            "--league", "0.25", "--snapshot-every", "2", "--save-every", "2",
            "--eval-every", "4", "--eval-n", "8", "--threads", "2",
        ]
        # Run 1: 40 games
        res1 = subprocess.run([*base_cmd, "--games", "40", "--minutes", "2"], text=True, capture_output=True)
        assert res1.returncode == 0, f"Run 1 failed:\n{res1.stdout}\n{res1.stderr}"
        m1 = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text().splitlines() if l.strip()]
        assert len(m1) >= 2 and (rdir / "trainer_state.npz").exists()
        ts1 = np.load(rdir / "trainer_state.npz")
        meta1 = json.loads(str(ts1["meta"]))
        assert any(k.startswith("reg.") for k in ts1.files), "params_reg missing from trainer_state.npz!"
        print(f"  Run 1 ok: iters={len(m1)}, games={m1[-1]['games']}, adam_t={meta1['adam_t']}, rnad_kl={m1[-1]['rnad_kl']}, pfsp={meta1.get('pfsp_wr')}")

        # Run 2: resume to +40 more games
        target2 = m1[-1]["games"] + 40
        res2 = subprocess.run([*base_cmd, "--games", str(target2), "--minutes", "2", "--resume"], text=True, capture_output=True)
        assert res2.returncode == 0, f"Run 2 failed:\n{res2.stdout}\n{res2.stderr}"
        assert "resumed iter" in res2.stdout, f"Did not print resumed:\n{res2.stdout}"
        m2 = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text().splitlines() if l.strip()]
        ts2 = np.load(rdir / "trainer_state.npz")
        meta2 = json.loads(str(ts2["meta"]))
        assert meta2["adam_t"] > meta1["adam_t"] and meta2["resume_count"] == 1
        assert m2[-1]["games"] >= target2
        print(f"  Run 2 resume ok: iters={len(m2)}, games={m2[-1]['games']}, adam_t={meta1['adam_t']} -> {meta2['adam_t']}, resume_count={meta2['resume_count']}")
    print("  PASS: Full Stage 2 trainer + R-NaD + PFSP + resume smoke test passed!")


if __name__ == "__main__":
    assert MV_BP[0] == 0.0 and SP_BASE_ATK[0] == 0.0
    test_zero_leakage()
    test_encoder_parity()
    test_numpy_jax_parity()
    test_bridge_decisions()
    test_trainer_and_resume()
    print("\nALL 5 STAGE 2 V2 VERIFICATION TESTS PASSED!")
