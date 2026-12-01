"""Stage 2 v2 Pre-RMSNorm + QK-Norm Bidirectional Transformer in pure JAX.

Upgrades over Stage 1 (python/pokemon_stage1_model.py):
  - QK-Norm (RMSNorm on Q and K per head) for long-horizon stability over 80-100M games (2M+ Adam steps).
  - Active move tokens embed both move_id and move_type_id + 22 Gen 9 damage/KO/attribute features.
  - Context-conditioned 2-layer SiLU policy heads:
      moves 0..7   read from [h_move_j, h_field, h_foe_active] (3*D -> D/2 -> 2)
      switches 8..13 read from [h_own_k, h_field, h_foe_active] (3*D -> D/2 -> 1)
      pass 14      reads from h_field
  - Auxiliary hidden-information heads can run on an arbitrary leading slice (e.g. 1/4 of minibatch)
    for 4x lower HBM traffic during TPU updates.
  - Full resumable trainer_state.npz including R-NaD EMA regularization weights (params_reg) and PFSP stats.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pokemon_stage2_encoder import (
    EVENT_CONT_DIM,
    FIELD_CONT_DIM,
    MON_CONT_DIM,
    MOVE_CONT_DIM,
    N_EVENTS,
    VOCAB_SIZES,
)

PRESETS = {
    "small": dict(d_model=128, n_heads=4, n_layers=3, d_ff=384),   # ~1.5M params (local smoke tests)
    "base": dict(d_model=320, n_heads=8, n_layers=6, d_ff=960),    # ~10.2M params (fast TPU v5e1 scale)
    "large": dict(d_model=384, n_heads=8, n_layers=8, d_ff=1024),  # ~17.5M params (high-capacity Stage 2)
}

EMB_DIMS = dict(
    species=64,
    moves=64,
    items=32,
    abilities=32,
    types=16,
    status=8,
    weather=16,
    terrain=16,
    event_kinds=16,
)
N_TOKENS = 1 + 6 + 6 + 4 + N_EVENTS  # 33

FIELD_IN_DIM = EMB_DIMS["weather"] + EMB_DIMS["terrain"] + FIELD_CONT_DIM
MON_IN_DIM = (
    EMB_DIMS["species"] + 3 * EMB_DIMS["types"] + EMB_DIMS["abilities"]
    + EMB_DIMS["items"] + EMB_DIMS["status"] + 4 * EMB_DIMS["moves"] + MON_CONT_DIM
)
MOVE_IN_DIM = EMB_DIMS["moves"] + EMB_DIMS["types"] + MOVE_CONT_DIM
EVENT_IN_DIM = EMB_DIMS["event_kinds"] + 2 * EMB_DIMS["species"] + EMB_DIMS["moves"] + EVENT_CONT_DIM


def _lin(rng, in_d, out_d, scale=1.0, bias=True):
    w = (rng.standard_normal((in_d, out_d), dtype=np.float32) * np.float32(scale / np.sqrt(in_d)))
    if not bias:
        return {"w": w}
    return {"w": w, "b": np.zeros(out_d, np.float32)}


def init_params(cfg: dict, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    d = cfg["d_model"]
    ff = cfg["d_ff"]
    nl = cfg["n_layers"]
    hd = d // cfg["n_heads"]
    act_h = d // 4

    emb = {}
    for name, edim in EMB_DIMS.items():
        tbl = (rng.standard_normal((VOCAB_SIZES[name], edim), dtype=np.float32) * np.float32(0.02))
        tbl[0] = 0.0
        emb[name] = tbl

    proj = {
        "field": _lin(rng, FIELD_IN_DIM, d, 1.0),
        "own_mon": _lin(rng, MON_IN_DIM, d, 1.0),
        "foe_mon": _lin(rng, MON_IN_DIM, d, 1.0),
        "move": _lin(rng, MOVE_IN_DIM, d, 1.0),
        "event": _lin(rng, EVENT_IN_DIM, d, 1.0),
        "pos": (rng.standard_normal((N_TOKENS, d), dtype=np.float32) * np.float32(0.02)),
    }

    blocks = []
    resid_scale = 1.0 / np.sqrt(2.0 * nl)
    for _ in range(nl):
        blocks.append({
            "n1": np.ones(d, np.float32),
            "qkv": _lin(rng, d, 3 * d, 1.0, bias=False),
            "q_norm": np.ones(hd, np.float32),
            "k_norm": np.ones(hd, np.float32),
            "wo": _lin(rng, d, d, resid_scale, bias=False),
            "n2": np.ones(d, np.float32),
            "w_gate": _lin(rng, d, ff, 1.0, bias=False),
            "w_up": _lin(rng, d, ff, 1.0, bias=False),
            "w_down": _lin(rng, ff, d, resid_scale, bias=False),
        })

    heads = {
        "norm": np.ones(d, np.float32),
        # Context-conditioned 2-layer action heads: [token, h_field] -> act_h -> out
        "move_h": _lin(rng, 2 * d, act_h, 1.0),
        "move_o": _lin(rng, act_h, 2, 0.01),
        "switch_h": _lin(rng, 2 * d, act_h, 1.0),
        "switch_o": _lin(rng, act_h, 1, 0.01),
        "pass_act": _lin(rng, d, 1, 0.01),
        # Value readout from [h_field, h_own_active, h_foe_active]
        "val_h": _lin(rng, 3 * d, d, 1.0),
        "val_o": _lin(rng, d, 1, 0.1),
        # Auxiliary hidden-information heads (training only)
        "aux_item": _lin(rng, d, VOCAB_SIZES["items"], 0.1),
        "aux_ability": _lin(rng, d, VOCAB_SIZES["abilities"], 0.1),
        "aux_tera": _lin(rng, d, VOCAB_SIZES["types"], 0.1),
        "aux_moves": _lin(rng, d, VOCAB_SIZES["moves"], 0.1),
        "aux_opp_act": _lin(rng, 3 * d, 15, 0.1),
    }
    return {"emb": emb, "proj": proj, "blocks": blocks, "heads": heads}


def count_params(params: dict) -> int:
    return int(sum(np.asarray(x).size for x in jax.tree.leaves(params)))


def _rms_norm(x, g):
    x32 = x.astype(jnp.float32)
    return x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + jnp.float32(1e-6)) * g


def _apply_lin(x, layer):
    y = x @ layer["w"]
    return y + layer["b"] if "b" in layer else y


def forward(
    params: dict,
    obs: dict,
    n_heads: int,
    with_aux: bool = False,
    use_bf16: bool = False,
    aux_batch: int | None = None,
):
    """Forward pass over batch of Stage 2 v2 observations (leading dim B).

    If with_aux=True and aux_batch is set (< B), auxiliary heads only compute on the leading `aux_batch`
    rows of the minibatch (cutting aux HBM traffic & FLOPs by B / aux_batch).
    """
    emb = params["emb"]
    proj = params["proj"]
    cdtype = jnp.bfloat16 if use_bf16 else jnp.float32

    f_ids = obs["field_ids"]
    f_in = jnp.concatenate([emb["weather"][f_ids[:, 0]], emb["terrain"][f_ids[:, 1]], obs["field_cont"]], axis=-1)
    tok_field = _apply_lin(f_in, proj["field"])[:, None, :]

    m_ids = obs["mon_ids"]
    m_in = jnp.concatenate([
        emb["species"][m_ids[:, :, 0]],
        emb["types"][m_ids[:, :, 1]],
        emb["types"][m_ids[:, :, 2]],
        emb["types"][m_ids[:, :, 3]],
        emb["abilities"][m_ids[:, :, 4]],
        emb["items"][m_ids[:, :, 5]],
        emb["status"][m_ids[:, :, 6]],
        emb["moves"][m_ids[:, :, 7]],
        emb["moves"][m_ids[:, :, 8]],
        emb["moves"][m_ids[:, :, 9]],
        emb["moves"][m_ids[:, :, 10]],
        obs["mon_cont"],
    ], axis=-1)
    tok_own = _apply_lin(m_in[:, :6], proj["own_mon"])
    tok_foe = _apply_lin(m_in[:, 6:], proj["foe_mon"])

    mv_ids = obs["move_ids"]  # (B, 4, 2) = (move_id, move_type_id)
    mv_in = jnp.concatenate([emb["moves"][mv_ids[:, :, 0]], emb["types"][mv_ids[:, :, 1]], obs["move_cont"]], axis=-1)
    tok_move = _apply_lin(mv_in, proj["move"])

    e_ids = obs["ev_ids"]
    ev_in = jnp.concatenate([
        emb["event_kinds"][e_ids[:, :, 0]],
        emb["species"][e_ids[:, :, 1]],
        emb["species"][e_ids[:, :, 2]],
        emb["moves"][e_ids[:, :, 3]],
        obs["ev_cont"],
    ], axis=-1)
    tok_ev = _apply_lin(ev_in, proj["event"])

    x = jnp.concatenate([tok_field, tok_own, tok_foe, tok_move, tok_ev], axis=1) + proj["pos"][None, :, :]
    B, L, D = x.shape
    hd = D // n_heads
    inv_sqrt_hd = jnp.float32(1.0 / np.sqrt(hd))

    for blk in params["blocks"]:
        h = _rms_norm(x, blk["n1"]).astype(cdtype)
        qkv = (h @ blk["qkv"]["w"].astype(cdtype)).reshape(B, L, 3, n_heads, hd)
        q = _rms_norm(qkv[:, :, 0], blk["q_norm"]).astype(cdtype)
        k = _rms_norm(qkv[:, :, 1], blk["k_norm"]).astype(cdtype)
        v = qkv[:, :, 2]
        attn = jnp.einsum("blhd,bshd->bhls", q, k, preferred_element_type=jnp.float32) * inv_sqrt_hd
        attn = jax.nn.softmax(attn, axis=-1).astype(cdtype)
        out = jnp.einsum("bhls,bshd->blhd", attn, v, preferred_element_type=cdtype).reshape(B, L, D)
        x = x + (out @ blk["wo"]["w"].astype(cdtype)).astype(jnp.float32)

        h2 = _rms_norm(x, blk["n2"]).astype(cdtype)
        ff = jax.nn.silu((h2 @ blk["w_gate"]["w"].astype(cdtype)).astype(jnp.float32)).astype(cdtype) * (
            h2 @ blk["w_up"]["w"].astype(cdtype)
        )
        x = x + (ff @ blk["w_down"]["w"].astype(cdtype)).astype(jnp.float32)

    heads = params["heads"]
    x = _rms_norm(x, heads["norm"])

    h_field = x[:, 0]         # (B, D)
    h_own = x[:, 1:7]         # (B, 6, D)
    h_foe = x[:, 7:13]        # (B, 6, D)
    h_moves = x[:, 13:17]     # (B, 4, D)

    # Context-conditioned policy readout (hidden matmuls in cdtype for fast TPU MXU, logits in fp32)
    f_bcast4 = jnp.broadcast_to(h_field[:, None, :], (B, 4, D))
    f_bcast6 = jnp.broadcast_to(h_field[:, None, :], (B, 6, D))
    mv_ctx = jnp.concatenate([h_moves, f_bcast4], axis=-1).astype(cdtype)
    sw_ctx = jnp.concatenate([h_own, f_bcast6], axis=-1).astype(cdtype)
    mv_hid = jax.nn.silu((mv_ctx @ heads["move_h"]["w"].astype(cdtype)).astype(jnp.float32) + heads["move_h"]["b"])
    sw_hid = jax.nn.silu((sw_ctx @ heads["switch_h"]["w"].astype(cdtype)).astype(jnp.float32) + heads["switch_h"]["b"])
    move_logits = _apply_lin(mv_hid, heads["move_o"]).reshape(B, 8)
    switch_logits = _apply_lin(sw_hid, heads["switch_o"])[..., 0]
    pass_logit = _apply_lin(h_field, heads["pass_act"])
    logits = jnp.concatenate([move_logits, switch_logits, pass_logit], axis=-1)

    ctx = jnp.concatenate([h_field, h_own[:, 0], h_foe[:, 0]], axis=-1)
    v_hid = jax.nn.silu((ctx.astype(cdtype) @ heads["val_h"]["w"].astype(cdtype)).astype(jnp.float32) + heads["val_h"]["b"])
    value = _apply_lin(v_hid, heads["val_o"])[..., 0]

    if not with_aux:
        return logits, value

    n_a = B if (aux_batch is None or aux_batch >= B) else aux_batch
    h_foe_a = h_foe[:n_a]
    ctx_a = ctx[:n_a]
    aux = {
        "item": _apply_lin(h_foe_a, heads["aux_item"]),
        "ability": _apply_lin(h_foe_a, heads["aux_ability"]),
        "tera": _apply_lin(h_foe_a, heads["aux_tera"]),
        "moves": _apply_lin(h_foe_a, heads["aux_moves"]),
        "opp_act": _apply_lin(ctx_a, heads["aux_opp_act"]),
    }
    return logits, value, aux


def _flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out.update(_flatten(v, f"{prefix}.{i}" if prefix else str(i)))
    else:
        out[prefix] = np.asarray(tree, np.float32)
    return out


def _unflatten(flat: dict, template):
    def rec(node, prefix=""):
        if isinstance(node, dict):
            return {k: rec(v, f"{prefix}.{k}" if prefix else k) for k, v in node.items()}
        if isinstance(node, list):
            return [rec(v, f"{prefix}.{i}" if prefix else str(i)) for i, v in enumerate(node)]
        return flat[prefix]
    return rec(template)


def save_checkpoint(path: Path, params: dict, meta: dict):
    arrays = _flatten(params)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, meta=np.array(json.dumps(meta)))
    tmp.replace(path)


def load_checkpoint(path: Path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    template = init_params(meta["model_cfg"], seed=0)
    flat = {k: z[k].astype(np.float32) for k in z.files if k != "meta"}
    return _unflatten(flat, template), meta


def save_trainer_state(path: Path, m: dict, v: dict, params_reg: dict, t, rng, jax_key, meta: dict):
    arrays = _flatten(m, "m") | _flatten(v, "v") | _flatten(params_reg, "reg")
    state_meta = dict(meta, adam_t=int(t), rng_state=rng.bit_generator.state)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, jax_key=np.asarray(jax.random.key_data(jax_key), np.uint32),
             meta=np.array(json.dumps(state_meta)))
    tmp.replace(path)


def load_trainer_state(path: Path, template_params: dict):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    m_flat = {k[2:]: jnp.asarray(z[k], jnp.float32) for k in z.files if k.startswith("m.")}
    v_flat = {k[2:]: jnp.asarray(z[k], jnp.float32) for k in z.files if k.startswith("v.")}
    reg_flat = {k[4:]: jnp.asarray(z[k], jnp.float32) for k in z.files if k.startswith("reg.")}
    m = _unflatten(m_flat, template_params)
    v = _unflatten(v_flat, template_params)
    params_reg = _unflatten(reg_flat, template_params) if reg_flat else None
    t = jnp.int32(meta["adam_t"])
    jax_key = jax.random.wrap_key_data(jnp.asarray(z["jax_key"], jnp.uint32))
    return m, v, params_reg, t, meta["rng_state"], jax_key, meta
