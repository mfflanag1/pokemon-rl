"""Stage 1 Jaxcalibur-style Pre-RMSNorm Bidirectional Transformer in pure JAX.

Architecture:
  - Learned embeddings for species (64), moves (64), items (32), abilities (32), types (16),
    status (8), weather (16), terrain (16), event_kind (16).
  - Token-type-specific input projections for 33 tokens:
      0      : field token
      1..6   : own 6 Pokemon tokens
      7..12  : opponent 6 Pokemon tokens (strictly partially observable)
      13..16 : own active's 4 move tokens
      17..32 : 16 turn-delta event history tokens
  - N layers of Pre-RMSNorm Multi-Head Self-Attention + SwiGLU FFN.
  - Structured action readout:
      moves 0..3 (plain + Tera = actions 0..7) read directly from active move tokens 13..16;
      switches 0..5 (actions 8..13) read directly from own Pokemon tokens 1..6;
      pass (action 14) reads from field token 0.
  - Value head + 5 auxiliary hidden-information prediction heads (skipped during rollout inference):
      opp_item, opp_ability, opp_tera, opp_moves (multi-label), opp_next_action.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pokemon_stage1_encoder import (
    EVENT_CONT_DIM,
    FIELD_CONT_DIM,
    MON_CONT_DIM,
    MOVE_CONT_DIM,
    N_EVENTS,
    VOCAB_SIZES,
)

PRESETS = {
    "small": dict(d_model=128, n_heads=4, n_layers=3, d_ff=384),   # ~1.2M params (local CPU smoke tests)
    "medium": dict(d_model=224, n_heads=7, n_layers=4, d_ff=640),  # ~3.7M params (fast L4 ablations)
    "base": dict(d_model=320, n_heads=8, n_layers=6, d_ff=960),    # ~8.5M params (Jaxcalibur scale)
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
MOVE_IN_DIM = EMB_DIMS["moves"] + MOVE_CONT_DIM
EVENT_IN_DIM = EMB_DIMS["event_kinds"] + 2 * EMB_DIMS["species"] + EMB_DIMS["moves"] + EVENT_CONT_DIM


def _lin(rng, in_d, out_d, scale=1.0, bias=True):
    w = (rng.standard_normal((in_d, out_d), dtype=np.float32) * np.float32(scale / np.sqrt(in_d)))
    if not bias:
        return {"w": w}
    return {"w": w, "b": np.zeros(out_d, np.float32)}


def init_params(cfg: dict, seed: int = 1) -> dict:
    """Initialize all transformer weights as float32 numpy arrays in a clean nested dict."""
    rng = np.random.default_rng(seed)
    d = cfg["d_model"]
    ff = cfg["d_ff"]
    nl = cfg["n_layers"]

    emb = {}
    for name, edim in EMB_DIMS.items():
        tbl = (rng.standard_normal((VOCAB_SIZES[name], edim), dtype=np.float32) * np.float32(0.02))
        tbl[0] = 0.0  # index 0 = unknown / none / pad starts at zero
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
            "wo": _lin(rng, d, d, resid_scale, bias=False),
            "n2": np.ones(d, np.float32),
            "w_gate": _lin(rng, d, ff, 1.0, bias=False),
            "w_up": _lin(rng, d, ff, 1.0, bias=False),
            "w_down": _lin(rng, ff, d, resid_scale, bias=False),
        })

    heads = {
        "norm": np.ones(d, np.float32),
        # Structured policy readout
        "move_act": _lin(rng, d, 2, 0.01),      # 4 move tokens -> (plain, tera) each = actions 0..7
        "switch_act": _lin(rng, d, 1, 0.01),    # 6 own mon tokens -> switch logit each = actions 8..13
        "pass_act": _lin(rng, d, 1, 0.01),      # field token -> pass logit = action 14
        # Value readout from [field, own_active, foe_active]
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
    y = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + jnp.float32(1e-6)) * g
    return y


def _apply_lin(x, layer):
    y = x @ layer["w"]
    return y + layer["b"] if "b" in layer else y


def forward(params: dict, obs: dict, n_heads: int, with_aux: bool = False, use_bf16: bool = False):
    """Forward pass over batch of structured observations (leading dim B).

    When use_bf16=True, transformer block matmuls run in bfloat16 (TensorCore / TPU MXU fast path)
    while master weights, RMSNorm, attention softmax, and heads stay in float32.
    """
    emb = params["emb"]
    proj = params["proj"]
    cdtype = jnp.bfloat16 if use_bf16 else jnp.float32

    # 1. Field token: (B, 1, d)
    f_ids = obs["field_ids"]  # (B, 2)
    f_in = jnp.concatenate([
        emb["weather"][f_ids[:, 0]],
        emb["terrain"][f_ids[:, 1]],
        obs["field_cont"],
    ], axis=-1)
    tok_field = _apply_lin(f_in, proj["field"])[:, None, :]

    # 2. Pokemon tokens: own (B, 6, d) + foe (B, 6, d)
    m_ids = obs["mon_ids"]   # (B, 12, 11)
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

    # 3. Active move tokens: (B, 4, d)
    mv_in = jnp.concatenate([emb["moves"][obs["move_ids"]], obs["move_cont"]], axis=-1)
    tok_move = _apply_lin(mv_in, proj["move"])

    # 4. Event history tokens: (B, 16, d)
    e_ids = obs["ev_ids"]  # (B, 16, 4)
    ev_in = jnp.concatenate([
        emb["event_kinds"][e_ids[:, :, 0]],
        emb["species"][e_ids[:, :, 1]],
        emb["species"][e_ids[:, :, 2]],
        emb["moves"][e_ids[:, :, 3]],
        obs["ev_cont"],
    ], axis=-1)
    tok_ev = _apply_lin(ev_in, proj["event"])

    # Concatenate 33 tokens + learned slot positional embeddings
    x = jnp.concatenate([tok_field, tok_own, tok_foe, tok_move, tok_ev], axis=1) + proj["pos"][None, :, :]
    B, L, D = x.shape
    hd = D // n_heads
    inv_sqrt_hd = jnp.float32(1.0 / np.sqrt(hd))

    # Pre-RMSNorm Transformer blocks (bf16 matmuls when use_bf16=True; fp32 residuals/norm/softmax)
    for blk in params["blocks"]:
        h = _rms_norm(x, blk["n1"]).astype(cdtype)
        qkv = (h @ blk["qkv"]["w"].astype(cdtype)).reshape(B, L, 3, n_heads, hd)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, L, H, hd)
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

    # Structured policy logits: moves 0..7, switches 8..13, pass 14
    move_logits = _apply_lin(h_moves, heads["move_act"]).reshape(B, 8)
    switch_logits = _apply_lin(h_own, heads["switch_act"])[..., 0]
    pass_logit = _apply_lin(h_field, heads["pass_act"])
    logits = jnp.concatenate([move_logits, switch_logits, pass_logit], axis=-1)  # (B, 15)

    # Value from [field, own_active, foe_active]
    ctx = jnp.concatenate([h_field, h_own[:, 0], h_foe[:, 0]], axis=-1)
    value = _apply_lin(jax.nn.silu(_apply_lin(ctx, heads["val_h"])), heads["val_o"])[..., 0]

    if not with_aux:
        return logits, value

    aux = {
        "item": _apply_lin(h_foe, heads["aux_item"]),          # (B, 6, NUM_ITEMS)
        "ability": _apply_lin(h_foe, heads["aux_ability"]),    # (B, 6, NUM_ABILITIES)
        "tera": _apply_lin(h_foe, heads["aux_tera"]),          # (B, 6, NUM_TYPES)
        "moves": _apply_lin(h_foe, heads["aux_moves"]),        # (B, 6, NUM_MOVES)
        "opp_act": _apply_lin(ctx, heads["aux_opp_act"]),      # (B, 15)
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
    cfg = meta["model_cfg"]
    template = init_params(cfg, seed=0)
    flat = {k: z[k].astype(np.float32) for k in z.files if k != "meta"}
    return _unflatten(flat, template), meta


def save_trainer_state(path: Path, m: dict, v: dict, t, rng, jax_key, meta: dict):
    arrays = _flatten(m, "m") | _flatten(v, "v")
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
    m = _unflatten(m_flat, template_params)
    v = _unflatten(v_flat, template_params)
    t = jnp.int32(meta["adam_t"])
    jax_key = jax.random.wrap_key_data(jnp.asarray(z["jax_key"], jnp.uint32))
    return m, v, t, meta["rng_state"], jax_key, meta
