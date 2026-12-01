"""Stage 1 structured token encoder for Maxcalibur (BattlePool.state() + ChannelSession bridge).

Produces a fixed 33-token sequence per player perspective, strictly partially observable:
  Token  0      : Field & side conditions (weather, terrain, hazards, screens, turn, Tera flags, active speed ratio)
  Tokens 1..6   : Own 6 Pokemon in live team-position order (slot 0 = active; action 8+k switches to slot k)
  Tokens 7..12  : Opponent 6 Pokemon in leak-free order [active, other revealed in reveal order, unrevealed=0]
  Tokens 13..16 : Own active's 4 move slots (move ID, PP fraction, disabled, legal, Tera-legal)
  Tokens 17..32 : Last 16 vectorized turn-delta events (actor/target species, move ID, event kind, HP deltas)

All discrete IDs are shifted by +1 so 0 ALWAYS means <NONE / UNREVEALED / PAD>.
During self-play training, BattlePoolStateEncoder ALSO extracts exact omniscient hidden-information targets
(opponent true item, ability, Tera type, 4 move IDs, aligned with tokens 7..12) from BattlePool.state() at
zero extra simulator cost, while strictly keeping hidden information out of model inputs.
"""
from __future__ import annotations

import numpy as np
import pikapro

FORMAT = "gen9randombattle"

# Exact Gen 9 type chart (rows: attacking type 0..17, cols: defending type 0..17; matches pikapro.names("types")[:18]).
TYPES_18 = (
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground",
    "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
)
CHART = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, .5, 0, 1, 1, .5, 1],
    [1, .5, .5, 1, 2, 2, 1, 1, 1, 1, 1, 2, .5, 1, .5, 1, 2, 1],
    [1, 2, .5, 1, .5, 1, 1, 1, 2, 1, 1, 1, 2, 1, .5, 1, 1, 1],
    [1, 1, 2, .5, .5, 1, 1, 1, 0, 2, 1, 1, 1, 1, .5, 1, 1, 1],
    [1, .5, 2, 1, .5, 1, 1, .5, 2, .5, 1, .5, 2, 1, .5, 1, .5, 1],
    [1, .5, .5, 1, 2, .5, 1, 1, 2, 2, 1, 1, 1, 1, 2, 1, .5, 1],
    [2, 1, 1, 1, 1, 2, 1, .5, 1, .5, .5, .5, 2, 0, 1, 2, 2, .5],
    [1, 1, 1, 1, 2, 1, 1, .5, .5, 1, 1, 1, .5, .5, 1, 1, 0, 2],
    [1, 2, 1, 2, .5, 1, 1, 2, 1, 0, 1, .5, 2, 1, 1, 1, 2, 1],
    [1, 1, 1, .5, 2, 1, 2, 1, 1, 1, 1, 2, .5, 1, 1, 1, .5, 1],
    [1, 1, 1, 1, 1, 1, 2, 2, 1, 1, .5, 1, 1, 1, 1, 0, .5, 1],
    [1, .5, 1, 1, 2, 1, .5, .5, 1, .5, 2, 1, 1, .5, 1, 2, .5, .5],
    [1, 2, 1, 1, 1, 2, .5, 1, .5, 2, 1, 2, 1, 1, 1, 1, .5, 1],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, .5, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, .5, 0],
    [1, 1, 1, 1, 1, 1, .5, 1, 1, 1, 2, 1, 1, 2, 1, .5, 1, .5],
    [1, .5, .5, .5, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, .5, 2],
    [1, .5, 1, 1, 1, 1, 2, .5, 1, 1, 1, 1, 1, 1, 2, 2, .5, 1],
], np.float32)
LOG_CHART = np.where(CHART > 0, np.log2(np.where(CHART > 0, CHART, 1.0)), -8.0).astype(np.float32)


def _build_def_profile():
    """Lookup table (21, 21, 18): clipped log2 effectiveness / 3 of each attacking type against (type1_id, type2_id).
    IDs are +1 shifted (0 = none/unknown, 1..18 = Normal..Fairy, 19 = Stellar, 20 = ???)."""
    tbl = np.zeros((21, 21, 18), np.float32)
    for t1 in range(1, 21):
        v1 = LOG_CHART[:, t1 - 1] if 1 <= t1 <= 18 else np.zeros(18, np.float32)
        for t2 in range(21):
            v2 = LOG_CHART[:, t2 - 1] if 1 <= t2 <= 18 and t2 != t1 else np.zeros(18, np.float32)
            tbl[t1, t2] = np.clip(v1 + v2, -3.0, 2.0) / 3.0
    return tbl


DEF_PROFILE = _build_def_profile()

# Vocabulary sizes (+1 for index 0 = unknown / none / pad)
SPECIES_NAMES = pikapro.names("species", FORMAT)
MOVE_NAMES = pikapro.names("moves", FORMAT)
ITEM_NAMES = pikapro.names("items", FORMAT)
ABILITY_NAMES = pikapro.names("abilities", FORMAT)
TYPE_NAMES = pikapro.names("types", FORMAT)

VOCAB_SIZES = dict(
    species=len(SPECIES_NAMES) + 1,
    moves=len(MOVE_NAMES) + 1,
    items=len(ITEM_NAMES) + 1,
    abilities=len(ABILITY_NAMES) + 1,
    types=len(TYPE_NAMES) + 1,
    status=len(pikapro.STATUS_CODES) + 1,
    weather=len(pikapro.WEATHER_CODES) + 1,
    terrain=len(pikapro.TERRAIN_CODES) + 1,
    event_kinds=9,  # 0=pad, 1=own_move, 2=foe_move, 3=own_switch, 4=foe_switch, 5=own_tera, 6=foe_tera, 7=own_faint, 8=foe_faint
)

# Normalized to_id -> +1 vocabulary index maps (for ChannelSession / Showdown bridge)
SPECIES_TO_ID = {pikapro.to_id(n): i + 1 for i, n in enumerate(SPECIES_NAMES) if pikapro.to_id(n)}
MOVE_TO_ID = {pikapro.to_id(n): i + 1 for i, n in enumerate(MOVE_NAMES) if pikapro.to_id(n)}
ITEM_TO_ID = {pikapro.to_id(n): i + 1 for i, n in enumerate(ITEM_NAMES) if pikapro.to_id(n)}
ABILITY_TO_ID = {pikapro.to_id(n): i + 1 for i, n in enumerate(ABILITY_NAMES) if pikapro.to_id(n)}
TYPE_TO_ID = {pikapro.to_id(n): i + 1 for i, n in enumerate(TYPE_NAMES) if pikapro.to_id(n)}
STATUS_TO_ID = {pikapro.to_id(s): i + 1 for i, s in enumerate(pikapro.STATUS_CODES) if pikapro.to_id(s)}
WEATHER_TO_ID = {
    "sunnyday": 1, "sun": 1, "raindance": 2, "rain": 2, "sandstorm": 3, "sand": 3,
    "snow": 4, "snowscape": 4, "hail": 4, "desolateland": 5, "harshsun": 5,
    "primordialsea": 6, "heavyrain": 6, "deltastream": 7, "strongwinds": 7,
}
TERRAIN_TO_ID = {
    "electricterrain": 1, "electric": 1, "grassyterrain": 2, "grassy": 2,
    "mistyterrain": 3, "misty": 3, "psychicterrain": 4, "psychic": 4,
}

# Fixed token dimensions
N_EVENTS = 16
FIELD_CONT_DIM = 30
MON_IDS_DIM = 11     # species, type1, type2, tera_type, ability, item, status, move0, move1, move2, move3
MON_CONT_DIM = 58    # scalars(9) + stats(6) + boosts(7) + pp(4) + dis(4) + volatiles(10) + def_profile(18)
MOVE_CONT_DIM = 6    # pp_frac, disabled, legal_plain, legal_tera, move_slot/3, is_active_alive
EVENT_IDS_DIM = 4    # event_kind, actor_species, target_species, move_id
EVENT_CONT_DIM = 4   # hp_delta_actor, hp_delta_target, turn_age, is_own_actor

# Column indices into pikapro.BattlePool.state()
_PC = {name: i for i, name in enumerate(pikapro.POKEMON_COLUMNS)}
_SC = {name: i for i, name in enumerate(pikapro.SIDE_COLUMNS)}
_FC = {name: i for i, name in enumerate(pikapro.FIELD_COLUMNS)}
_REQ_WAIT = pikapro.REQUEST_CODES.index("wait")
_REQ_FORCE_SWITCH = pikapro.REQUEST_CODES.index("force_switch")

# High-value battle volatiles extracted from the 128-bit volatile mask (volatiles0..3)
_VOL_NAMES = [
    "protect", "confusion", "taunt", "encore", "disable", "substitute",
    "leech_seed", "perish_song", "locked_move", "trapped",
]
_VOL_BITS = [
    (pikapro.VOLATILE_NAMES.index(v) // 32, pikapro.VOLATILE_NAMES.index(v) % 32)
    if v in pikapro.VOLATILE_NAMES else (-1, 0)
    for v in _VOL_NAMES
]
_MV_COLS = np.array([_PC[f"move{k}"] for k in range(1, 5)])
_PP_COLS = np.array([_PC[f"move{k}_pp"] for k in range(1, 5)])
_MAXPP_COLS = np.array([_PC[f"move{k}_max_pp"] for k in range(1, 5)])
_DIS_COLS = np.array([_PC[f"move{k}_disabled"] for k in range(1, 5)])
_BOOST_COLS = np.array([_PC[f"boost_{b}"] for b in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")])


def _shift_id(x: np.ndarray, vmax: int) -> np.ndarray:
    """Map pikapro int32 ID (-1 = none, 0..V-1) -> [0..V] safely clipped."""
    return np.clip(x + 1, 0, vmax - 1).astype(np.int32)


def _stage_mult(stage: np.ndarray) -> np.ndarray:
    s = stage.astype(np.float32)
    return np.where(s >= 0, (2.0 + s) / 2.0, 2.0 / (2.0 - np.minimum(s, 0.0)))


def _randbats_stat(base: int, level: int, is_hp: bool = False) -> int:
    core = (2 * base + 31 + 21) * level // 100
    return core + level + 10 if is_hp else core + 5


def _extract_volatiles(pokes: np.ndarray) -> np.ndarray:
    """pokes (..., 52) int32 -> (..., len(_VOL_NAMES)) float32."""
    out = np.zeros((*pokes.shape[:-1], len(_VOL_NAMES)), np.float32)
    v_base = _PC["volatiles0"]
    for idx, (word, bit) in enumerate(_VOL_BITS):
        if word >= 0:
            out[..., idx] = ((pokes[..., v_base + word].astype(np.uint32) >> np.uint32(bit)) & np.uint32(1)).astype(np.float32)
    return out


class BattlePoolStateEncoder:
    """Vectorized, strictly leak-free structured token encoder over pikapro.BattlePool.state().

    Tracks per-episode opponent reveal state indexed by permanent Pokemon ID (0..5) so switching never
    corrupts reveal state, and orders opponent tokens [active, other revealed in reveal order, unrevealed]
    to match ChannelSession / Showdown exactly.
    """

    def __init__(self, n: int):
        self.n = n
        self.foe_seen_order = np.full((n, 2, 6), 99, np.int32)   # reveal rank per permanent id (99 = unrevealed)
        self.foe_next_rank = np.zeros((n, 2), np.int32)
        self.foe_mv_order = np.full((n, 2, 6, 4), 99, np.int32)  # reveal rank per (perm_id, move_slot)
        self.foe_mv_next = np.zeros((n, 2, 6), np.int32)
        # Turn-delta ring buffer (oldest..newest in 0..N_EVENTS-1)
        self.ev_ids = np.zeros((n, 2, N_EVENTS, EVENT_IDS_DIM), np.int32)
        self.ev_cont = np.zeros((n, 2, N_EVENTS, EVENT_CONT_DIM), np.float32)
        # Previous step snapshot for turn-delta events
        self.prev_own_id = np.full((n, 2), -1, np.int32)
        self.prev_foe_id = np.full((n, 2), -1, np.int32)
        self.prev_own_hp = np.ones((n, 2, 6), np.float32)
        self.prev_foe_hp = np.ones((n, 2, 6), np.float32)
        self.prev_turn = np.zeros(n, np.int32)
        self.initialized = False

    def reset_done(self, done: np.ndarray):
        if not np.any(done):
            return
        self.foe_seen_order[done] = 99
        self.foe_next_rank[done] = 0
        self.foe_mv_order[done] = 99
        self.foe_mv_next[done] = 0
        self.ev_ids[done] = 0
        self.ev_cont[done] = 0.0
        self.prev_own_id[done] = -1
        self.prev_foe_id[done] = -1
        self.prev_own_hp[done] = 1.0
        self.prev_foe_hp[done] = 1.0
        self.prev_turn[done] = 0

    def _push_event(self, mask: np.ndarray, kind: int, actor_sp: np.ndarray, target_sp: np.ndarray,
                    move_id: np.ndarray, hp_d_a: np.ndarray, hp_d_t: np.ndarray, is_own: float):
        """Append one event to the 16-slot ring buffer for all (b, p) where mask[b, p] is True."""
        if not np.any(mask):
            return
        idx = np.nonzero(mask)
        self.ev_ids[idx[0], idx[1], :-1] = self.ev_ids[idx[0], idx[1], 1:]
        self.ev_cont[idx[0], idx[1], :-1] = self.ev_cont[idx[0], idx[1], 1:]
        self.ev_ids[idx[0], idx[1], -1, 0] = kind
        self.ev_ids[idx[0], idx[1], -1, 1] = actor_sp[idx]
        self.ev_ids[idx[0], idx[1], -1, 2] = target_sp[idx]
        self.ev_ids[idx[0], idx[1], -1, 3] = move_id[idx]
        self.ev_cont[idx[0], idx[1], -1, 0] = hp_d_a[idx]
        self.ev_cont[idx[0], idx[1], -1, 1] = hp_d_t[idx]
        self.ev_cont[idx[0], idx[1], -1, 2] = 0.0
        self.ev_cont[idx[0], idx[1], -1, 3] = is_own

    def encode(
        self,
        pokes: np.ndarray,
        sides: np.ndarray,
        field: np.ndarray,
        masks: np.ndarray,
        requests: np.ndarray,
        done: np.ndarray | None = None,
        return_aux: bool = True,
    ) -> dict[str, np.ndarray]:
        """Encode current BattlePool state for both players: leading shape (N, 2, ...)."""
        if not self.initialized:
            self.reset_done(np.ones(self.n, bool))
            self.initialized = True
        elif done is not None:
            self.reset_done(np.asarray(done, bool))

        n = self.n
        b_ix = np.arange(n)[:, None]
        p_ix = np.arange(2)[None, :]

        own = pokes                   # (N, 2, 6, 52), slot 0 is active
        opp = pokes[:, ::-1]          # (N, 2, 6, 52), slot 0 is opponent's active
        own_side = sides              # (N, 2, 21)
        opp_side = sides[:, ::-1]     # (N, 2, 21)

        # 1. Update opponent reveal tracking indexed by permanent Pokemon ID (0..5)
        opp_perm = opp[..., _PC["id"]]                 # (N, 2, 6) in 0..5
        opp_act_perm = opp_perm[:, :, 0]               # (N, 2) active opponent's permanent id
        newly_seen = self.foe_seen_order[b_ix, p_ix, opp_act_perm] == 99
        if np.any(newly_seen):
            ii, pp = np.nonzero(newly_seen)
            pid = opp_act_perm[ii, pp]
            self.foe_seen_order[ii, pp, pid] = self.foe_next_rank[ii, pp]
            self.foe_next_rank[ii, pp] += 1

        # Track revealed opponent moves on active opponent (PP used or last_move > -1)
        opp_act_mv = opp[:, :, 0, :][..., _MV_COLS]          # (N, 2, 4)
        opp_act_pp = opp[:, :, 0, :][..., _PP_COLS]
        opp_act_maxpp = opp[:, :, 0, :][..., _MAXPP_COLS]
        opp_act_last = opp[:, :, 0, _PC["last_move"]][..., None]
        mv_used = ((opp_act_pp < opp_act_maxpp) & (opp_act_mv >= 0)) | ((opp_act_mv == opp_act_last) & (opp_act_last >= 0))
        cur_mv_ranks = self.foe_mv_order[b_ix, p_ix, opp_act_perm]  # (N, 2, 4)
        new_mv = mv_used & (cur_mv_ranks == 99)
        if np.any(new_mv):
            for mslot in range(4):
                nm = new_mv[:, :, mslot]
                if np.any(nm):
                    ii, pp = np.nonzero(nm)
                    pid = opp_act_perm[ii, pp]
                    self.foe_mv_order[ii, pp, pid, mslot] = self.foe_mv_next[ii, pp, pid]
                    self.foe_mv_next[ii, pp, pid] += 1

        # 2. Compute turn-delta events (pure vectorized NumPy; updates only when battle progressed)
        own_perm = own[..., _PC["id"]]
        own_act_perm = own_perm[:, :, 0]
        own_hp_by_id = np.zeros((n, 2, 6), np.float32)
        opp_hp_by_id = np.zeros((n, 2, 6), np.float32)
        own_hp_frac = own[..., _PC["hp"]] / np.maximum(own[..., _PC["max_hp"]], 1).astype(np.float32)
        opp_hp_frac = opp[..., _PC["hp"]] / np.maximum(opp[..., _PC["max_hp"]], 1).astype(np.float32)
        own_hp_by_id[b_ix[..., None], p_ix[..., None], own_perm] = own_hp_frac
        opp_hp_by_id[b_ix[..., None], p_ix[..., None], opp_perm] = opp_hp_frac

        turn = field[:, _FC["turn"]]                           # (N,)
        turn_advanced = (turn > self.prev_turn) & (self.prev_turn > 0)
        if np.any(turn_advanced):
            ta = turn_advanced[:, None] & np.ones((1, 2), bool)
            # Age existing events by +0.05 (capped at 1.0)
            self.ev_cont[turn_advanced, :, :, 2] = np.minimum(self.ev_cont[turn_advanced, :, :, 2] + 0.05, 1.0)
            own_sp = _shift_id(own[:, :, 0, _PC["species"]], VOCAB_SIZES["species"])
            opp_sp = _shift_id(opp[:, :, 0, _PC["species"]], VOCAB_SIZES["species"])
            own_last = _shift_id(own[:, :, 0, _PC["last_move"]], VOCAB_SIZES["moves"])
            opp_last = _shift_id(opp[:, :, 0, _PC["last_move"]], VOCAB_SIZES["moves"])
            d_own_hp = own_hp_by_id[b_ix, p_ix, own_act_perm] - self.prev_own_hp[b_ix, p_ix, own_act_perm]
            d_opp_hp = opp_hp_by_id[b_ix, p_ix, opp_act_perm] - self.prev_foe_hp[b_ix, p_ix, opp_act_perm]
            zero_mv = np.zeros((n, 2), np.int32)
            # Own switch / move
            own_sw = ta & (self.prev_own_id >= 0) & (own_act_perm != self.prev_own_id)
            own_mv = ta & ~own_sw & (own_last > 0)
            self._push_event(own_sw, 3, own_sp, opp_sp, zero_mv, d_own_hp, d_opp_hp, 1.0)
            self._push_event(own_mv, 1, own_sp, opp_sp, own_last, d_own_hp, d_opp_hp, 1.0)
            # Foe switch / move
            foe_sw = ta & (self.prev_foe_id >= 0) & (opp_act_perm != self.prev_foe_id)
            foe_mv = ta & ~foe_sw & (opp_last > 0)
            self._push_event(foe_sw, 4, opp_sp, own_sp, zero_mv, d_opp_hp, d_own_hp, 0.0)
            self._push_event(foe_mv, 2, opp_sp, own_sp, opp_last, d_opp_hp, d_own_hp, 0.0)

        self.prev_own_id[:] = own_act_perm
        self.prev_foe_id[:] = opp_act_perm
        self.prev_own_hp[:] = own_hp_by_id
        self.prev_foe_hp[:] = opp_hp_by_id
        self.prev_turn[:] = turn

        # 3. Build leak-free opponent token ordering: slot 0 = active, then revealed in reveal order, then unrevealed
        slot_ranks = self.foe_seen_order[b_ix[..., None], p_ix[..., None], opp_perm].copy()  # (N, 2, 6)
        slot_ranks[:, :, 0] = -1  # active always first
        opp_order = np.argsort(slot_ranks, axis=-1, kind="stable")                           # (N, 2, 6)
        opp_sorted = np.take_along_axis(opp, opp_order[..., None], axis=2)                   # (N, 2, 6, 52)
        opp_sorted_perm = opp_sorted[..., _PC["id"]]
        opp_is_seen = self.foe_seen_order[b_ix[..., None], p_ix[..., None], opp_sorted_perm] < 99  # (N, 2, 6)

        # Left-align revealed opponent moves by reveal rank so slot index never leaks
        opp_mv_ranks = self.foe_mv_order[b_ix[..., None], p_ix[..., None], opp_sorted_perm]  # (N, 2, 6, 4)
        mv_perm = np.argsort(opp_mv_ranks, axis=-1, kind="stable")                           # (N, 2, 6, 4)
        opp_mv_ranks_sorted = np.take_along_axis(opp_mv_ranks, mv_perm, axis=-1)
        opp_mv_revealed = (opp_mv_ranks_sorted < 99) & opp_is_seen[..., None]

        # 4. Assemble Field token (N, 2, 2) ids + (N, 2, FIELD_CONT_DIM) float32
        weather_id = np.broadcast_to(_shift_id(field[:, _FC["weather"]], VOCAB_SIZES["weather"])[:, None], (n, 2))
        terrain_id = np.broadcast_to(_shift_id(field[:, _FC["terrain"]], VOCAB_SIZES["terrain"])[:, None], (n, 2))
        field_ids = np.stack([weather_id, terrain_id], axis=-1).astype(np.int32)

        own_spe = (own[:, :, 0, _PC["spe"]].astype(np.float32)
                   * _stage_mult(own[:, :, 0, _PC["boost_spe"]])
                   * np.where(own[:, :, 0, _PC["status"]] == 3, 0.5, 1.0))
        opp_spe = (opp[:, :, 0, _PC["spe"]].astype(np.float32)
                   * _stage_mult(opp[:, :, 0, _PC["boost_spe"]])
                   * np.where(opp[:, :, 0, _PC["status"]] == 3, 0.5, 1.0))
        speed_ratio = np.clip(np.log2(np.maximum(own_spe, 1.0) / np.maximum(opp_spe, 1.0)), -2.0, 2.0) / 2.0
        faster = np.sign(own_spe - opp_spe)
        f_bcast = lambda col, scale: np.broadcast_to((field[:, _FC[col]].astype(np.float32) / scale)[:, None], (n, 2))
        field_cont = np.stack([
            np.clip(f_bcast("turn", 100.0), 0.0, 3.0),
            f_bcast("weather_turns", 8.0),
            f_bcast("terrain_turns", 8.0),
            f_bcast("trick_room_turns", 5.0),
            f_bcast("gravity_turns", 5.0),
            f_bcast("magic_room_turns", 5.0),
            f_bcast("wonder_room_turns", 5.0),
            own_side[:, :, _SC["total_fainted"]] / 6.0,
            opp_side[:, :, _SC["total_fainted"]] / 6.0,
            (own_side[:, :, _SC["gimmicks_used"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["gimmicks_used"]] > 0).astype(np.float32),
            (requests == _REQ_FORCE_SWITCH).astype(np.float32),
            (own_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32),
            own_side[:, :, _SC["spikes"]] / 3.0,
            own_side[:, :, _SC["toxic_spikes"]] / 2.0,
            (own_side[:, :, _SC["sticky_web"]] > 0).astype(np.float32),
            own_side[:, :, _SC["reflect"]] / 8.0,
            own_side[:, :, _SC["light_screen"]] / 8.0,
            own_side[:, :, _SC["aurora_veil"]] / 8.0,
            own_side[:, :, _SC["tailwind"]] / 4.0,
            (opp_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32),
            opp_side[:, :, _SC["spikes"]] / 3.0,
            opp_side[:, :, _SC["toxic_spikes"]] / 2.0,
            (opp_side[:, :, _SC["sticky_web"]] > 0).astype(np.float32),
            opp_side[:, :, _SC["reflect"]] / 8.0,
            opp_side[:, :, _SC["light_screen"]] / 8.0,
            opp_side[:, :, _SC["aurora_veil"]] / 8.0,
            opp_side[:, :, _SC["tailwind"]] / 4.0,
            speed_ratio,
            faster,
        ], axis=-1).astype(np.float32)

        # 5. Assemble Own 6 + Foe 6 Pokemon tokens -> (N, 2, 12, MON_IDS_DIM) & (N, 2, 12, MON_CONT_DIM)
        own_ids, own_cont = self._encode_mons(own, is_own=True)
        opp_ids, opp_cont = self._encode_mons(opp_sorted, is_own=False, seen=opp_is_seen,
                                              mv_perm=mv_perm, mv_seen=opp_mv_revealed)
        mon_ids = np.concatenate([own_ids, opp_ids], axis=2)
        mon_cont = np.concatenate([own_cont, opp_cont], axis=2)

        # 6. Assemble Own Active 4 Move tokens -> (N, 2, 4) move_id & (N, 2, 4, MOVE_CONT_DIM)
        act = own[:, :, 0, :]                                # (N, 2, 52)
        move_ids = _shift_id(act[..., _MV_COLS], VOCAB_SIZES["moves"])
        act_pp = act[..., _PP_COLS].astype(np.float32)
        act_maxpp = np.maximum(act[..., _MAXPP_COLS], 1).astype(np.float32)
        act_dis = (act[..., _DIS_COLS] > 0).astype(np.float32)
        legal_plain = masks[:, :, 0:8:2].astype(np.float32)  # actions 0, 2, 4, 6
        legal_tera = masks[:, :, 1:8:2].astype(np.float32)   # actions 1, 3, 5, 7
        slot_pos = np.broadcast_to((np.arange(4, dtype=np.float32) / 3.0)[None, None, :], (n, 2, 4))
        alive_act = np.broadcast_to((act[:, :, _PC["fainted"]] == 0).astype(np.float32)[:, :, None], (n, 2, 4))
        move_cont = np.stack([act_pp / act_maxpp, act_dis, legal_plain, legal_tera, slot_pos, alive_act], axis=-1).astype(np.float32)

        out = dict(
            field_ids=field_ids,
            field_cont=field_cont,
            mon_ids=mon_ids,
            mon_cont=mon_cont,
            move_ids=move_ids,
            move_cont=move_cont,
            ev_ids=self.ev_ids.copy(),
            ev_cont=self.ev_cont.copy(),
        )
        if return_aux:
            # Ground-truth hidden-info targets aligned with opponent tokens 0..5 (never fed into model inputs!)
            out["aux_opp_seen"] = opp_is_seen.astype(np.bool_)
            out["aux_opp_untera"] = (opp_is_seen & (opp_sorted[..., _PC["terastallized"]] == 0)).astype(np.bool_)
            out["aux_opp_item"] = _shift_id(opp_sorted[..., _PC["item"]], VOCAB_SIZES["items"])
            out["aux_opp_ability"] = _shift_id(opp_sorted[..., _PC["ability"]], VOCAB_SIZES["abilities"])
            out["aux_opp_tera"] = _shift_id(opp_sorted[..., _PC["tera_type"]], VOCAB_SIZES["types"])
            out["aux_opp_moves"] = _shift_id(opp_sorted[..., _MV_COLS], VOCAB_SIZES["moves"])  # (N, 2, 6, 4)
        return out

    def _encode_mons(self, arr, is_own: bool, seen=None, mv_perm=None, mv_seen=None):
        """arr: (N, 2, 6, 52) int32 -> ids (N, 2, 6, 11) int32, cont (N, 2, 6, 52) float32."""
        sp = _shift_id(arr[..., _PC["species"]], VOCAB_SIZES["species"])
        t1 = _shift_id(arr[..., _PC["type1"]], VOCAB_SIZES["types"])
        t2 = _shift_id(arr[..., _PC["type2"]], VOCAB_SIZES["types"])
        terad = (arr[..., _PC["terastallized"]] > 0)
        tera_raw = _shift_id(arr[..., _PC["tera_type"]], VOCAB_SIZES["types"])
        tera = tera_raw if is_own else np.where(terad, tera_raw, 0)
        # Own sees full item/ability/moves; foe masks unrevealed item/ability/moves strictly to 0
        abil = _shift_id(arr[..., _PC["ability"]], VOCAB_SIZES["abilities"]) if is_own else np.zeros_like(sp)
        item = _shift_id(arr[..., _PC["item"]], VOCAB_SIZES["items"]) if is_own else np.zeros_like(sp)
        stat = _shift_id(arr[..., _PC["status"]], VOCAB_SIZES["status"])

        raw_mvs = _shift_id(arr[..., _MV_COLS], VOCAB_SIZES["moves"])
        raw_pp = arr[..., _PP_COLS].astype(np.float32) / np.maximum(arr[..., _MAXPP_COLS], 1).astype(np.float32)
        raw_dis = (arr[..., _DIS_COLS] > 0).astype(np.float32)
        if not is_own:
            mvs = np.where(mv_seen, np.take_along_axis(raw_mvs, mv_perm, axis=-1), 0)
            pp_frac = np.where(mv_seen, np.take_along_axis(raw_pp, mv_perm, axis=-1), 0.0)
            dis = np.where(mv_seen, np.take_along_axis(raw_dis, mv_perm, axis=-1), 0.0)
        else:
            mvs, pp_frac, dis = raw_mvs, raw_pp, raw_dis

        ids = np.concatenate([
            np.stack([sp, t1, t2, tera, abil, item, stat], axis=-1),
            mvs,
        ], axis=-1).astype(np.int32)

        hp_max = np.maximum(arr[..., _PC["max_hp"]], 1).astype(np.float32)
        hp_frac = arr[..., _PC["hp"]].astype(np.float32) / hp_max
        # Leak-free stats: own has all 6 real stats; foe zeroes atk (avoids 0-Atk-IV leak on special attackers)
        atk = (arr[..., _PC["atk"]].astype(np.float32) / 500.0) if is_own else np.zeros_like(hp_frac)
        stats6 = np.stack([
            hp_max / 500.0,
            atk,
            arr[..., _PC["def"]].astype(np.float32) / 500.0,
            arr[..., _PC["spa"]].astype(np.float32) / 500.0,
            arr[..., _PC["spd"]].astype(np.float32) / 500.0,
            arr[..., _PC["spe"]].astype(np.float32) / 500.0,
        ], axis=-1)
        boosts = arr[..., _BOOST_COLS].astype(np.float32) / 6.0
        vols = _extract_volatiles(arr)  # (N, 2, 6, 10)
        scalars = np.stack([
            np.ones_like(hp_frac),
            np.full_like(hp_frac, 1.0 if is_own else 0.0),
            (arr[..., _PC["active_slot"]] >= 0).astype(np.float32),
            (arr[..., _PC["fainted"]] > 0).astype(np.float32),
            terad.astype(np.float32),
            arr[..., _PC["level"]].astype(np.float32) / 100.0,
            hp_frac,
            np.clip(arr[..., _PC["status_counter"]].astype(np.float32) / 5.0, 0.0, 1.0),
            np.clip(arr[..., _PC["active_turns"]].astype(np.float32) / 10.0, 0.0, 1.0),
        ], axis=-1)  # 9
        def_prof = DEF_PROFILE[t1, t2]  # (N, 2, 6, 18)
        cont = np.concatenate([scalars, stats6, boosts, pp_frac, dis, vols, def_prof], axis=-1).astype(np.float32)

        if not is_own:
            m = seen[..., None]
            ids = np.where(m, ids, 0)
            cont = np.where(m, cont, 0.0)
        return ids, cont


class ChannelSessionEncoder:
    """Single-battle Showdown bridge encoder producing the exact same token arrays as BattlePoolStateEncoder
    from a pikapro.rl.ChannelSession (BattleView + Showdown request JSON)."""

    def __init__(self):
        self.ev_ids = np.zeros((N_EVENTS, EVENT_IDS_DIM), np.int32)
        self.ev_cont = np.zeros((N_EVENTS, EVENT_CONT_DIM), np.float32)
        self.prev_own_ident = None
        self.prev_foe_ident = None
        self.prev_own_hp: dict[str, float] = {}
        self.prev_foe_hp: dict[str, float] = {}
        self.prev_turn = 0
        self.foe_order: list[str] = []
        self.foe_move_order: dict[str, list[str]] = {}
        self.last_own_move = 0
        self.last_foe_move = 0

    def observe_protocol(self, lines: list[str], own_side: str):
        """Record last used move per side from public protocol lines (for turn-delta event history)."""
        for line in lines:
            if line.startswith("|move|"):
                parts = line.split("|")
                if len(parts) >= 4:
                    actor = parts[2][:2]
                    mid = MOVE_TO_ID.get(pikapro.to_id(parts[3]), 0)
                    if actor == own_side:
                        self.last_own_move = mid
                    else:
                        self.last_foe_move = mid

    def _push(self, kind: int, actor_sp: int, target_sp: int, move_id: int, hp_d_a: float, hp_d_t: float, is_own: float):
        self.ev_ids[:-1] = self.ev_ids[1:]
        self.ev_cont[:-1] = self.ev_cont[1:]
        self.ev_ids[-1] = (kind, actor_sp, target_sp, move_id)
        self.ev_cont[-1] = (hp_d_a, hp_d_t, 0.0, is_own)

    def encode(self, view, request: dict, mask_15: np.ndarray) -> dict[str, np.ndarray]:
        """Encode one ChannelSession decision -> batch-1 arrays matching BattlePoolStateEncoder."""
        # Own team in live request team-position order (matches BattlePool slot 0..5!)
        req_mons = (request.get("side") or {}).get("pokemon") or []
        own_role = view.player_role or "p1"
        foe_role = "p2" if own_role == "p1" else "p1"
        by_slot = {p.slot: (ident, p) for ident, p in view.team.items() if p.slot is not None}
        own_list = []
        for k, pm in enumerate(req_mons[:6]):
            det_sp = (pm.get("details") or "").split(",")[0].strip()
            key_det = f"{own_role}: {det_sp}"
            if key_det in view.team:
                own_list.append((key_det, view.team[key_det]))
            elif pm["ident"] in view.team:
                own_list.append((pm["ident"], view.team[pm["ident"]]))
            elif k in by_slot:
                own_list.append(by_slot[k])
            else:
                own_list.append((pm["ident"], None))

        # Opponent team: active first, then other revealed in reveal order
        foe_act = view.opponent_active_pokemon
        foe_act_ident = foe_act.identifier(foe_role) if foe_act is not None else None
        for ident in view.opponent_team:
            if ident not in self.foe_order:
                self.foe_order.append(ident)
        foe_list = []
        if foe_act is not None and foe_act_ident is not None:
            foe_list.append((foe_act_ident, foe_act))
        for ident in self.foe_order:
            q = view.opponent_team.get(ident)
            if q is not None and ident != foe_act_ident:
                foe_list.append((ident, q))
        foe_list = foe_list[:6]

        # Update turn-delta events
        own_act_ident, own_act = own_list[0] if own_list else (None, None)
        turn = int(view.turn or 0)
        if turn > self.prev_turn and self.prev_turn > 0:
            self.ev_cont[:, 2] = np.minimum(self.ev_cont[:, 2] + 0.05, 1.0)
            own_sp = SPECIES_TO_ID.get(own_act.species, 0) if own_act else 0
            foe_sp = SPECIES_TO_ID.get(foe_act.species, 0) if foe_act else 0
            own_hp = float(own_act.current_hp_fraction or 0.0) if own_act else 0.0
            foe_hp = float(foe_act.current_hp_fraction or 0.0) if foe_act else 0.0
            d_own = own_hp - self.prev_own_hp.get(own_act_ident, own_hp) if own_act_ident else 0.0
            d_foe = foe_hp - self.prev_foe_hp.get(foe_act_ident, foe_hp) if foe_act_ident else 0.0
            if self.prev_own_ident and own_act_ident and own_act_ident != self.prev_own_ident:
                self._push(3, own_sp, foe_sp, 0, d_own, d_foe, 1.0)
            elif self.last_own_move > 0:
                self._push(1, own_sp, foe_sp, self.last_own_move, d_own, d_foe, 1.0)
            if self.prev_foe_ident and foe_act_ident and foe_act_ident != self.prev_foe_ident:
                self._push(4, foe_sp, own_sp, 0, d_foe, d_own, 0.0)
            elif self.last_foe_move > 0:
                self._push(2, foe_sp, own_sp, self.last_foe_move, d_foe, d_own, 0.0)
            self.last_own_move = 0
            self.last_foe_move = 0
        self.prev_turn = turn
        self.prev_own_ident = own_act_ident
        self.prev_foe_ident = foe_act_ident
        for ident, p in view.team.items():
            self.prev_own_hp[ident] = float(p.current_hp_fraction or 0.0)
        for ident, q in view.opponent_team.items():
            self.prev_foe_hp[ident] = float(q.current_hp_fraction or 0.0)

        # Field token
        w_id = 0
        w_turns = 0.0
        for wk, wt in (view.weather or {}).items():
            w_id = WEATHER_TO_ID.get(pikapro.to_id(wk), 0)
            w_turns = float(wt) / 8.0
            break
        t_id = 0
        t_turns = 0.0
        flds = view.fields or {}
        for fk, ft in flds.items():
            fid = TERRAIN_TO_ID.get(pikapro.to_id(fk), 0)
            if fid:
                t_id, t_turns = fid, float(ft) / 8.0
                break
        field_ids = np.array([w_id, t_id], np.int32)

        def _sc(d, key, scale):
            return float((d or {}).get(key, 0)) / scale

        osc = view.side_conditions or {}
        fsc = view.opponent_side_conditions or {}
        own_spe = self._eff_spe(own_act, is_own=True)
        foe_spe = self._eff_spe(foe_act, is_own=False)
        spe_ratio = float(np.clip(np.log2(max(own_spe, 1.0) / max(foe_spe, 1.0)), -2.0, 2.0) / 2.0)
        faster = float(np.sign(own_spe - foe_spe))
        field_cont = np.array([
            min(turn / 100.0, 3.0), w_turns, t_turns,
            float(flds.get("trickroom", 0)) / 5.0,
            float(flds.get("gravity", 0)) / 5.0,
            float(flds.get("magicroom", 0)) / 5.0,
            float(flds.get("wonderroom", 0)) / 5.0,
            sum(1 for p in view.team.values() if p.fainted) / 6.0,
            sum(1 for q in view.opponent_team.values() if q.fainted) / 6.0,
            float(bool(view.used_tera)), float(bool(view.opponent_used_tera)),
            float(bool(view.force_switch)),
            float(bool(osc.get("stealthrock"))), _sc(osc, "spikes", 3.0), _sc(osc, "toxicspikes", 2.0), float(bool(osc.get("stickyweb"))),
            _sc(osc, "reflect", 8.0), _sc(osc, "lightscreen", 8.0), _sc(osc, "auroraveil", 8.0), _sc(osc, "tailwind", 4.0),
            float(bool(fsc.get("stealthrock"))), _sc(fsc, "spikes", 3.0), _sc(fsc, "toxicspikes", 2.0), float(bool(fsc.get("stickyweb"))),
            _sc(fsc, "reflect", 8.0), _sc(fsc, "lightscreen", 8.0), _sc(fsc, "auroraveil", 8.0), _sc(fsc, "tailwind", 4.0),
            spe_ratio, faster,
        ], np.float32)

        # Pokemon tokens (12)
        mon_ids = np.zeros((12, MON_IDS_DIM), np.int32)
        mon_cont = np.zeros((12, MON_CONT_DIM), np.float32)
        for k, (ident, p) in enumerate(own_list):
            if p is not None:
                mon_ids[k], mon_cont[k] = self._encode_one(ident, p, is_own=True)
        for k, (ident, q) in enumerate(foe_list):
            mon_ids[6 + k], mon_cont[6 + k] = self._encode_one(ident, q, is_own=False)

        # Active move tokens (4)
        move_ids = np.zeros(4, np.int32)
        move_cont = np.zeros((4, MOVE_CONT_DIM), np.float32)
        req_moves = ((request.get("active") or [{}])[0]).get("moves") or []
        alive_act = float(own_act is not None and not own_act.fainted)
        for j, rm in enumerate(req_moves[:4]):
            move_ids[j] = MOVE_TO_ID.get(pikapro.to_id(rm.get("id") or rm.get("move") or ""), 0)
            pp = float(rm.get("pp", 1))
            maxpp = float(max(rm.get("maxpp", 1), 1))
            dis = float(bool(rm.get("disabled")))
            move_cont[j] = (pp / maxpp, dis, float(mask_15[2 * j]), float(mask_15[2 * j + 1]), j / 3.0, alive_act)

        return dict(
            field_ids=field_ids[None],
            field_cont=field_cont[None],
            mon_ids=mon_ids[None],
            mon_cont=mon_cont[None],
            move_ids=move_ids[None],
            move_cont=move_cont[None],
            ev_ids=self.ev_ids[None].copy(),
            ev_cont=self.ev_cont[None].copy(),
        )

    def _eff_spe(self, p, is_own: bool) -> float:
        if p is None or not p.level:
            return 100.0
        if is_own and p.stats and p.stats.get("spe"):
            spe = float(p.stats["spe"])
        elif p.base_stats and "spe" in p.base_stats:
            spe = float(_randbats_stat(p.base_stats["spe"], p.level))
        else:
            spe = 100.0
        st = float((p.boosts or {}).get("spe", 0))
        mult = (2.0 + st) / 2.0 if st >= 0 else 2.0 / (2.0 - st)
        return spe * mult * (0.5 if p.status == "par" else 1.0)

    def _encode_one(self, ident: str, p, is_own: bool):
        sp = SPECIES_TO_ID.get(p.species, 0)
        t1 = TYPE_TO_ID.get(pikapro.to_id(p.type_1 or ""), 0)
        t2 = TYPE_TO_ID.get(pikapro.to_id(p.type_2 or ""), 0)
        tera = TYPE_TO_ID.get(pikapro.to_id(p.tera_type or ""), 0) if (is_own or p.is_terastallized) else 0
        # Match BattlePool training: own exposes item/ability; foe masks to 0 (aligned with training distribution)
        abil = ABILITY_TO_ID.get(pikapro.to_id(p.ability or ""), 0) if is_own else 0
        item = ITEM_TO_ID.get(pikapro.to_id(p.item or ""), 0) if is_own else 0
        stat = STATUS_TO_ID.get(pikapro.to_id(p.status or "none"), 1)

        mvs = np.zeros(4, np.int32)
        pp_f = np.zeros(4, np.float32)
        dis = np.zeros(4, np.float32)
        if is_own:
            mlist = list((p.moves or {}).values())[:4]
        else:
            order = self.foe_move_order.setdefault(ident, [])
            for mid in (p.moves or {}):
                if mid not in order:
                    order.append(mid)
            mlist = [p.moves[mid] for mid in order[:4] if mid in (p.moves or {})]
        for j, mv in enumerate(mlist):
            mvs[j] = MOVE_TO_ID.get(mv.id, 0)
            if mv.current_pp is not None and mv.max_pp:
                pp_f[j] = float(mv.current_pp) / max(float(mv.max_pp), 1.0)
            else:
                pp_f[j] = 1.0
            dis[j] = float(bool(mv.disabled))

        ids = np.array([sp, t1, t2, tera, abil, item, stat, *mvs], np.int32)
        lvl = int(p.level or 0)
        base = p.base_stats or {}
        st = p.stats or {}
        if is_own:
            hp_max = float(p.max_hp or (_randbats_stat(base["hp"], lvl, True) if ("hp" in base and lvl) else 1))
        else:
            # Showdown reports opponent HP in percent (max_hp == 100), so compute real Randbats max HP from base stats
            hp_max = float(_randbats_stat(base["hp"], lvl, True) if ("hp" in base and lvl) else (p.max_hp or 1))
        atk = float(st.get("atk") or (_randbats_stat(base["atk"], lvl) if ("atk" in base and lvl) else 0)) / 500.0 if is_own else 0.0
        def_s = float((st.get("def") if is_own else None) or (_randbats_stat(base["def"], lvl) if ("def" in base and lvl) else 0)) / 500.0
        spa_s = float((st.get("spa") if is_own else None) or (_randbats_stat(base["spa"], lvl) if ("spa" in base and lvl) else 0)) / 500.0
        spd_s = float((st.get("spd") if is_own else None) or (_randbats_stat(base["spd"], lvl) if ("spd" in base and lvl) else 0)) / 500.0
        spe_s = float((st.get("spe") if is_own else None) or (_randbats_stat(base["spe"], lvl) if ("spe" in base and lvl) else 0)) / 500.0
        bst = p.boosts or {}
        boosts = np.array([float(bst.get(k, 0)) / 6.0 for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")], np.float32)
        eff_set = {pikapro.to_id(e) for e in (p.effects or ())}
        vols = np.array([float(pikapro.to_id(v) in eff_set) for v in _VOL_NAMES], np.float32)
        act_turns = 0.0 if not p.active else (0.1 if (p.first_turn or (self.prev_turn <= 1)) else 0.2)
        scalars = np.array([
            1.0, 1.0 if is_own else 0.0, float(bool(p.active)), float(bool(p.fainted)),
            float(bool(p.is_terastallized)), lvl / 100.0, float(p.current_hp_fraction or 0.0),
            min(float(p.status_counter or 0) / 5.0, 1.0), act_turns,
        ], np.float32)
        cont = np.concatenate([scalars, np.array([hp_max / 500.0, atk, def_s, spa_s, spd_s, spe_s], np.float32),
                               boosts, pp_f, dis, vols, DEF_PROFILE[t1, t2]]).astype(np.float32)
        return ids, cont
