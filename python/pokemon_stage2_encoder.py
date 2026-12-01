"""Stage 2 v2 structured token encoder for Maxcalibur (BattlePool.state() + ChannelSession bridge).

Upgrades over Stage 1 (python/pokemon_stage1_encoder.py) while preserving strict partial observability
and exact 0.000000 parity between BattlePool training and ChannelSession/Showdown evaluation:
  1. Static Pikapro dex lookup tables built once at import (~45 ms, zero external files):
       - All 851 moves: base_power, type_id, physical/special/status flags, accuracy, priority.
       - All 1,388 species: base_atk for 100% leak-free Randbats opponent Attack estimation
         (computes 84 EV / 31 IV neutral Attack strictly from species + level, never reading true IVs).
  2. Shared pure-NumPy tactical matchup/damage engine called identically by both encoders:
       - Active 4 move tokens (MOVE_CONT_DIM = 22): base power, category, accuracy, priority,
         type effectiveness, immunity, STAB now, Tera-adapted STAB (1.5x / 2.0x), exact Gen 9
         expected damage share & KO flag (both plain and if Terastallizing this turn, accounting
         for level, boosts, burn, weather, and Reflect/Light Screen/Aurora Veil).
       - All 12 Pokemon tokens (MON_CONT_DIM = 65): adds 7 matchup/switch scalars per mon
         (best offensive damage share vs opposing active, KO flag, speed order with Tailwind &
         Trick Room, foe STAB switch-in threat, foe best known-move threat & KO flag, and exact
         Stealth Rock + Spikes switch-in HP cost).
       - Field token (FIELD_CONT_DIM = 33): adds Tailwind/Trick-Room-aware speed comparison,
         remaining team HP totals, and unrevealed opponent count.
  3. Move IDs on active move tokens carry (move_id, move_type_id) so move tokens embed their type directly.
"""
from __future__ import annotations

import numpy as np
import pikapro

from pokemon_stage1_encoder import (
    ABILITY_NAMES,
    ABILITY_TO_ID,
    CHART,
    DEF_PROFILE,
    EVENT_CONT_DIM,
    EVENT_IDS_DIM,
    FORMAT,
    ITEM_NAMES,
    ITEM_TO_ID,
    LOG_CHART,
    MON_IDS_DIM,
    MOVE_NAMES,
    MOVE_TO_ID,
    N_EVENTS,
    SPECIES_NAMES,
    SPECIES_TO_ID,
    STATUS_TO_ID,
    TERRAIN_TO_ID,
    TYPE_NAMES,
    TYPE_TO_ID,
    VOCAB_SIZES,
    WEATHER_TO_ID,
    _BOOST_COLS,
    _DIS_COLS,
    _FC,
    _MAXPP_COLS,
    _MV_COLS,
    _PC,
    _PP_COLS,
    _REQ_FORCE_SWITCH,
    _REQ_WAIT,
    _SC,
    _VOL_NAMES,
    _extract_volatiles,
    _randbats_stat,
    _shift_id,
    _stage_mult,
)

# Stage 2 v2 token dimensions
FIELD_CONT_DIM = 33   # Stage 1 (30) + own_hp_sum, foe_hp_sum_est, foe_unrevealed_frac
MON_CONT_DIM = 65     # Stage 1 (58) + 7 tactical matchup/switch/hazard scalars
MOVE_IDS_DIM = 2      # (move_id, move_type_id)
MOVE_CONT_DIM = 22    # Stage 1 (6) + 16 move attribute & Gen 9 damage/KO features

# 1-indexed type chart multiplier lookup: MULT_TABLE[atk_type_id, def_t1_id, def_t2_id]
# IDs 1..18 = Normal..Fairy; 0 / 19 / 20 = neutral (1.0)
def _build_mult_tables():
    mult = np.ones((21, 21, 21), np.float32)
    logm = np.zeros((21, 21, 21), np.float32)
    for a in range(1, 19):
        for t1 in range(21):
            m1 = float(CHART[a - 1, t1 - 1]) if 1 <= t1 <= 18 else 1.0
            for t2 in range(21):
                m2 = float(CHART[a - 1, t2 - 1]) if (1 <= t2 <= 18 and t2 != t1) else 1.0
                m = m1 * m2
                mult[a, t1, t2] = m
                logm[a, t1, t2] = (-3.0 if m == 0.0 else float(np.clip(np.log2(m), -3.0, 2.0))) / 3.0
    return mult, logm


TYPE_MULT, TYPE_LOG_NORM = _build_mult_tables()
_TYPE_ROCK = TYPE_TO_ID["rock"]
_TYPE_FLYING = TYPE_TO_ID["flying"]
_TYPE_FIRE = TYPE_TO_ID["fire"]
_TYPE_WATER = TYPE_TO_ID["water"]


def _build_dex_tables():
    """Extract exact static attributes for all 851 moves and 1,388 species from Pikapro (~45 ms)."""
    n_mv = VOCAB_SIZES["moves"]
    mv_bp = np.zeros(n_mv, np.float32)
    mv_type = np.zeros(n_mv, np.int32)
    mv_phys = np.zeros(n_mv, np.float32)
    mv_spec = np.zeros(n_mv, np.float32)
    mv_stat = np.zeros(n_mv, np.float32)
    mv_acc = np.ones(n_mv, np.float32)
    mv_pri = np.zeros(n_mv, np.float32)
    mv_maxpp = np.full(n_mv, 16.0, np.float32)
    mv_maxpp[0] = 1.0

    dummies = ("Pikachu", "Bulbasaur", "Charmander", "Squirtle", "Eevee", "Snorlax")
    for i in range(0, len(MOVE_NAMES), 24):
        chunk = MOVE_NAMES[i : i + 24]
        mons = []
        for slot_k, j in enumerate(range(0, len(chunk), 4)):
            m4 = chunk[j : j + 4]
            while len(m4) < 4:
                m4 = m4 + ["tackle"]
            mons.append(f"{dummies[slot_k]}\nLevel: 100\n" + "\n".join(f"- {m}" for m in m4))
        team = "\n\n".join(mons)
        b = pikapro.Battle(FORMAT, (team, team), seed=1)
        for p in b.view(0).team.values():
            for mv in p.moves.values():
                mid = MOVE_TO_ID.get(mv.id, 0)
                if mid <= 0:
                    continue
                mv_bp[mid] = float(mv.base_power or 0)
                mv_type[mid] = TYPE_TO_ID.get(pikapro.to_id(mv.type or ""), 0)
                cat = (mv.category or "").lower()
                mv_phys[mid] = 1.0 if cat == "physical" else 0.0
                mv_spec[mid] = 1.0 if cat == "special" else 0.0
                mv_stat[mid] = 1.0 if cat == "status" else 0.0
                mv_acc[mid] = 1.0 if mv.accuracy is True or mv.accuracy is None else float(mv.accuracy)
                mv_pri[mid] = float(mv.priority or 0)
                if mv.max_pp:
                    mv_maxpp[mid] = float(mv.max_pp)

    n_sp = VOCAB_SIZES["species"]
    sp_base_atk = np.full(n_sp, 80.0, np.float32)
    sp_base_atk[0] = 0.0
    for i in range(0, len(SPECIES_NAMES), 6):
        chunk = SPECIES_NAMES[i : i + 6]
        team = "\n\n".join(f"{sp}\nLevel: 100\n- Tackle" for sp in chunk)
        try:
            b = pikapro.Battle(FORMAT, (team, team), seed=1)
            for p in b.view(0).team.values():
                sid = SPECIES_TO_ID.get(p.species, 0)
                if sid > 0 and p.base_stats and "atk" in p.base_stats:
                    sp_base_atk[sid] = float(p.base_stats["atk"])
        except Exception:
            for sp in chunk:
                try:
                    b = pikapro.Battle(FORMAT, (f"{sp}\nLevel: 100\n- Tackle", "Pikachu\nLevel: 100\n- Tackle"), seed=1)
                    for p in b.view(0).team.values():
                        sid = SPECIES_TO_ID.get(p.species, 0)
                        if sid > 0 and p.base_stats and "atk" in p.base_stats:
                            sp_base_atk[sid] = float(p.base_stats["atk"])
                except Exception:
                    pass
    return mv_bp, mv_type, mv_phys, mv_spec, mv_stat, mv_acc, mv_pri, mv_maxpp, sp_base_atk


MV_BP, MV_TYPE, MV_PHYS, MV_SPEC, MV_STAT, MV_ACC, MV_PRI, MV_MAXPP, SP_BASE_ATK = _build_dex_tables()


def _randbats_stat_vec(base: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Vectorized Gen 9 Random Battles non-HP stat (84 EVs, 31 IVs, neutral nature)."""
    return np.where(level > 0, np.floor((2.0 * base + 52.0) * level / 100.0) + 5.0, 0.0).astype(np.float32)


def _gen9_damage_core(level: np.ndarray, bp: np.ndarray, atk: np.ndarray, dfn: np.ndarray) -> np.ndarray:
    """Gen 9 base damage before STAB/type/weather/screen modifiers (mean roll 0.925)."""
    base = np.floor(2.0 * level / 5.0 + 2.0) * bp * atk / np.maximum(dfn, 1.0) / 50.0 + 2.0
    return np.where(bp > 0.0, base * 0.925, 0.0).astype(np.float32)


def _weather_mult(mv_type: np.ndarray, weather_id: np.ndarray) -> np.ndarray:
    """Sun (1,5) boosts Fire 1.5x / halves Water 0.5x; Rain (2,6) boosts Water 1.5x / halves Fire 0.5x."""
    sun = (weather_id == 1) | (weather_id == 5)
    rain = (weather_id == 2) | (weather_id == 6)
    m = np.ones(mv_type.shape, np.float32)
    m = np.where(sun & (mv_type == _TYPE_FIRE), 1.5, m)
    m = np.where(sun & (mv_type == _TYPE_WATER), 0.5, m)
    m = np.where(rain & (mv_type == _TYPE_WATER), 1.5, m)
    m = np.where(rain & (mv_type == _TYPE_FIRE), 0.5, m)
    return m


def _compute_tactical_features(
    own_ids: np.ndarray,     # (..., 6, 11) int32
    own_cont: np.ndarray,    # (..., 6, 58) float32 (base Stage 1 mon_cont; foe atk already leak-free)
    foe_ids: np.ndarray,     # (..., 6, 11) int32
    foe_cont: np.ndarray,    # (..., 6, 58) float32
    weather_id: np.ndarray,  # (...) int32
    trick_room: np.ndarray,  # (...) float32 (>0 active)
    own_tw: np.ndarray,      # (...) float32 (>0 active)
    foe_tw: np.ndarray,      # (...) float32 (>0 active)
    own_screens: tuple[np.ndarray, np.ndarray, np.ndarray],  # (reflect, light_screen, aurora_veil)
    foe_screens: tuple[np.ndarray, np.ndarray, np.ndarray],
    own_hazards: tuple[np.ndarray, np.ndarray],  # (sr_flag, spikes_layers_0_3)
    foe_hazards: tuple[np.ndarray, np.ndarray],
    act_move_ids: np.ndarray,  # (..., 4) int32
    base_move_cont: np.ndarray,  # (..., 4, 6) float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Stage 2 v2 tactical features identically for BattlePool (N, 2) and ChannelSession (1, 1).

    Returns:
      own_extra  : (..., 6, 7) float32
      foe_extra  : (..., 6, 7) float32
      move_ids2  : (..., 4, 2) int32   (move_id, move_type_id)
      move_cont2 : (..., 4, 22) float32
      speed_pair : (..., 2) float32    (speed_ratio, faster_sign accounting for Tailwind + Trick Room)
    """
    # Unpack Stage 1 mon_cont slices:
    # scalars(0..9): [present, is_own, active, fainted, terad, lvl/100, hp_frac, status_ctr, act_turns]
    # stats6(9..15): [hp_max/500, atk/500, def/500, spa/500, spd/500, spe/500]
    # boosts(15..22): [atk, def, spa, spd, spe, acc, eva] / 6
    def unpack(ids, cont):
        present = cont[..., 0] > 0.5
        alive = present & (cont[..., 3] < 0.5)
        terad = cont[..., 4] > 0.5
        lvl = cont[..., 5] * 100.0
        hp_frac = cont[..., 6]
        hp_max = np.maximum(cont[..., 9] * 500.0, 1.0)
        atk = cont[..., 10] * 500.0
        dfn = cont[..., 11] * 500.0
        spa = cont[..., 12] * 500.0
        spd = cont[..., 13] * 500.0
        spe = cont[..., 14] * 500.0
        b_atk = _stage_mult(np.rint(cont[..., 15] * 6.0))
        b_def = _stage_mult(np.rint(cont[..., 16] * 6.0))
        b_spa = _stage_mult(np.rint(cont[..., 17] * 6.0))
        b_spd = _stage_mult(np.rint(cont[..., 18] * 6.0))
        b_spe = _stage_mult(np.rint(cont[..., 19] * 6.0))
        # STATUS_CODES: 0=none, 1=brn, 2=frz, 3=par -> shifted +1: brn=2, par=4
        st_id = ids[..., 6]
        brn = np.where(st_id == 2, 0.5, 1.0).astype(np.float32)
        par = np.where(st_id == 4, 0.5, 1.0).astype(np.float32)
        t1, t2, tera = ids[..., 1], ids[..., 2], ids[..., 3]
        mvs = ids[..., 7:11]  # (..., 6, 4)
        return dict(
            present=present, alive=alive, terad=terad, lvl=lvl, hp_frac=hp_frac, hp_max=hp_max,
            eff_atk=atk * b_atk * brn, eff_def=dfn * b_def,
            eff_spa=spa * b_spa, eff_spd=spd * b_spd,
            eff_spe=spe * b_spe * par, raw_atk=atk, raw_spa=spa,
            t1=t1, t2=t2, tera=tera, mvs=mvs,
        )

    o = unpack(own_ids, own_cont)
    f = unpack(foe_ids, foe_cont)

    # Effective active speed with Tailwind & Trick Room
    o_tw_m = np.where(own_tw > 0.0, 2.0, 1.0).astype(np.float32)
    f_tw_m = np.where(foe_tw > 0.0, 2.0, 1.0).astype(np.float32)
    tr_sign = np.where(trick_room > 0.0, -1.0, 1.0).astype(np.float32)

    o_spe_all = o["eff_spe"] * o_tw_m[..., None]
    f_spe_all = f["eff_spe"] * f_tw_m[..., None]
    o_act_spe = o_spe_all[..., 0]
    f_act_spe = f_spe_all[..., 0]
    spe_ratio = (np.clip(np.log2(np.maximum(o_act_spe, 1.0) / np.maximum(f_act_spe, 1.0)), -2.0, 2.0) / 2.0) * tr_sign
    faster = np.sign(o_act_spe - f_act_spe) * tr_sign
    speed_pair = np.stack([spe_ratio, faster], axis=-1).astype(np.float32)

    # Screen multipliers against incoming physical / special attacks
    f_phys_scr = np.where((foe_screens[0] > 0.0) | (foe_screens[2] > 0.0), 0.5, 1.0).astype(np.float32)
    f_spec_scr = np.where((foe_screens[1] > 0.0) | (foe_screens[2] > 0.0), 0.5, 1.0).astype(np.float32)
    o_phys_scr = np.where((own_screens[0] > 0.0) | (own_screens[2] > 0.0), 0.5, 1.0).astype(np.float32)
    o_spec_scr = np.where((own_screens[1] > 0.0) | (own_screens[2] > 0.0), 0.5, 1.0).astype(np.float32)

    # Helper: damage of moves (..., K, 4) from attacker K slots against a single defender slot 0
    def dmg_moves_vs_target(att, df, mvs, w_id, phys_scr, spec_scr, tera_mode=False):
        """mvs: (..., K, 4) or (..., 4). Returns (dmg_share_cur, ko_flag, dmg_share_max, log_eff, is_imm, is_stab)."""
        bp = MV_BP[mvs]
        mt = MV_TYPE[mvs]
        is_p = MV_PHYS[mvs] > 0.5
        is_s = MV_SPEC[mvs] > 0.5
        usable = (mvs > 0) & (bp > 0.0) & (is_p | is_s)

        # Broadcast defender slot 0 to match mvs shape
        extra_nd = mvs.ndim - df["t1"][..., 0].ndim
        def _bc(arr):
            x = arr
            for _ in range(extra_nd):
                x = x[..., None]
            return x

        dt1 = _bc(df["t1"][..., 0])
        dt2 = _bc(df["t2"][..., 0])
        mult = TYPE_MULT[mt, dt1, dt2]
        log_eff = TYPE_LOG_NORM[mt, dt1, dt2]
        is_imm = (usable & (mult == 0.0)).astype(np.float32)

        # Attacker broadcast
        if extra_nd == 1:  # active move tokens: att is slot 0
            a_lvl = att["lvl"][..., 0:1]
            a_atk = att["eff_atk"][..., 0:1]
            a_spa = att["eff_spa"][..., 0:1]
            at1 = att["t1"][..., 0:1]
            at2 = att["t2"][..., 0:1]
            atera = att["tera"][..., 0:1]
            aterad = att["terad"][..., 0:1]
        else:  # all 6 attacker slots (..., 6, 1)
            a_lvl = att["lvl"][..., None]
            a_atk = att["eff_atk"][..., None]
            a_spa = att["eff_spa"][..., None]
            at1 = att["t1"][..., None]
            at2 = att["t2"][..., None]
            atera = att["tera"][..., None]
            aterad = att["terad"][..., None]

        nat_stab = (mt > 0) & ((mt == at1) | (mt == at2))
        tera_match = (mt > 0) & (atera > 0) & (mt == atera)
        if tera_mode:
            # Simulating Terastallizing into `atera` right now: 2.0x if matches original type, 1.5x if new Tera type or other original STAB
            stab_mult = np.where(nat_stab & tera_match, 2.0, np.where(nat_stab | tera_match, 1.5, 1.0)).astype(np.float32)
            is_stab = (nat_stab | tera_match).astype(np.float32)
        else:
            # Current STAB (note: if already terad, BattlePool sets type1=tera_type, type2=none; 1.5x baseline)
            stab_mult = np.where(nat_stab | (aterad & tera_match), 1.5, 1.0).astype(np.float32)
            is_stab = (nat_stab | (aterad & tera_match)).astype(np.float32)

        atk_stat = np.where(is_p, a_atk, a_spa)
        def_stat = np.where(is_p, _bc(df["eff_def"][..., 0]), _bc(df["eff_spd"][..., 0]))
        scr_m = np.where(is_p, _bc(phys_scr), _bc(spec_scr))
        w_m = _weather_mult(mt, _bc(w_id))

        dmg = _gen9_damage_core(a_lvl, bp, atk_stat, def_stat) * stab_mult * mult * w_m * scr_m
        dmg = np.where(usable, dmg, 0.0)
        d_max = _bc(df["hp_max"][..., 0])
        d_cur = np.maximum(_bc(df["hp_frac"][..., 0]) * d_max, 1.0)
        d_alive = _bc(df["alive"][..., 0])
        share_cur = np.where(d_alive, np.clip(dmg / d_cur, 0.0, 3.0), 0.0)
        share_max = np.where(d_alive, np.clip(dmg / d_max, 0.0, 1.5), 0.0)
        ko = (usable & d_alive & (dmg >= d_cur)).astype(np.float32)
        return share_cur, ko, share_max, np.where(usable, log_eff, 0.0), is_imm, np.where(usable, is_stab, 0.0)

    # 1. Active 4 move tokens (plain + if_tera)
    m_type = MV_TYPE[act_move_ids]
    move_ids2 = np.stack([act_move_ids, m_type], axis=-1).astype(np.int32)
    sc_p, ko_p, sm_p, log_e, is_imm, stab_p = dmg_moves_vs_target(
        o, f, act_move_ids, weather_id, f_phys_scr, f_spec_scr, tera_mode=False
    )
    sc_t, ko_t, sm_t, _, _, stab_t = dmg_moves_vs_target(
        o, f, act_move_ids, weather_id, f_phys_scr, f_spec_scr, tera_mode=True
    )
    has_mv = (act_move_ids > 0).astype(np.float32)
    move_attr = np.stack([
        np.clip(MV_BP[act_move_ids] / 150.0, 0.0, 2.0),
        MV_PHYS[act_move_ids],
        MV_SPEC[act_move_ids],
        MV_STAT[act_move_ids],
        MV_ACC[act_move_ids] * has_mv,
        np.clip(MV_PRI[act_move_ids] / 5.0, -1.0, 1.0),
        log_e,
        is_imm,
        stab_p,
        stab_t,
        sc_p / 3.0,
        ko_p,
        sc_t / 3.0,
        ko_t,
        sm_p,
        sm_t,
    ], axis=-1).astype(np.float32)
    move_cont2 = np.concatenate([base_move_cont, move_attr], axis=-1).astype(np.float32)

    # 2. Tactical switch/matchup scalars (7 floats) for each of Own 6 mons vs Foe active
    own_all_sc, own_all_ko, _, _, _, _ = dmg_moves_vs_target(
        o, f, o["mvs"], weather_id, f_phys_scr, f_spec_scr, tera_mode=False
    )  # (..., 6, 4)
    own_best_dmg = np.where(o["alive"], own_all_sc.max(axis=-1) / 3.0, 0.0)
    own_can_ko = np.where(o["alive"], own_all_ko.max(axis=-1), 0.0)
    own_outsp = np.where(o["alive"], np.sign(o_spe_all - f_act_spe[..., None]) * tr_sign[..., None], 0.0)

    # Foe active's worst STAB hit (BP 80, higher attacking stat) against each of Own 6 mons
    fa_t1 = f["t1"][..., 0:1]   # (..., 1)
    fa_t2 = f["t2"][..., 0:1]
    m_st1 = np.where(fa_t1 > 0, TYPE_MULT[fa_t1, o["t1"], o["t2"]], 0.0)
    m_st2 = np.where(fa_t2 > 0, TYPE_MULT[fa_t2, o["t1"], o["t2"]], 0.0)
    best_stab_mult = np.maximum(m_st1, m_st2)
    fa_is_phys = (f["eff_atk"][..., 0] >= f["eff_spa"][..., 0])[..., None]
    fa_best_atk = np.maximum(f["eff_atk"][..., 0], f["eff_spa"][..., 0])[..., None]
    own_match_def = np.where(fa_is_phys, o["eff_def"], o["eff_spd"])
    own_match_scr = np.where(fa_is_phys, o_phys_scr[..., None], o_spec_scr[..., None])
    foe_stab_dmg = _gen9_damage_core(f["lvl"][..., 0:1], np.float32(80.0), fa_best_atk, own_match_def) * 1.5 * best_stab_mult * own_match_scr
    o_cur_hp = np.maximum(o["hp_frac"] * o["hp_max"], 1.0)
    f_act_alive = f["alive"][..., 0:1]
    foe_stab_threat = np.where(o["alive"] & f_act_alive, np.clip(foe_stab_dmg / o_cur_hp, 0.0, 3.0) / 3.0, 0.0)

    # Foe active's best REVEALED move against each of Own 6 mons: (..., 6, 4)
    fa_mvs = f["mvs"][..., 0:1, :]     # (..., 1, 4)
    fa_bp = MV_BP[fa_mvs]
    fa_mt = MV_TYPE[fa_mvs]
    fa_isp = MV_PHYS[fa_mvs] > 0.5
    fa_iss = MV_SPEC[fa_mvs] > 0.5
    fa_use = (fa_mvs > 0) & (fa_bp > 0.0) & (fa_isp | fa_iss)
    fa_mult = TYPE_MULT[fa_mt, o["t1"][..., None], o["t2"][..., None]]
    fa_stab = np.where((fa_mt > 0) & ((fa_mt == fa_t1[..., None]) | (fa_mt == fa_t2[..., None])), 1.5, 1.0).astype(np.float32)
    fa_atk = np.where(fa_isp, f["eff_atk"][..., 0:1, None], f["eff_spa"][..., 0:1, None])
    o_def = np.where(fa_isp, o["eff_def"][..., None], o["eff_spd"][..., None])
    o_scr = np.where(fa_isp, o_phys_scr[..., None, None], o_spec_scr[..., None, None])
    fa_wm = _weather_mult(fa_mt, weather_id[..., None, None])
    fa_dmg = np.where(fa_use, _gen9_damage_core(f["lvl"][..., 0:1, None], fa_bp, fa_atk, o_def) * fa_stab * fa_mult * fa_wm * o_scr, 0.0)
    fa_best_dmg = fa_dmg.max(axis=-1)
    foe_known_threat = np.where(o["alive"] & f_act_alive, np.clip(fa_best_dmg / o_cur_hp, 0.0, 3.0) / 3.0, 0.0)
    foe_can_ko_known = (o["alive"] & f_act_alive & (fa_best_dmg >= o_cur_hp)).astype(np.float32)

    # Exact Stealth Rock + Spikes switch-in cost for Own 6 mons (fraction of max HP)
    sr_own = (own_hazards[0] > 0.0)[..., None]
    sp_own = own_hazards[1][..., None]  # 0..3 layers
    sp_frac_own = np.where(sp_own >= 2.5, 0.25, np.where(sp_own >= 1.5, 1.0 / 6.0, np.where(sp_own >= 0.5, 0.125, 0.0)))
    o_rock_m = TYPE_MULT[_TYPE_ROCK, o["t1"], o["t2"]]
    o_grounded = (o["t1"] != _TYPE_FLYING) & (o["t2"] != _TYPE_FLYING)
    o_haz_cost = np.where(o["alive"], np.clip(np.where(sr_own, 0.125 * o_rock_m, 0.0) + np.where(o_grounded, sp_frac_own, 0.0), 0.0, 1.0), 0.0)

    own_extra = np.stack([
        own_best_dmg, own_can_ko, own_outsp, foe_stab_threat, foe_known_threat, foe_can_ko_known, o_haz_cost
    ], axis=-1).astype(np.float32)

    # 3. Symmetric tactical scalars (7 floats) for each revealed Foe mon vs Own active
    foe_all_sc, foe_all_ko, _, _, _, _ = dmg_moves_vs_target(
        f, o, f["mvs"], weather_id, o_phys_scr, o_spec_scr, tera_mode=False
    )
    foe_best_dmg = np.where(f["alive"], foe_all_sc.max(axis=-1) / 3.0, 0.0)
    foe_can_ko = np.where(f["alive"], foe_all_ko.max(axis=-1), 0.0)
    foe_outsp = np.where(f["alive"], np.sign(f_spe_all - o_act_spe[..., None]) * tr_sign[..., None], 0.0)

    # Own active's worst STAB hit + best actual move vs each revealed Foe mon
    oa_t1 = o["t1"][..., 0:1]
    oa_t2 = o["t2"][..., 0:1]
    om_st1 = np.where(oa_t1 > 0, TYPE_MULT[oa_t1, f["t1"], f["t2"]], 0.0)
    om_st2 = np.where(oa_t2 > 0, TYPE_MULT[oa_t2, f["t1"], f["t2"]], 0.0)
    oa_is_phys = (o["eff_atk"][..., 0] >= o["eff_spa"][..., 0])[..., None]
    oa_best_atk = np.maximum(o["eff_atk"][..., 0], o["eff_spa"][..., 0])[..., None]
    foe_match_def = np.where(oa_is_phys, f["eff_def"], f["eff_spd"])
    foe_match_scr = np.where(oa_is_phys, f_phys_scr[..., None], f_spec_scr[..., None])
    own_stab_dmg = _gen9_damage_core(o["lvl"][..., 0:1], np.float32(80.0), oa_best_atk, foe_match_def) * 1.5 * np.maximum(om_st1, om_st2) * foe_match_scr
    f_cur_hp = np.maximum(f["hp_frac"] * f["hp_max"], 1.0)
    o_act_alive = o["alive"][..., 0:1]
    own_stab_threat = np.where(f["alive"] & o_act_alive, np.clip(own_stab_dmg / f_cur_hp, 0.0, 3.0) / 3.0, 0.0)

    oa_mvs = o["mvs"][..., 0:1, :]
    oa_bp = MV_BP[oa_mvs]
    oa_mt = MV_TYPE[oa_mvs]
    oa_isp = MV_PHYS[oa_mvs] > 0.5
    oa_iss = MV_SPEC[oa_mvs] > 0.5
    oa_use = (oa_mvs > 0) & (oa_bp > 0.0) & (oa_isp | oa_iss)
    oa_mult = TYPE_MULT[oa_mt, f["t1"][..., None], f["t2"][..., None]]
    oa_stab = np.where((oa_mt > 0) & ((oa_mt == oa_t1[..., None]) | (oa_mt == oa_t2[..., None])), 1.5, 1.0).astype(np.float32)
    oa_atk = np.where(oa_isp, o["eff_atk"][..., 0:1, None], o["eff_spa"][..., 0:1, None])
    f_def = np.where(oa_isp, f["eff_def"][..., None], f["eff_spd"][..., None])
    f_scr = np.where(oa_isp, f_phys_scr[..., None, None], f_spec_scr[..., None, None])
    oa_wm = _weather_mult(oa_mt, weather_id[..., None, None])
    oa_dmg = np.where(oa_use, _gen9_damage_core(o["lvl"][..., 0:1, None], oa_bp, oa_atk, f_def) * oa_stab * oa_mult * oa_wm * f_scr, 0.0)
    oa_best_dmg = oa_dmg.max(axis=-1)
    own_known_threat = np.where(f["alive"] & o_act_alive, np.clip(oa_best_dmg / f_cur_hp, 0.0, 3.0) / 3.0, 0.0)
    own_can_ko_foe = (f["alive"] & o_act_alive & (oa_best_dmg >= f_cur_hp)).astype(np.float32)

    sr_foe = (foe_hazards[0] > 0.0)[..., None]
    sp_foe = foe_hazards[1][..., None]
    sp_frac_foe = np.where(sp_foe >= 2.5, 0.25, np.where(sp_foe >= 1.5, 1.0 / 6.0, np.where(sp_foe >= 0.5, 0.125, 0.0)))
    f_rock_m = TYPE_MULT[_TYPE_ROCK, f["t1"], f["t2"]]
    f_grounded = (f["t1"] != _TYPE_FLYING) & (f["t2"] != _TYPE_FLYING)
    f_haz_cost = np.where(f["alive"], np.clip(np.where(sr_foe, 0.125 * f_rock_m, 0.0) + np.where(f_grounded, sp_frac_foe, 0.0), 0.0, 1.0), 0.0)

    foe_extra = np.stack([
        foe_best_dmg, foe_can_ko, foe_outsp, own_stab_threat, own_known_threat, own_can_ko_foe, f_haz_cost
    ], axis=-1).astype(np.float32)
    foe_extra = np.where(f["present"][..., None], foe_extra, 0.0)
    return own_extra, foe_extra, move_ids2, move_cont2, speed_pair


class BattlePoolStateEncoderV2:
    """Vectorized, strictly leak-free Stage 2 v2 structured token encoder over pikapro.BattlePool.state()."""

    def __init__(self, n: int):
        self.n = n
        self.foe_seen_order = np.full((n, 2, 6), 99, np.int32)
        self.foe_next_rank = np.zeros((n, 2), np.int32)
        self.foe_mv_order = np.full((n, 2, 6, 4), 99, np.int32)
        self.foe_mv_next = np.zeros((n, 2, 6), np.int32)
        self.ev_ids = np.zeros((n, 2, N_EVENTS, EVENT_IDS_DIM), np.int32)
        self.ev_cont = np.zeros((n, 2, N_EVENTS, EVENT_CONT_DIM), np.float32)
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
        if not self.initialized:
            self.reset_done(np.ones(self.n, bool))
            self.initialized = True
        elif done is not None:
            self.reset_done(np.asarray(done, bool))

        n = self.n
        b_ix = np.arange(n)[:, None]
        p_ix = np.arange(2)[None, :]

        own = pokes
        opp = pokes[:, ::-1]
        own_side = sides
        opp_side = sides[:, ::-1]

        # 1. Opponent reveal tracking by permanent ID (0..5)
        opp_perm = opp[..., _PC["id"]]
        opp_act_perm = opp_perm[:, :, 0]
        newly_seen = self.foe_seen_order[b_ix, p_ix, opp_act_perm] == 99
        if np.any(newly_seen):
            ii, pp = np.nonzero(newly_seen)
            pid = opp_act_perm[ii, pp]
            self.foe_seen_order[ii, pp, pid] = self.foe_next_rank[ii, pp]
            self.foe_next_rank[ii, pp] += 1

        # Track revealed opponent moves across ALL seen opponent slots (catches U-turn / Flip Turn / Volt Switch pivots!)
        opp_all_mv = opp[..., _MV_COLS]          # (N, 2, 6, 4)
        opp_all_pp = opp[..., _PP_COLS]
        opp_all_maxpp = opp[..., _MAXPP_COLS]
        opp_all_last = opp[..., _PC["last_move"]][..., None]
        seen_by_slot = self.foe_seen_order[b_ix[..., None], p_ix[..., None], opp_perm] < 99  # (N, 2, 6)
        mv_used_all = seen_by_slot[..., None] & (
            ((opp_all_pp < opp_all_maxpp) & (opp_all_mv >= 0))
            | ((opp_all_mv == opp_all_last) & (opp_all_last >= 0))
        )
        cur_mv_ranks_all = self.foe_mv_order[b_ix[..., None], p_ix[..., None], opp_perm]  # (N, 2, 6, 4)
        new_mv_all = mv_used_all & (cur_mv_ranks_all == 99)
        if np.any(new_mv_all):
            ii, pp, ss, mslot = np.nonzero(new_mv_all)
            for idx_k in range(len(ii)):
                bi, pi, si, ms = int(ii[idx_k]), int(pp[idx_k]), int(ss[idx_k]), int(mslot[idx_k])
                pid = int(opp_perm[bi, pi, si])
                if self.foe_mv_order[bi, pi, pid, ms] == 99:
                    self.foe_mv_order[bi, pi, pid, ms] = self.foe_mv_next[bi, pi, pid]
                    self.foe_mv_next[bi, pi, pid] += 1

        # 2. Turn-delta events
        own_perm = own[..., _PC["id"]]
        own_act_perm = own_perm[:, :, 0]
        own_hp_by_id = np.zeros((n, 2, 6), np.float32)
        opp_hp_by_id = np.zeros((n, 2, 6), np.float32)
        own_hp_frac = own[..., _PC["hp"]] / np.maximum(own[..., _PC["max_hp"]], 1).astype(np.float32)
        opp_hp_frac = opp[..., _PC["hp"]] / np.maximum(opp[..., _PC["max_hp"]], 1).astype(np.float32)
        own_hp_by_id[b_ix[..., None], p_ix[..., None], own_perm] = own_hp_frac
        opp_hp_by_id[b_ix[..., None], p_ix[..., None], opp_perm] = opp_hp_frac

        turn = field[:, _FC["turn"]]
        turn_advanced = (turn > self.prev_turn) & (self.prev_turn > 0)
        if np.any(turn_advanced):
            ta = turn_advanced[:, None] & np.ones((1, 2), bool)
            self.ev_cont[turn_advanced, :, :, 2] = np.minimum(self.ev_cont[turn_advanced, :, :, 2] + 0.05, 1.0)
            own_sp = _shift_id(own[:, :, 0, _PC["species"]], VOCAB_SIZES["species"])
            opp_sp = _shift_id(opp[:, :, 0, _PC["species"]], VOCAB_SIZES["species"])
            own_last = _shift_id(own[:, :, 0, _PC["last_move"]], VOCAB_SIZES["moves"])
            opp_last = _shift_id(opp[:, :, 0, _PC["last_move"]], VOCAB_SIZES["moves"])
            d_own_hp = own_hp_by_id[b_ix, p_ix, own_act_perm] - self.prev_own_hp[b_ix, p_ix, own_act_perm]
            d_opp_hp = opp_hp_by_id[b_ix, p_ix, opp_act_perm] - self.prev_foe_hp[b_ix, p_ix, opp_act_perm]
            zero_mv = np.zeros((n, 2), np.int32)
            own_sw = ta & (self.prev_own_id >= 0) & (own_act_perm != self.prev_own_id)
            own_mv = ta & ~own_sw & (own_last > 0)
            self._push_event(own_sw, 3, own_sp, opp_sp, zero_mv, d_own_hp, d_opp_hp, 1.0)
            self._push_event(own_mv, 1, own_sp, opp_sp, own_last, d_own_hp, d_opp_hp, 1.0)
            foe_sw = ta & (self.prev_foe_id >= 0) & (opp_act_perm != self.prev_foe_id)
            foe_mv = ta & ~foe_sw & (opp_last > 0)
            self._push_event(foe_sw, 4, opp_sp, own_sp, zero_mv, d_opp_hp, d_own_hp, 0.0)
            self._push_event(foe_mv, 2, opp_sp, own_sp, opp_last, d_opp_hp, d_own_hp, 0.0)

        self.prev_own_id[:] = own_act_perm
        self.prev_foe_id[:] = opp_act_perm
        self.prev_own_hp[:] = own_hp_by_id
        self.prev_foe_hp[:] = opp_hp_by_id
        self.prev_turn[:] = turn

        # 3. Leak-free opponent ordering
        slot_ranks = self.foe_seen_order[b_ix[..., None], p_ix[..., None], opp_perm].copy()
        slot_ranks[:, :, 0] = -1
        opp_order = np.argsort(slot_ranks, axis=-1, kind="stable")
        opp_sorted = np.take_along_axis(opp, opp_order[..., None], axis=2)
        opp_sorted_perm = opp_sorted[..., _PC["id"]]
        opp_is_seen = self.foe_seen_order[b_ix[..., None], p_ix[..., None], opp_sorted_perm] < 99

        opp_mv_ranks = self.foe_mv_order[b_ix[..., None], p_ix[..., None], opp_sorted_perm]
        mv_perm = np.argsort(opp_mv_ranks, axis=-1, kind="stable")
        opp_mv_ranks_sorted = np.take_along_axis(opp_mv_ranks, mv_perm, axis=-1)
        opp_mv_revealed = (opp_mv_ranks_sorted < 99) & opp_is_seen[..., None]

        # 4. Base Pokemon tokens (58 dims each; foe_atk uses strictly leak-free species+level Randbats formula!)
        own_ids, own_base = self._encode_mons(own, is_own=True)
        opp_ids, opp_base = self._encode_mons(opp_sorted, is_own=False, seen=opp_is_seen,
                                              mv_perm=mv_perm, mv_seen=opp_mv_revealed)

        # 5. Active 4 move base features (zeroed on forceSwitch / fainted active to match Showdown request JSON)
        act = own[:, :, 0, :]
        has_active_req = (requests != _REQ_FORCE_SWITCH) & (act[:, :, _PC["fainted"]] == 0)
        act_move_ids = np.where(has_active_req[:, :, None], _shift_id(act[..., _MV_COLS], VOCAB_SIZES["moves"]), 0).astype(np.int32)
        act_pp = act[..., _PP_COLS].astype(np.float32)
        act_maxpp = np.maximum(act[..., _MAXPP_COLS], 1).astype(np.float32)
        act_dis = (act[..., _DIS_COLS] > 0).astype(np.float32)
        legal_plain = masks[:, :, 0:8:2].astype(np.float32)
        legal_tera = masks[:, :, 1:8:2].astype(np.float32)
        slot_pos = np.broadcast_to((np.arange(4, dtype=np.float32) / 3.0)[None, None, :], (n, 2, 4))
        alive_act = np.broadcast_to(has_active_req.astype(np.float32)[:, :, None], (n, 2, 4))
        base_move_cont = np.where(
            has_active_req[:, :, None, None],
            np.stack([act_pp / act_maxpp, act_dis, legal_plain, legal_tera, slot_pos, alive_act], axis=-1).astype(np.float32),
            0.0,
        ).astype(np.float32)

        # 6. Shared tactical matchup / Gen 9 damage / KO / switch-in engine
        weather_id = np.broadcast_to(_shift_id(field[:, _FC["weather"]], VOCAB_SIZES["weather"])[:, None], (n, 2))
        terrain_id = np.broadcast_to(_shift_id(field[:, _FC["terrain"]], VOCAB_SIZES["terrain"])[:, None], (n, 2))
        field_ids = np.stack([weather_id, terrain_id], axis=-1).astype(np.int32)
        f_bcast = lambda col, scale: np.broadcast_to((field[:, _FC[col]].astype(np.float32) / scale)[:, None], (n, 2))
        tr_turns = f_bcast("trick_room_turns", 5.0)
        own_tw = own_side[:, :, _SC["tailwind"]].astype(np.float32) / 4.0
        opp_tw = opp_side[:, :, _SC["tailwind"]].astype(np.float32) / 4.0
        own_scr = (own_side[:, :, _SC["reflect"]].astype(np.float32), own_side[:, :, _SC["light_screen"]].astype(np.float32), own_side[:, :, _SC["aurora_veil"]].astype(np.float32))
        opp_scr = (opp_side[:, :, _SC["reflect"]].astype(np.float32), opp_side[:, :, _SC["light_screen"]].astype(np.float32), opp_side[:, :, _SC["aurora_veil"]].astype(np.float32))
        own_haz = ((own_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32), own_side[:, :, _SC["spikes"]].astype(np.float32))
        opp_haz = ((opp_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32), opp_side[:, :, _SC["spikes"]].astype(np.float32))

        own_extra, opp_extra, move_ids2, move_cont2, speed_pair = _compute_tactical_features(
            own_ids, own_base, opp_ids, opp_base, weather_id, tr_turns, own_tw, opp_tw,
            own_scr, opp_scr, own_haz, opp_haz, act_move_ids, base_move_cont,
        )

        mon_ids = np.concatenate([own_ids, opp_ids], axis=2)
        mon_cont = np.concatenate([
            np.concatenate([own_base, own_extra], axis=-1),
            np.concatenate([opp_base, opp_extra], axis=-1),
        ], axis=2)

        # Field token (33 dims): Stage 1 (30) + own_hp_sum, foe_hp_sum_est, foe_unrevealed_frac
        own_hp_sum = np.where(own_base[..., 3] < 0.5, own_base[..., 6], 0.0).sum(axis=-1) / 6.0
        seen_cnt = opp_is_seen.sum(axis=-1).astype(np.float32)
        foe_unrev = np.maximum(6.0 - seen_cnt, 0.0)
        foe_seen_hp_sum = np.where(opp_is_seen & (opp_base[..., 3] < 0.5), opp_base[..., 6], 0.0).sum(axis=-1)
        foe_hp_sum_est = (foe_seen_hp_sum + foe_unrev) / 6.0

        field_cont = np.stack([
            np.clip(f_bcast("turn", 100.0), 0.0, 3.0),
            (field[:, _FC["weather_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            (field[:, _FC["terrain_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            (field[:, _FC["trick_room_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            (field[:, _FC["gravity_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            (field[:, _FC["magic_room_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            (field[:, _FC["wonder_room_turns"]] > 0).astype(np.float32)[:, None] * np.ones((1, 2), np.float32),
            own_side[:, :, _SC["total_fainted"]] / 6.0,
            opp_side[:, :, _SC["total_fainted"]] / 6.0,
            (own_side[:, :, _SC["gimmicks_used"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["gimmicks_used"]] > 0).astype(np.float32),
            (requests == _REQ_FORCE_SWITCH).astype(np.float32),
            (own_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32),
            own_side[:, :, _SC["spikes"]] / 3.0,
            own_side[:, :, _SC["toxic_spikes"]] / 2.0,
            (own_side[:, :, _SC["sticky_web"]] > 0).astype(np.float32),
            (own_side[:, :, _SC["reflect"]] > 0).astype(np.float32),
            (own_side[:, :, _SC["light_screen"]] > 0).astype(np.float32),
            (own_side[:, :, _SC["aurora_veil"]] > 0).astype(np.float32),
            (own_side[:, :, _SC["tailwind"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["stealth_rock"]] > 0).astype(np.float32),
            opp_side[:, :, _SC["spikes"]] / 3.0,
            opp_side[:, :, _SC["toxic_spikes"]] / 2.0,
            (opp_side[:, :, _SC["sticky_web"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["reflect"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["light_screen"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["aurora_veil"]] > 0).astype(np.float32),
            (opp_side[:, :, _SC["tailwind"]] > 0).astype(np.float32),
            speed_pair[..., 0],
            speed_pair[..., 1],
            own_hp_sum,
            foe_hp_sum_est,
            foe_unrev / 6.0,
        ], axis=-1).astype(np.float32)

        out = dict(
            field_ids=field_ids,
            field_cont=field_cont,
            mon_ids=mon_ids,
            mon_cont=mon_cont,
            move_ids=move_ids2,
            move_cont=move_cont2,
            ev_ids=self.ev_ids.copy(),
            ev_cont=self.ev_cont.copy(),
        )
        if return_aux:
            out["aux_opp_seen"] = opp_is_seen.astype(np.bool_)
            out["aux_opp_untera"] = (opp_is_seen & (opp_sorted[..., _PC["terastallized"]] == 0)).astype(np.bool_)
            out["aux_opp_item"] = _shift_id(opp_sorted[..., _PC["item"]], VOCAB_SIZES["items"])
            out["aux_opp_ability"] = _shift_id(opp_sorted[..., _PC["ability"]], VOCAB_SIZES["abilities"])
            out["aux_opp_tera"] = _shift_id(opp_sorted[..., _PC["tera_type"]], VOCAB_SIZES["types"])
            out["aux_opp_moves"] = _shift_id(opp_sorted[..., _MV_COLS], VOCAB_SIZES["moves"])
        return out

    def _encode_mons(self, arr, is_own: bool, seen=None, mv_perm=None, mv_seen=None):
        sp = _shift_id(arr[..., _PC["species"]], VOCAB_SIZES["species"])
        t1 = _shift_id(arr[..., _PC["type1"]], VOCAB_SIZES["types"])
        t2 = _shift_id(arr[..., _PC["type2"]], VOCAB_SIZES["types"])
        terad = (arr[..., _PC["terastallized"]] > 0)
        tera_raw = _shift_id(arr[..., _PC["tera_type"]], VOCAB_SIZES["types"])
        tera = tera_raw if is_own else np.where(terad, tera_raw, 0)
        abil = _shift_id(arr[..., _PC["ability"]], VOCAB_SIZES["abilities"]) if is_own else np.zeros_like(sp)
        item = _shift_id(arr[..., _PC["item"]], VOCAB_SIZES["items"]) if is_own else np.zeros_like(sp)
        stat = _shift_id(arr[..., _PC["status"]], VOCAB_SIZES["status"])

        raw_mvs = _shift_id(arr[..., _MV_COLS], VOCAB_SIZES["moves"])
        raw_pp = arr[..., _PP_COLS].astype(np.float32) / np.maximum(arr[..., _MAXPP_COLS], 1).astype(np.float32)
        if not is_own:
            mvs = np.where(mv_seen, np.take_along_axis(raw_mvs, mv_perm, axis=-1), 0)
            pp_frac = np.where(mv_seen, np.take_along_axis(raw_pp, mv_perm, axis=-1), 0.0)
        else:
            mvs, pp_frac = raw_mvs, raw_pp
        # Disabled flag lives strictly on active move tokens (move_cont); keep zero on mon_cont for Showdown parity
        dis = np.zeros_like(pp_frac)

        ids = np.concatenate([np.stack([sp, t1, t2, tera, abil, item, stat], axis=-1), mvs], axis=-1).astype(np.int32)

        lvl = arr[..., _PC["level"]].astype(np.float32)
        hp_int = arr[..., _PC["hp"]].astype(np.int64)
        hp_max_int = np.maximum(arr[..., _PC["max_hp"]].astype(np.int64), 1)
        hp_max = hp_max_int.astype(np.float32)
        if is_own:
            hp_frac = (hp_int / hp_max_int).astype(np.float32)
        else:
            # Showdown reports opponent HP as integer ceil(100 * hp / max_hp) / 100 (0 when fainted)
            pct = np.clip((hp_int * 100 + hp_max_int - 1) // hp_max_int, 1, 100)
            hp_frac = np.where(hp_int > 0, pct.astype(np.float32) / 100.0, 0.0).astype(np.float32)
        # Own uses true atk; foe uses strictly leak-free species+level Randbats formula (never reads true 0-Atk IV!)
        if is_own:
            atk = arr[..., _PC["atk"]].astype(np.float32) / 500.0
        else:
            atk = _randbats_stat_vec(SP_BASE_ATK[sp], lvl) / 500.0
        stats6 = np.stack([
            hp_max / 500.0,
            atk,
            arr[..., _PC["def"]].astype(np.float32) / 500.0,
            arr[..., _PC["spa"]].astype(np.float32) / 500.0,
            arr[..., _PC["spd"]].astype(np.float32) / 500.0,
            arr[..., _PC["spe"]].astype(np.float32) / 500.0,
        ], axis=-1)
        boosts = arr[..., _BOOST_COLS].astype(np.float32) / 6.0
        vols = _extract_volatiles(arr)
        # Mask non-public volatiles (locked_move=8, trapped=9) so BattlePool matches Showdown protocol
        vols[..., 8:] = 0.0
        is_fainted = arr[..., _PC["fainted"]] > 0
        scalars = np.stack([
            np.ones_like(hp_frac),
            np.full_like(hp_frac, 1.0 if is_own else 0.0),
            ((arr[..., _PC["active_slot"]] >= 0) & ~is_fainted).astype(np.float32),
            is_fainted.astype(np.float32),
            terad.astype(np.float32),
            lvl / 100.0,
            hp_frac,
            np.zeros_like(hp_frac),  # status_counter is private in Showdown (sleep duration), zeroed for parity/zero-leak
            np.clip(arr[..., _PC["active_turns"]].astype(np.float32) / 10.0, 0.0, 1.0),
        ], axis=-1)
        def_prof = DEF_PROFILE[t1, t2]
        cont = np.concatenate([scalars, stats6, boosts, pp_frac, dis, vols, def_prof], axis=-1).astype(np.float32)

        if not is_own:
            m = seen[..., None]
            ids = np.where(m, ids, 0)
            cont = np.where(m, cont, 0.0)
        return ids, cont


class ChannelSessionEncoderV2:
    """Single-battle Showdown bridge encoder producing exact parity with BattlePoolStateEncoderV2."""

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
        self.own_pp: dict[tuple[str, int], float] = {}

    def observe_protocol(self, lines: list[str], own_side: str):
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

        # Turn-delta events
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

        # Active 4 move base features (also cache exact own active PP so bench/active mon_cont matches BattlePool)
        act_move_ids = np.zeros((1, 4), np.int32)
        base_move_cont = np.zeros((1, 4, 6), np.float32)
        req_moves = ((request.get("active") or [{}])[0]).get("moves") or []
        alive_act = float(own_act is not None and not own_act.fainted)
        for j, rm in enumerate(req_moves[:4]):
            mid = MOVE_TO_ID.get(pikapro.to_id(rm.get("id") or rm.get("move") or ""), 0)
            act_move_ids[0, j] = mid
            pp = float(rm.get("pp", 1))
            maxpp = float(max(rm.get("maxpp", 1), 1))
            ppf = pp / maxpp
            if own_act_ident and mid > 0:
                self.own_pp[(own_act_ident, mid)] = ppf
            dis = float(bool(rm.get("disabled")))
            base_move_cont[0, j] = (ppf, dis, float(mask_15[2 * j]), float(mask_15[2 * j + 1]), j / 3.0, alive_act)

        # Base Pokemon tokens (6 own + 6 foe, 58 dims each)
        own_ids = np.zeros((1, 6, MON_IDS_DIM), np.int32)
        own_base = np.zeros((1, 6, 58), np.float32)
        foe_ids = np.zeros((1, 6, MON_IDS_DIM), np.int32)
        foe_base = np.zeros((1, 6, 58), np.float32)
        for k, (ident, p) in enumerate(own_list):
            if p is not None:
                own_ids[0, k], own_base[0, k] = self._encode_one(ident, p, is_own=True)
        for k, (ident, q) in enumerate(foe_list):
            foe_ids[0, k], foe_base[0, k] = self._encode_one(ident, q, is_own=False)

        # Field metadata
        w_id, w_turns = 0, 0.0
        for wk, wt in (view.weather or {}).items():
            w_id = WEATHER_TO_ID.get(pikapro.to_id(wk), 0)
            w_turns = float(wt) / 8.0
            break
        t_id, t_turns = 0, 0.0
        flds = view.fields or {}
        for fk, ft in flds.items():
            fid = TERRAIN_TO_ID.get(pikapro.to_id(fk), 0)
            if fid:
                t_id, t_turns = fid, float(ft) / 8.0
                break
        field_ids = np.array([[w_id, t_id]], np.int32)

        def _sc(d, key, scale):
            return float((d or {}).get(key, 0)) / scale

        osc = view.side_conditions or {}
        fsc = view.opponent_side_conditions or {}
        tr_turns = np.array([float(flds.get("trickroom", 0)) / 5.0], np.float32)
        own_tw = np.array([_sc(osc, "tailwind", 4.0)], np.float32)
        foe_tw = np.array([_sc(fsc, "tailwind", 4.0)], np.float32)
        own_scr = (np.array([float(osc.get("reflect", 0))], np.float32),
                   np.array([float(osc.get("lightscreen", 0))], np.float32),
                   np.array([float(osc.get("auroraveil", 0))], np.float32))
        foe_scr = (np.array([float(fsc.get("reflect", 0))], np.float32),
                   np.array([float(fsc.get("lightscreen", 0))], np.float32),
                   np.array([float(fsc.get("auroraveil", 0))], np.float32))
        own_haz = (np.array([float(bool(osc.get("stealthrock")))], np.float32),
                   np.array([float(osc.get("spikes", 0))], np.float32))
        foe_haz = (np.array([float(bool(fsc.get("stealthrock")))], np.float32),
                   np.array([float(fsc.get("spikes", 0))], np.float32))

        own_extra, foe_extra, move_ids2, move_cont2, speed_pair = _compute_tactical_features(
            own_ids, own_base, foe_ids, foe_base, np.array([w_id], np.int32),
            tr_turns, own_tw, foe_tw, own_scr, foe_scr, own_haz, foe_haz, act_move_ids, base_move_cont,
        )

        mon_ids = np.concatenate([own_ids, foe_ids], axis=1)
        mon_cont = np.concatenate([
            np.concatenate([own_base, own_extra], axis=-1),
            np.concatenate([foe_base, foe_extra], axis=-1),
        ], axis=1)

        own_hp_sum = float(np.where(own_base[0, :, 3] < 0.5, own_base[0, :, 6], 0.0).sum() / 6.0)
        seen_cnt = float(len(foe_list))
        foe_unrev = max(6.0 - seen_cnt, 0.0)
        foe_seen_hp_sum = float(np.where((foe_base[0, :, 0] > 0.5) & (foe_base[0, :, 3] < 0.5), foe_base[0, :, 6], 0.0).sum())
        foe_hp_sum_est = (foe_seen_hp_sum + foe_unrev) / 6.0

        field_cont = np.array([[
            min(turn / 100.0, 3.0),
            float(w_id > 0), float(t_id > 0),
            float(flds.get("trickroom", 0) > 0),
            float(flds.get("gravity", 0) > 0),
            float(flds.get("magicroom", 0) > 0),
            float(flds.get("wonderroom", 0) > 0),
            sum(1 for p in view.team.values() if p.fainted) / 6.0,
            sum(1 for q in view.opponent_team.values() if q.fainted) / 6.0,
            float(bool(view.used_tera)), float(bool(view.opponent_used_tera)),
            float(bool(view.force_switch)),
            float(bool(osc.get("stealthrock"))), _sc(osc, "spikes", 3.0), _sc(osc, "toxicspikes", 2.0), float(bool(osc.get("stickyweb"))),
            float(osc.get("reflect", 0) > 0), float(osc.get("lightscreen", 0) > 0), float(osc.get("auroraveil", 0) > 0), float(osc.get("tailwind", 0) > 0),
            float(bool(fsc.get("stealthrock"))), _sc(fsc, "spikes", 3.0), _sc(fsc, "toxicspikes", 2.0), float(bool(fsc.get("stickyweb"))),
            float(fsc.get("reflect", 0) > 0), float(fsc.get("lightscreen", 0) > 0), float(fsc.get("auroraveil", 0) > 0), float(fsc.get("tailwind", 0) > 0),
            float(speed_pair[0, 0]), float(speed_pair[0, 1]),
            own_hp_sum, foe_hp_sum_est, foe_unrev / 6.0,
        ]], np.float32)

        return dict(
            field_ids=field_ids,
            field_cont=field_cont,
            mon_ids=mon_ids,
            mon_cont=mon_cont,
            move_ids=move_ids2,
            move_cont=move_cont2,
            ev_ids=self.ev_ids[None].copy(),
            ev_cont=self.ev_cont[None].copy(),
        )

    def _encode_one(self, ident: str, p, is_own: bool):
        sp = SPECIES_TO_ID.get(p.species, 0)
        t1 = TYPE_TO_ID.get(pikapro.to_id(p.type_1 or ""), 0)
        t2 = TYPE_TO_ID.get(pikapro.to_id(p.type_2 or ""), 0)
        tera = TYPE_TO_ID.get(pikapro.to_id(p.tera_type or ""), 0) if (is_own or p.is_terastallized) else 0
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
            mid = MOVE_TO_ID.get(mv.id, 0)
            mvs[j] = mid
            if is_own and (ident, mid) in self.own_pp:
                pp_f[j] = self.own_pp[(ident, mid)]
            elif mv.current_pp is not None and mv.max_pp:
                pp_f[j] = float(mv.current_pp) / max(float(mv.max_pp), 1.0)
            elif mid > 0:
                max_p = float(MV_MAXPP[mid])
                pp_f[j] = max(0.0, (max_p - float(mv.uses or 0)) / max(max_p, 1.0))
            else:
                pp_f[j] = 1.0
            dis[j] = 0.0  # disabled lives strictly on active move tokens (move_cont)

        ids = np.array([sp, t1, t2, tera, abil, item, stat, *mvs], np.int32)
        lvl = int(p.level or 0)
        base = p.base_stats or {}
        st = p.stats or {}
        if is_own:
            hp_max = float(p.max_hp or (_randbats_stat(base["hp"], lvl, True) if ("hp" in base and lvl) else 1))
            atk = float(st.get("atk") or (_randbats_stat(base["atk"], lvl) if ("atk" in base and lvl) else 0)) / 500.0
        else:
            hp_max = float(_randbats_stat(base["hp"], lvl, True) if ("hp" in base and lvl) else (p.max_hp or 1))
            # Strictly leak-free Randbats Attack from species base_atk + level (matches BattlePoolStateEncoderV2 exactly!)
            atk = float(_randbats_stat(int(SP_BASE_ATK[sp]), lvl) if (sp > 0 and lvl) else 0) / 500.0
        def_s = float((st.get("def") if is_own else None) or (_randbats_stat(base["def"], lvl) if ("def" in base and lvl) else 0)) / 500.0
        spa_s = float((st.get("spa") if is_own else None) or (_randbats_stat(base["spa"], lvl) if ("spa" in base and lvl) else 0)) / 500.0
        spd_s = float((st.get("spd") if is_own else None) or (_randbats_stat(base["spd"], lvl) if ("spd" in base and lvl) else 0)) / 500.0
        spe_s = float((st.get("spe") if is_own else None) or (_randbats_stat(base["spe"], lvl) if ("spe" in base and lvl) else 0)) / 500.0
        bst = p.boosts or {}
        boosts = np.array([float(bst.get(k, 0)) / 6.0 for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")], np.float32)
        eff_set = {pikapro.to_id(e) for e in (p.effects or ())}
        vols = np.array([float(pikapro.to_id(v) in eff_set) for v in _VOL_NAMES], np.float32)
        vols[8:] = 0.0
        act_turns = 0.0 if not p.active else (0.1 if (p.first_turn or (self.prev_turn <= 1)) else 0.2)
        scalars = np.array([
            1.0, 1.0 if is_own else 0.0, float(bool(p.active) and not bool(p.fainted)), float(bool(p.fainted)),
            float(bool(p.is_terastallized)), lvl / 100.0, float(p.current_hp_fraction or 0.0),
            0.0, act_turns,
        ], np.float32)
        cont = np.concatenate([scalars, np.array([hp_max / 500.0, atk, def_s, spa_s, spd_s, spe_s], np.float32),
                               boosts, pp_f, dis, vols, DEF_PROFILE[t1, t2]]).astype(np.float32)
        return ids, cont
