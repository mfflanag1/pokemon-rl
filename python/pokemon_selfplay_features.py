"""Matchup features appended to Pikapro's "basic" observation (scripts/selfplay-train.py, python/pokemon_selfplay_policy.py).

The basic vector has every Pokemon's types and every known move's type, base power and category, but
not how they interact. A plain MLP trained on it plateaued at max-base-power level (about 47% against
max_base_power, 12% against simple_heuristics) whether it trained by self-play or against
simple_heuristics directly. These 30 numbers spell the interaction out, computed in numpy from the
basic vector itself (no new information, no per-battle Python):

* own active's moves 0-3 against the foe's active: log2 type effectiveness (immunity -3), STAB, and
  effective power (base power x effectiveness x 1.5 for STAB; 0 for status moves or unknown moves);
* for each own row 0-5: the best effective power of its moves against the foe's active (what switching
  it in threatens), the foe active's worst STAB type against it, and the foe active's best known move
  against it (what it would take).

The type chart is Gen 9's, read from the pinned Showdown (`Dex.forFormat('gen9randombattle')`).
"""
import numpy as np

TYPES = ["normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground", "flying", "psychic",
         "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy"]
CHART = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, .5, 0, 1, 1, .5, 1], [1, .5, .5, 1, 2, 2, 1, 1, 1, 1, 1, 2, .5, 1, .5, 1, 2, 1],
    [1, 2, .5, 1, .5, 1, 1, 1, 2, 1, 1, 1, 2, 1, .5, 1, 1, 1], [1, 1, 2, .5, .5, 1, 1, 1, 0, 2, 1, 1, 1, 1, .5, 1, 1, 1],
    [1, .5, 2, 1, .5, 1, 1, .5, 2, .5, 1, .5, 2, 1, .5, 1, .5, 1], [1, .5, .5, 1, 2, .5, 1, 1, 2, 2, 1, 1, 1, 1, 2, 1, .5, 1],
    [2, 1, 1, 1, 1, 2, 1, .5, 1, .5, .5, .5, 2, 0, 1, 2, 2, .5], [1, 1, 1, 1, 2, 1, 1, .5, .5, 1, 1, 1, .5, .5, 1, 1, 0, 2],
    [1, 2, 1, 2, .5, 1, 1, 2, 1, 0, 1, .5, 2, 1, 1, 1, 2, 1], [1, 1, 1, .5, 2, 1, 2, 1, 1, 1, 1, 2, .5, 1, 1, 1, .5, 1],
    [1, 1, 1, 1, 1, 1, 2, 2, 1, 1, .5, 1, 1, 1, 1, 0, .5, 1], [1, .5, 1, 1, 2, 1, .5, .5, 1, .5, 2, 1, 1, .5, 1, 2, .5, .5],
    [1, 2, 1, 1, 1, 2, .5, 1, .5, 2, 1, 2, 1, 1, 1, 1, .5, 1], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, .5, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, .5, 0], [1, 1, 1, 1, 1, 1, .5, 1, 1, 1, 2, 1, 1, 2, 1, .5, 1, .5],
    [1, .5, .5, .5, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, .5, 2], [1, .5, 1, 1, 1, 1, 2, .5, 1, 1, 1, 1, 1, 1, 2, 2, .5, 1],
], np.float32)                                     # CHART[attacking type, defending type]
LOG = np.where(CHART > 0, np.log2(np.where(CHART > 0, CHART, 1)), -8).astype(np.float32)   # immunity: -8 before clipping
SIZE = 4 * 3 + 6 * 3


def multiplier(log_eff):
    """Damage multiplier from clipped log2 effectiveness: -3 only arises from an immunity (two types resist
    at most 1/4), so it means 0."""
    return np.where(log_eff <= -3, 0.0, np.exp2(log_eff))


class Features:
    """Index arrays into the basic vector, built once from VecEnv(...).observation["columns"]."""

    def __init__(self, columns):
        ix = {c: i for i, c in enumerate(columns)}

        def block(side, fields):
            return np.array([[ix[f"{side}{k}.{f}"] for f in fields] for k in range(6)])
        self.active = {s: block(s, ["active"])[:, 0] for s in ("own", "foe")}
        self.types = {s: block(s, [f"type_{t}" for t in TYPES]) for s in ("own", "foe")}               # (6, 18)
        self.move_type = {s: np.stack([block(s, [f"move{m}_type_{t}" for t in TYPES]) for m in range(4)], 1)
                          for s in ("own", "foe")}                                                    # (6, 4, 18)
        self.move_num = {s: np.stack([block(s, [f"move{m}_{f}" for f in ("known", "base_power", "status")])
                                      for m in range(4)], 1) for s in ("own", "foe")}                 # (6, 4, 3)

    def __call__(self, obs):
        """obs (..., basic) float32 -> (..., basic + SIZE)."""
        lead = obs.shape[:-1]
        x = obs.reshape(-1, obs.shape[-1])
        own_types, foe_types = x[:, self.types["own"]], x[:, self.types["foe"]]          # (B, 6, 18)
        own_mt, foe_mt = x[:, self.move_type["own"]], x[:, self.move_type["foe"]]          # (B, 6, 4, 18)
        own_mn, foe_mn = x[:, self.move_num["own"]], x[:, self.move_num["foe"]]            # (B, 6, 4, 3)
        own_act, foe_act = x[:, self.active["own"]], x[:, self.active["foe"]]              # (B, 6)
        has_foe = foe_act.max(1) > 0
        fa = foe_act.argmax(1)
        rows = np.arange(len(x))
        foe_t = foe_types[rows, fa]                                                         # (B, 18)

        # Each defender's types folded once: D[..., a] = log2 effectiveness of attacking type a against it.
        foe_d = (foe_t @ LOG.T).clip(-8, 2)                                                    # (B, 18)
        own_d = own_types @ LOG.T                                                              # (B, 6, 18)
        own_e = np.einsum("bkma,ba->bkm", own_mt, foe_d).clip(-3, 2)                           # own moves vs foe active
        own_stab = np.einsum("bkma,bka->bkm", own_mt, own_types) > 0
        usable = (own_mn[..., 0] > 0) & (own_mn[..., 2] == 0)
        own_power = np.where(usable, own_mn[..., 1] * multiplier(own_e) * np.where(own_stab, 1.5, 1.0), 0.0)
        oa = own_act.argmax(1)
        act = [own_e[rows, oa], own_stab[rows, oa].astype(np.float32), own_power[rows, oa]]   # 3 x (B, 4)
        threat_now = own_power.max(2)                                                          # (B, 6)
        # The foe active's STAB types and known moves against each own row.
        foe_stab = np.where(foe_t[:, None, :] > 0, own_d, -8).max(2).clip(-3, 2)              # (B, 6)
        fmt, fmn = foe_mt[rows, fa], foe_mn[rows, fa]                                          # (B, 4, 18), (B, 4, 3)
        fe = np.einsum("bma,bka->bkm", fmt, own_d).clip(-3, 2)                                 # (B, 6, 4)
        fstab = (np.einsum("bma,ba->bm", fmt, foe_t) > 0)[:, None, :]
        fusable = ((fmn[..., 0] > 0) & (fmn[..., 2] == 0))[:, None, :]
        foe_best = np.where(fusable, fmn[:, None, :, 1] * multiplier(fe) * np.where(fstab, 1.5, 1.0), 0.0).max(2)
        extra = np.concatenate(act + [threat_now, foe_stab, foe_best], 1).astype(np.float32)
        extra *= has_foe[:, None]
        return np.concatenate([x, extra], 1).reshape(*lead, -1)


# --------------------------------------------------------------------------- levels, stats, speed, damage
# What the basic vector leaves out: level (65-100 in Random Battles) and stats, so who moves first and
# how much a hit takes. 102 more numbers (--features matchup+stats), from a BattleView (Pikapro's view
# of what the player knows) plus the basic vector:
#
# * per observation row (own 0-5, foe 6-11): level/100 and the six stats/500. Own stats are the real
#   ones; a foe's are estimated from its species' base stats and level, which is exact for Random
#   Battles sets (84 EVs, 31 IVs, neutral nature) except attackers built with 0 Attack;
# * speed: log2 of own active's effective Speed over the foe active's (boosts, paralysis), and who is
#   faster (+1, 0, -1);
# * own active's 4 moves against the foe active: expected damage as a share of the foe's remaining HP
#   (0-3) and whether it is expected to knock out (Gen 9 damage formula with level, attack and defence
#   stats with boosts, STAB, type effectiveness, burn, mean roll; items, abilities and weather ignored);
# * the foe active's known moves against own active: the best share of own remaining HP and a
#   knock-out flag;
# * for each own row: the foe active's best STAB hit (base power 80, its higher attacking stat) as a
#   share of that row's remaining HP, which is what a switch-in would take.
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
ROW = 1 + len(STATS)
STAT_SIZE = 12 * ROW + 2 + 4 + 4 + 2 + 6


def randbats_stat(base, level, hp=False):
    """A Gen 9 Random Battles stat: 84 EVs and 31 IVs, neutral nature."""
    core = (2 * base + 31 + 21) * level // 100
    return core + level + 10 if hp else core + 5


def static_rows(view):
    """(12, ROW): level/100 and the six stats/500 per observation row; unrevealed rows are 0."""
    out = np.zeros((12, ROW), np.float32)
    for p in view.team.values():
        if p.row is None or not p.level:
            continue
        stats, base = p.stats or {}, p.base_stats or {}
        vals = [p.max_hp or 0] + [stats.get(k) or (randbats_stat(base[k], p.level) if k in base else 0)
                                  for k in STATS[1:]]
        out[p.row] = [p.level / 100] + [v / 500 for v in vals]
    for q in view.opponent_team.values():
        if q.row is None or not q.level or not q.base_stats:
            continue
        b = q.base_stats
        out[6 + q.row] = [q.level / 100, randbats_stat(b["hp"], q.level, True) / 500] + \
                         [randbats_stat(b[k], q.level) / 500 for k in STATS[1:]]
    return out


def stage_multiplier(stage):
    return np.where(stage >= 0, (2 + stage) / 2, 2 / (2 - np.minimum(stage, 0)))


def mean_damage(level, power, attack, defence):
    """Gen 9 base damage before modifiers."""
    return np.floor(2 * level / 5 + 2) * power * attack / np.maximum(defence, 1) / 50 + 2


class StatFeatures:
    """obs (..., basic) and static (..., 12, ROW) -> (..., STAT_SIZE)."""

    def __init__(self, columns):
        ix = {c: i for i, c in enumerate(columns)}

        def per_row(side, name):
            return np.array([ix[f"{side}{k}.{name}"] for k in range(6)])
        sides = ("own", "foe")
        self.active = {s: per_row(s, "active") for s in sides}
        self.hp = {s: per_row(s, "hp") for s in sides}
        self.present = {s: per_row(s, "present") for s in sides}
        self.fainted = {s: per_row(s, "fainted") for s in sides}
        self.par = {s: per_row(s, "status_par") for s in sides}
        self.brn = {s: per_row(s, "status_brn") for s in sides}
        self.boost = {s: {b: per_row(s, f"boost_{b}") for b in ("atk", "def", "spa", "spd", "spe")} for s in sides}
        self.types = {s: np.array([[ix[f"{s}{k}.type_{t}"] for t in TYPES] for k in range(6)]) for s in sides}
        self.move_type = {s: np.array([[[ix[f"{s}{k}.move{m}_type_{t}"] for t in TYPES] for m in range(4)]
                                       for k in range(6)]) for s in sides}
        self.move_num = {s: np.array([[[ix[f"{s}{k}.move{m}_{f}"] for f in ("known", "base_power", "physical", "status")]
                                       for m in range(4)] for k in range(6)]) for s in sides}

    def __call__(self, obs, static):
        lead = obs.shape[:-1]
        x = obs.reshape(-1, obs.shape[-1])
        st = static.reshape(-1, 12, ROW)
        rows = np.arange(len(x))
        own_act, foe_act = x[:, self.active["own"]], x[:, self.active["foe"]]
        both = (own_act.max(1) > 0) & (foe_act.max(1) > 0)
        oa, fa = own_act.argmax(1), foe_act.argmax(1)
        own_st, foe_st = st[:, :6], st[:, 6:]

        def stat(table, r, k):
            return table[rows, r, 1 + STATS.index(k)] * 500

        def boosted(side, r, k):
            return stage_multiplier(np.rint(x[rows, self.boost[side][k][r]] * 6))

        def flag(table, side, r):
            return x[rows, table[side][r]] > 0
        level_o, level_f = own_st[rows, oa, 0] * 100, foe_st[rows, fa, 0] * 100
        speed_o = stat(own_st, oa, "spe") * boosted("own", oa, "spe") * np.where(flag(self.par, "own", oa), .5, 1)
        speed_f = stat(foe_st, fa, "spe") * boosted("foe", fa, "spe") * np.where(flag(self.par, "foe", fa), .5, 1)
        speed = [np.log2(np.maximum(speed_o, 1) / np.maximum(speed_f, 1)).clip(-2, 2), np.sign(speed_o - speed_f)]
        own_t = x[:, self.types["own"]][rows, oa]
        foe_t = x[:, self.types["foe"]][rows, fa]

        def hits(mt, mn, attacker_types, defender_types, level, atk_phys, atk_spec, def_phys, def_spec, hp_max, hp_now):
            """Expected damage of 4 moves as a share of remaining HP (B, 4), and knock-out flags."""
            eff = np.einsum("bma,ba->bm", mt, (defender_types @ LOG.T).clip(-8, 2)).clip(-3, 2)
            stab = np.einsum("bma,ba->bm", mt, attacker_types) > 0
            phys = mn[..., 2] > 0
            attack = np.where(phys, atk_phys[:, None], atk_spec[:, None])
            defence = np.where(phys, def_phys[:, None], def_spec[:, None])
            dmg = mean_damage(level[:, None], mn[..., 1] * 100, attack, defence) * np.where(stab, 1.5, 1.0) \
                * multiplier(eff) * 0.925
            usable = (mn[..., 0] > 0) & (mn[..., 3] == 0)
            share = np.where(usable, dmg / np.maximum(hp_max, 1)[:, None], 0.0)
            now = np.maximum(hp_now, .01)[:, None]
            return (share / now).clip(0, 3), (share >= now) & usable
        burn_o = np.where(flag(self.brn, "own", oa), .5, 1)
        burn_f = np.where(flag(self.brn, "foe", fa), .5, 1)
        own_hits, own_ko = hits(
            x[:, self.move_type["own"]][rows, oa], x[:, self.move_num["own"]][rows, oa], own_t, foe_t, level_o,
            stat(own_st, oa, "atk") * boosted("own", oa, "atk") * burn_o, stat(own_st, oa, "spa") * boosted("own", oa, "spa"),
            stat(foe_st, fa, "def") * boosted("foe", fa, "def"), stat(foe_st, fa, "spd") * boosted("foe", fa, "spd"),
            foe_st[rows, fa, 1] * 500, x[rows, self.hp["foe"][fa]])
        foe_hits, foe_ko = hits(
            x[:, self.move_type["foe"]][rows, fa], x[:, self.move_num["foe"]][rows, fa], foe_t, own_t, level_f,
            stat(foe_st, fa, "atk") * boosted("foe", fa, "atk") * burn_f, stat(foe_st, fa, "spa") * boosted("foe", fa, "spa"),
            stat(own_st, oa, "def") * boosted("own", oa, "def"), stat(own_st, oa, "spd") * boosted("own", oa, "spd"),
            own_st[rows, oa, 1] * 500, x[rows, self.hp["own"][oa]])
        # The foe active's best STAB hit on each own row (what a switch-in takes).
        own_types = x[:, self.types["own"]]                                                 # (B, 6, 18)
        best = np.where(foe_t[:, None, :] > 0, own_types @ LOG.T, -8).max(2).clip(-3, 2)   # (B, 6)
        f_atk, f_spa = stat(foe_st, fa, "atk"), stat(foe_st, fa, "spa")
        phys = (f_atk >= f_spa)[:, None]
        defence = np.where(phys, own_st[:, :, 1 + STATS.index("def")], own_st[:, :, 1 + STATS.index("spd")]) * 500
        dmg = mean_damage(level_f[:, None], 80, np.maximum(f_atk, f_spa)[:, None], defence) * 1.5 * multiplier(best) * 0.925
        share = dmg / np.maximum(own_st[:, :, 1] * 500, 1)
        alive = (x[:, self.present["own"]] > 0) & (x[:, self.fainted["own"]] == 0)
        threat = np.where(alive, (share / np.maximum(x[:, self.hp["own"]], .01)).clip(0, 3), 0.0)
        dynamic = np.concatenate([np.stack(speed, 1), own_hits, own_ko, foe_hits.max(1, keepdims=True),
                                  foe_ko.any(1, keepdims=True), threat], 1).astype(np.float32) * both[:, None]
        out = np.concatenate([st.reshape(len(x), -1), dynamic], 1).astype(np.float32)
        return out.reshape(*lead, STAT_SIZE)


class StaticCache:
    """static_rows for every (battle, player) of a VecEnv, refreshed only when an episode starts or a foe
    row is newly revealed (views cost about 44 us each; refreshing all 2,048 every round would triple a
    training iteration)."""

    def __init__(self, env):
        self.env = env
        n = env.n
        self.static = np.zeros((n, 2, 12, ROW), np.float32)
        self.seen = np.zeros((n, 2, 6), bool)
        cols = env.observation["columns"]
        ix = {c: i for i, c in enumerate(cols)}
        self.foe_present = np.array([ix[f"foe{k}.present"] for k in range(6)])
        self.started = False
        self.refreshed = 0

    def update(self, step):
        """Call once per env.step. VecEnv reuses one Step object and fills its buffers in place, so steps
        can't be told apart by identity; a repeated call only re-reads the just-finished battles."""
        present = step.obs[..., self.foe_present] > 0                                    # (n, 2, 6)
        new = np.asarray(step.done, bool) if self.started else np.ones(self.env.n, bool)
        self.started = True
        need = new[:, None] | (present & ~self.seen).any(-1)
        for i, player in zip(*np.nonzero(need)):
            self.static[i, player] = static_rows(self.env.view(int(i), int(player)))
        self.seen[need] = present[need]
        self.refreshed += int(need.sum())
        return self.static
