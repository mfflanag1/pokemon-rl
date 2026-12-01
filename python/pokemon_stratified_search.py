"""Equal-budget top-mass worker with systematic sampling of the active foe's set."""
from bisect import bisect_right
from copy import deepcopy
from itertools import accumulate
import random

from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_revival import teacher
from fp.modes.random_battle import RandomBattleMode
from fp.search.random_battles import (
    get_all_remaining_sets_for_revealed_pkmn, populate_pkmn_from_set,
    populate_randombattle_unrevealed_pkmn,
)


def set_key(s):
    p = s.pkmn_set
    return (p.item or "", p.ability or "", p.tera_type or "", tuple(sorted(s.pkmn_moveset.moves)),
            p.nature or "", tuple(p.evs), p.level or 0)


def systematic(sets, n, rng):
    if not sets:
        return [None] * n
    ordered = sorted(sets, key=set_key)
    cumulative = list(accumulate(s.pkmn_set.count for s in ordered))
    total = cumulative[-1]
    assert total > 0 and n > 0
    offset = rng.random()
    draws = [ordered[bisect_right(cumulative, (i+offset)/n*total)] for i in range(n)]
    rng.shuffle(draws)
    return draws


class StratifiedMode(RandomBattleMode):
    def prepare_battles(self, battle, num_battles):
        # Same pinned generator for the revealed bench and unrevealed slots.
        options = get_all_remaining_sets_for_revealed_pkmn(deepcopy(battle))
        active_sets = systematic(options[battle.opponent.active.name], num_battles, random)
        worlds = []
        for chosen in active_sets:
            world = deepcopy(battle)
            if chosen is not None:
                populate_pkmn_from_set(world.opponent.active, chosen)
            for member in world.opponent.reserve:
                possible = options[member.name]
                if member.is_alive() and possible:
                    draw = random.choices(possible, weights=[s.pkmn_set.count for s in possible])[0]
                    populate_pkmn_from_set(member, draw)
            populate_randombattle_unrevealed_pkmn(world)
            world.opponent.lock_moves()
            worlds.append((world, 1/num_battles))
        # The external worker serves one request at a time. The native search
        # deep-copies battle.mode, so record this audit on the worker class.
        StratifiedMode.audit = dict(worlds=num_battles, compatible=len(options[battle.opponent.active.name]),
                                    distinct=len({set_key(s) for s in active_sets if s is not None}))
        return worlds


class StratifiedAdapter(teacher.RevivalFoulPlayAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mode = StratifiedMode()
        mode.datasets = self.battle.mode.datasets
        self.battle.mode = mode

    def choose(self):
        StratifiedMode.audit = None
        reply = super().choose()
        if reply["selection"]["kind"] == "native-legal-root":
            assert StratifiedMode.audit["worlds"] == reply["sampled_worlds"]
            reply["sampling"] = StratifiedMode.audit
        return reply


if __name__ == "__main__":
    legal.select_legal_from_mcts_results = select_top_mass
    teacher.RevivalFoulPlayAdapter = StratifiedAdapter
    teacher.main()
