"""Ex ante coverage for four sampled active sets given opening species and level."""
import json
from pathlib import Path

from pokemon_stratified_search import set_key
from pokemon_external_benchmark.foul_play import FoulPlayAdapter
from fp.battle.state import Pokemon


def coverage(weights, matches, n=4):
    """Exact chance at least one world includes the trait under either sampler."""
    total = sum(weights)
    if total == 0:
        return 0., 0.
    mass = sum(w for w, yes in zip(weights, matches) if yes)/total
    # Shared systematic offset ranges over [0,total). Project each matching
    # cumulative-weight interval onto this circle; its union gives hit probability.
    spans = []
    cursor = 0
    for w, yes in zip(weights, matches):
        if yes:
            width = n*w
            if width >= total:
                return 1-(1-mass)**n, 1.
            start = n*cursor % total
            spans.append((start, min(start+width,total)))
            if start+width > total:
                spans.append((0,start+width-total))
        cursor += w
    covered = end = 0
    for a,b in sorted(spans):
        covered += max(0, b-max(a,end))
        end = max(end,b)
    return 1-(1-mass)**n, covered/total


def main():
    root = Path("artifacts/reviews/f71-set-coverage-v1")
    leads = json.loads((root/"leads.json").read_bytes())
    bot = FoulPlayAdapter("p1",200,71001)
    rows = []
    for lead in leads:
        observed = Pokemon(lead["species"],lead["level"])
        sets = sorted(bot.battle.mode.get_all_remaining_sets(observed),key=set_key)
        weights = [x.pkmn_set.count for x in sets]
        moves = [set(x.pkmn_moveset.moves) for x in sets]
        true_moves = set(lead["moves"])
        assert 1 <= len(true_moves) <= 4
        move_coverage = [coverage(weights,[move in m for m in moves]) for move in true_moves]
        exact = [m == true_moves and x.pkmn_set.level == lead["level"] and x.pkmn_set.item == lead["item"]
                 and x.pkmn_set.ability == lead["ability"] and x.pkmn_set.tera_type == lead["tera"]
                 for m,x in zip(moves,sets)]
        rows.append(dict(known_species=bool(sets), full_support=any(exact),
                         move_support=sum(any(move in m for m in moves) for move in true_moves)/len(true_moves),
                         moves=[sum(col)/len(true_moves) for col in zip(*move_coverage)], exact=coverage(weights,exact)))
    n = len(rows)
    result = dict(leads=n, leads_with_options=sum(r["known_species"] for r in rows),
                  exact_in_support=sum(r["full_support"] for r in rows),
                  fraction_moves_in_support=sum(r["move_support"] for r in rows)/n,
                  **{k:[sum(r[k][i] for r in rows)/n for i in (0,1)] for k in ("moves","exact")})
    with (root/"report.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__ == "__main__":
    main()
