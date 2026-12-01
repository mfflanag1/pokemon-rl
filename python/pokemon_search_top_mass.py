"""Play the legal move with greatest aggregated native search mass."""
from pokemon_teacher_legality import teacher as legal
from pokemon_teacher_revival.teacher import main as serve_teacher

sample_root = legal.select_legal_from_mcts_results


def select_top_mass(*args, **kwargs):
    result = sample_root(*args, **kwargs)
    audit = result['audit']
    # Preserve the normal single draw and RNG progression. For an exact
    # mass tie, max() keeps the first entry in the original retained order.
    selected = max(audit['retained'], key=lambda entry: entry['mass'])
    audit['sampled_before_max'] = audit['decision']
    audit['decision'] = result['decision'] = selected['choice']
    audit['decision_action'] = selected['action']
    return result


if __name__ == '__main__':
    legal.select_legal_from_mcts_results = select_top_mass
    try:
        serve_teacher()
    finally:
        legal.select_legal_from_mcts_results = sample_root
