"""Four-cell, paired-seat-cluster estimates for the frozen F42 sampling screen.

Administrative cutoffs retain [0, 1] score bounds. Every bootstrap draw keeps
both seats and all four policies together; its percentile coverage is approximate.
"""
import numpy as np

from pokemon_full_train.campaign import score_interval
from pokemon_online_continuation.reporting import outcome_summary


SEEDS = (7103, 8209, 9311)
CELLS = ('control_stochastic', 'control_greedy',
         'assisted_stochastic', 'assisted_greedy')
OPPONENTS = ('baseline-v1', 'tactical', 'base_power', 'random')
CONTRASTS = {
    'assisted_vs_control_stochastic': (-1, 0, 1, 0),
    'assisted_vs_control_greedy': (0, -1, 0, 1),
    'greedy_vs_stochastic_control': (-1, 1, 0, 0),
    'greedy_vs_stochastic_assisted': (0, 0, -1, 1),
    'sampling_interaction': (1, -1, -1, 1),
}
PRIMARY = ('assisted_vs_control_stochastic', 'assisted_vs_control_greedy',
           'sampling_interaction')


def validate_settings(settings):
    if settings['family_cells'] != 9 or settings['diagnostic_family_cells'] != 51:
        raise ValueError('F42 fixed nine-primary/51-diagnostic contrast families')
    if (type(settings['seed']) is not int or not 0 <= settings['seed'] < 2**32
            or type(settings['resamples']) is not int or settings['resamples'] < 1
            or not 0 < settings['alpha'] < 1
            or not 0 <= settings['practical_improvement'] <= 2
            or not 0 <= settings['max_final_cutoff_rate'] < 1):
        raise ValueError('Invalid F42 statistical settings')


def family_scores(cells, opponent):
    """Return lower/upper scores as [schedule family, policy cell]."""
    if set(cells) != set(CELLS) or opponent not in OPPONENTS:
        raise ValueError('F42 four-cell/opponent inventory')
    n = len(cells[CELLS[0]])
    if not n or n % 2 or any(len(cells[cell]) != n for cell in CELLS):
        raise ValueError('Incomplete paired four-cell evaluation')
    lower, upper = np.zeros((n // 2, 4)), np.zeros((n // 2, 4))
    identity = ('episode', 'swap', 'learner_side', 'opponent', 'provenance', 'split')
    summaries = {cell: outcome_summary(cells[cell]) for cell in CELLS}
    for index in range(n):
        expected = cells[CELLS[0]][index]
        swap = bool(index % 2)
        for column, cell in enumerate(CELLS):
            game = cells[cell][index]
            if any(game.get(key) != expected.get(key) for key in identity):
                raise ValueError('F42 four-cell schedule identity mismatch')
            if (type(game.get('episode')) is not int or game['episode'] != index // 2
                    or game.get('swap') is not swap
                    or game.get('learner_side') != ('p2' if swap else 'p1')
                    or game.get('opponent') != opponent or game.get('split') != 'development'
                    or not isinstance(game.get('provenance'), dict) or not game['provenance']):
                raise ValueError('Missing/duplicate family, wrong seat, or invalid provenance')
            low, high = score_interval(game)
            lower[index // 2, column] += low / 2
            upper[index // 2, column] += high / 2
    return lower, upper, summaries


def contrast_bounds(lower, upper, coefficients):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    positive, negative = np.maximum(coefficients, 0), np.minimum(coefficients, 0)
    return lower @ positive + upper @ negative, upper @ positive + lower @ negative


def summarize_contrast(lower, upper, coefficients, settings, family_cells):
    low, high = contrast_bounds(lower, upper, coefficients)
    n = len(low)
    rng = np.random.default_rng(settings['seed'])
    lower_draws, upper_draws = [], []
    for first in range(0, settings['resamples'], 256):
        ids = rng.integers(0, n, (min(256, settings['resamples'] - first), n))
        lower_draws.extend(low[ids].mean(axis=1))
        upper_draws.extend(high[ids].mean(axis=1))
    tail = settings['alpha'] / (2 * family_cells)
    interval = [float(np.quantile(lower_draws, tail)),
                float(np.quantile(upper_draws, 1 - tail))]
    support = [float(sum(min(c, 0) for c in coefficients)),
               float(sum(max(c, 0) for c in coefficients))]
    width = support[1] - support[0]
    radius = float(width * np.sqrt(np.log(2 * family_cells / settings['alpha']) / (2 * n)))
    point = [float(low.mean()), float(high.mean())]
    return {
        'pairs': n, 'games_per_cell': n * 2,
        'coefficients': dict(zip(CELLS, coefficients)),
        'cutoff_aware_point_interval': point,
        'approximate_familywise_bootstrap_interval': interval,
        'bounded_hoeffding_interval': [max(support[0], point[0] - radius),
                                      min(support[1], point[1] + radius)],
        'bounded_support': support, 'hoeffding_radius': radius,
        'bootstrap_resamples': settings['resamples'], 'family_cells': family_cells,
        'family_lower_bounds': low.tolist(), 'family_upper_bounds': high.tolist(),
        'gate': 'positive' if interval[0] > 0 else 'negative' if interval[1] < 0 else 'inconclusive',
    }


def analyze(panels, settings):
    """Analyze every fixed seed, four-cell endpoint and opponent without selection."""
    validate_settings(settings)
    if set(panels) != {str(seed) for seed in SEEDS}:
        raise ValueError('F42 complete fixed seed inventory')
    seeds, total_games, primary_count, diagnostic_count = {}, 0, 0, 0
    for seed in SEEDS:
        source = panels[str(seed)]
        if set(source) != set(CELLS) or any(set(source[cell]) != set(OPPONENTS) for cell in CELLS):
            raise ValueError('F42 complete fixed cell/opponent inventory')
        contrasts, endpoints = {}, {cell: {} for cell in CELLS}
        regressions = []
        for opponent in OPPONENTS:
            lower, upper, summaries = family_scores({cell: source[cell][opponent] for cell in CELLS}, opponent)
            total_games += len(lower) * 2 * len(CELLS)
            for cell in CELLS:
                endpoints[cell][opponent] = summaries[cell]
            contrasts[opponent] = {}
            for name, coefficients in CONTRASTS.items():
                primary = opponent == 'baseline-v1' and name in PRIMARY
                family = settings['family_cells'] if primary else settings['diagnostic_family_cells']
                result = summarize_contrast(lower, upper, coefficients, settings, family)
                result['multiplicity_family'] = 'nine primary baseline contrasts' if primary else '51 diagnostic contrasts'
                contrasts[opponent][name] = result
                primary_count += int(primary)
                diagnostic_count += int(not primary)
                if result['gate'] == 'negative':
                    regressions.append({'opponent': opponent, 'contrast': name,
                        'cutoff_aware_point_interval': result['cutoff_aware_point_interval'],
                        'approximate_familywise_bootstrap_interval': result['approximate_familywise_bootstrap_interval']})
        interaction = contrasts['baseline-v1']['sampling_interaction']
        checks = {
            'cutoff_aware_interaction_at_least_practical_gain': interaction['cutoff_aware_point_interval'][0]
                >= settings['practical_improvement'],
            'adjusted_interaction_lower_positive': interaction['approximate_familywise_bootstrap_interval'][0] > 0,
            'all_four_baseline_cutoff_rates_admitted': all(endpoints[cell]['baseline-v1']['cutoff_rate']
                <= settings['max_final_cutoff_rate'] for cell in CELLS),
        }
        seeds[str(seed)] = {'contrasts': contrasts, 'endpoints': endpoints,
            'primary_sampling_gate': {'checks': checks, 'passed': all(checks.values())},
            'detected_negative_contrasts': regressions}
    if (primary_count, diagnostic_count) != (9, 51):
        raise ValueError('F42 contrast count drift')
    return {'seeds': seeds, 'all_seed_primary_passed': all(
                row['primary_sampling_gate']['passed'] for row in seeds.values()),
        'counts': {'seeds': 3, 'cells': 12, 'opponents': 4, 'evaluation_games': total_games,
                   'primary_contrasts': primary_count, 'diagnostic_contrasts': diagnostic_count,
                   'total_contrasts': primary_count + diagnostic_count},
        'limitations': [
            'Fresh development schedules conditional on six frozen checkpoints and one inherited shared corpus; no population-of-trained-models or held-out/public-strength inference.',
            'Both seats and all four cells form one resampled schedule family. Games and contrasts are dependent; percentile bootstrap coverage is approximate.',
            'Cutoffs retain unresolved score bounds. Terminal-only value summaries exclude cutoffs.',
            'Positive interaction means greedy helps assisted more than control; it is not an entropy-only causal estimate or proof that assisted greedy outperforms control greedy.',
            'Failure of the all-seed conjunction is not proof of no sampling contribution; absence of a negative contrast is not noninferiority.',
        ]}
