"""Analytic cutoff/interaction and complete-inventory tests without battles."""
from copy import deepcopy
import unittest
import numpy as np

from pokemon_full_learning.statistics import compare
from pokemon_sampling_diagnostic.statistics import (
    CELLS, CONTRASTS, OPPONENTS, SEEDS, analyze, family_scores, summarize_contrast)


SETTINGS = {'seed': 42, 'resamples': 512, 'alpha': .05, 'family_cells': 9,
            'diagnostic_family_cells': 51, 'practical_improvement': .05,
            'max_final_cutoff_rate': .05}


def games(scores, opponent='baseline-v1'):
    rows = []
    for index, score in enumerate(scores):
        swap = bool(index % 2)
        side = 'p2' if swap else 'p1'
        other = 'p1' if swap else 'p2'
        rows.append({'episode': index // 2, 'swap': swap, 'learner_side': side,
            'opponent': opponent, 'provenance': {'pair': index // 2, 'swap': swap},
            'split': 'development', 'decisions': 1, 'value_mean': .5,
            'terminal_value_mse': None if score is None else (.5 - score)**2,
            'outcome': {'kind': 'administrative_cutoff' if score is None else 'terminal',
                        'rewards': None if score is None else {side: score, other: 1 - score}}})
    return rows


def cells(scores, opponent='baseline-v1'):
    return {cell: games(scores[cell], opponent) for cell in CELLS}


class SamplingStatistics(unittest.TestCase):
    def test_known_interaction_and_simple_contrast_match_existing(self):
        data = cells(dict(zip(CELLS, [[0, 0, .5, .5], [.5, .5, .5, .5],
                                     [0, 0, 0, 0], [1, 1, 1, 1]])))
        lo, hi, _ = family_scores(data, 'baseline-v1')
        actual = summarize_contrast(lo, hi, CONTRASTS['sampling_interaction'], SETTINGS, 9)
        self.assertEqual(actual['family_lower_bounds'], [.5, 1.])
        self.assertEqual(actual['family_upper_bounds'], [.5, 1.])
        self.assertEqual(actual['cutoff_aware_point_interval'], [.75, .75])
        old = compare(data['control_stochastic'], data['assisted_stochastic'], SETTINGS)
        new = summarize_contrast(lo, hi, CONTRASTS['assisted_vs_control_stochastic'], SETTINGS, 9)
        for key in ('cutoff_aware_point_interval', 'approximate_familywise_bootstrap_interval',
                    'bounded_hoeffding_interval'):
            self.assertEqual(new[key], old[key])

    def test_interaction_support_and_hoeffding_radius_are_doubled(self):
        data = cells({cell: [.5] * 16 for cell in CELLS})
        lo, hi, _ = family_scores(data, 'baseline-v1')
        simple = summarize_contrast(lo, hi, CONTRASTS['assisted_vs_control_stochastic'], SETTINGS, 9)
        interaction = summarize_contrast(lo, hi, CONTRASTS['sampling_interaction'], SETTINGS, 9)
        self.assertEqual(interaction['bounded_support'], [-2., 2.])
        self.assertEqual(interaction['hoeffding_radius'], 2 * simple['hoeffding_radius'])
        self.assertEqual(interaction['bounded_hoeffding_interval'], [-2., 2.])

    def test_cutoffs_are_bounds_not_draws_or_losses(self):
        data = cells({cell: [None, None] for cell in CELLS})
        lo, hi, summaries = family_scores(data, 'baseline-v1')
        result = summarize_contrast(lo, hi, CONTRASTS['sampling_interaction'], SETTINGS, 9)
        self.assertEqual(result['cutoff_aware_point_interval'], [-2., 2.])
        self.assertEqual(result['approximate_familywise_bootstrap_interval'], [-2., 2.])
        self.assertEqual(summaries['control_greedy']['true_ties'], 0)
        self.assertIsNone(summaries['control_greedy']['terminal_game_mean_predicted_value'])
        data['assisted_greedy'] = games([1, 1])
        lo, hi, _ = family_scores(data, 'baseline-v1')
        result = summarize_contrast(lo, hi, CONTRASTS['sampling_interaction'], SETTINGS, 9)
        self.assertEqual(result['cutoff_aware_point_interval'], [-1., 2.])

    def test_same_family_cell_cancellation_uses_joint_bootstrap(self):
        scores = [0, 0, 1, 1] * 8
        data = cells({cell: scores for cell in CELLS})
        lo, hi, _ = family_scores(data, 'baseline-v1')
        for coefficients in CONTRASTS.values():
            result = summarize_contrast(lo, hi, coefficients, SETTINGS, 9)
            self.assertEqual(result['approximate_familywise_bootstrap_interval'], [0., 0.])

    def test_seats_are_averaged_before_resampling(self):
        data = cells({cell: [0, 1] * 4 for cell in CELLS})
        lo, hi, _ = family_scores(data, 'baseline-v1')
        np.testing.assert_array_equal(lo, np.full((4, 4), .5))
        np.testing.assert_array_equal(hi, lo)

    def test_missing_swapped_duplicate_and_different_provenance_rejected(self):
        good = cells({cell: [.5] * 4 for cell in CELLS})
        mutations = [lambda d: d.pop('control_greedy'),
            lambda d: d['assisted_greedy'].pop(),
            lambda d: d['assisted_greedy'][0].update(swap=True),
            lambda d: d['assisted_greedy'][0].update(learner_side='p2'),
            lambda d: d['assisted_greedy'][2].update(episode=0),
            lambda d: d['assisted_greedy'][0].update(provenance={'pair': 99}),
            lambda d: d['assisted_greedy'][0].update(split='train'),
            lambda d: d['assisted_greedy'][0].update(opponent='random')]
        for mutate in mutations:
            data = deepcopy(good)
            mutate(data)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                family_scores(data, 'baseline-v1')

    def test_complete_sixty_contrasts_and_gate_not_superiority(self):
        scores = dict(zip(CELLS, [[1] * 4, [1] * 4, [0] * 4, [.5] * 4]))
        panels = {str(seed): {cell: {opponent: games(scores[cell], opponent)
            for opponent in OPPONENTS} for cell in CELLS} for seed in SEEDS}
        result = analyze(panels, SETTINGS)
        self.assertEqual(result['counts'], {'seeds': 3, 'cells': 12, 'opponents': 4,
            'evaluation_games': 192, 'primary_contrasts': 9, 'diagnostic_contrasts': 51,
            'total_contrasts': 60})
        self.assertTrue(result['all_seed_primary_passed'])
        for row in result['seeds'].values():
            baseline = row['contrasts']['baseline-v1']
            self.assertEqual(baseline['sampling_interaction']['cutoff_aware_point_interval'], [.5, .5])
            self.assertEqual(baseline['assisted_vs_control_greedy']['gate'], 'negative')
            self.assertTrue(row['primary_sampling_gate']['passed'])
        missing = deepcopy(panels)
        missing.pop('9311')
        with self.assertRaises(ValueError): analyze(missing, SETTINGS)
        missing = deepcopy(panels)
        missing['7103']['control_greedy'].pop('random')
        with self.assertRaises(ValueError): analyze(missing, SETTINGS)

    def test_all_four_cutoff_rates_and_all_seeds_required(self):
        scores = dict(zip(CELLS, [[1] * 4, [1] * 4, [0] * 4, [1] * 4]))
        panels = {str(seed): {cell: {opponent: games(scores[cell], opponent)
            for opponent in OPPONENTS} for cell in CELLS} for seed in SEEDS}
        panels['9311']['control_greedy']['baseline-v1'] = games([None, 1, 1, 1])
        result = analyze(panels, SETTINGS)
        self.assertFalse(result['all_seed_primary_passed'])
        self.assertTrue(result['seeds']['7103']['primary_sampling_gate']['passed'])
        self.assertFalse(result['seeds']['9311']['primary_sampling_gate']['checks'][
            'all_four_baseline_cutoff_rates_admitted'])

    def test_invalid_multiplicity_and_cutoff_target_rejected(self):
        data = cells({cell: [None, None] for cell in CELLS})
        data['assisted_greedy'][0]['outcome']['rewards'] = {'p1': .5, 'p2': .5}
        with self.assertRaises(ValueError): family_scores(data, 'baseline-v1')
        panels = {str(seed): {cell: {opponent: games([.5, .5], opponent)
            for opponent in OPPONENTS} for cell in CELLS} for seed in SEEDS}
        with self.assertRaises(ValueError): analyze(panels, {**SETTINGS, 'family_cells': 3})


if __name__ == '__main__':
    unittest.main()
