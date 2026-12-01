"""Offline fixtures only: no worker, model, simulator, or training imports."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pokemon_metamon_runtime import results as r


def records(seed=None, outcome='win'):
    answer = []
    for episode, swap in r.EXPECTED:
        spec = r.fixed_spec(episode, swap)
        if seed is not None:
            spec['actor_seed'] = r.derived_seed('f44-control-actor-v1', seed, 44261108)
        side = spec['learner_side']
        winner = None if outcome in ('draw', 'cutoff') else 'Full ' + (side if outcome == 'win' else ('p2' if side == 'p1' else 'p1'))
        rewards = {s: .5 if winner is None else float(winner == 'Full ' + s) for s in ('p1', 'p2')}
        terminal = outcome != 'cutoff'
        provenance = {'reference_commit': r.SHOWDOWN_PIN, 'episode_id': f'{episode}-{swap}',
            'split': 'development', 'swap': swap, 'seed': [1, 2, 3, episode],
            'scenario': {'episode_index': episode},
            'teams': [{'partition': 'development', 'team_key': f'{episode}-{s}', 'seed': episode + s} for s in (1, 2)]}
        game = {'outcome': {'kind': 'terminal' if terminal else 'administrative_cutoff',
            'winner': winner, 'rewards': rewards if terminal else {'p1': 0, 'p2': 0}},
            'provenance': provenance, 'decisions': 6, 'accepted_decisions': 6}
        record = {'spec': spec, 'terminal': terminal, 'cutoff': not terminal,
            'winner': winner, 'learner_score': rewards[side] if terminal else None, 'elapsed_seconds': .2}
        if seed is None:
            record.update(game)
            record.update(policy='Kakuna34-f44-cpu-legal-v1', candidate_decisions=3,
                worker_cleanup_ok=True, rejections=0, native_timesteps=3,
                actor_seed=r.derived_seed('f44-native-actor-v1', 44261108, episode, swap), inference_seconds=.01)
        else:
            game.update({k: spec[k] for k in ('episode', 'swap', 'learner_side', 'split', 'opponent')})
            game.update(accepted_controlled_decisions=3, unavailable_choices=0, rejected_attempts=[])
            record.update(policy=f'F41-control-{seed}-stochastic', game=game)
        answer.append(record)
    return answer


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def screen_fixture(root):
    candidate, controls = root/'candidate', root/'controls'
    jobs = [r.fixed_spec(*key) for key in r.EXPECTED]
    common = {'plan_sha256': 'a' * 64, 'engineering': False}
    write(candidate/'launch.json', common | {'specs': jobs})
    write(controls/'launch.json', common | {'shared_specs': jobs, 'control_seeds': list(r.CONTROL_SEEDS)})
    common_report = {'status': 'passed', 'engineering': False, 'optimizer_steps': 0,
        'all_workers_cleaned': True, 'wall_seconds': 20., 'parent_peak_rss_mib': 100., 'memory_scope': 'Parent only'}
    write(candidate/'report.json', common_report | {'games': 64, 'state_unchanged': True,
        'terminals': 64, 'cutoffs': 0, 'decisions': 384, 'candidate_decisions': 192,
        'inference_seconds': .64, 'model': 'Kakuna34-f44-cpu-legal-v1'})
    for i, record in enumerate(records()):
        write(candidate/f'game-{i:03d}'/'game.json', record)
    for seed in r.CONTROL_SEEDS:
        entries = records(seed, 'loss')
        for first in range(0, 64, 8):
            chunk = entries[first:first + 8]
            write(controls/str(seed)/f'games-{first:03d}.json', {'games': chunk,
                'specs': [g['spec'] for g in chunk],
                'profile': {'collection_seconds': 1., 'encode_infer_sync_seconds': .1}})
        write(controls/str(seed)/'report.json', {'status': 'passed', 'games': 64,
            'state_unchanged': True, 'optimizer_steps': 0, 'cleanup': [{'ok': True}] * 8})
    write(controls/'report.json', common_report | {'games': 192, 'all_states_unchanged': True,
        'completed_seeds': list(r.CONTROL_SEEDS), 'counts': {'terminal': 192, 'cutoff': 0,
        'decisions': 1152, 'controlled_decisions': 576}, 'collection_seconds': 24.,
        'encode_infer_sync_seconds': 2.4})
    return candidate, controls


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indices = np.random.default_rng(r.BOOTSTRAP_SEED).integers(0, 32, (r.RESAMPLES, 32))

    def test_winner_score_scale_and_cutoff_not_zero_imputed(self):
        for outcome, expected in (('win', (1., 1.)), ('loss', (0., 0.)),
                                  ('draw', (.5, .5)), ('cutoff', (0., 1.))):
            with self.subTest(outcome=outcome):
                self.assertEqual(r.game_bounds(records(outcome=outcome)[0])[:2], expected)
        bad = records(outcome='loss')[0]
        bad['learner_score'] = -.5
        with self.assertRaisesRegex(ValueError, 'Learner score'):
            r.game_bounds(bad)
        summary = r.summarize(r.index_records(records(outcome='cutoff')))
        self.assertEqual(summary['win_equivalent_bounds'], [0., 1.])
        self.assertIsNone(summary['terminal_only_score'])
        self.assertIsNone(summary['fully_observed_score'])

    def test_constant_paired_gain_and_all_cutoff_bounds(self):
        candidate = r.index_records(records())
        control = r.index_records(records(7103, 'loss'), 7103)
        result = r.paired_contrast(candidate, control, self.indices)
        self.assertEqual(result['gain_bounds'], [1., 1.])
        self.assertEqual(result['bonferroni_percentile_interval'], [1., 1.])
        unresolved = r.paired_contrast(r.index_records(records(outcome='cutoff')),
            r.index_records(records(7103, 'cutoff'), 7103), self.indices)
        self.assertEqual(unresolved['gain_bounds'], [-1., 1.])
        self.assertEqual(unresolved['bonferroni_percentile_interval'], [-1., 1.])

    def test_paired_correlation_is_retained_and_record_order_irrelevant(self):
        candidate, control = records(), records(7103)
        losses, control_losses = records(outcome='loss'), records(7103, 'loss')
        for i in range(32):
            candidate[i], control[i] = losses[i], control_losses[i]
        a = r.paired_contrast(r.index_records(candidate), r.index_records(control, 7103), self.indices)
        b = r.paired_contrast(r.index_records(candidate[::-1]), r.index_records(control[::-1], 7103), self.indices)
        self.assertEqual(a, b)
        self.assertEqual(a['bonferroni_percentile_interval'], [0., 0.])

    def test_nonconstant_distribution_bootstraps_family_means(self):
        candidate, control = records(), records(7103, 'loss')
        for i in range(32):
            candidate[i] = records(outcome='loss')[i]
        result = r.paired_contrast(r.index_records(candidate), r.index_records(control, 7103), self.indices)
        # Independent binomial proportion of the 16 winning families in each resample.
        proportions = (self.indices >= 16).sum(axis=1) / 32
        q = .05 / 6
        self.assertEqual(result['gain_bounds'], [.5, .5])
        self.assertEqual(result['bonferroni_percentile_interval'],
                         np.quantile(proportions, [q, 1-q]).tolist())

    def test_missing_duplicate_and_metadata_mismatch_fail(self):
        with self.assertRaisesRegex(ValueError, '64 games'):
            r.index_records(records()[:-1])
        duplicate = records()
        duplicate[-1] = copy.deepcopy(duplicate[0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            r.index_records(duplicate)
        controls = r.index_records(records(7103), 7103)
        controls[(0, False)]['game']['provenance']['teams'].reverse()
        with self.assertRaisesRegex(ValueError, 'metadata differs'):
            r.paired_contrast(r.index_records(records()), controls, self.indices)

    def test_complete_screen_inventories_costs_and_all_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            candidate, controls = screen_fixture(Path(folder))
            result = r.analyze(candidate, controls)
            self.assertEqual(result['evaluation_games'], 256)
            self.assertEqual(result['total_decisions'], 1536)
            self.assertEqual([c['control_seed'] for c in result['contrasts']], list(r.CONTROL_SEEDS))
            self.assertEqual(result['candidate']['policy'], 'Kakuna34-f44-cpu-legal-v1')
            self.assertIsNone(result['selection_or_promotion_gate'])
            (controls/'9311'/'games-056.json').unlink()
            with self.assertRaisesRegex(ValueError, 'chunk inventory'):
                r.analyze(candidate, controls)

    def test_exclusive_output_preserves_existing_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.json'
            r.exclusive(path, {'first': True})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                r.exclusive(path, {'second': True})
            self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
