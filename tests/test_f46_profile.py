"""Focused F46 engineering-accounting guards; no simulator or optimizer execution."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('profile_fast_encoder', ROOT / 'scripts/profile-fast-encoder.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def plan():
    return {'order': ['reference', 'optimized', 'optimized', 'reference'],
        'schedules': {'warmup': {'a': [None] * 4, 'b': [None] * 4},
            'measured': {'a': [None] * 16, 'b': [None] * 24, 'c': [None] * 32},
            'evaluation': [None] * 8},
        'selected_rows_per_stream_per_cell': {'a': 256, 'b': 256, 'c': 512},
        'epochs': 2, 'minibatch_rows': 256}


def gate():
    return {'whole_cycle_time_reduction_each_paired_comparison_min': .1,
        'parent_and_workers_sampled_peak_memory_increase_max_fraction': .1,
        'parent_and_workers_sampled_peak_memory_increase_allowance_mib': 64}


def cells(times=(10., 8., 8., 10.), memory=(1000., 1000., 1000., 1000.)):
    return [dict(training_cycle_seconds=t, parent_sampled_peak_mib=mem,
                 workers_summed_sampled_peak_mib=mem) for t, mem in zip(times, memory)]


class BudgetTests(unittest.TestCase):
    def test_derived_fixed_budget(self):
        self.assertEqual(m.budget(plan()), {'physical_games': 352, 'training_games': 288,
            'warmup_games': 32, 'evaluation_games': 32, 'measured_selected_rows': 4096,
            'measured_optimizer_steps': 32, 'compile_warmup_steps': 8,
            'disposable_optimizer_steps': 40})

    def test_counts_derive_from_records_not_old_numerators(self):
        p = plan(); p['schedules']['measured']['a'].append(None)
        self.assertEqual(m.budget(p)['physical_games'], 356)
        p['selected_rows_per_stream_per_cell']['a'] += 256
        self.assertEqual(m.budget(p)['measured_selected_rows'], 5120)
        self.assertEqual(m.budget(p)['disposable_optimizer_steps'], 50)

    def test_partial_minibatch_rejected(self):
        p = plan(); p['selected_rows_per_stream_per_cell']['a'] += 1
        with self.assertRaisesRegex(ValueError, 'Nonintegral'):
            m.budget(p)


class ParityTests(unittest.TestCase):
    def test_array_parity_enforces_dtype_shape_and_exact_bytes(self):
        a = {'x': np.array([0., 1.], np.float32)}
        m.compare_arrays(a, {'x': a['x'].copy()}, 'fixture')
        for bad in [{'x': a['x'].astype(np.float64)}, {'x': a['x'].reshape(2, 1)},
                    {'x': np.array([-0., 1.], np.float32)}, {'wrong': a['x']}]:
            with self.assertRaises(ValueError): m.compare_arrays(a, bad, 'fixture')

    def test_rejected_annotation_snapshot_count_key_and_final_digest(self):
        from pokemon_online_continuation.campaign import annotate_selection
        game = {'episode': 1, 'swap': False, 'opponent': 'frozen_f32',
            'provenance': {}, 'outcome': {'kind': 'terminal'},
            'trace': [['p1', 1, 4]], 'decisions': 1, 'eligible_learner_rows': 1,
            'accepted_decisions': 0, 'unavailable_choices': 1,
            'rejected_attempts': [{'learner_row_index': 0, 'controlled': True, 'selected_for_update': None}]}
        saved = m.game_snapshot([game]); old_digest = m.old.action_digest([game])
        selected = annotate_selection([([{}], game)], {'selected_indices': [0], 'collected_rows': 1})
        self.assertEqual(selected['rejected_selected_rows'], 1)
        self.assertIsNone(saved[0]['rejected_attempts'][0]['selected_for_update'])
        record = m.finalize_record({'games': [game]})
        self.assertNotEqual(record['action_outcome_sha256'], old_digest)
        self.assertEqual(record['action_outcome_sha256'], m.old.action_digest(record['games']))

    def test_all_adam_moments_and_counter_are_retained(self):
        p = {'w': np.array([1.], np.float32)}
        opt = ({'w': np.array([.2], np.float32)}, {'w': np.array([.3], np.float32)}, np.int32(4096))
        arrays = m.state_arrays(p, opt)
        self.assertEqual(set(arrays), {'p/w', 'm/w', 'v/w', 'step'})
        bad = {k: v.copy() for k, v in arrays.items()}; bad['m/w'][0] += .01
        with self.assertRaises(ValueError): m.compare_arrays(arrays, bad, 'Adam')

    def test_npz_roundtrip_and_exclusive_write(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'state.npz'
            arrays = {'m/w': np.ones(3, np.float32), 'step': np.array(4096, np.int32)}
            m.save_arrays(path, arrays); m.compare_arrays(arrays, m.load_arrays(path), 'roundtrip')
            with self.assertRaises(FileExistsError): m.save_arrays(path, arrays)
            out = Path(folder) / 'report.json'; m.write(out, {'status': 'fixture'})
            with self.assertRaises(FileExistsError): m.write(out, {})

    def test_all_actor_outputs_include_waiting_rows_and_log_probability(self):
        state = {'logp': -.5, 'feature': 1.}
        def actor(*args):
            return [(np.array([state['feature']], np.float32), np.array([True]), 0, state['logp'], .5),
                    (np.array([0.], np.float32), np.array([False]), -1, 0., .5)]
        capture = m.ActorCapture(actor)
        args = ({}, [{}, {}], [{}, {}], [1, 2], [0, 0], 8, {})
        capture(*args); state['feature'] = 2.; capture(*args); state['feature'] = 1.; state['logp'] = -.4; capture(*args)
        self.assertEqual(capture.calls[0]['rows'], 2)
        self.assertEqual(len({x['all_outputs_sha256'] for x in capture.calls}), 3)

    def test_warmup_checks_same_observation_directly_and_stops_mismatch(self):
        def enc(player, catalog, history): return np.array([player['x']], np.float32), np.array([True])
        def actor(p, players, histories, seeds, counters, capacity, catalog):
            return [(*enc(players[0], catalog, histories[0]), 0, -.1, .5)]
        capture = m.ActorCapture(actor, enc, enc); capture.differential = True
        args = ({}, [{'x': 1}], [{}], [1], [0], 8, {})
        capture(*args); self.assertEqual(capture.calls[0]['differential_rows'], 1)
        capture.candidate_encoder = lambda *args: (np.array([2.], np.float32), np.array([True]))
        with self.assertRaisesRegex(ValueError, 'Warmup'): capture(*args)
        self.assertEqual(len(capture.calls), 1)

    def test_row_links_include_rejected_attempts_and_bootstrap(self):
        def row(value, nxt, reward=0., terminal=False, bootstrap=0., trajectory=0):
            return dict(features=np.array([value], np.float32), mask=np.array([True]), action=0,
                old_logp=-.1, value=value, reward=reward, next_index=nxt, bootstrap=bootstrap,
                terminal=terminal, trajectory=trajectory)
        # First row can represent a rejected attempt: it must not be removed.
        collection = [([row(.2, 1), row(.4, -1, 1., True)], {}), ([row(.5, -1, bootstrap=.7)], {})]
        arrays = m.row_arrays(collection)
        self.assertEqual(arrays['next_index'].tolist(), [1, -1, -1])
        self.assertEqual(arrays['trajectory'].tolist(), [0, 0, 2])
        reconstructed = m.reconstructed_batch(arrays)
        self.assertEqual(len(reconstructed['actions']), 3)
        self.assertAlmostEqual(float(reconstructed['returns'][0]), .97, places=6)
        self.assertAlmostEqual(float(reconstructed['returns'][2]), .7, places=6)
        corrupted = {k: v.copy() for k, v in arrays.items()}; corrupted['next_index'][0] = 2
        with self.assertRaisesRegex(ValueError, 'Cross-player'): m.reconstructed_batch(corrupted)


class GateTests(unittest.TestCase):
    def test_both_time_pairs_must_pass_not_average(self):
        self.assertTrue(m.retention(cells(), gate())['retained'])
        self.assertFalse(m.retention(cells((10., 5., 9.5, 10.)), gate())['retained'])
        self.assertEqual([(p['reference_cell'], p['optimized_cell']) for p in m.retention(cells(), gate())['pairs']], [(0, 1), (3, 2)])

    def test_memory_rejection_requires_both_thresholds(self):
        self.assertTrue(m.retention(cells(memory=(100., 150., 150., 100.)), gate())['retained'])
        self.assertTrue(m.retention(cells(memory=(1000., 1090., 1090., 1000.)), gate())['retained'])
        self.assertFalse(m.retention(cells(memory=(1000., 1150., 1000., 1000.)), gate())['retained'])

    def test_missing_memory_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'positive memory'):
            m.retention(cells(memory=(0., 10., 10., 10.)), gate())


if __name__ == '__main__': unittest.main()
