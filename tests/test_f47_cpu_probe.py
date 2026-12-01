"""F47 fake-only qualification: no simulator, inference, or learner updates."""
import copy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('f47_probe', ROOT / 'scripts/prime-cpu-probe.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def authorization(plan_sha='a' * 64, remaining=60):
    return {'user_approved': True, 'purpose': m.PURPOSE, 'plan_sha256': plan_sha,
            'deadline_utc': datetime.fromtimestamp(time.time() + remaining, timezone.utc).isoformat()}


def row(value=.2):
    return dict(features=np.array([value], np.float32), mask=np.array([True]), action=0,
        old_logp=np.float32(-.1), value=np.float32(value), reward=np.float32(1.), next_index=-1,
        bootstrap=np.float32(0.), terminal=True, trajectory=0)


class FakeProcess:
    pid = 99999999
    def poll(self): return 0


class FakeWorker:
    process = FakeProcess()
    cleanup_result = {'ok': True, 'errors': [], 'returncode': 0}


class FakePool:
    all_pools = []
    fail_at_collection = None
    collections = 0
    vary_capacity = False
    def __init__(self, evidence, workers, catalog, frozen):
        self.workers = [FakeWorker() for _ in range(workers)]
        self.closed = False
        self.all_pools.append(self)
    def close(self): self.closed = True
    def collect(self, parameters, specs):
        FakePool.collections += 1
        if FakePool.collections == FakePool.fail_at_collection:
            raise RuntimeError('fixture collection failure')
        answer = []
        for spec in specs:
            value = .4 if self.vary_capacity and len(self.workers) == 8 else .2
            rows = [row(value) for _ in range(32)] if spec['split'] == 'train' else []
            game = {**spec, 'provenance': {'fixture': True}, 'outcome': {'kind': 'terminal'},
                'trace': [['p1', 1, 0] for _ in range(32)], 'decisions': 32,
                'accepted_decisions': 32, 'accepted_controlled_decisions': len(rows),
                'unavailable_choices': 0, 'eligible_learner_rows': len(rows), 'rejected_attempts': []}
            answer.append((rows, game))
        return answer, {'collection_seconds': .01}


class FakeMemory:
    def __init__(self, workers): pass
    def start(self): return self
    def finish(self):
        return {'samples': [{'rss_kib': {'99999999': 1024}}], 'errors': [],
                'parent_sampled_peak_mib': 1., 'workers_summed_sampled_peak_mib': 1.}


def fake_save(folder, parameters, optimizer, metadata):
    folder.mkdir()
    arrays = {p + '__' + k: v for p, values in [('p', parameters), ('m', optimizer[0]), ('v', optimizer[1])]
              for k, v in values.items()}
    arrays['metadata'] = np.frombuffer(m.canonical({**metadata, 'optimizer_step': int(optimizer[2])}), np.uint8)
    m.save_arrays(folder / 'checkpoint.npz', arrays)
    m.write(folder / 'latest.json', {'file': 'checkpoint.npz', 'sha256': m.sha(folder / 'checkpoint.npz')})


def fake_load(folder, expected):
    raw = m.load_arrays(folder / 'checkpoint.npz')
    meta = json.loads(raw['metadata'].tobytes())
    groups = [{k.split('__', 1)[1]: v for k, v in raw.items() if k.startswith(prefix + '__')}
              for prefix in ('p', 'm', 'v')]
    return groups[0], (groups[1], groups[2], np.int32(meta['optimizer_step'])), meta


def fake_optimize(parameters, optimizer, batch, seed):
    groups = [{k: v + np.float32(.01) for k, v in group.items()}
              for group in (parameters, optimizer[0], optimizer[1])]
    return groups[0], (groups[1], groups[2], np.int32(4104)), [{'loss': .1}] * 8


class PlanTests(unittest.TestCase):
    def test_prepare_has_no_approval_and_fixed_dynamic_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'prepared'
            result = m.prepare(out)
            p = m.read(out / 'plan.json')
            self.assertEqual(result['status'], 'prepared-not-authorized')
            self.assertEqual(p['order_workers'], [4, 8, 8, 4])
            self.assertEqual(p['expected_counts']['physical_games'], 352)
            self.assertEqual(p['expected_counts']['disposable_optimizer_steps'], 40)
            self.assertEqual(p['expected_counts']['measured_selected_rows'], 4096)
            self.assertNotIn('deadline_utc', p)
            with self.assertRaisesRegex(ValueError, 'overwrite'): m.prepare(out)
            p['order_workers'][0] = 8
            with self.assertRaisesRegex(ValueError, 'plan drift'): m.validate_plan(p)

    def test_dependency_list_never_contains_rejected_encoder(self):
        deps = m.dependency_paths()
        self.assertTrue(deps)
        self.assertFalse(any('pokemon_fast_encoder' in p or 'profile-fast-encoder' in p for p in deps))

    def test_approval_must_bind_plan_purpose_explicit_boolean_and_utc(self):
        plan = {'execution_cap_seconds': 600}
        auth = authorization()
        self.assertLessEqual(m.authorized_stop(plan, 'a' * 64, auth) - time.time(), 60)
        for field, wrong in [('user_approved', 1), ('purpose', 'train'), ('plan_sha256', 'b' * 64),
                             ('deadline_utc', '2030-01-01T00:00:00'), ('deadline_utc', '2020-01-01T00:00:00Z')]:
            bad = {**auth, field: wrong}
            with self.assertRaises(ValueError): m.authorized_stop(plan, 'a' * 64, bad)

    def test_runtime_cap_cannot_be_extended_by_longer_resource_deadline(self):
        auth = authorization(remaining=7200)
        before = time.time()
        self.assertEqual(m.authorized_stop({'execution_cap_seconds': 600}, 'a' * 64, auth, before), before + 600)

    def test_relative_paths_and_escaping_inventory_rejected(self):
        with self.assertRaises(ValueError): m.absolute('relative/path')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): m.verify_inventory(Path(tmp), {'../escape': 'a'}, exact=False)

    def test_inventory_detects_changed_bytes_and_added_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); m.write(folder / 'x.json', {'x': 1})
            inv = m.file_inventory(folder); m.verify_inventory(folder, inv)
            m.write(folder / 'extra.json', {})
            with self.assertRaisesRegex(ValueError, 'inventory'): m.verify_inventory(folder, inv)
            (folder / 'extra.json').unlink(); (folder / 'x.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Hash'): m.verify_inventory(folder, inv)


class EvidenceTests(unittest.TestCase):
    def test_exact_dtype_shape_signed_zero_and_moments(self):
        a = {'x': np.array([0., 1.], np.float32)}
        for b in ({'x': a['x'].astype(np.float64)}, {'x': a['x'].reshape(1, 2)},
                  {'x': np.array([-0., 1.], np.float32)}):
            with self.assertRaises(ValueError): m.compare_arrays(a, b, 'fixture')
        state = m.state_arrays({'w': np.array([1.])}, ({'w': np.array([2.])}, {'w': np.array([3.])}, np.int32(4096)))
        self.assertEqual(set(state), {'p/w', 'm/w', 'v/w', 'step'})

    def test_cross_capacity_difference_report_is_descriptive(self):
        a = {'x': np.array([1.], np.float32)}; b = {'x': np.array([1.25], np.float32)}
        result = m.array_differences(a, b)['x']
        self.assertFalse(result['bit_equal']); self.assertEqual(result['max_abs_difference'], .25)

    def test_terminal_and_cutoff_gae_links(self):
        rows = [row(.2), row(.4)]
        rows[0].update(next_index=1, terminal=False, reward=np.float32(0.))
        arrays = m.row_arrays([(rows, {})])
        batch = m.reconstruct_batch(arrays)
        self.assertAlmostEqual(float(batch['returns'][0]), .97, places=6)
        arrays['trajectory'][1] = 9
        with self.assertRaisesRegex(ValueError, 'Cross-player'): m.reconstruct_batch(arrays)

    def test_exclusive_array_and_report_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'x.npz'; m.save_arrays(p, {'x': np.ones(2)})
            with self.assertRaises(FileExistsError): m.save_arrays(p, {'x': np.ones(2)})
            q = Path(tmp) / 'x.json'; m.write(q, {})
            with self.assertRaises(FileExistsError): m.write(q, {})


class FakeLifecycleTests(unittest.TestCase):
    def setUp(self):
        FakePool.all_pools = []; FakePool.collections = 0; FakePool.fail_at_collection = None
        FakePool.vary_capacity = False

    def fake_context(self):
        from contextlib import ExitStack
        stack = ExitStack()
        parameters = {'w': np.array([1.], np.float32)}
        optimizer = ({'w': np.array([.2], np.float32)}, {'w': np.array([.3], np.float32)}, np.int32(4096))
        identity = {'f34_metadata': {'optimizer_step': 4096}}
        for target, value in [('pokemon_teacher_assisted.collector.Pool', FakePool),
            ('pokemon_full_train.storage.runtime', lambda: {'backend': 'cpu', 'x64': False}),
            ('pokemon_online_continuation.common.load_initial', lambda seed: (parameters, optimizer, {}, {}, identity)),
            ('pokemon_structured_policy.checkpoint.save', fake_save),
            ('pokemon_structured_policy.checkpoint.load', fake_load),
            ('pokemon_structured_policy.learning.optimize_batch', fake_optimize)]:
            stack.enter_context(patch(target, value))
        stack.enter_context(patch.object(m, 'build_manifest', lambda: {'fixture': True}))
        stack.enter_context(patch.object(m.old, 'Memory', FakeMemory))
        return stack

    def test_end_to_end_fake_accounting_checkpoint_recovery_and_check(self):
        with tempfile.TemporaryDirectory() as tmp, self.fake_context():
            base = Path(tmp); out = base / 'probe'; m.prepare(out)
            auth = base / 'authorization.json'; m.write(auth, authorization(m.sha(out / 'plan.json')))
            result = m.run(out, auth)
            self.assertEqual(result['counts'], {'physical_games': 352, 'measured_selected_rows': 4096, 'disposable_optimizer_steps': 40})
            self.assertTrue(all(p.closed for p in FakePool.all_pools))
            checked = m.check(out, base / 'postcheck.json')
            self.assertEqual(checked['checkpoint_roundtrips'], 4)
            self.assertEqual(checked['original_next_update_recoveries'], 1)
            self.assertTrue(checked['same_capacity_repeats_exact'])
            with self.assertRaises(FileExistsError): m.run(out, auth)

    def test_failure_preserves_evidence_and_closes_pool_without_restart(self):
        with tempfile.TemporaryDirectory() as tmp, self.fake_context():
            base = Path(tmp); out = base / 'probe'; m.prepare(out)
            auth = base / 'authorization.json'; m.write(auth, authorization(m.sha(out / 'plan.json')))
            FakePool.fail_at_collection = 2
            with self.assertRaisesRegex(RuntimeError, 'fixture collection'): m.run(out, auth)
            self.assertTrue(all(p.closed for p in FakePool.all_pools))
            failure = m.read(out / 'run/failure.json')
            self.assertEqual(failure['status'], 'failed')
            self.assertEqual(len(failure['completed_games']), 4)
            self.assertTrue((out / 'run/cell-0-workers-4/cleanup.json').is_file())

    def test_unapproved_run_creates_no_run_directory_or_pool(self):
        with tempfile.TemporaryDirectory() as tmp, self.fake_context():
            base = Path(tmp); out = base / 'probe'; m.prepare(out)
            auth = base / 'authorization.json'; m.write(auth, {**authorization(m.sha(out / 'plan.json')), 'user_approved': False})
            with self.assertRaisesRegex(ValueError, 'approval'): m.run(out, auth)
            self.assertFalse((out / 'run').exists()); self.assertFalse(FakePool.all_pools)

    def test_cross_capacity_numeric_differences_are_retained_without_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp, self.fake_context():
            base = Path(tmp); out = base / 'probe'; m.prepare(out)
            auth = base / 'authorization.json'; m.write(auth, authorization(m.sha(out / 'plan.json')))
            FakePool.vary_capacity = True
            self.assertEqual(m.run(out, auth)['status'], 'passed')
            checked = m.check(out, base / 'postcheck.json')
            self.assertFalse(checked['across_capacity']['batch']['features']['bit_equal'])
            self.assertTrue(checked['same_capacity_repeats_exact'])

    def test_postcheck_reconstructs_selected_arrays_instead_of_trusting_report(self):
        with tempfile.TemporaryDirectory() as tmp, self.fake_context():
            base = Path(tmp); out = base / 'probe'; m.prepare(out)
            auth = base / 'authorization.json'; m.write(auth, authorization(m.sha(out / 'plan.json')))
            m.run(out, auth)
            path = out / 'run/cell-0-workers-4/batch.npz'
            arrays = m.load_arrays(path); arrays['advantages'][0] += 1
            path.unlink(); m.save_arrays(path, arrays)
            # Rebind the outer inventory to exercise independent semantic checks.
            (out / 'output-hashes.json').write_text(json.dumps(m.file_inventory(out / 'run')))
            with self.assertRaisesRegex(ValueError, 'Saved selected GAE'):
                m.check(out, base / 'postcheck.json')


if __name__ == '__main__':
    unittest.main()
