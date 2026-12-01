"""Pure F45 contract, interval, journal and failure fixtures; no models or games."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pokemon_metamon_forms import results as r
from pokemon_metamon_forms import check as c
from pokemon_metamon_forms import screen as s
from pokemon_metamon_forms import workflow as w
from pokemon_metamon_forms.control_screen import instrument

PLAN = s.ROOT / 'artifacts/reviews/f45-screen-preparation/science-plan.json'


def records(seed=None, winner=True, cutoff=False):
    answer = []
    for episode, swap in r.EXPECTED:
        spec = r.fixed_spec(episode, swap)
        if seed is not None:
            spec['actor_seed'] = s.derived_seed('f45-control-actor-v1', seed, 45261109)
        side = spec['learner_side']
        winning_side = side if winner else ('p1' if side == 'p2' else 'p2')
        name = None if cutoff else 'Full ' + winning_side
        rewards = {seat: float(seat == winning_side) if not cutoff else 0 for seat in ('p1', 'p2')}
        provenance = {'reference_commit': s.SHOWDOWN_PIN, 'episode_id': f'{episode}-{swap}',
            'split': 'development', 'swap': swap, 'seed': [1, 2, 3, episode],
            'scenario': {'run_seed': 45261109, 'episode_index': episode, 'swap': swap},
            'teams': [{'partition': 'development', 'team_key': f'{episode}-{seat}', 'seed': episode + seat}
                      for seat in (1, 2)]}
        game = {'outcome': {'kind': 'administrative_cutoff' if cutoff else 'terminal',
            'winner': name, 'rewards': rewards}, 'provenance': provenance,
            'decisions': 6, 'accepted_decisions': 6}
        record = {'spec': spec, 'terminal': not cutoff, 'cutoff': cutoff,
            'winner': name, 'learner_score': None if cutoff else rewards[side], 'elapsed_seconds': .2}
        if seed is None:
            record.update(game)
            record.update(policy=r.CANDIDATE_LABELS[0], candidate_decisions=3,
                worker_cleanup_ok=True, rejections=0, native_timesteps=3,
                actor_seed=s.derived_seed('f45-native-actor-v1', 45261109, episode, swap), inference_seconds=.01)
        else:
            game.update({k: spec[k] for k in ('episode', 'swap', 'learner_side', 'split', 'opponent')})
            game.update(accepted_controlled_decisions=3, unavailable_choices=0, rejected_attempts=[])
            record.update(policy=f'F41-control-{seed}-stochastic', game=game)
        answer.append(record)
    return answer


def statistics(candidate, controls):
    indices = np.random.default_rng(r.BOOTSTRAP_SEED).integers(0, 32, (20000, 32))
    ci = r.index_records(candidate)
    summaries = {str(seed): r.summarize(r.index_records(values, seed), seed) for seed, values in controls.items()}
    contrasts = [{'control_seed': seed, **r.paired_contrast(ci, r.index_records(controls[seed], seed), indices)}
                 for seed in r.CONTROL_SEEDS]
    return {'contrasts': contrasts, 'selection_gate': r.selection_gate(contrasts, r.summarize(ci), summaries)}


class F45ScreenTests(unittest.TestCase):
    def test_fixed_contract_no_seed_budget_or_gate_edits(self):
        plan = json.loads(PLAN.read_text())
        self.assertEqual(len(s.specs(plan)), 64)
        self.assertEqual(len(s.specs(plan, engineering=True)), 8)
        self.assertEqual(s.specs(plan)[0]['seed'], 45261109)
        for section, key, value in ((None, 'schedule_seed', 44261108), (None, 'pairs', 31),
                ('statistics', 'resamples', 1000), ('selection_gate', 'minimum_lower_point_gain', .05),
                ('replays', 'episodes', [0, 1, 2, 3])):
            changed = copy.deepcopy(plan)
            (changed if section is None else changed[section])[key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                s.validate_plan(changed)

    def test_science_budget_cannot_be_overridden(self):
        plan = json.loads(PLAN.read_text())
        for pairs in (1, 4, 32):
            with self.assertRaises(ValueError): s.specs(plan, pairs=pairs)
        for pairs in (0, 5, True):
            with self.assertRaises(ValueError): s.specs(plan, engineering=True, pairs=pairs)

    def test_deadline_is_absolute_finite_and_no_implicit_extension(self):
        for value in (True, float('nan'), float('inf'), None):
            with self.assertRaises(ValueError): s.remaining(value)
        with patch.object(s.time, 'time', return_value=100):
            self.assertEqual(s.remaining(120), 20)
            with self.assertRaises(TimeoutError): s.remaining(100)

    def test_cutoff_retains_unknown_interval(self):
        row = records(cutoff=True)[0]
        self.assertEqual(r.game_bounds(row), (0., 1., 'cutoff'))
        row['learner_score'] = 0
        with self.assertRaises(ValueError): r.game_bounds(row)

    def test_complete_three_control_gate_passes_only_all(self):
        candidate = records()
        controls = {seed: records(seed, winner=False) for seed in r.CONTROL_SEEDS}
        result = statistics(candidate, controls)
        self.assertTrue(result['selection_gate']['passed'])
        c.independent_statistics(candidate, controls, result)
        controls[9311] = records(9311)
        result = statistics(candidate, controls)
        self.assertFalse(result['selection_gate']['passed'])
        self.assertEqual([x['passed'] for x in result['selection_gate']['per_control']], [True, True, False])

    def test_independent_bootstrap_catches_tampered_interval(self):
        candidate = records()
        losses = records(winner=False)
        candidate[:32] = losses[:32]
        controls = {seed: records(seed, winner=False) for seed in r.CONTROL_SEEDS}
        result = statistics(candidate, controls)
        c.independent_statistics(candidate, controls, result)
        result['contrasts'][0]['bonferroni_percentile_interval'][0] += .01
        with self.assertRaisesRegex(ValueError, 'bootstrap'): c.independent_statistics(candidate, controls, result)

    def test_all_cutoffs_cannot_pass_selection(self):
        result = statistics(records(cutoff=True), {seed: records(seed, cutoff=True) for seed in r.CONTROL_SEEDS})
        self.assertFalse(result['selection_gate']['passed'])
        self.assertEqual(result['contrasts'][0]['gain_bounds'], [-1., 1.])

    def test_incomplete_or_relabelled_policy_records_fail(self):
        with self.assertRaises(ValueError): r.index_records(records()[:-1])
        changed = records(); changed[-1] = copy.deepcopy(changed[0])
        with self.assertRaises(ValueError): r.index_records(changed)
        changed = records(); changed[0]['actor_seed'] = 1
        with self.assertRaises(ValueError): r.index_records(changed)

    def test_recorded_action_blocks_are_complete_and_not_redrawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'journal.jsonl'
            entries = [{'kind': 'command', 'op': 'start', 'run_seed': 1},
                {'kind': 'response', 'op': 'start', 'data': {'outcome': None}},
                {'kind': 'native-choice', 'decision': {'native_action': 2}},
                {'kind': 'command', 'op': 'step', 'actions': {'p1': 7}},
                {'kind': 'response', 'op': 'step', 'data': {'outcome': {'kind': 'terminal'}}},
                {'kind': 'command', 'op': 'close'},
                {'kind': 'response', 'op': 'close', 'data': {'closed': True}}]
            path.write_text(''.join(json.dumps(x) + '\n' for x in entries))
            blocks = c.journal_blocks(path)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0][1]['command']['actions'], {'p1': 7})
            path.write_text(''.join(json.dumps(x) + '\n' for x in entries[:4]))
            with self.assertRaisesRegex(ValueError, 'Incomplete'): c.journal_blocks(path)

    def test_inherited_manifest_group_and_live_hash_are_checked(self):
        parent = s.ROOT / 'artifacts/reviews/f45-screen-preparation'
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root = Path(tmp); source = root / 'bound.txt'; source.write_text('original')
            relative = lambda p: str(p.relative_to(s.ROOT))
            inherited = root / 'prior.json'
            inherited.write_text(json.dumps({'some_group': {relative(source): s.digest(source)}}))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'status': 'passed', 'source_files': {relative(inherited): s.digest(inherited)},
                'source_manifest_references': [{'path': relative(inherited), 'sha256': s.digest(inherited),
                    'groups': ['some_group']}]}))
            self.assertEqual(w.verify_sources(manifest)[1], 2)
            source.write_text('drift')
            with self.assertRaisesRegex(ValueError, 'Inherited source'): w.verify_sources(manifest)

    def test_control_rejection_stops_without_retry(self):
        class Worker:
            calls = 0
            def request(self, op, **payload):
                self.calls += 1
                return {'submitted': [{'side': 'p1', 'action': 3, 'accepted': False}]}
        worker = Worker()
        pool = type('Pool', (), {'workers': [worker]})()
        with tempfile.TemporaryDirectory() as tmp:
            with patch('pokemon_metamon_forms.control_screen.remaining', return_value=10):
                _, logs = instrument(pool, Path(tmp), 100)
                try:
                    with self.assertRaisesRegex(RuntimeError, 'rejected'):
                        worker.request('step', actions={'p1': 3}, request_ids={'p1': 1})
                    self.assertEqual(worker.calls, 1)
                finally:
                    for log in logs: log.close()

    def test_inherited_frozen_archive_is_checked_when_present(self):
        parent = s.ROOT / 'artifacts/reviews/f45-screen-preparation'
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root = Path(tmp); source = root / 'bound.txt'; source.write_text('original')
            relative = lambda p: str(p.relative_to(s.ROOT))
            archived = root / 'archive' / relative(source)
            archived.parent.mkdir(parents=True); archived.write_bytes(source.read_bytes())
            inherited = root / 'prior.json'
            inherited.write_text(json.dumps({'source_files': {relative(source): s.digest(source)},
                'archive_root': relative(root / 'archive')}))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'status': 'passed', 'source_files': {relative(inherited): s.digest(inherited)},
                'source_manifest_references': [{'path': relative(inherited), 'sha256': s.digest(inherited)}]}))
            self.assertEqual(w.verify_sources(manifest)[1], 3)
            archived.write_text('drift')
            with self.assertRaisesRegex(ValueError, 'frozen source'): w.verify_sources(manifest)

    def test_partial_failure_reports_all_unstarted_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'candidate/game-000').mkdir(parents=True)
            (root / 'candidate/game-000/game.json').write_text(json.dumps(records()[0]))
            counts = w.partial_counts(root)
            self.assertEqual(counts['completed_games_by_policy'], {'candidate': 1, '7103': 0, '8209': 0, '9311': 0})
            self.assertEqual(counts['unstarted_or_incomplete_games_by_policy']['candidate'], 63)

    def test_failed_midchunk_preserves_physical_outcomes_and_pending_starts(self):
        def commands(episode, swap, result=None, pending=False):
            start = {'kind': 'command', 'op': 'start', 'run_seed': 45261109,
                'episode_index': episode, 'split': 'development', 'swap': swap}
            frame = {'provenance': {'split': 'development', 'scenario': {
                'run_seed': 45261109, 'episode_index': episode, 'swap': swap}}, 'outcome': None}
            rows = [start, {'kind': 'response', 'op': 'start', 'data': frame}]
            rows.append({'kind': 'command', 'op': 'cutoff' if result == 'administrative_cutoff' else 'step'})
            if not pending:
                rows.append({'kind': 'response', 'op': rows[-1]['op'],
                    'data': {**frame, 'outcome': {'kind': result}}})
            return rows
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); control = root / 'controls/7103'; control.mkdir(parents=True)
            events = commands(0, False, 'terminal') + commands(0, True, 'administrative_cutoff') + commands(1, False, pending=True)
            (control / 'worker-0-requests.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events))
            # A candidate terminal frame can also precede game.json persistence.
            (root / 'candidate/game-000').mkdir(parents=True)
            candidate = root / 'candidate/game-001'; candidate.mkdir()
            (candidate / 'journal.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in commands(0, True, 'terminal')))
            result = w.partial_counts(root)
            self.assertTrue(result['accounting_complete'])
            self.assertEqual(result['completed_games_by_policy'], {'candidate': 1, '7103': 2, '8209': 0, '9311': 0})
            self.assertEqual(result['persisted_game_summaries_by_policy']['7103'], 0)
            self.assertEqual(result['journal_completed_not_persisted_by_policy']['7103'], 2)
            self.assertEqual(result['started_games_by_policy']['7103'], 3)
            self.assertEqual(result['confirmed_started_games_by_policy']['7103'], 3)
            self.assertEqual(result['started_incomplete_games_by_policy']['7103'], 1)
            self.assertEqual(result['unstarted_games_by_policy']['7103'], 61)
            self.assertEqual(result['started_incomplete_coordinates_by_policy']['7103'], [{'episode': 1, 'swap': False}])
            self.assertEqual(result['allocated_candidate_folders_without_start_evidence'], 1)

    def test_stage_launch_agreement_cannot_substitute_for_admission(self):
        plan_hash, schedule_hash = 'a' * 64, 'b' * 64
        candidate = {'plan_sha256': plan_hash, 'schedule_admission_sha256': schedule_hash,
            'engineering': False, 'engineering_schedule_admission_bypass': False}
        control = candidate | {'workers': 8}
        c.validate_stage_admission(candidate, control, plan_hash, schedule_hash)
        for key, value in (('plan_sha256', 'c' * 64), ('schedule_admission_sha256', 'd' * 64),
                ('engineering', True), ('engineering_schedule_admission_bypass', True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate_stage_admission(candidate | {key: value}, control | {key: value}, plan_hash, schedule_hash)
        with self.assertRaisesRegex(ValueError, 'worker count'):
            c.validate_stage_admission(candidate, control | {'workers': 4}, plan_hash, schedule_hash)

    def test_malformed_outcome_preserves_failure_accounting_with_unknown_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root / 'controls/7103'; folder.mkdir(parents=True)
            start = {'kind': 'command', 'op': 'start', 'run_seed': 45261109,
                'episode_index': 0, 'swap': False, 'split': 'development'}
            response = {'kind': 'response', 'op': 'start', 'data': {
                'provenance': {'split': 'development', 'scenario': {
                    'run_seed': 45261109, 'episode_index': 0, 'swap': False}}, 'outcome': []}}
            (folder / 'worker-0-requests.jsonl').write_text(json.dumps(start) + '\n' + json.dumps(response) + '\n')
            result = w.partial_counts(root)
            self.assertFalse(result['accounting_complete'])
            self.assertEqual(result['completed_games_by_policy']['7103'], 0)
            self.assertEqual(result['started_games_by_policy']['7103'], 1)
            self.assertIsNone(result['unstarted_games_by_policy']['7103'])
            self.assertEqual(result['unstarted_games_by_policy']['8209'], 64)
            self.assertEqual(result['accounting_errors'][0]['error'], 'Unknown outcome kind')

    def test_exclusive_output_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            s.exclusive(path, {'status': 'first'})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError): s.exclusive(path, {'status': 'second'})
            self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
