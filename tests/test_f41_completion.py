"""Small synthetic completion records; no games, JAX or scientific workflow."""
import copy
import importlib.util
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('f41_completion', ROOT / 'scripts/check-teacher-revival.py')
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def value(games):
    return {'games': games, 'terminals': games, 'cutoffs': 0, 'decisions': games * 2,
        'learner_wins': games // 2, 'learner_losses': games // 2, 'true_ties': games % 2,
        'terminal_game_mean_value_mse': .25, 'game_mean_predicted_value': .5}


def fixture():
    plan = json.loads((ROOT / 'contracts/teacher-revival-v1/plan.json').read_text())
    stages = [{'schema_version': 'f41-stage-v1', 'command': checker.expected_commands()[s], 'stage': s, 'pid': i + 100, 'exit_code': 0, 'deadline_timeout': False,
               'cleanup_status': 'passed', 'leaked_after_success': False, 'wait_error': None,
               'started_utc': f'2026-10-29T18:{10 + i * 2:02d}:00Z',
               'ended_utc': f'2026-10-29T18:{11 + i * 2:02d}:00Z'}
              for i, s in enumerate(checker.STAGES)]
    cleanups = {r['stage']: {'status': 'passed', 'root_pid': r['pid'], 'returncode': 0,
        'stage_was_running': False, 'remaining_pids': [], 'errors': [], 'identity_changed_skipped': [],
        'live_descendants_at_cleanup': [], 'initial_live_pids': [], 'signals': [],
        'unresolved_unknown_pids': [], 'reused_pids': [], 'handle_signals': [], 'unknown_overflow': 0, 'table_error': None} for r in stages}
    receipt = {'schema_version': 'f41-teacher-revival-receipt-v1', 'status': 'completed', 'input_hash': 'a' * 64, 'stages': stages, 'completed_utc': '2026-10-29T18:25:00Z'}
    manifest = {'schema_version': 'f41-inputs-v1', 'plan': plan}
    counts = {k: v for k, v in checker.COUNTS.items() if k not in
        ('external_evaluation_games', 'all_evaluation_games', 'teacher_train_games', 'teacher_probe_games')}
    counts['training_games'] = 144
    summary = {'status': 'passed', 'input_hash': receipt['input_hash'], 'counts': counts,
        'external_counts': {'games': 0},
        'extra_demonstration_presentations': 1572864, 'verification': dict(checker.VERIFICATION),
        'teacher_roles': {role: {'games': n, 'accepted_labels': n * 2, 'terminal_games': n, 'cutoff_games': 0}
            for role, n in [('train', 384), ('probe', 96)]},
        'contrasts': 36, 'all_seed_primary_passed': False,
        'teacher_adaptation_assessed': False, 'seeds': {}}
    for seed in checker.SEEDS:
        endpoints = {e: {o: value(n) for o, n in checker.GAMES.items()} for e in checker.ENDPOINTS}
        accounting = {a: {'counts': dict(checker.ARM_COUNTS), 'training': value(24),
            'streams': {s: {'selected_rows': n, 'collected_rows': n + 8, 'excluded_rows': 8, 'games': 8}
                for s, n in checker.STREAM_ROWS.items()}} for a in checker.ARMS}
        contrasts = {}
        for opponent, games in checker.GAMES.items():
            contrasts[opponent] = {}
            for name, (before, after) in checker.CONTRASTS.items():
                family = 'three primary baseline contrasts' if name == 'assisted_vs_control' and opponent == 'baseline-v1' else '33 diagnostic contrasts'
                contrasts[opponent][name] = {'before_endpoint': before, 'after_endpoint': after,
                    'initial': copy.deepcopy(endpoints[before][opponent]),
                    'final': copy.deepcopy(endpoints[after][opponent]), 'pairs': games // 2,
                    'multiplicity_family': family, 'cutoff_aware_point_interval': [0., 0.],
                    'approximate_familywise_bootstrap_interval': [0., 0.],
                    'bounded_hoeffding_interval': [-1., 1.], 'bootstrap_resamples': plan['statistics']['resamples'],
                    'gate': 'inconclusive'}
        gate = {'checks': {'practical_gain': False, 'adjusted_lower_positive': False,
                          'both_final_cutoffs_admitted': True}, 'passed': False}
        summary['seeds'][seed] = {'endpoints': endpoints, 'accounting': accounting,
            'analysis': {'contrasts': contrasts, 'primary_gate': copy.deepcopy(gate),
                         'teacher_adaptation_gate': {'assessed': False}}}
    completion = {'status': 'passed', 'input_hash': receipt['input_hash'], 'completed_utc': '2026-10-29T18:25:01Z'}
    workflow_exit = {**completion, 'exit_code': 0}
    return receipt, manifest, summary, completion, workflow_exit, {r['stage']: copy.deepcopy(r) for r in stages}, cleanups


class CompletionTests(unittest.TestCase):
    def test_complete_comparison_with_failed_learning_gates_is_valid(self):
        data = fixture()
        checker.validate_completion(*data)
        self.assertEqual(data[1]['plan']['expected_counts'], checker.COUNTS)
        self.assertEqual(sum(checker.GAMES.values()) * 9, 6912)

    def test_every_fixed_training_counter_is_enforced(self):
        for key in ('cohorts', 'optimizer_steps', 'selected_rows', 'row_presentations',
                    'demonstration_presentations', 'evaluation_games', 'checkpoint_comparisons',
                    'original_next_update_recoveries', 'training_games'):
            with self.subTest(key=key):
                data = fixture()
                data[2]['counts'][key] -= 1
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_missing_seed_arm_endpoint_opponent_and_contrast_are_rejected(self):
        paths = [('seeds', '7103'), ('seeds', '7103', 'accounting', 'control'),
            ('seeds', '7103', 'endpoints', 'assisted'),
            ('seeds', '7103', 'endpoints', 'initial', 'random'),
            ('seeds', '7103', 'analysis', 'contrasts', 'baseline-v1', 'assisted_vs_control')]
        for path in paths:
            with self.subTest(path=path):
                data = fixture()
                current = data[2]
                for key in path[:-1]:
                    current = current[key]
                del current[path[-1]]
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_all_required_stage_exits_must_succeed_in_order(self):
        for mutation in ('missing', 'duplicate', 'reorder', 'timeout', 'nonzero', 'unlinked', 'missing_exit'):
            with self.subTest(mutation=mutation):
                data = fixture()
                stage = data[0]['stages'][0]
                if mutation == 'missing':
                    data[0]['stages'].pop()
                elif mutation == 'duplicate':
                    data[0]['stages'][1] = copy.deepcopy(stage)
                elif mutation == 'reorder':
                    data[0]['stages'].reverse()
                elif mutation == 'timeout':
                    stage['deadline_timeout'] = data[5][stage['stage']]['deadline_timeout'] = True
                elif mutation == 'nonzero':
                    stage['exit_code'] = data[5][stage['stage']]['exit_code'] = 1
                elif mutation == 'unlinked':
                    data[5][stage['stage']]['extra'] = True
                else:
                    del data[5][stage['stage']]
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_teacher_external_and_every_verifier_count_are_enforced(self):
        for role in ('train', 'probe'):
            data = fixture()
            data[2]['teacher_roles'][role]['games'] -= 1
            with self.assertRaises(ValueError):
                checker.validate_completion(*data)
        for key in checker.VERIFICATION:
            with self.subTest(key=key):
                data = fixture()
                data[2]['verification'][key] -= 1
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)
        data = fixture()
        data[2]['external_counts']['games'] = 1150
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)

    def test_cleanup_cannot_claim_pass_with_leaks_errors_skips_or_wrong_stage(self):
        mutations = {'status': 'failed', 'root_pid': 9999, 'returncode': 1, 'stage_was_running': True,
            'remaining_pids': [42], 'errors': ['failed'], 'identity_changed_skipped': [42],
            'live_descendants_at_cleanup': [42], 'initial_live_pids': [42], 'signals': [{'pid': 42}]}
        for key, bad in mutations.items():
            with self.subTest(key=key):
                data = fixture()
                data[6]['training'][key] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)
        data = fixture()
        del data[6]['training']
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)

    def test_stage_failure_flags_cannot_be_hidden_by_passed_cleanup(self):
        for key, bad in [('cleanup_status', 'failed'), ('leaked_after_success', True), ('wait_error', 'interrupted')]:
            with self.subTest(key=key):
                data = fixture()
                data[0]['stages'][0][key] = bad
                data[5]['fixed-schedules'][key] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_pair_counts_directions_and_multiplicity_families_are_enforced(self):
        for key, bad in [('pairs', 255), ('before_endpoint', 'initial'),
                         ('multiplicity_family', '33 diagnostic contrasts')]:
            with self.subTest(key=key):
                data = fixture()
                data[2]['seeds']['7103']['analysis']['contrasts']['baseline-v1']['assisted_vs_control'][key] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_stream_and_endpoint_accounting_cannot_hide_a_missing_cell(self):
        data = fixture()
        data[2]['seeds']['7103']['accounting']['assisted']['streams']['tactical']['selected_rows'] -= 1
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)
        data = fixture()
        data[2]['seeds']['7103']['endpoints']['initial']['baseline-v1']['games'] -= 1
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)

    def test_terminal_and_cutoff_accounting_and_value_scope_are_enforced(self):
        for field, bad in [('terminals', 511), ('learner_wins', 0),
                           ('terminal_game_mean_value_mse', None), ('game_mean_predicted_value', float('nan'))]:
            with self.subTest(field=field):
                data = fixture()
                data[2]['seeds']['7103']['endpoints']['initial']['baseline-v1'][field] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_completion_linkage_and_claimed_gate_cannot_be_rewritten(self):
        for mutation in ('input', 'exit', 'gate', 'all_seed', 'budget'):
            with self.subTest(mutation=mutation):
                data = fixture()
                if mutation == 'input':
                    data[3]['input_hash'] = 'wrong'
                elif mutation == 'exit':
                    data[4]['exit_code'] = 1
                elif mutation == 'gate':
                    data[2]['seeds']['7103']['analysis']['primary_gate']['passed'] = True
                elif mutation == 'all_seed':
                    data[2]['all_seed_primary_passed'] = True
                else:
                    data[1]['plan']['expected_counts']['cohorts'] -= 1
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)


def owner_fixture():
    plan = fixture()[1]['plan']
    start = checker.utc_timestamp('2026-10-29T18:00:00Z', 'fixture')
    claim = {'schema_version': 'f41-launcher-claim-v1', 'pid': 100, 'started_unix': start}
    launch = {'schema_version': 'f41-driver-launch-v1', 'launcher_pid': 100, 'driver_pid': 101,
              'started_unix': start, 'command': [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/run-teacher-revival.py')]}
    workflow = {'schema_version': 'f41-workflow-claim-v1', 'pid': 101, 'parent_pid': 100,
                'started_utc': '2026-10-29T18:00:01Z'}
    cleanup = copy.deepcopy(fixture()[6]['teacher-acquisition'])
    cleanup['root_pid'] = 101
    driver = {'schema_version': 'f41-driver-exit-v1', 'exit_code': 0, 'error': None,
              'ended_unix': start + 1600, 'elapsed_seconds': 1600, 'cleanup': cleanup}
    return launch, workflow, claim, driver, plan


class IntegrityTests(unittest.TestCase):
    def test_live_and_archived_source_mutations_are_rejected(self):
        for mutation in ('live', 'archive', 'admission'):
            with self.subTest(mutation=mutation), TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'source.py').write_text('original')
                archive = root / 'admission/source'
                archive.mkdir(parents=True)
                (archive / 'source.py').write_text('original')
                files = {'source.py': checker.sha(root / 'source.py')}
                with patch.object(checker, 'ROOT', root):
                    checker.verify_hash_inventory(files, archive=archive, admitted=files)
                    admitted = dict(files)
                    if mutation == 'live':
                        (root / 'source.py').write_text('changed')
                    elif mutation == 'archive':
                        (archive / 'source.py').write_text('changed')
                    else:
                        admitted['source.py'] = 'f' * 64
                    with self.assertRaises(ValueError):
                        checker.verify_hash_inventory(files, archive=archive, admitted=admitted)

    def test_evidence_inventory_rejects_mutated_missing_and_extra_files(self):
        for mutation in ('mutated', 'missing', 'extra', 'failure', 'symlink'):
            with self.subTest(mutation=mutation), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for rel in checker.OUTPUT_PATHS.values():
                    folder = root / rel
                    folder.mkdir(parents=True)
                    (folder / 'record.json').write_text('{}')
                review = root / checker.REVIEW
                for stage in checker.STAGES:
                    for suffix in ('.log', '-launch.json', '-exit.json', '-cleanup.json'):
                        (review / (stage + suffix)).write_text('{}')
                evidence = {str(p.relative_to(root)): checker.sha(p) for p in root.rglob('*') if p.is_file()}
                receipt = {'evidence_files': evidence}
                with patch.object(checker, 'ROOT', root):
                    self.assertEqual(checker.validate_evidence_inventory(receipt), len(evidence))
                    base = root / checker.OUTPUT_PATHS['training']
                    path = base / 'record.json'
                    if mutation == 'mutated':
                        path.write_text('{"changed":true}')
                    elif mutation == 'missing':
                        del evidence[str(path.relative_to(root))]
                    elif mutation == 'extra':
                        (base / 'extra.json').write_text('{}')
                    elif mutation == 'failure':
                        (base / 'failure.json').write_text('{}')
                        evidence[str((base / 'failure.json').relative_to(root))] = checker.sha(base / 'failure.json')
                    else:
                        (base / 'linked.json').symlink_to(path)
                    with self.assertRaises(ValueError):
                        checker.validate_evidence_inventory(receipt)

    def test_source_paths_cannot_escape_or_alias(self):
        with TemporaryDirectory() as tmp, patch.object(checker, 'ROOT', Path(tmp)):
            for relative in ('../outside', '/absolute', './alias', 'a/../alias', ''):
                with self.subTest(relative=relative), self.assertRaises(ValueError):
                    checker.bound_path(relative)

    def test_postcheck_is_exclusive_and_outside_sealed_review(self):
        with TemporaryDirectory() as tmp, patch.object(checker, 'ROOT', Path(tmp)):
            root = Path(tmp)
            (root / checker.REVIEW).mkdir(parents=True)
            existing = root / 'existing.json'
            existing.write_text('retain me')
            for output in (existing, root / checker.REVIEW / 'postcheck.json'):
                with self.subTest(output=str(output)), self.assertRaises(ValueError):
                    checker.check(output)
            self.assertEqual(existing.read_text(), 'retain me')

    def test_stage_commands_and_cleanup_unknown_fields_are_enforced(self):
        data = fixture()
        data[0]['stages'][0]['command'][-1] = '/wrong/output'
        data[5]['fixed-schedules']['command'][-1] = '/wrong/output'
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)
        for field, bad in [('unresolved_unknown_pids', [2]), ('reused_pids', [3]),
                           ('handle_signals', ['TERM']), ('unknown_overflow', 1), ('table_error', 'error')]:
            with self.subTest(field=field):
                data = fixture()
                data[6]['training'][field] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_intervals_cannot_hide_missing_or_nonfinite_estimates(self):
        for field, bad in [('cutoff_aware_point_interval', [.2, .2]),
                           ('approximate_familywise_bootstrap_interval', [float('nan'), .2]),
                           ('bounded_hoeffding_interval', [.3, -.1]),
                           ('bootstrap_resamples', 1), ('gate', 'improvement')]:
            with self.subTest(field=field):
                data = fixture()
                contrast = data[2]['seeds']['7103']['analysis']['contrasts']['baseline-v1']['assisted_vs_control']
                contrast[field] = bad
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)

    def test_real_driver_stage_orchestration_with_fake_child_runs_no_science(self):
        python_path = str(ROOT / 'python')
        with patch.object(sys, 'path', [python_path, *sys.path]):
            spec = importlib.util.spec_from_file_location('f41_driver_under_test', ROOT / 'scripts/run-teacher-revival.py')
            driver = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(driver)
        class Child:
            pid = 123
            def poll(self):
                return 0
        for stage, command in checker.expected_commands().items():
            with self.subTest(stage=stage), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                report = folder / 'report.json'
                report.write_text('{"status":"passed"}')
                cleanup = fixture()[6]['training']
                cleanup['root_pid'] = Child.pid
                with patch.object(driver, 'REVIEW', folder), patch.object(driver, 'before_deadline'), \
                     patch.object(driver.subprocess, 'Popen', return_value=Child()) as popen, \
                     patch.object(driver, 'capture_tree', return_value={}), \
                     patch.object(driver, 'terminate_tree', return_value=cleanup):
                    record = driver.stage(stage, ['-m', *command[5:]], report)
                self.assertEqual(record['command'], command)
                self.assertEqual(popen.call_args.args[0], command)
                self.assertEqual(record['exit_code'], 0)
                self.assertEqual(record['cleanup_status'], 'passed')
                self.assertFalse(record['leaked_after_success'])
                self.assertEqual(json.loads((folder / (stage + '-exit.json')).read_text()), record)
                self.assertEqual(json.loads((folder / (stage + '-cleanup.json')).read_text()), cleanup)

    def test_valid_outer_owner_and_cleanup(self):
        checker.validate_owner_records(*owner_fixture())

    def test_outer_cleanup_errors_leaks_and_identity_mutations_fail(self):
        cases = [('exit_code', 1), ('error', 'interrupted'), ('root_pid', 999),
                 ('remaining_pids', [99]), ('status', 'failed'), ('stage_was_running', True),
                 ('unresolved_unknown_pids', [1]), ('table_error', 'unreadable'),
                 ('parent_pid', 999), ('driver_pid', 999), ('command', ['/unexpected'])]
        for field, bad in cases:
            with self.subTest(field=field):
                data = owner_fixture()
                if field in ('exit_code', 'error'):
                    data[3][field] = bad
                elif field == 'parent_pid':
                    data[1][field] = bad
                elif field in ('driver_pid', 'command'):
                    data[0][field] = bad
                else:
                    data[3]['cleanup'][field] = bad
                with self.assertRaises(ValueError):
                    checker.validate_owner_records(*data)

    def test_stage_receipt_completion_and_outer_deadlines_are_enforced(self):
        for mutation in ('stage_after_deadline', 'stage_reversed', 'stage_overlap', 'receipt', 'completion', 'workflow'):
            with self.subTest(mutation=mutation):
                data = fixture()
                if mutation == 'stage_after_deadline':
                    data[0]['stages'][-1]['ended_utc'] = '2026-10-29T22:00:00Z'
                    data[5]['measured-results']['ended_utc'] = '2026-10-29T22:00:00Z'
                elif mutation == 'stage_reversed':
                    data[0]['stages'][0]['ended_utc'] = '2026-10-29T18:09:00Z'
                    data[5]['fixed-schedules']['ended_utc'] = '2026-10-29T18:09:00Z'
                elif mutation == 'stage_overlap':
                    data[0]['stages'][1]['started_utc'] = '2026-10-29T18:10:30Z'
                    data[5]['teacher-acquisition']['started_utc'] = '2026-10-29T18:10:30Z'
                else:
                    index = {'receipt': 0, 'completion': 3, 'workflow': 4}[mutation]
                    data[index]['completed_utc'] = '2026-10-29T22:00:00Z'
                with self.assertRaises(ValueError):
                    checker.validate_completion(*data)
        for mutation in ('start', 'cleanup'):
            data = owner_fixture()
            if mutation == 'start':
                data[1]['started_utc'] = '2026-10-29T22:00:00Z'
            else:
                data[3]['ended_unix'] = checker.utc_timestamp(data[4]['deadline_utc'], 'deadline') + 61
            with self.assertRaises(ValueError):
                checker.validate_owner_records(*data)

    def test_unassessed_teacher_adaptation_cannot_be_claimed(self):
        data = fixture()
        data[2]['teacher_adaptation_assessed'] = True
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)
        data = fixture()
        data[2]['seeds']['7103']['analysis']['teacher_adaptation_gate']['assessed'] = True
        with self.assertRaises(ValueError):
            checker.validate_completion(*data)


if __name__ == '__main__':
    unittest.main()
