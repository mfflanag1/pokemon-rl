#!/usr/bin/env python3
"""Independent read-only F41 receipt/source/evidence verification after driver exit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'7103', '8209', '9311'}
ARMS = {'control', 'assisted'}
ENDPOINTS = {'initial', *ARMS}
GAMES = {'baseline-v1': 512, 'tactical': 128, 'base_power': 64, 'random': 64}
STAGES = ('fixed-schedules', 'teacher-acquisition', 'training', 'sampled-verification', 'measured-results')
COUNTS = {'cohorts': 1536, 'optimizer_steps': 12288, 'selected_rows': 1572864,
    'row_presentations': 3145728, 'demonstration_presentations': 1572864,
    'evaluation_games': 6912, 'external_evaluation_games': 0, 'all_evaluation_games': 6912,
    'checkpoint_comparisons': 18, 'original_next_update_recoveries': 12,
    'teacher_train_games': 384, 'teacher_probe_games': 96}
VERIFICATION = {'training_games': 36, 'evaluation_games': 48,
    'teacher_action_replay_games': 12,
    'game_executions': 96, 'sampled_updates': 12, 'optimizer_steps_recomputed': 96,
    'checkpoint_comparisons': 18}
ARM_COUNTS = {'cohorts': 256, 'optimizer_steps': 2048, 'selected_rows': 262144,
              'row_presentations': 524288}
STREAM_ROWS = {'self_play': 65536, 'frozen_f32': 65536, 'tactical': 131072}
CONTRASTS = {'control_vs_initial': ('initial', 'control'),
    'assisted_vs_initial': ('initial', 'assisted'), 'assisted_vs_control': ('control', 'assisted')}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, label)
    return value


def counts_match(actual, expected, label, *, exact=False):
    if exact:
        require(set(actual) == set(expected), label + ' inventory')
    for key, value in expected.items():
        require(integer(actual[key], label + '/' + key) == value, label + '/' + key)


def value_cell(cell, games, label):
    require(integer(cell['games'], label + '/games', 1) == games, label + '/games')
    for key in ('terminals', 'cutoffs', 'decisions', 'learner_wins', 'learner_losses', 'true_ties'):
        integer(cell[key], label + '/' + key)
    require(cell['terminals'] + cell['cutoffs'] == games, label + '/outcomes')
    require(sum(cell[k] for k in ('learner_wins', 'learner_losses', 'true_ties')) == cell['terminals'],
            label + '/terminal rewards')
    mse = cell['terminal_game_mean_value_mse']
    require((mse is None) == (cell['terminals'] == 0), label + '/terminal-only value')
    for name, value in [('mean value', cell['game_mean_predicted_value']), ('terminal MSE', mse)]:
        if value is not None:
            require(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1,
                    label + '/' + name)
    require(cell['game_mean_predicted_value'] is not None, label + '/missing mean value')


def validate_completion(receipt, manifest, summary, completion, workflow_exit, stage_exits, stage_cleanups):
    """Validate fixed completion semantics without replaying games or importing JAX.

    Byte identity is checked separately by main. A failed learning gate is valid
    experiment completion; only its consistency with the recorded bounds matters.
    """
    try:
        _validate_completion(receipt, manifest, summary, completion, workflow_exit, stage_exits, stage_cleanups)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Incomplete or malformed F41 completion: ' + str(exc)) from exc


def _validate_completion(receipt, manifest, summary, completion, workflow_exit, stage_exits, stage_cleanups):
    require(receipt.get('schema_version') == 'f41-teacher-revival-receipt-v1', 'Receipt schema')
    require(manifest.get('schema_version') == 'f41-inputs-v1', 'Admission schema')
    require(receipt['status'] == 'completed' and summary['status'] == 'passed', 'Completion status')
    plan = manifest['plan']
    require(plan['schema_version'] == 'f41-teacher-revival-plan-v1', 'Plan schema')
    require(plan['seeds'] == [7103, 8209, 9311] and plan['arms'] == ['control', 'assisted'], 'Plan cells')
    counts_match(plan['expected_counts'], COUNTS, 'Plan counts', exact=True)
    deadline = utc_timestamp(plan['deadline_utc'], 'Plan deadline')
    previous_end = utc_timestamp(plan['start_utc'], 'Plan start')
    receipt_time = utc_timestamp(receipt['completed_utc'], 'Receipt completion time')
    require(previous_end < deadline and receipt_time <= deadline, 'Receipt crossed hard deadline')
    require(summary['input_hash'] == receipt['input_hash'], 'Summary input linkage')
    for record in (completion, workflow_exit):
        record_time = utc_timestamp(record['completed_utc'], 'Completion record time')
        require(receipt_time <= record_time <= deadline, 'Completion crossed hard deadline or predates receipt')
        require(record['status'] == 'passed' and record['input_hash'] == receipt['input_hash'], 'Completion linkage')
    require(type(workflow_exit['exit_code']) is int and workflow_exit['exit_code'] == 0, 'Workflow exit')
    require([r['stage'] for r in receipt['stages']] == list(STAGES), 'Required ordered stages')
    require(set(stage_exits) == set(STAGES), 'Stage exit inventory')
    require(set(stage_cleanups) == set(STAGES), 'Stage cleanup inventory')
    for entry in receipt['stages']:
        name = entry['stage']
        started = utc_timestamp(entry['started_utc'], 'Stage start: ' + name)
        ended = utc_timestamp(entry['ended_utc'], 'Stage end: ' + name)
        require(previous_end <= started <= ended <= receipt_time <= deadline, 'Stage time order/deadline: ' + name)
        previous_end = ended
        require(entry.get('schema_version') == 'f41-stage-v1' and entry.get('command') == expected_commands()[name], 'Stage command/schema: ' + name)
        require(entry == stage_exits[name], 'Stage receipt/exit mismatch: ' + name)
        require(type(entry['exit_code']) is int and entry['exit_code'] == 0
                and entry['deadline_timeout'] is False, 'Unsuccessful stage: ' + name)
        require(entry['cleanup_status'] == 'passed' and entry['leaked_after_success'] is False
                and entry['wait_error'] is None, 'Unsuccessful stage cleanup: ' + name)
        cleanup = stage_cleanups[name]
        validate_runtime_cleanup(cleanup)
        require(cleanup['status'] == entry['cleanup_status']
                and integer(cleanup['root_pid'], 'Cleanup root PID', 1) == integer(entry['pid'], 'Stage PID', 1)
                and type(cleanup['returncode']) is int and cleanup['returncode'] == entry['exit_code'],
                'Stage cleanup linkage: ' + name)
        require(cleanup['stage_was_running'] is False, 'Stage was still running during successful cleanup: ' + name)
        for key in ('remaining_pids', 'errors', 'identity_changed_skipped',
                    'live_descendants_at_cleanup', 'initial_live_pids', 'signals'):
            require(cleanup[key] == [], 'Nonempty cleanup ' + key + ': ' + name)
    for k in ('cohorts', 'optimizer_steps', 'selected_rows', 'row_presentations',
              'demonstration_presentations', 'evaluation_games', 'checkpoint_comparisons',
              'original_next_update_recoveries'):
        counts_match(summary['counts'], {k: COUNTS[k]}, 'Training counts')
    require(summary['extra_demonstration_presentations'] == COUNTS['demonstration_presentations'], 'Demo presentation linkage')
    counts_match(summary['external_counts'], {'games': 0}, 'External counts', exact=True)
    require(summary['counts']['evaluation_games'] + summary['external_counts']['games'] == 6912, 'All evaluation games')
    counts_match(summary['verification'], VERIFICATION, 'Verification counts', exact=True)
    require(set(summary['teacher_roles']) == {'train', 'probe'}, 'Teacher role inventory')
    for role, expected in [('train', 384), ('probe', 96)]:
        cell = summary['teacher_roles'][role]
        counts_match(cell, {'games': expected}, 'Teacher ' + role)
        require(integer(cell['accepted_labels'], 'Teacher labels', 1) >= expected, 'Every teacher game labeled')
        require(integer(cell['terminal_games'], 'Teacher terminals') + integer(cell['cutoff_games'], 'Teacher cutoffs') == expected,
                'Teacher outcome totals')
    require(set(summary['seeds']) == SEEDS, 'Seed inventory')
    families = {'three primary baseline contrasts': 0, '33 diagnostic contrasts': 0}
    total_contrasts, total_games, training_games = 0, 0, 0
    for seed, result in summary['seeds'].items():
        require(set(result['endpoints']) == ENDPOINTS and set(result['accounting']) == ARMS, 'Seed endpoint/arm inventory')
        for endpoint, cells in result['endpoints'].items():
            require(set(cells) == set(GAMES), 'Opponent inventory')
            for opponent, expected in GAMES.items():
                value_cell(cells[opponent], expected, seed + '/' + endpoint + '/' + opponent)
                total_games += expected
        for arm, cell in result['accounting'].items():
            counts_match(cell['counts'], ARM_COUNTS, 'Arm counts', exact=True)
            require(set(cell['streams']) == set(STREAM_ROWS), 'Stream inventory')
            for stream, rows in STREAM_ROWS.items():
                stats = cell['streams'][stream]
                counts_match(stats, {'selected_rows': rows}, 'Stream selected rows')
                require(integer(stats['collected_rows'], 'Collected rows') - rows == integer(stats['excluded_rows'], 'Excluded rows'),
                        'Stream row accounting')
                integer(stats['games'], 'Stream games', 1)
            games = sum(s['games'] for s in cell['streams'].values())
            value_cell(cell['training'], games, seed + '/' + arm + '/training')
            training_games += games
        contrasts = result['analysis']['contrasts']
        require(set(contrasts) == set(GAMES), 'Contrast opponent inventory')
        for opponent, cells in contrasts.items():
            require(set(cells) == set(CONTRASTS), 'Contrast endpoint inventory')
            for name, (before, after) in CONTRASTS.items():
                contrast = cells[name]
                require(contrast['before_endpoint'] == before and contrast['after_endpoint'] == after, 'Contrast direction')
                require(contrast['initial'] == result['endpoints'][before][opponent]
                        and contrast['final'] == result['endpoints'][after][opponent], 'Contrast endpoint linkage')
                counts_match(contrast, {'pairs': GAMES[opponent] // 2}, 'Contrast pairs')
                family = 'three primary baseline contrasts' if name == 'assisted_vs_control' and opponent == 'baseline-v1' else '33 diagnostic contrasts'
                require(contrast['multiplicity_family'] == family, 'Contrast multiplicity family')
                validate_contrast(contrast, GAMES[opponent], plan['statistics'], seed + '/' + opponent + '/' + name)
                families[family] += 1
                total_contrasts += 1
        for opponent, name in [('baseline-v1', 'primary_gate')]:
            contrast = contrasts[opponent]['assisted_vs_control']
            checks = {'practical_gain': contrast['cutoff_aware_point_interval'][0] >= .05,
                'adjusted_lower_positive': contrast['approximate_familywise_bootstrap_interval'][0] > 0,
                'both_final_cutoffs_admitted': all(result['endpoints'][a][opponent]['cutoffs'] / GAMES[opponent] <= .05 for a in ARMS)}
            gate = result['analysis'][name]
            require(gate['checks'] == checks and gate['passed'] is all(checks.values()), 'Learning gate consistency')
    require(total_contrasts == summary['contrasts'] == 36 and families == {'three primary baseline contrasts': 3, '33 diagnostic contrasts': 33}, 'Contrast totals')
    require(total_games == 6912, 'Endpoint evaluation totals')
    counts_match(summary['counts'], {'training_games': training_games}, 'Training game linkage')
    require(summary.get('teacher_adaptation_assessed') is False, 'Teacher adaptation must remain unassessed')
    for result in summary['seeds'].values():
        require(result['analysis']['teacher_adaptation_gate'].get('assessed') is False, 'Per-seed teacher adaptation must remain unassessed')
    for field, gate in [('all_seed_primary_passed', 'primary_gate')]:
        require(summary[field] is all(s['analysis'][gate]['passed'] for s in summary['seeds'].values()), 'All-seed gate consistency')


REVIEW = 'artifacts/reviews/f41-teacher-revival'
PLAN_RELATIVE = 'contracts/teacher-revival-v1/plan.json'
RECEIPT_RELATIVE = 'artifacts/reports/f41-teacher-revival.json'
QUALIFICATION_RELATIVE = 'artifacts/reviews/f41-teacher-revival-preparation/qualification-final.json'
TEACHER_POLICY = 'f41-revival-max-own-maxhp-v1'
BINDINGS = {}
OUTPUT_PATHS = {
    'schedules': REVIEW + '/fixed-schedules-v1',
    'demonstrations': 'artifacts/runs/f41-teacher-data-v1',
    'training': 'artifacts/runs/f41-teacher-revival-v1',
    'verification': REVIEW + '/sampled-verification-v1',
    'results': REVIEW + '/measured-results-v1',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound_path(relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute()
            and '..' not in Path(relative).parts and str(Path(relative)) == relative,
            'Invalid project-relative path')
    path = ROOT / relative
    require(path.resolve().is_relative_to(ROOT.resolve()), 'Path escapes project: ' + relative)
    return path


def read(path):
    return json.loads(Path(path).read_text())


def expected_commands():
    admission = ROOT / REVIEW / 'admission'
    paths = {k: ROOT / v for k, v in OUTPUT_PATHS.items()}
    tails = {
        'fixed-schedules': ['schedules', '--admission', admission, '--output', paths['schedules']],
        'teacher-acquisition': ['demonstrations', '--admission', admission, '--plan', ROOT / PLAN_RELATIVE,
                                '--output', paths['demonstrations']],
        'training': ['campaign', '--admission', admission, '--demonstrations', paths['demonstrations'],
                     '--run', paths['training']],
        'sampled-verification': ['verification', '--training-run', paths['training'],
                                 '--demonstrations', paths['demonstrations'], '--output', paths['verification']],
        'measured-results': ['reporting', '--training-run', paths['training'],
                             '--demonstrations', paths['demonstrations'], '--verification', paths['verification'],
                             '--output', paths['results']],
    }
    prefix = [str(ROOT / '.venv/bin/python'), '-m', 'pokemon_teacher_runtime.lifecycle',
              '--', 'pokemon_teacher_revival.stage']
    return {name: prefix + ['pokemon_teacher_revival.' + tail[0], *map(str, tail[1:])]
            for name, tail in tails.items()}



def utc_timestamp(value, label):
    require(isinstance(value, str), label + ' must be a timestamp')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except (ValueError, TypeError) as exc:
        raise ValueError(label + ' invalid timestamp') from exc
    require(parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0,
            label + ' must explicitly use UTC')
    return parsed.timestamp()


def unix_timestamp(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            label + ' invalid timestamp')
    return value


def validate_owner_records(launch, workflow, claim, driver, plan):
    """Verify the actual launcher/driver identities after bounded cleanup exits."""
    try:
        require(launch['schema_version'] == 'f41-driver-launch-v1'
                and claim['schema_version'] == 'f41-launcher-claim-v1'
                and workflow['schema_version'] == 'f41-workflow-claim-v1'
                and driver['schema_version'] == 'f41-driver-exit-v1', 'Outer owner schemas')
        launcher_pid = integer(claim['pid'], 'Launcher PID', 1)
        driver_pid = integer(launch['driver_pid'], 'Driver PID', 1)
        require(integer(launch['launcher_pid'], 'Launch owner PID', 1) == launcher_pid
                and integer(workflow['pid'], 'Workflow PID', 1) == driver_pid
                and integer(workflow['parent_pid'], 'Workflow parent PID', 1) == launcher_pid
                and launcher_pid != driver_pid, 'Outer owner identity linkage')
        require(launch['command'] == [str(ROOT / '.venv/bin/python'),
                str(ROOT / 'scripts/run-teacher-revival.py')], 'Outer driver command')
        started = unix_timestamp(launch['started_unix'], 'Driver launch time')
        require(unix_timestamp(claim['started_unix'], 'Launcher claim time') == started,
                'Launcher/driver start linkage')
        workflow_started = utc_timestamp(workflow['started_utc'], 'Workflow claim time')
        ended = unix_timestamp(driver['ended_unix'], 'Driver exit time')
        deadline = utc_timestamp(plan['deadline_utc'], 'Hard deadline')
        require(utc_timestamp(plan['start_utc'], 'Goal start') <= started <= workflow_started < deadline
                and workflow_started <= ended <= deadline + 60, 'Outer lifetime/deadline')
        require(type(driver['elapsed_seconds']) in (int, float) and math.isfinite(driver['elapsed_seconds'])
                and driver['elapsed_seconds'] >= 0, 'Outer elapsed time')
        require(type(driver['exit_code']) is int and driver['exit_code'] == 0
                and driver['error'] is None, 'Outer driver failure')
        cleanup = driver['cleanup']
        validate_runtime_cleanup(cleanup)
        require(cleanup['status'] == 'passed' and cleanup['stage_was_running'] is False
                and integer(cleanup['root_pid'], 'Outer cleanup PID', 1) == driver_pid
                and type(cleanup['returncode']) is int and cleanup['returncode'] == 0,
                'Outer driver cleanup linkage')
        for key in ('remaining_pids', 'errors', 'identity_changed_skipped',
                    'live_descendants_at_cleanup', 'initial_live_pids', 'signals'):
            require(cleanup[key] == [], 'Outer cleanup unresolved: ' + key)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Incomplete F41 outer execution: ' + str(exc)) from exc


def validate_runtime_cleanup(cleanup):
    for key in ('unresolved_unknown_pids', 'reused_pids', 'handle_signals'):
        require(cleanup.get(key) == [], 'Unresolved cleanup: ' + key)
    require(type(cleanup.get('unknown_overflow')) is int and cleanup['unknown_overflow'] == 0,
            'Cleanup unknown identity overflow')
    require('table_error' in cleanup and cleanup['table_error'] is None, 'Cleanup process-table error')


def validate_contrast(contrast, games, settings, label):
    for field in ('cutoff_aware_point_interval', 'approximate_familywise_bootstrap_interval',
                  'bounded_hoeffding_interval'):
        values = contrast[field]
        require(isinstance(values, list) and len(values) == 2
                and all(type(x) in (int, float) and math.isfinite(x) and -1 <= x <= 1 for x in values)
                and values[0] <= values[1], label + '/' + field)
    before, after = contrast['initial'], contrast['final']
    before_low = (before['learner_wins'] + .5 * before['true_ties']) / games
    after_low = (after['learner_wins'] + .5 * after['true_ties']) / games
    wanted = [after_low - before_low - before['cutoffs'] / games,
              after_low + after['cutoffs'] / games - before_low]
    require(all(abs(a - b) < 1e-12 for a, b in zip(contrast['cutoff_aware_point_interval'], wanted)),
            label + '/point estimate not linked to outcomes')
    interval = contrast['approximate_familywise_bootstrap_interval']
    gate = 'improvement' if interval[0] > 0 else 'regression' if interval[1] < 0 else 'inconclusive'
    require(contrast['gate'] == gate, label + '/interval gate')
    require(integer(contrast['bootstrap_resamples'], label + '/bootstrap', 1) == settings['resamples'],
            label + '/bootstrap budget')


def verify_hash_inventory(files, *, archive=None, admitted=None, label='Files'):
    require(isinstance(files, dict) and bool(files), label + ' inventory missing')
    for relative, expected in files.items():
        require(isinstance(expected, str) and len(expected) == 64
                and all(c in '0123456789abcdef' for c in expected), label + ' invalid digest')
        require(sha(bound_path(relative)) == expected, label + ' live mismatch: ' + relative)
        if archive is not None:
            target = Path(archive) / relative
            require(target.resolve().is_relative_to(Path(archive).resolve()), label + ' archive escape')
            require(sha(target) == expected, label + ' archived mismatch: ' + relative)
        if admitted is not None:
            require(admitted.get(relative) == expected, label + ' absent from admission: ' + relative)


def verify_execution(manifest, *, archives=True):
    """Read-only qualification/source admission; never rerun any engineering work."""
    try:
        require(manifest['schema_version'] == 'f41-inputs-v1', 'F41 input schema')
        sources, plan = manifest['source_files'], manifest['plan']
        require(sources.get(PLAN_RELATIVE) == sha(bound_path(PLAN_RELATIVE)), 'Unbound plan bytes')
        require(read(bound_path(PLAN_RELATIVE)) == plan, 'Plan differs from admitted plan')
        require(plan['schema_version'] == 'f41-teacher-revival-plan-v1', 'F41 plan schema')
        require(plan['seeds'] == [7103, 8209, 9311] and plan['arms'] == ['control', 'assisted'], 'Fixed seeds/arms')
        counts_match(plan['expected_counts'], COUNTS, 'Plan expected counts', exact=True)
        require(plan['qualification_paths'] == [QUALIFICATION_RELATIVE], 'Qualification inventory')
        require(plan['teacher_data']['teacher_policy'] == TEACHER_POLICY, 'Teacher identity')
        require(plan['initialization']['adam'] == 'reset-all-moments-and-step'
                and plan['initialization']['same_parameters_between_arms'] is True
                and plan['initialization']['architecture_changed'] is False, 'Matched F34 initialization')
        require(manifest['runtime']['backend'] == 'cpu' and manifest['runtime']['x64'] is False, 'CPU FP32 runtime')
        execution = plan['execution']
        require(execution['runtime'] == 'cpu' and execution['teacher_policy'] == TEACHER_POLICY, 'Execution identity')
        authorization_path = execution['authorization']
        require(sources.get(authorization_path) == sha(bound_path(authorization_path)), 'Authorization admission')
        authorization = read(bound_path(authorization_path))
        require(authorization['schema_version'] == 'f41-authorization-v1'
                and authorization['new_experiment'] == 'F41' and authorization['old_goal_reset'] is False,
                'New F41 authorization')
        for field, plan_field in [('started_utc', 'start_utc'), ('compatibility_cutoff_utc', 'checkpoint_utc'),
                                  ('deadline_utc', 'deadline_utc')]:
            require(authorization[field] == plan[plan_field], 'Authorization clock: ' + field)
        require(execution['compatibility_cutoff_utc'] == authorization['compatibility_cutoff_utc'], 'Readiness cutoff')
        require(sources.get(QUALIFICATION_RELATIVE) == sha(bound_path(QUALIFICATION_RELATIVE)), 'Qualification admission')
        qualified = read(bound_path(QUALIFICATION_RELATIVE))
        require(qualified['schema_version'] == 'f41-qualification-v1' and qualified['status'] == 'passed',
                'Qualification schema/status')
        integer(qualified['tests_passed'], 'Focused qualification tests', 1)
        verify_hash_inventory(qualified['source_files'], admitted=sources, label='Qualification sources')
        verify_hash_inventory(qualified['evidence_files'], admitted=sources, label='Qualification evidence')
        require(QUALIFICATION_RELATIVE not in qualified['source_files'], 'Circular qualification source')
        build = qualified['build']
        require(build['status'] == 'passed' and build['pinned'] is True, 'Pinned build status')
        bindings = {'pinned build': build['manifest'], 'teacher readiness': qualified['teacher_readiness'],
                    'learner preflight': qualified['learner_preflight']}
        for label, entry in bindings.items():
            require(entry['sha256'] == sha(bound_path(entry['path']))
                    and sources.get(entry['path']) == entry['sha256'], label + ' binding')
            if label != 'pinned build':
                require(read(bound_path(entry['path']))['status'] == 'passed', label + ' status')
        for relative in plan['fixture_qualification_paths']:
            require(sources.get(relative) == sha(bound_path(relative)), 'Fixture qualification admission')
            fixture = read(bound_path(relative))
            require(fixture['status'] == 'passed', 'Fixture qualification status')
            verify_hash_inventory(fixture['source_files'], admitted=sources, label='Fixture sources')
            if fixture.get('evidence_files'):
                verify_hash_inventory(fixture['evidence_files'], admitted=sources, label='Fixture evidence')
        if archives:
            verify_hash_inventory(sources, archive=ROOT / REVIEW / 'admission/source', label='Admitted sources')
        return execution
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Incomplete F41 execution admission: ' + str(exc)) from exc


def validate_teacher_journals(demonstrations):
    # Qualification owns the journal/accepted-label join logic; this wrapper is
    # deliberately lazy so semantic completion tests need neither JAX nor workers.
    import sys
    source = str(ROOT / 'python')
    if source not in sys.path:
        sys.path.insert(0, source)
    from pokemon_teacher_revival.qualification import validate_teacher_journals as validate
    return validate(demonstrations)


def validate_evidence_inventory(receipt):
    wanted = {}
    for relative in OUTPUT_PATHS.values():
        base = bound_path(relative)
        require(base.is_dir(), 'Missing output directory: ' + relative)
        for path in sorted(base.rglob('*')):
            require(not path.is_symlink(), 'Output symlink: ' + str(path))
            if path.is_file():
                require(path.name != 'failure.json', 'Scientific stage preserved a failure: ' + str(path))
                wanted[str(path.relative_to(ROOT))] = sha(path)
    for name in STAGES:
        for suffix in ('.log', '-launch.json', '-exit.json', '-cleanup.json'):
            path = bound_path(REVIEW + '/' + name + suffix)
            wanted[str(path.relative_to(ROOT))] = sha(path)
    require(receipt['evidence_files'] == wanted, 'Complete output/stage evidence inventory mismatch')
    return len(wanted)


def check(output):
    """Verify an existing completed run; do not mutate any sealed evidence."""
    output = Path(output).resolve()
    review = bound_path(REVIEW)
    require(not output.is_relative_to(review.resolve()), 'Postcheck must be outside sealed review directory')
    require(not output.exists(), 'Postcheck output already exists; inspect it without overwriting')
    receipt_path = bound_path(RECEIPT_RELATIVE)
    full = read(receipt_path)
    body = {k: v for k, v in full.items() if k != 'content_hash'}
    canonical = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    require(hashlib.sha256(canonical).hexdigest() == full['content_hash'], 'Receipt content hash')
    require(receipt_path.read_bytes() == (review / 'f41-teacher-revival-receipt.json').read_bytes(),
            'Archived receipt bytes differ')
    require(body['input_manifest'] == REVIEW + '/admission/manifest.json', 'Admission manifest path')
    manifest_path = bound_path(body['input_manifest'])
    require(sha(manifest_path) == body['input_hash'], 'Admission manifest hash')
    manifest = read(manifest_path)
    require(manifest['source_files'] == body['source_files'], 'Source inventory/admission mismatch')
    execution = verify_execution(manifest)
    require(body['execution'] == execution, 'Receipt execution identity')
    require(body['output_paths'] == OUTPUT_PATHS and body['summary'] == OUTPUT_PATHS['results'] + '/summary.json',
            'Receipt output paths')
    count = validate_evidence_inventory(body)
    require(sha(bound_path(body['summary'])) == body['summary_sha256'], 'Summary hash')
    completion, workflow, driver = [read(review / name) for name in
                                    ('completion.json', 'workflow-exit.json', 'driver-exit.json')]
    for record, schema in [(completion, 'f41-completion-v1'), (workflow, 'f41-workflow-exit-v1')]:
        require(record['schema_version'] == schema and record['receipt'] == RECEIPT_RELATIVE
                and record['receipt_sha256'] == sha(receipt_path), 'Completion receipt linkage')
    owner_names = ('driver-launch.json', 'workflow-claim.json', 'launcher-claim.json', 'driver-exit.json', 'driver.log')
    owner_hashes = {REVIEW + '/' + name: sha(review / name) for name in owner_names}
    validate_owner_records(read(review / 'driver-launch.json'), read(review / 'workflow-claim.json'),
                           read(review / 'launcher-claim.json'), driver, manifest['plan'])
    require(not (review / 'workflow-failure.json').exists(), 'Workflow failure evidence present')
    exits, cleanups = {}, {}
    for stage in STAGES:
        exits[stage] = read(review / (stage + '-exit.json'))
        cleanups[stage] = read(review / (stage + '-cleanup.json'))
        launch = read(review / (stage + '-launch.json'))
        require(all(exits[stage].get(k) == v for k, v in launch.items()), 'Launch/exit identity: ' + stage)
    reports = {'fixed-schedules': 'schedules', 'teacher-acquisition': 'demonstrations', 'training': 'training',
               'sampled-verification': 'verification', 'measured-results': 'results'}
    for stage, key in reports.items():
        report = read(bound_path(OUTPUT_PATHS[key]) / ('summary.json' if key == 'results' else 'report.json'))
        require(report['status'] == 'passed' and report['input_hash'] == body['input_hash'], 'Stage report: ' + stage)
    copied_manifest = bound_path(OUTPUT_PATHS['training']) / 'inputs/manifest.json'
    require(copied_manifest.read_bytes() == manifest_path.read_bytes(), 'Training admission copy')
    verify_hash_inventory(body['source_files'], archive=copied_manifest.parent / 'source', label='Training copied sources')
    summary = read(bound_path(body['summary']))
    validate_completion(body, manifest, summary, completion, workflow, exits, cleanups)
    require(utc_timestamp(read(review / 'workflow-claim.json')['started_utc'], 'Workflow claim')
            <= utc_timestamp(exits[STAGES[0]]['started_utc'], 'First stage')
            and utc_timestamp(workflow['completed_utc'], 'Workflow completion') <= driver['ended_unix'],
            'Outer owner/stage/completion time linkage')
    teacher_audit = validate_teacher_journals(bound_path(OUTPUT_PATHS['demonstrations']))
    require(body['teacher_policy_audit'] == teacher_audit, 'Teacher journal/label audit linkage')
    result = {'schema_version': 'f41-postcheck-v1', 'status': 'passed', 'receipt_sha256': sha(receipt_path),
        'content_hash': full['content_hash'], 'input_hash': body['input_hash'],
        'live_and_archived_sources': len(body['source_files']), 'evidence_files': count,
        'fixed_counts_cells_stages_verified': True, 'teacher_policy_audit': teacher_audit,
        'owner_records_sha256': owner_hashes,
        'scope': 'Every live/frozen admitted source, copied training input, full live output/evidence inventory, archived receipt bytes, successful ordered commands/cleanup, counts, cells, contrasts and completion links; no new games or teacher search.'}
    require(all(sha(bound_path(relative)) == expected for relative, expected in owner_hashes.items()),
            'Outer owner records changed during postcheck')
    with output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    return result


def main(output):
    print(json.dumps(check(output), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    main(parser.parse_args().output)
