"""F45 recorded-action replay and independent offline integrity/statistical checks.

Replay deliberately imports no actor or model. All original actions are submitted
once to fresh workers and every response frame must match the original journal.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from pokemon_metamon_runtime.check import (candidate_journal, control_journal, cleanup,
    outcome, provenance, read, require, rows, summaries)
from .screen import (ROOT, canonical, digest, exclusive, derived_seed, remaining,
    specs, validate_plan, load_schedule_admission)
from .workflow import verify_sources

SEEDS = (7103, 8209, 9311)
REPLAY_EPISODES = (0, 8, 16, 24)
POLICY = 'Kakuna34-f45-cpu-forms-v1'
WEIGHTS = '7e7474d5b2ec6624afdeb29a7cf1dc5c84817d5aee8ec39c1d35a153b18df26c'


def journal_blocks(path):
    """Return each complete game's command/response pairs without native calls."""
    pending, current, blocks = None, None, []
    for row in rows(path):
        if row['kind'] in ('native-choice', 'hello'):
            continue
        if row['kind'] == 'command':
            require(pending is None, 'Unanswered replay-source command')
            pending = {k: v for k, v in row.items() if k != 'kind'}
            if row['op'] == 'start':
                require(current is None, 'Replay-source restarted incomplete game')
                current = []
        elif row['kind'] == 'response':
            require(pending is not None and row['op'] == pending['op'], 'Replay-source response mismatch')
            if pending['op'] == 'close':
                require(current is None and row['data'] == {'closed': True}, 'Invalid source close')
            else:
                require(current is not None, 'Replay-source response without start')
                current.append({'command': pending, 'response': row['data']})
                if row['data'].get('outcome') is not None:
                    blocks.append(current)
                    current = None
            pending = None
        else:
            raise ValueError('Unknown replay-source journal event')
    require(pending is None and current is None, 'Incomplete replay-source journal')
    return blocks


def replay_selection(run):
    """Select exactly the predeclared coordinates, independent of observed outcomes."""
    run = Path(run)
    selected = []
    for episode in REPLAY_EPISODES:
        for swap in (False, True):
            path = run / 'candidate' / f'game-{2 * episode + int(swap):03d}' / 'journal.jsonl'
            blocks = journal_blocks(path)
            require(len(blocks) == 1, 'Candidate source journal inventory mismatch')
            selected.append({'policy': POLICY, 'control_seed': None, 'episode': episode,
                'swap': swap, 'source': str(path.resolve().relative_to(ROOT)),
                'source_sha256': digest(path), 'worker_module': 'packages/metamon-runtime/worker.mjs',
                'pairs': blocks[0]})
    for seed in SEEDS:
        found = {}
        for path in sorted((run / 'controls' / str(seed)).glob('worker-*-requests.jsonl')):
            for block in journal_blocks(path):
                start = block[0]['command']
                key = (start['episode_index'], start['swap'])
                require(key not in found, 'Repeated source control coordinate')
                found[key] = (path, block)
        require(set(found) == {(ep, sw) for ep in range(32) for sw in (False, True)},
                'Control replay-source inventory incomplete')
        for episode in REPLAY_EPISODES:
            for swap in (False, True):
                path, block = found[(episode, swap)]
                selected.append({'policy': f'F41-control-{seed}-stochastic', 'control_seed': seed,
                    'episode': episode, 'swap': swap, 'source': str(path.resolve().relative_to(ROOT)),
                    'source_sha256': digest(path), 'worker_module': 'packages/teacher-assisted/worker.mjs',
                    'pairs': block})
    require(len(selected) == 32, 'Fixed replay count mismatch')
    for item in selected:
        start = item['pairs'][0]['command']
        require(start['op'] == 'start' and start['run_seed'] == 45261109 and
                start['episode_index'] == item['episode'] and start['swap'] is item['swap'] and
                start['split'] == 'development', 'Replay coordinates differ from fixed science')
    return selected


def replay(run, output, deadline):
    from pokemon_worker_watch.transport import Worker
    output = Path(output)
    remaining(deadline)
    selected = replay_selection(run)
    output.mkdir(parents=True, exist_ok=False)
    exclusive(output / 'selection.json', {'schema_version': 'f45-fixed-replay-selection-v1',
        'games': [{k: v for k, v in x.items() if k != 'pairs'} for x in selected],
        'selection_independent_of_outcomes': True, 'new_model_inference_calls': 0})
    completed, started = [], time.perf_counter()
    try:
        for index, item in enumerate(selected):
            remaining(deadline)
            folder = output / f'game-{index:03d}'
            folder.mkdir(exist_ok=False)
            worker, clean = None, None
            try:
                worker = Worker(folder / 'worker', timeout=min(60., remaining(deadline)),
                    command=['node', item['worker_module']])
                expected_hash, actual_hash = hashlib.sha256(), hashlib.sha256()
                with (folder / 'journal.jsonl').open('x') as journal:
                    for pair in item['pairs']:
                        worker.timeout = min(60., remaining(deadline))
                        command = dict(pair['command'])
                        op = command.pop('op')
                        journal.write(canonical({'kind': 'command', 'op': op, **command}).decode() + '\n')
                        journal.flush()
                        actual = worker.request(op, **command)
                        journal.write(canonical({'kind': 'response', 'op': op, 'data': actual}).decode() + '\n')
                        journal.flush()
                        expected_hash.update(canonical(pair['response']) + b'\n')
                        actual_hash.update(canonical(actual) + b'\n')
                        require(actual == pair['response'], 'Fresh recorded-action replay frame mismatch')
                        remaining(deadline)
                    require(worker.request('close') == {'closed': True}, 'Replay close acknowledgment failed')
            finally:
                if worker is not None:
                    clean = worker.close()
                    exclusive(folder / 'cleanup.json', clean or worker.cleanup_result or {'ok': False})
            cleanup(clean)
            record = {k: v for k, v in item.items() if k != 'pairs'}
            record.update(status='passed', frames=len(item['pairs']),
                expected_frames_sha256=expected_hash.hexdigest(), actual_frames_sha256=actual_hash.hexdigest(),
                worker_cleanup_ok=True, model_inference_calls=0)
            exclusive(folder / 'report.json', record)
            completed.append(record)
        exclusive(output / 'report.json', {'status': 'passed', 'games': 32,
            'candidate_games': 8, 'control_games': 24, 'model_inference_calls': 0,
            'optimizer_steps': 0, 'all_workers_cleaned': True,
            'all_recorded_actions_and_frames_equal': True, 'wall_seconds': time.perf_counter() - started,
            'records': completed, 'new_learning_or_strength_samples': 0})
    except BaseException as exc:
        exclusive(output / 'failure.json', {'status': 'failed', 'error': repr(exc),
            'completed_games': len(completed), 'incomplete_or_unstarted': [
                {k: v for k, v in item.items() if k != 'pairs'} for item in selected[len(completed):]],
            'wall_seconds': time.perf_counter() - started})
        raise


def check_replays(run):
    selected = replay_selection(run)
    folder = Path(run) / 'replays'
    report = read(folder / 'report.json')
    expected = [{k: v for k, v in item.items() if k != 'pairs'} for item in selected]
    require(read(folder / 'selection.json')['games'] == expected, 'Recorded replay selection changed')
    require(sorted(p.name for p in folder.glob('game-*')) == [f'game-{i:03d}' for i in range(32)],
            'Replay folder inventory mismatch')
    records = []
    for index, item in enumerate(selected):
        game = folder / f'game-{index:03d}'
        require(journal_blocks(game / 'journal.jsonl') == [item['pairs']],
                'Replay commands/frames differ from original selected game')
        result = read(game / 'report.json')
        stream_hash = hashlib.sha256(b''.join(canonical(p['response']) + b'\n' for p in item['pairs'])).hexdigest()
        require(all(result.get(k) == v for k, v in expected[index].items()) and
                result.get('status') == 'passed' and result.get('frames') == len(item['pairs']) and
                result.get('expected_frames_sha256') == result.get('actual_frames_sha256') == stream_hash and
                result.get('model_inference_calls') == 0 and result.get('worker_cleanup_ok') is True,
                'Replay identity/hash/accounting mismatch')
        cleanup(read(game / 'cleanup.json'))
        records.append(result)
    require(report.get('status') == 'passed' and report.get('games') == 32 and
            report.get('candidate_games') == 8 and report.get('control_games') == 24 and
            report.get('records') == records and report.get('model_inference_calls') == 0 and
            report.get('all_workers_cleaned') is True, 'Incomplete replay report')
    return report


def independent_statistics(candidate, controls, result):
    """Recompute family endpoints and bootstrap without production analysis helpers."""
    import numpy as np
    indices = np.random.default_rng(45261111).integers(0, 32, size=(20000, 32))
    require(len(result['contrasts']) == 3, 'Expected three dependent contrasts')
    gates = []
    for seed, contrast in zip(SEEDS, result['contrasts']):
        family = []
        for episode in range(32):
            endpoints = []
            for swap in (False, True):
                index = 2 * episode + int(swap)
                c, k = candidate[index], controls[seed][index]
                require(c['provenance'] == k['game']['provenance'], 'Independent pairing mismatch')
                cl, cu, _ = outcome(c); kl, ku, _ = outcome(k)
                endpoints.append((cl - ku, cu - kl))
            family.append([sum(e[j] for e in endpoints) / 2 for j in (0, 1)])
        matrix = np.asarray(family)
        point = matrix.mean(axis=0).tolist()
        sampled = matrix[indices].mean(axis=1)
        interval = [float(np.quantile(sampled[:, 0], .05 / 6)),
                    float(np.quantile(sampled[:, 1], 1 - .05 / 6))]
        require(contrast['control_seed'] == seed and contrast['gain_bounds'] == point and
                contrast['bonferroni_percentile_interval'] == interval and
                contrast['family_gains'] == [{'episode': i, 'lower': row[0], 'upper': row[1]}
                    for i, row in enumerate(family)], 'Independent bootstrap/endpoints differ')
        gates.append({'control_seed': seed, 'lower_point_gain_at_least_10pp': point[0] >= .1,
            'adjusted_lower_bound_positive': interval[0] > 0,
            'both_cutoff_rates_at_most_5pct': sum(g['cutoff'] for g in candidate) / 64 <= .05 and
                sum(g['cutoff'] for g in controls[seed]) / 64 <= .05})
    for row in gates:
        row['passed'] = all(row[k] for k in ('lower_point_gain_at_least_10pp',
            'adjusted_lower_bound_positive', 'both_cutoff_rates_at_most_5pct'))
    require(result['selection_gate']['per_control'] == gates and
            result['selection_gate']['passed'] is all(g['passed'] for g in gates),
            'Independent selection gate differs')


def verify_engineering(run, plan_path, schedule_path):
    """Validate all four fixed engineering pairs per policy, without ranking."""
    run = Path(run)
    plan = validate_plan(read(plan_path))
    admission = read(schedule_path)
    load_schedule_admission(schedule_path, plan_path, plan)
    identities = admission['engineering_identities']
    require(len(identities) == 4, 'Engineering schedule family inventory mismatch')
    jobs = specs(plan, engineering=True)
    candidate, controls = run / 'candidate', run / 'controls'
    c_report, k_report = read(candidate / 'report.json'), read(controls / 'report.json')
    for report, count in ((c_report, 8), (k_report, 24)):
        require(report.get('status') == 'passed' and report.get('engineering') is True and
                report.get('games') == count and report.get('optimizer_steps') == 0 and
                report.get('all_workers_cleaned') is True, 'Engineering report inventory mismatch')
    require(c_report['state_unchanged'] is True and k_report['all_states_unchanged'] is True and
            k_report['completed_seeds'] == list(SEEDS), 'Engineering state/seed mismatch')
    require(read(candidate / 'launch.json')['specs'] == read(controls / 'launch.json')['shared_specs'] == jobs,
            'Engineering fixed spec inventory mismatch')
    require(sorted(candidate.glob('game-*/game.json')) == [candidate / f'game-{i:03d}/game.json' for i in range(8)],
            'Engineering candidate inventory mismatch')
    decisions, calls, terminals, cutoffs = 0, 0, 0, 0
    def identity(game, job):
        provenance(game, job)
        row = identities[job['episode']]
        teams = row['teams'][::-1] if job['swap'] else row['teams']
        require(game['provenance']['teams'] == teams and game['provenance']['seed'] == row['mechanics_seed'],
                'Engineering game differs from admitted team identity')
    for i, job in enumerate(jobs):
        folder = candidate / f'game-{i:03d}'
        game = read(folder / 'game.json')
        require(game['spec'] == job and game['policy'] == POLICY and
                game['actor_seed'] == derived_seed('f45-native-actor-v1', 45261110, job['episode'], job['swap']),
                'Engineering candidate actor/coordinate mismatch')
        identity(game, job); outcome(game)
        d, n = candidate_journal(folder, game)
        decisions += d; calls += n; terminals += game['terminal']; cutoffs += game['cutoff']
    require(c_report['decisions'] == decisions and c_report['candidate_decisions'] == calls and
            c_report['terminals'] == terminals and c_report['cutoffs'] == cutoffs, 'Engineering candidate totals differ')
    checkpoint = read(candidate / 'checkpoint.json')
    require(checkpoint['sha256'] == WEIGHTS == digest(ROOT / checkpoint['path']) and
            checkpoint['state_hash'] == c_report['checkpoint_state_hash'], 'Engineering candidate checkpoint differs')
    control_decisions, controlled = 0, 0
    for seed in SEEDS:
        folder = controls / str(seed)
        require(sorted(folder.glob('games-*.json')) == [folder / 'games-000.json'], 'Engineering control chunk mismatch')
        chunk = read(folder / 'games-000.json')
        expected = [j | {'actor_seed': derived_seed('f45-control-actor-v1', seed, 45261110)} for j in jobs]
        require(chunk['specs'] == expected and len(chunk['games']) == 8, 'Engineering control fixed coordinates mismatch')
        journals = {}
        require(sorted(folder.glob('worker-*-requests.jsonl')) ==
                [folder / f'worker-{i}-requests.jsonl' for i in range(8)], 'Engineering control journal inventory mismatch')
        for path in sorted(folder.glob('worker-*-requests.jsonl')):
            found = control_journal(path)
            require(not (set(found) & set(journals)), 'Engineering repeated journal game')
            journals.update(found)
        require(len(journals) == 8, 'Engineering missing control journal games')
        for record, job in zip(chunk['games'], expected):
            require(record['spec'] == job and record['policy'] == f'F41-control-{seed}-stochastic',
                    'Engineering control policy/spec mismatch')
            game = record['game']; identity(game, job); outcome(record)
            journal = journals.pop(game['provenance']['episode_id'])
            require(journal['outcome'] == game['outcome'] and journal['provenance'] == game['provenance'] and
                    journal['trace'] == [r[:3] for r in game['trace']] and
                    len(journal['trace']) == game['accepted_decisions'] == game['decisions'] and
                    not game['unavailable_choices'] and not game['rejected_attempts'] and
                    game['eligible_learner_rows'] == 0, 'Engineering control action/ack/training mismatch')
            actor_trace = [r for r in journal['trace'] if r[0] == job['learner_side']]
            require(actor_trace == [[r['side'], r['request_id'], r['action']] for r in game['actor_trace']] and
                    len(actor_trace) == game['accepted_controlled_decisions'], 'Engineering control actor join mismatch')
            control_decisions += game['decisions']; controlled += len(actor_trace)
        report = read(folder / 'report.json')
        cleanups = read(folder / 'cleanup.json')['workers']
        require(report['status'] == 'passed' and report['games'] == 8 and report['state_unchanged'] is True and
                len(cleanups) == 8 and cleanups == report['cleanup'], 'Engineering control state/cleanup mismatch')
        for item in cleanups: cleanup(item)
        for name, expected in read(folder / 'checkpoint.json')['files_sha256'].items():
            require(digest(ROOT / name) == expected, 'Engineering sealed control changed')
    require(k_report['counts']['decisions'] == control_decisions and
            k_report['counts']['controlled_decisions'] == controlled, 'Engineering control totals mismatch')
    return {'status': 'passed', 'engineering_games': 32, 'candidate_games': 8, 'control_games': 24,
        'native_inference_calls_joined': calls, 'candidate_decisions_joined': decisions,
        'control_decisions_joined': control_decisions, 'all_action_ack_joins_checked': True,
        'all_states_unchanged_and_cleanup_confirmed': True, 'ranking_or_strength_claim': False,
        'scientific_reuse': False, 'plan_sha256': digest(plan_path), 'schedule_sha256': digest(schedule_path)}


def validate_stage_admission(candidate_launch, control_launch, plan_hash, schedule_hash):
    """Join stage claims to the admitted inputs, not merely to one another."""
    for launch in (candidate_launch, control_launch):
        require(launch.get('plan_sha256') == plan_hash and
                launch.get('schedule_admission_sha256') == schedule_hash and
                launch.get('engineering') is False and
                launch.get('engineering_schedule_admission_bypass') is False,
                'Stage launch does not bind the exact scientific admission')
    require(control_launch.get('workers') == 8, 'Scientific control worker count changed')


def verify(run, review, manifest_path, plan_path, schedule_path):
    from .results import analyze
    run, review = Path(run), Path(review)
    manifest, source_count = verify_sources(manifest_path)
    plan = validate_plan(read(plan_path))
    identities = load_schedule_admission(schedule_path, plan_path, plan)
    for path in (plan_path, schedule_path):
        require(manifest['source_files'].get(str(Path(path).resolve().relative_to(ROOT))) == digest(path),
                'Plan/schedule is not admitted')
    claim = read(review / 'workflow-claim.json')
    require(claim['manifest_sha256'] == digest(manifest_path) and claim['plan_sha256'] == digest(plan_path)
            and claim['schedule_admission_sha256'] == digest(schedule_path), 'Workflow admission mismatch')
    workflow = read(review / 'workflow-exit.json')
    require(workflow.get('status') == 'passed' and workflow.get('exit_code') == 0 and
            workflow.get('completed_stages') == ['candidate', 'controls', 'replays', 'results'] and
            workflow['ended_unix'] <= claim['deadline_unix'], 'Workflow failed/incomplete/after cutoff')
    driver = read(review / 'driver-exit.json')
    require(driver.get('exit_code') == 0, 'Driver did not exit successfully')
    validate_stage_admission(read(run / 'candidate' / 'launch.json'), read(run / 'controls' / 'launch.json'),
        digest(plan_path), digest(schedule_path))
    for stage in workflow['completed_stages']:
        launch, exit_record = read(review / (stage + '-science-launch.json')), read(review / (stage + '-science-exit.json'))
        require(launch['deadline_unix'] == claim['deadline_unix'] and launch['started_unix'] < claim['deadline_unix']
                and exit_record.get('exit_code') == 0 and exit_record.get('timed_out') is False and
                exit_record.get('supervision_error') is None and exit_record.get('survivors_before_cleanup') == []
                and exit_record.get('survivors_after_cleanup') == [] and
                exit_record.get('all_observed_identities_absent') is True, 'Stage ownership/cleanup/deadline mismatch')
    result = read(run / 'results.json')
    require(result == analyze(run / 'candidate', run / 'controls'), 'Measured results differ from recomputation')
    candidate, controls, joined = [], {}, Counter()
    jobs = specs(plan)
    for index, job in enumerate(jobs):
        folder = run / 'candidate' / f'game-{index:03d}'
        game = read(folder / 'game.json')
        require(game['spec'] == job and game['actor_seed'] == derived_seed(
            'f45-native-actor-v1', 45261109, job['episode'], job['swap']), 'Candidate coordinates/seed mismatch')
        provenance(game, job)
        identity = identities[(job['episode'], job['swap'])]
        require(game['provenance']['teams'] == identity['teams'] and
                game['provenance']['seed'] == identity['mechanics_seed'], 'Candidate admitted teams mismatch')
        decisions, calls = candidate_journal(folder, game)
        joined['candidate_decisions'] += decisions; joined['native_inference_calls'] += calls
        candidate.append(game)
    checkpoint = read(run / 'candidate' / 'checkpoint.json')
    c_report = read(run / 'candidate' / 'report.json')
    require(checkpoint['sha256'] == WEIGHTS == digest(ROOT / checkpoint['path']) and
            checkpoint['state_hash'] == c_report['checkpoint_state_hash'], 'Frozen candidate checkpoint differs')
    for seed in SEEDS:
        folder = run / 'controls' / str(seed)
        checkpoint = read(folder / 'checkpoint.json')
        for name, expected in checkpoint['files_sha256'].items():
            require(digest(ROOT / name) == expected, 'Sealed control checkpoint changed')
        cleanups = read(folder / 'cleanup.json')['workers']
        require(len(cleanups) == 8 and cleanups == read(folder / 'report.json')['cleanup'], 'Control cleanup mismatch')
        for value in cleanups: cleanup(value)
        journals = {}
        files = sorted(folder.glob('worker-*-requests.jsonl'))
        require(files == [folder / f'worker-{i}-requests.jsonl' for i in range(8)], 'Control journal inventory mismatch')
        for path in files:
            found = control_journal(path)
            require(not set(found) & set(journals), 'Repeated control journal game')
            journals.update(found)
        records = [game for path in sorted(folder.glob('games-*.json')) for game in read(path)['games']]
        require(len(journals) == len(records) == 64, 'Control game/journal count mismatch')
        for record, job in zip(records, jobs):
            game = record['game']; provenance(game, record['spec'])
            journal = journals.pop(game['provenance']['episode_id'])
            require(journal['provenance'] == game['provenance'] and journal['outcome'] == game['outcome'] and
                    journal['trace'] == [row[:3] for row in game['trace']] and
                    len(journal['trace']) == game['decisions'] == game['accepted_decisions'],
                    'Control journal/action/outcome mismatch')
            actor_trace = [row for row in journal['trace'] if row[0] == job['learner_side']]
            require(actor_trace == [[r['side'], r['request_id'], r['action']] for r in game['actor_trace']] and
                    len(actor_trace) == game['accepted_controlled_decisions'] and
                    game['eligible_learner_rows'] == 0, 'Control actor trace/training mismatch')
            joined['control_decisions'] += game['decisions']
        controls[seed] = records
    independent_statistics(candidate, controls, result)
    replay_report = check_replays(run)
    evidence = {}
    for folder in (run, review):
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                require('failure' not in path.name.lower(), 'Scientific failure file present')
                evidence[str(path.resolve().relative_to(ROOT))] = digest(path)
    require(manifest == verify_sources(manifest_path)[0], 'Sources changed during postcheck')
    record = {'schema_version': 'f45-screen-postcheck-v1', 'status': 'passed',
        'manifest_path': str(Path(manifest_path).resolve().relative_to(ROOT)),
        'manifest_sha256': digest(manifest_path), 'source_hashes_checked': source_count,
        'evaluation_games': 256, 'candidate_games': 64, 'control_games': 192,
        'recorded_action_replays': replay_report['games'], 'contrasts': 3,
        'bootstrap_independently_recomputed': True, 'all_journals_checked': True,
        'all_observed_process_cleanup_confirmed': True, 'optimizer_steps': 0,
        'paid_compute_used': False, 'selection_gate': result['selection_gate'], **dict(joined),
        'output_roots': [str(p.resolve().relative_to(ROOT)) for p in (run, review)],
        'evidence_files': evidence,
        'limitations': ['Process absence covers observed identities only.',
            'Small dependent development screen does not establish public strength, independent replication or training benefit.',
            'No GPU, training, or spending authorized by this result.']}
    record['content_hash'] = hashlib.sha256(canonical(record)).hexdigest()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--deadline-unix', type=float)
    for name in ('review', 'manifest', 'plan', 'schedule-admission'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'Exclusive output already exists')
    if args.replay:
        require(not args.engineering, 'Replay and engineering check are distinct modes')
        replay(args.run, args.output, args.deadline_unix)
        return
    if args.engineering:
        require(args.plan and args.schedule_admission, 'Engineering check requires plan and schedule')
        require(not args.output.resolve().is_relative_to(args.run.resolve()), 'Engineering check output must be external')
        try:
            result = verify_engineering(args.run, args.plan, args.schedule_admission)
        except BaseException as exc:
            exclusive(args.output, {'status': 'failed', 'error': repr(exc)})
            raise
        exclusive(args.output, result)
        print(json.dumps(result), flush=True)
        return
    require(all((args.review, args.manifest, args.plan, args.schedule_admission)), 'Offline check requires all admission paths')
    require(not args.output.resolve().is_relative_to(args.run.resolve()) and
            not args.output.resolve().is_relative_to(args.review.resolve()), 'Postcheck output must be outside run/review')
    started = time.perf_counter()
    try:
        result = verify(args.run, args.review, args.manifest, args.plan, args.schedule_admission)
    except BaseException as exc:
        exclusive(args.output, {'status': 'failed', 'error': repr(exc), 'elapsed_seconds': time.perf_counter() - started})
        raise
    # Timing is outside the content-hashed scientific record, whose hash remains stable.
    exclusive(args.output, result)
    print(json.dumps({'status': result['status'], 'evaluation_games': 256, 'replays': 32,
        'elapsed_seconds': time.perf_counter() - started, 'content_hash': result['content_hash']}), flush=True)


if __name__ == '__main__':
    main()
