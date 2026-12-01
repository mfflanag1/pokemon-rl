"""Read-only F44 receipt, inventory, outcome, and journal verifier (stdlib only)."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7103, 8209, 9311)
PIN = '942cda71d14bf0618bd57991708a2e2734b6daba'
WEIGHTS = '7e7474d5b2ec6624afdeb29a7cf1dc5c84817d5aee8ec39c1d35a153b18df26c'
POLICY = 'Kakuna34-f44-cpu-legal-v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def local(name):
    require(isinstance(name, str) and name and not Path(name).is_absolute() and
            '..' not in Path(name).parts, 'Receipt path must be a relative project path')
    return ROOT / name


def exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        file.write(canonical(value) + b'\n')


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], 'big')


def spec(episode, swap, control=None):
    value = dict(seed=44261108, episode=episode, max_turns=240, split='development',
        swap=swap, opponent='baseline-v1', learner_side='p2' if swap else 'p1')
    if control is not None:
        value['actor_seed'] = seed('f44-control-actor-v1', control, 44261108)
    return value


def rows(path):
    with Path(path).open() as file:
        for index, line in enumerate(file):
            require(index < 50000 and len(line) <= 8_000_000, 'Journal read bound exceeded')
            require(line.endswith('\n'), 'Incomplete journal line')
            yield json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def cleanup(value):
    require(isinstance(value, dict) and value.get('ok') is True and
            not value.get('errors') and value.get('wait_timed_out') is False,
            'Worker cleanup did not succeed')


def outcome(record):
    game = record.get('game', record)
    result = game['outcome']
    terminal, cutoff = result.get('kind') == 'terminal', result.get('kind') == 'administrative_cutoff'
    require(terminal != cutoff and record.get('terminal') is terminal and record.get('cutoff') is cutoff,
            'Outcome/terminal/cutoff mismatch')
    winner = result.get('winner')
    require(record.get('winner') == winner, 'Winner summary mismatch')
    if cutoff:
        require(winner is None and record.get('learner_score') is None, 'Cutoff falsely scored')
        return (0., 1., 'cutoff')
    require(winner in (None, 'Full p1', 'Full p2'), 'Unknown winner')
    rewards = {s: .5 if winner is None else float(winner == 'Full ' + s) for s in ('p1', 'p2')}
    require(result.get('rewards') == rewards, 'Winner/reward mismatch')
    score = rewards[record['spec']['learner_side']]
    require(record.get('learner_score') == score, 'Learner score mismatch')
    return (score, score, 'draw' if winner is None else 'win' if score else 'loss')


def provenance(game, job):
    p = game['provenance']
    require(p.get('reference_commit') == PIN and p.get('split') == 'development' and
            p.get('swap') is job['swap'] and len(p.get('teams', [])) == 2 and
            all(t.get('partition') == 'development' for t in p['teams']), 'Game provenance mismatch')
    scenario = p.get('scenario', {})
    require(scenario.get('run_seed') == job['seed'] and scenario.get('episode_index') == job['episode'] and
            scenario.get('swap') is job['swap'], 'Game scenario coordinates mismatch')


def validate_step(command, before, after, *, candidate=False):
    actions, ids = command['actions'], command['request_ids']
    expected_sides = {s for s in ('p1', 'p2') if any(before['players'][s]['mask'])}
    require(set(actions) == set(ids) == expected_sides and actions, 'Step omitted or added actionable side')
    for side, action in actions.items():
        player = before['players'][side]
        require(type(action) is int and 0 <= action < 14 and player['mask'][action] is True and
                ids[side] == player['request_id'], 'Step action/mask/request identity mismatch')
    ack = after.get('submitted')
    require(isinstance(ack, list) and len(ack) == len(actions) and
            {r.get('side') for r in ack} == set(actions), 'Missing/duplicate acknowledgment')
    for row in ack:
        require(row.get('accepted') is True and row.get('action') == actions[row['side']],
                'Rejected or altered action; no redraw accepted')
        if candidate:
            require(row.get('request_id') == ids[row['side']], 'Candidate acknowledgment request mismatch')
    return ack


def candidate_journal(folder, game):
    side = game['spec']['learner_side']
    command = before = native = final = None
    chosen, decisions, actor_count = [], Counter(), 0
    previous_action, starts, closes, seen_ids = None, 0, 0, set()
    protocol, protocol_lines = hashlib.sha256(), 0
    for row in rows(folder / 'journal.jsonl'):
        kind = row.get('kind')
        if kind == 'hello':
            require(before is None and starts == 0 and row['data'].get('integration') == 'f44-metamon-player-v1'
                    and row['data'].get('reference_commit') == PIN, 'Candidate hello mismatch')
        elif kind == 'native-choice':
            require(command is None and native is None and before is not None and before['outcome'] is None,
                    'Duplicate or misplaced native choice')
            player = before['players'][side]
            require(any(player['mask']) and row.get('request_id') == player['request_id'] and
                    row['request_id'] not in seen_ids, 'Native inference on waiting/repeated request')
            decision, mapping = row['decision'], row['native_to_local']
            require(len(mapping) == 13 and all(type(x) is int and -1 <= x < 14 for x in mapping) and
                    {x for x in mapping if x >= 0} == {i for i, v in enumerate(player['mask']) if v},
                    'Native mapping does not exactly cover authoritative legal actions')
            probs, action = decision['probabilities'], decision['native_action']
            require(len(probs) == 13 and all(type(p) in (float, int) and math.isfinite(p) and p >= 0 for p in probs)
                    and math.isclose(sum(probs), 1., abs_tol=1e-5) and
                    all(probs[i] == 0 for i, local_action in enumerate(mapping) if local_action < 0) and
                    type(action) is int and 0 <= action < 13 and mapping[action] >= 0,
                    'Native probability/action legality mismatch')
            require(decision['timestep'] == actor_count and decision['previous_native_action'] == previous_action,
                    'Native timestep/previous action mismatch')
            require(actor_count or decision['reward_input'] == 0., 'First native reward was not reset')
            native = row
        elif kind == 'command':
            require(command is None, 'Unanswered command before next command')
            command = row
            if row['op'] == 'start':
                starts += 1
                job = game['spec']
                require(starts == 1 and row['run_seed'] == job['seed'] and row['episode_index'] == job['episode']
                        and row['swap'] is job['swap'] and row['split'] == 'development' and
                        row['external_side'] == side and row['baseline_side'] != side, 'Candidate start mismatch')
            elif row['op'] == 'step':
                require(before is not None and before['outcome'] is None, 'Step after outcome or before start')
                require((native is not None) == (side in row['actions']), 'Native choice/step inventory mismatch')
                if native:
                    require(row['actions'][side] == native['native_to_local'][native['decision']['native_action']]
                            and row['request_ids'][side] == native['request_id'], 'Native action changed before submission')
            elif row['op'] == 'cutoff':
                require(native is None and before['outcome'] is None and
                        all(before['players'][s]['phase'] == 'move' and any(before['players'][s]['mask'])
                            for s in ('p1', 'p2')) and before['players']['p1']['turn'] >= 240, 'Invalid cutoff boundary')
            elif row['op'] == 'close':
                closes += 1
                require(final is not None and native is None and closes == 1, 'Premature/repeated candidate close')
            else:
                raise ValueError('Unknown candidate command')
        elif kind == 'response':
            require(command is not None and row['op'] == command['op'], 'Response/command ordering mismatch')
            after, op = row['data'], row['op']
            if op == 'step':
                ack = validate_step(command, before, after, candidate=True)
                chosen.append({'actions': command['actions'], 'request_ids': command['request_ids'],
                    'native_choice': native['decision'] if native else None, 'submitted': ack})
                decisions.update(command['actions'].keys())
                if native:
                    seen_ids.add(native['request_id'])
                    previous_action = native['decision']['native_action']
                    actor_count += 1
                native = None
            if op in ('start', 'step'):
                external = after['external']
                require(external['side'] == side and external['schema_version'] == 'f34-external-player-v1',
                        'Foreign candidate protocol packet')
                for line in external['protocol']:
                    require(isinstance(line, str) and '\n' not in line and '\r' not in line and
                            not line.startswith('|split|'), 'Unsplit/private protocol boundary failure')
                    protocol.update((line + '\n').encode()); protocol_lines += 1
            if op in ('start', 'step', 'cutoff'):
                before = after
                if after['outcome'] is not None:
                    require(final is None, 'Repeated outcome')
                    final = after
            elif op == 'close':
                require(after == {'closed': True}, 'Close acknowledgment mismatch')
            command = None
        else:
            raise ValueError('Unknown candidate journal event')
    require(command is None and native is None and starts == closes == 1 and final is not None,
            'Incomplete candidate journal lifecycle')
    require(final['outcome'] == game['outcome'] and final['provenance'] == game['provenance'] and
            chosen == game['choices'], 'Candidate game and journal disagree')
    require(actor_count == game['native_timesteps'] == game['candidate_decisions'] == decisions[side] and
            sum(decisions.values()) == game['decisions'] == game['accepted_decisions'] and
            dict(decisions) == game['decisions_by_side'], 'Candidate journal decision count mismatch')
    require(protocol.hexdigest() == game['protocol_sha256'] and protocol_lines == game['protocol_lines'],
            'Candidate parsed protocol coverage mismatch')
    cleanup(read(folder / 'cleanup.json'))
    return sum(decisions.values()), actor_count


def control_journal(path):
    command = before = current = None
    games = {}
    for row in rows(path):
        if row.get('kind') == 'command':
            require(command is None, 'Unanswered control command')
            command = row
            if row['op'] == 'start':
                require(current is None or current['outcome'] is not None, 'Control restarted unfinished game')
                current = {'start': row, 'outcome': None, 'trace': [], 'frames': [], 'provenance': None}
            else:
                require(current is not None and current['outcome'] is None and row['op'] in ('step', 'cutoff'),
                        'Invalid control operation/lifecycle')
        elif row.get('kind') == 'response':
            require(command is not None and row['op'] == command['op'], 'Control response/command mismatch')
            after, op = row['data'], row['op']
            if op == 'start':
                current['provenance'] = after['provenance']
            elif op == 'step':
                validate_step(command, before, after)
                for side, action in command['actions'].items():
                    current['trace'].append([side, command['request_ids'][side], action])
                    current['frames'].append(before['players'][side]['mask'])
            elif op == 'cutoff':
                require(all(before['players'][s]['phase'] == 'move' and any(before['players'][s]['mask'])
                            for s in ('p1', 'p2')) and before['players']['p1']['turn'] >= 240 and
                        after['outcome']['kind'] == 'administrative_cutoff', 'Control cutoff boundary mismatch')
            before = after
            if after['outcome'] is not None:
                current['outcome'] = after['outcome']
                identity = current['provenance']['episode_id']
                require(identity not in games, 'Repeated control game identity')
                games[identity] = current
            command = None
        else:
            raise ValueError('Unknown control journal event')
    require(command is None and (current is None or current['outcome'] is not None), 'Incomplete control journal')
    return games


def summaries(records):
    counts, lower, upper = Counter(), 0., 0.
    for row in records:
        lo, hi, kind = outcome(row)
        lower += lo; upper += hi; counts[kind] += 1
    return {'games': len(records), 'wins': counts['win'], 'losses': counts['loss'],
        'draws': counts['draw'], 'cutoffs': counts['cutoff'], 'terminals': len(records) - counts['cutoff'],
        'win_equivalent_bounds': [lower / len(records), upper / len(records)],
        'decisions': sum(row.get('game', row)['decisions'] for row in records)}


def verify(receipt_path):
    receipt = read(receipt_path)
    require(receipt.get('status') == 'passed', 'Receipt is not passed')
    content = dict(receipt); expected = content.pop('content_hash')
    require(hashlib.sha256(canonical(content)).hexdigest() == expected, 'Receipt content hash mismatch')
    require(local(receipt['archived_receipt']).read_bytes() == Path(receipt_path).read_bytes(),
            'Archived receipt bytes differ')
    require(receipt['source_files'] == receipt['archived_source_files'], 'Live/archive source inventory mismatch')
    archive = local(receipt['archive_root'])
    require({str(p.relative_to(archive)) for p in archive.rglob('*') if p.is_file()} ==
            set(receipt['archived_source_files']), 'Frozen source archive additions/omissions')
    for name, expected in receipt['source_files'].items():
        require(sha(local(name)) == sha(archive / name) == expected, 'Live/frozen source changed: ' + name)
    evidence = receipt['evidence_files']
    for name, expected in evidence.items():
        require(sha(local(name)) == expected, 'Evidence changed: ' + name)
    for name in receipt['output_roots']:
        root = local(name)
        require(root.is_dir(), 'Missing output root')
        actual = {str(p.relative_to(ROOT)) for p in root.rglob('*') if p.is_file()}
        expected = {p for p in evidence if p.startswith(name.rstrip('/') + '/')}
        require(actual == expected, 'Output inventory additions/omissions: ' + name)
        require(not any('failure' in Path(p).name.lower() for p in actual), 'Scientific failure evidence present')
    for key in ('workflow_exit', 'driver_exit'):
        name = receipt[key]
        require(name in evidence and read(local(name)).get('exit_code') == 0, 'Missing successful ' + key)
    workflow = read(local(receipt['workflow_exit']))
    require(workflow.get('completed_stages') == ['candidate', 'controls'] and
            workflow.get('optimizer_steps') == 0, 'Incomplete workflow stage inventory')
    for stage in ('candidate', 'controls'):
        path = local(receipt['workflow_exit']).parent / (stage + '-science-exit.json')
        require(str(path.relative_to(ROOT)) in evidence, 'Unbound scientific stage exit')
        record = read(path)
        require(record.get('exit_code') == 0 and record.get('timed_out') is False and
                record.get('supervision_error') is None and record.get('survivors_before_cleanup') == [] and
                record.get('survivors_after_cleanup') == [] and record.get('all_observed_identities_absent') is True,
                'Scientific stage exit/ownership/cleanup mismatch: ' + stage)
    candidate, controls = local(receipt['candidate_root']), local(receipt['control_root'])
    for root in (candidate, controls):
        require(any(root == local(p) or root.is_relative_to(local(p)) for p in receipt['output_roots']),
                'Screen root outside exact output inventories')
    c_report, k_report = read(candidate / 'report.json'), read(controls / 'report.json')
    for report, count in ((c_report, 64), (k_report, 192)):
        require(report.get('status') == 'passed' and report.get('engineering') is False and
                report.get('games') == count and report.get('optimizer_steps') == 0 and
                report.get('all_workers_cleaned') is True, 'Incomplete scientific stage report')
    require(c_report.get('state_unchanged') is True and k_report.get('all_states_unchanged') is True and
            k_report.get('completed_seeds') == list(SEEDS), 'Frozen state or seed inventory mismatch')
    checkpoint = read(candidate / 'checkpoint.json')
    require(checkpoint['sha256'] == WEIGHTS == sha(local(checkpoint['path'])) and
            checkpoint['state_hash'] == c_report['checkpoint_state_hash'], 'Candidate checkpoint identity mismatch')
    c_launch, k_launch = read(candidate / 'launch.json'), read(controls / 'launch.json')
    plan_path = receipt['plan_path']
    require(plan_path in evidence and read(local(plan_path)).get('candidate') == POLICY and
            c_report.get('model') == POLICY and c_launch.get('plan_sha256') == sha(local(plan_path))
            and k_launch.get('plan_sha256') == sha(local(plan_path)), 'Exact admitted candidate/plan linkage mismatch')
    jobs = [spec(e, swap) for e in range(32) for swap in (False, True)]
    require(c_launch.get('specs') == k_launch.get('shared_specs') == jobs and
            c_launch.get('engineering') is False and k_launch.get('engineering') is False and
            c_launch.get('engineering_schedule_admission_bypass') is False and
            k_launch.get('engineering_schedule_admission_bypass') is False and
            c_launch.get('plan_sha256') == k_launch.get('plan_sha256') and
            c_launch.get('schedule_admission_sha256') == k_launch.get('schedule_admission_sha256') and
            k_launch.get('workers') == 8 and k_launch.get('control_seeds') == list(SEEDS), 'Launch/admission mismatch')
    candidate_records, native_calls, journal_decisions = [], 0, 0
    folders = sorted(p for p in candidate.glob('game-*') if p.is_dir())
    require(folders == [candidate / f'game-{i:03d}' for i in range(64)], 'Candidate game inventory mismatch')
    for job, folder in zip(jobs, folders):
        game = read(folder / 'game.json')
        require(game['spec'] == job and game.get('policy') == POLICY and game.get('rejections') == 0 and
                game.get('worker_cleanup_ok') is True and
                game.get('actor_seed') == seed('f44-native-actor-v1', 44261108, job['episode'], job['swap']),
                'Candidate game fixed identity mismatch')
        provenance(game, job); outcome(game)
        decisions, calls = candidate_journal(folder, game)
        journal_decisions += decisions; native_calls += calls
        candidate_records.append(game)
    require(c_report['decisions'] == journal_decisions and c_report['candidate_decisions'] == native_calls,
            'Candidate report/journal totals mismatch')
    control_records, control_decisions = {}, 0
    for host_seed in SEEDS:
        folder = controls / str(host_seed)
        report = read(folder / 'report.json')
        require(report.get('status') == 'passed' and report.get('games') == 64 and
                report.get('state_unchanged') is True and report.get('optimizer_steps') == 0,
                'Incomplete control seed report')
        cleanups = read(folder / 'cleanup.json')['workers']
        require(len(cleanups) == 8 and cleanups == report['cleanup'], 'Control cleanup inventory mismatch')
        for item in cleanups: cleanup(item)
        checkpoint = read(folder / 'checkpoint.json')
        for name, expected in checkpoint['files_sha256'].items():
            require(sha(local(name)) == expected, 'Sealed control checkpoint/report changed')
        journals = {}
        require(sorted(folder.glob('worker-*-requests.jsonl')) ==
                [folder / f'worker-{i}-requests.jsonl' for i in range(8)], 'Control journal inventory mismatch')
        for i in range(8):
            found = control_journal(folder / f'worker-{i}-requests.jsonl')
            require(not (set(found) & set(journals)), 'Control game repeated across workers')
            journals.update(found)
        require(len(journals) == 64, 'Control journals do not contain exactly 64 games')
        files = sorted(folder.glob('games-*.json'))
        require(files == [folder / f'games-{i:03d}.json' for i in range(0, 64, 8)], 'Control chunk inventory mismatch')
        records = []
        for first, path in zip(range(0, 64, 8), files):
            chunk = read(path)
            expected_jobs = [spec(j['episode'], j['swap'], host_seed) for j in jobs[first:first + 8]]
            require(chunk['specs'] == expected_jobs and len(chunk['games']) == 8, 'Control chunk spec/count mismatch')
            for expected_job, record in zip(expected_jobs, chunk['games']):
                require(record['spec'] == expected_job and record['policy'] == f'F41-control-{host_seed}-stochastic',
                        'Control game identity mismatch')
                game = record['game']; provenance(game, expected_job); outcome(record)
                require(game.get('eligible_learner_rows') == 0 and game.get('unavailable_choices') == 0 and
                        game.get('rejected_attempts') == [], 'Training/rejected choices in control screen')
                journal = journals.pop(game['provenance']['episode_id'])
                require(journal['provenance'] == game['provenance'] and journal['outcome'] == game['outcome'] and
                        journal['trace'] == [row[:3] for row in game['trace']], 'Control game/journal trace mismatch')
                require(len(journal['trace']) == game['decisions'] == game['accepted_decisions'],
                        'Control journal decision mismatch')
                actor_trace = [row for row in journal['trace'] if row[0] == expected_job['learner_side']]
                require(actor_trace == [[row['side'], row['request_id'], row['action']] for row in game['actor_trace']]
                        and len(actor_trace) == game['accepted_controlled_decisions'], 'Control actor trace join mismatch')
                control_decisions += len(journal['trace'])
                records.append(record)
        require(not journals, 'Unreported completed control games')
        control_records[host_seed] = records
    require(k_report['counts']['decisions'] == control_decisions, 'Control report/journal decision totals mismatch')
    result_path = receipt['result_path']
    require(result_path in evidence, 'Measured results are not receipt-bound')
    results = read(local(result_path))
    require(results.get('status') == 'passed' and results.get('evaluation_games') == 256 and
            results.get('optimizer_steps') == results.get('training_games') == results.get('self_play_games') == 0 and
            results.get('total_decisions') == journal_decisions + control_decisions and
            set(results.get('controls', {})) == {str(x) for x in SEEDS}, 'Measured results totals mismatch')
    for key, value in summaries(candidate_records).items():
        require(results['candidate'].get(key) == value, 'Measured candidate summary mismatch: ' + key)
    contrasts = results['contrasts']
    require(len(contrasts) == 3 and [c['control_seed'] for c in contrasts] == list(SEEDS), 'Contrast inventory mismatch')
    for host_seed, contrast in zip(SEEDS, contrasts):
        records = control_records[host_seed]
        for key, value in summaries(records).items():
            require(results['controls'][str(host_seed)].get(key) == value, 'Measured control summary mismatch: ' + key)
        family = []
        for ep in range(32):
            lows, highs = [], []
            for index in (2 * ep, 2 * ep + 1):
                cand, ctrl = candidate_records[index], records[index]
                require(cand['provenance'] == ctrl['game']['provenance'], 'Shared candidate/control schedules differ')
                cl, cu, _ = outcome(cand); kl, ku, _ = outcome(ctrl)
                lows.append(cl - ku); highs.append(cu - kl)
            family.append({'episode': ep, 'lower': sum(lows) / 2, 'upper': sum(highs) / 2})
        require(contrast.get('family_gains') == family and contrast.get('gain_bounds') ==
                [sum(g[k] for g in family) / 32 for k in ('lower', 'upper')] and
                contrast.get('paired_families') == 32, 'Paired contrast point/family bounds mismatch')
        interval = contrast['bonferroni_percentile_interval']
        require(len(interval) == 2 and all(type(v) in (float, int) and math.isfinite(v) for v in interval) and
                -1 <= interval[0] <= interval[1] <= 1, 'Invalid reported bootstrap interval')
    completion = local(receipt.get('completion_path', 'artifacts/reviews/f44-metamon-runtime-completion.json'))
    if completion.exists():
        require(read(completion).get('receipt_sha256') == sha(receipt_path), 'Completion receipt linkage mismatch')
    return {'status': 'passed', 'receipt_sha256': sha(receipt_path), 'source_files': len(receipt['source_files']),
        'archived_source_files': len(receipt['archived_source_files']), 'evidence_files': len(evidence),
        'evaluation_games': 256, 'candidate_games': 64, 'control_games': 192, 'control_seeds': list(SEEDS),
        'contrasts': 3, 'native_inference_calls_joined': native_calls,
        'candidate_decisions_joined': journal_decisions, 'control_decisions_joined': control_decisions,
        'no_missing_extra_rejected_or_resampled_actions': True, 'all_cleanup_and_states_confirmed': True,
        'completion_linkage_checked': completion.exists(), 'bootstrap_recomputed': False,
        'scope': 'Read-only byte/inventory, state-check reports, outcome/point-bound recomputation and complete recorded action/ack joins; no simulation/model inference or NumPy bootstrap replay.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, default=ROOT / 'artifacts/reports/f44-metamon-runtime.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Exclusive checker output already exists')
    require(not args.output.resolve().is_relative_to(ROOT / 'artifacts/reviews/f44-metamon-runtime'),
            'Postcheck output must be outside frozen review directory')
    started = time.perf_counter()
    try:
        result = verify(args.receipt)
    except BaseException as exc:
        exclusive(args.output, {'status': 'failed', 'error': repr(exc),
            'elapsed_seconds': time.perf_counter() - started})
        raise
    result['elapsed_seconds'] = time.perf_counter() - started
    exclusive(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
