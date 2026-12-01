"""One bounded F45 screen. Reuse frozen process supervision; never resume/retry."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pokemon_metamon_runtime.workflow import supervise
from .screen import ROOT, digest, exclusive, remaining, validate_plan, load_schedule_admission


def verify_sources(path):
    """Small new manifest may reference sealed source maps without copying them."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get('status') != 'passed' or not manifest.get('source_files'):
        raise ValueError('F45 source admission did not pass')
    count = 0
    for group in ('source_files', 'qualification_files'):
        for name, expected in manifest.get(group, {}).items():
            target = (ROOT / name).resolve()
            if Path(name).is_absolute() or not target.is_relative_to(ROOT) or digest(target) != expected:
                raise ValueError('F45 admitted file changed: ' + name)
            count += 1
    for reference in manifest.get('source_manifest_references', []):
        target = (ROOT / reference['path']).resolve()
        if not target.is_relative_to(ROOT) or digest(target) != reference['sha256']:
            raise ValueError('Inherited manifest changed')
        inherited = json.loads(target.read_text())
        for group in reference.get('groups', ['source_files']):
            for name, expected in inherited[group].items():
                source = (ROOT / name).resolve()
                if Path(name).is_absolute() or not source.is_relative_to(ROOT) or digest(source) != expected:
                    raise ValueError('Inherited source changed: ' + name)
                count += 1
                archive_name = (inherited.get('source_archive_root') or inherited.get('archive_root')) if group == 'source_files' else None
                if archive_name:
                    archived = (ROOT / archive_name / name).resolve()
                    if not archived.is_relative_to(ROOT) or digest(archived) != expected:
                        raise ValueError('Inherited frozen source changed: ' + name)
                    count += 1
    return manifest, count


def partial_counts(run):
    """Count observed physical outcomes even when an eight-game chunk failed.

    A persisted start command establishes an attempt, not proof the worker
    started. Successful start responses and terminal/cutoff responses are
    reported separately. Malformed evidence leaves unstarted counts unknown.
    """
    run = Path(run)
    expected = {(episode, swap) for episode in range(32) for swap in (False, True)}
    policies = ('candidate', '7103', '8209', '9311')
    attempts, confirmed, completed, persisted = ({p: set() for p in policies} for _ in range(4))
    errors, allocated = [], set()

    def coordinate(value, *, command=False):
        if not isinstance(value, dict):
            raise ValueError('Game coordinate must be an object')
        key = (value.get('episode_index' if command else 'episode'), value.get('swap'))
        if (type(key[0]) is not int or type(key[1]) is not bool or key not in expected or
                value.get('run_seed' if command else 'seed') != 45261109 or
                value.get('split') != 'development'):
            raise ValueError('Unexpected fixed game coordinate')
        return key

    def problem(policy, path, exc, line=None):
        errors.append({'policy': policy, 'path': str(path), 'line': line, 'error': str(exc)})

    def journal(policy, path):
        current, pending, line_number = None, None, 0
        try:
            with path.open() as file:
                for line_number, line in enumerate(file, 1):
                    if not line.endswith('\n'):
                        raise ValueError('Incomplete final journal line; subsequent state unknown')
                    row = json.loads(line)
                    if row['kind'] in ('hello', 'native-choice'):
                        continue
                    if row['kind'] == 'command':
                        if pending is not None:
                            raise ValueError('Unanswered command before next command')
                        pending = row['op']
                        if pending == 'start':
                            current = coordinate(row, command=True)
                            if current in attempts[policy]:
                                raise ValueError('Repeated start coordinate; distinct-count summary is insufficient')
                            attempts[policy].add(current)
                    elif row['kind'] == 'response':
                        if pending != row['op']:
                            raise ValueError('Unmatched journal response')
                        if pending in ('start', 'step', 'cutoff'):
                            if current is None:
                                raise ValueError('Frame without a start coordinate')
                            frame = row['data']
                            scenario = frame['provenance']['scenario']
                            if coordinate({**scenario, 'split': frame['provenance']['split']}, command=True) != current:
                                raise ValueError('Frame/start coordinates differ')
                            if pending == 'start':
                                confirmed[policy].add(current)
                            result = frame.get('outcome')
                            if result is not None:
                                if not isinstance(result, dict) or result.get('kind') not in ('terminal', 'administrative_cutoff'):
                                    raise ValueError('Unknown outcome kind')
                                completed[policy].add(current)
                        pending = None
                    else:
                        raise ValueError('Unknown journal event')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problem(policy, path, exc, line_number)
        # A command without a response is expected evidence of an interrupted
        # game. Its start attempt remains counted, without inventing completion.

    for policy in policies:
        folder = run / ('candidate' if policy == 'candidate' else 'controls/' + policy)
        logs = sorted(folder.glob('game-*/journal.jsonl' if policy == 'candidate' else 'worker-*-requests.jsonl'))
        for path in logs:
            journal(policy, path)
        if policy == 'candidate':
            for folder_path in folder.glob('game-*'):
                try:
                    index = int(folder_path.name.removeprefix('game-'))
                    if not 0 <= index < 64:
                        raise ValueError('Unexpected allocated candidate folder')
                    allocated.add((index // 2, bool(index % 2)))
                except ValueError as exc:
                    problem(policy, folder_path, exc)
        summaries = sorted(folder.glob('game-*/game.json' if policy == 'candidate' else 'games-*.json'))
        for path in summaries:
            try:
                value = json.loads(path.read_text())
                for record in ([value] if policy == 'candidate' else value['games']):
                    key = coordinate(record['spec'])
                    if record.get('game', record)['outcome']['kind'] not in ('terminal', 'administrative_cutoff'):
                        raise ValueError('Persisted game has no completed outcome')
                    persisted[policy].add(key)
                    attempts[policy].add(key); confirmed[policy].add(key); completed[policy].add(key)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problem(policy, path, exc)
    encoded = lambda keys: [{'episode': ep, 'swap': sw} for ep, sw in sorted(keys)]
    affected = {row['policy'] for row in errors}
    return {'completed_games_by_policy': {p: len(completed[p]) for p in policies},
        'persisted_game_summaries_by_policy': {p: len(persisted[p]) for p in policies},
        'journal_completed_not_persisted_by_policy': {p: len(completed[p] - persisted[p]) for p in policies},
        'started_games_by_policy': {p: len(attempts[p]) for p in policies},
        'confirmed_started_games_by_policy': {p: len(confirmed[p]) for p in policies},
        'started_incomplete_games_by_policy': {p: len(attempts[p] - completed[p]) for p in policies},
        'unstarted_games_by_policy': {p: None if p in affected else 64 - len(attempts[p]) for p in policies},
        'unstarted_or_incomplete_games_by_policy': {p: None if p in affected else 64 - len(completed[p]) for p in policies},
        'completed_coordinates_by_policy': {p: encoded(completed[p]) for p in policies},
        'started_incomplete_coordinates_by_policy': {p: encoded(attempts[p] - completed[p]) for p in policies},
        'unstarted_coordinates_by_policy': {p: None if p in affected else encoded(expected - attempts[p]) for p in policies},
        'allocated_candidate_folders_without_start_evidence': len(allocated - attempts['candidate']),
        'accounting_complete': not errors, 'accounting_errors': errors,
        'started_definition': 'Distinct coordinates with recorded start commands or completed summaries; confirmed starts require a successful frame/summary.',
        'partial_evidence_not_a_comparison': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'schedule-admission', 'manifest', 'review', 'run'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    args = parser.parse_args()
    remaining(args.deadline_unix)
    admission, _ = verify_sources(args.manifest)
    for path in (args.plan, args.schedule_admission):
        name = str(path.resolve().relative_to(ROOT))
        if admission['source_files'].get(name) != digest(path):
            raise ValueError('Exact plan/schedule must be source-bound: ' + name)
    plan = validate_plan(json.loads(args.plan.read_text()))
    load_schedule_admission(args.schedule_admission, args.plan, plan)
    args.review.mkdir(parents=True, exist_ok=True)
    exclusive(args.review / 'workflow-claim.json', {'schema_version': 'f45-workflow-claim-v1',
        'pid': os.getpid(), 'started_unix': time.time(), 'deadline_unix': args.deadline_unix,
        'manifest_path': str(args.manifest.resolve().relative_to(ROOT)),
        'manifest_sha256': digest(args.manifest), 'plan_sha256': digest(args.plan),
        'schedule_admission_sha256': digest(args.schedule_admission),
        'run_root': str(args.run.resolve().relative_to(ROOT)), 'no_restarts': True,
        'paid_services_authorized': False})
    args.run.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='python', JAX_PLATFORMS='cpu',
        TORCHDYNAMO_DISABLE='1', METAMON_CACHE_DIR=str(ROOT / 'artifacts/vendor/metamon-f44-cache'),
        WANDB_MODE='disabled', HF_HUB_OFFLINE='1')
    fixed = ['--plan', str(args.plan), '--schedule-admission', str(args.schedule_admission),
        '--deadline-unix', str(args.deadline_unix)]
    stages = [
        ('candidate', ROOT / '.venv-metamon-f43/bin/python',
         ['-m', 'pokemon_metamon_forms.screen', *fixed, '--output', str(args.run / 'candidate')]),
        ('controls', ROOT / '.venv/bin/python',
         ['-m', 'pokemon_metamon_forms.control_screen', *fixed, '--output', str(args.run / 'controls')]),
        ('replays', ROOT / '.venv/bin/python',
         ['-m', 'pokemon_metamon_forms.check', '--replay', '--run', str(args.run),
          '--output', str(args.run / 'replays'), '--deadline-unix', str(args.deadline_unix)]),
        ('results', ROOT / '.venv/bin/python',
         ['-m', 'pokemon_metamon_forms.results', '--candidate', str(args.run / 'candidate'),
          '--controls', str(args.run / 'controls'), '--output', str(args.run / 'results.json')]),
    ]
    completed, started = [], time.perf_counter()
    try:
        for name, python, tail in stages:
            verify_sources(args.manifest)
            remaining(args.deadline_unix)
            command = [str(python), *tail]
            with (args.review / (name + '-science.log')).open('xb') as log:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                exclusive(args.review / (name + '-science-launch.json'), {'pid': proc.pid,
                    'pgid': proc.pid, 'command': command, 'started_unix': time.time(),
                    'deadline_unix': args.deadline_unix})
                outcome = supervise(proc, args.deadline_unix)
                exclusive(args.review / (name + '-science-exit.json'), outcome)
                if (outcome['exit_code'] != 0 or outcome['timed_out'] or outcome['supervision_error'] or
                        outcome['survivors_before_cleanup'] or not outcome['all_observed_identities_absent']):
                    raise RuntimeError(name + ' stage failed or cleanup unverified')
            report_path = args.run / ('results.json' if name == 'results' else name + '/report.json')
            report = json.loads(report_path.read_text())
            if report.get('status') != 'passed':
                raise ValueError('Missing passed stage report: ' + name)
            expected = {'candidate': 64, 'controls': 192, 'replays': 32, 'results': 256}[name]
            if report.get('evaluation_games' if name == 'results' else 'games') != expected:
                raise ValueError('Stage game inventory mismatch: ' + name)
            completed.append(name)
            verify_sources(args.manifest)
        exclusive(args.review / 'workflow-exit.json', {'status': 'passed', 'exit_code': 0,
            'completed_stages': completed, 'wall_seconds': time.perf_counter() - started,
            'ended_unix': time.time(), 'deadline_unix': args.deadline_unix, 'optimizer_steps': 0,
            'independent_postcheck_still_required': True})
    except BaseException as exc:
        failure = {'status': 'failed', 'exit_code': 1, 'error': repr(exc), 'completed_stages': completed,
            'unstarted_or_incomplete_stages': [s[0] for s in stages if s[0] not in completed],
            'wall_seconds': time.perf_counter() - started, 'ended_unix': time.time(),
            'deadline_unix': args.deadline_unix, **partial_counts(args.run)}
        exclusive(args.review / 'workflow-failure.json', failure)
        exclusive(args.review / 'workflow-exit.json', failure)
        raise


if __name__ == '__main__':
    main()
