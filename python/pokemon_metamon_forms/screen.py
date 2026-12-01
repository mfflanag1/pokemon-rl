"""F45 fixed, frozen Kakuna screening; no training, retries, or fallback choices.

Only player-visible external packets and that player's authoritative action mask
reach the adapter/model. Complete frames remain coordinator evidence. Importing
this module does not import torch, JAX, Metamon or start a worker.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SIDES = ('p1', 'p2')
SHOWDOWN_PIN = '942cda71d14bf0618bd57991708a2e2734b6daba'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        file.write(canonical(value) + b'\n')


def append(file, value):
    file.write(canonical(value).decode() + '\n')
    file.flush()


def derived_seed(*parts):
    # Match the inherited coordinator's seed encoding without importing JAX.
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], 'big')


def remaining(deadline):
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError('Expected finite absolute F45 execution cutoff')
    left = deadline - time.time()
    if left <= 0:
        raise TimeoutError('F45 execution cutoff reached; no new work admitted')
    return left


def validate_plan(plan):
    expected = {'target_format': 'gen9randombattle',
        'schedule_seed': 45261109, 'pairs': 32, 'swaps': [False, True], 'max_turns': 240,
        'split': 'development', 'opponent': 'baseline-v1', 'control_seeds': [7103, 8209, 9311],
        'control_mode': 'stochastic', 'control_workers': 8, 'total_evaluation_games': 256,
        'candidate_temperature': 1.0, 'candidate': 'Kakuna34-f45-cpu-forms-v1'}
    if (not isinstance(plan, dict) or plan.get('schema_version') !=
            'f45-metamon-forms-plan-v1' or
            any(plan.get(k) != v for k, v in expected.items())):
        raise ValueError('F45 fixed screening plan mismatch')
    if plan.get('engineering') != {'schedule_seed': 45261110, 'pairs': 4, 'scientific_reuse': False}:
        raise ValueError('F45 fixed engineering namespace mismatch')
    statistics = plan.get('statistics', {})
    if any(statistics.get(k) != v for k, v in {'resamples': 20000, 'seed': 45261111,
            'family_alpha': .05, 'family_size': 3}.items()):
        raise ValueError('F45 fixed statistics mismatch')
    replays = plan.get('replays', {})
    if any(replays.get(k) != v for k, v in {'episodes': [0, 8, 16, 24],
            'swaps': [False, True], 'candidate_games': 8, 'control_games': 24,
            'total_games': 32}.items()):
        raise ValueError('F45 fixed replay inventory mismatch')
    gate = plan.get('selection_gate', {})
    if any(gate.get(k) != v for k, v in {'minimum_lower_point_gain': .1,
            'adjusted_lower_bound_strictly_above': 0., 'maximum_cutoff_rate': .05,
            'all_three_controls_required': True, 'complete_valid_comparison_required': True}.items()):
        raise ValueError('F45 fixed policy-selection gate mismatch')
    return plan


def specs(plan, *, engineering=False, pairs=None):
    validate_plan(plan)
    if type(engineering) is not bool:
        raise ValueError('Engineering flag must be boolean')
    if engineering:
        count = 4 if pairs is None else pairs
        if type(count) is not int or not 1 <= count <= 4:
            raise ValueError('Engineering may use only the first 1..4 fixed pairs')
        seed = plan['engineering']['schedule_seed']
    else:
        if pairs is not None:
            raise ValueError('Scientific screening cannot override its fixed pair budget')
        count, seed = plan['pairs'], plan['schedule_seed']
    return [dict(seed=seed, episode=episode, max_turns=plan['max_turns'],
        split='development', swap=swap, opponent='baseline-v1',
        learner_side='p2' if swap else 'p1')
        for episode in range(count) for swap in (False, True)]


def load_schedule_admission(path, plan_path, plan):
    """Verify frozen metadata before any scientific model call or game starts."""
    if path is None:
        raise ValueError('Scientific screening requires --schedule-admission')
    record = json.loads(Path(path).read_text())
    if (record.get('schema_version') != 'f45-fixed-schedule-admission-v1' or
            record.get('status') != 'passed' or record.get('collisions') != [] or
            record.get('families') != 32 or record.get('unique_f45_team_keys') != 64):
        raise ValueError('Scientific schedule admission did not pass complete inventory')
    plan_rel = str(Path(plan_path).resolve().relative_to(ROOT))
    if record.get('source_files', {}).get(plan_rel) != digest(plan_path):
        raise ValueError('Schedule admission does not bind this exact plan revision')
    for name, expected in (record['source_files'] | record['historical_files']).items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError('Schedule admission source/history changed: ' + name)
    jobs = [{key: job[key] for key in ('seed', 'episode', 'split', 'swap')}
            for job in specs(plan)[::2]]
    if record.get('jobs') != jobs:
        raise ValueError('Schedule admission job coordinates/order changed')
    rows, swaps = record.get('identities'), record.get('swapped_identities')
    if not isinstance(rows, list) or not isinstance(swaps, list) or len(rows) != 32 or len(swaps) != 32:
        raise ValueError('Schedule admission must preserve both orientations of all 32 families')
    result, keys = {}, []
    for job, row, swapped in zip(jobs, rows, swaps):
        if (any(row.get(k) != v for k, v in job.items()) or len(row.get('teams', [])) != 2 or
                any(t.get('partition') != 'development' for t in row['teams']) or
                swapped != (row | {'swap': True, 'teams': row['teams'][::-1]})):
            raise ValueError('Schedule admission team/mechanics/seat swap mismatch')
        keys.extend(t['team_key'] for t in row['teams'])
        result[(job['episode'], False)] = row
        result[(job['episode'], True)] = swapped
    if len(set(keys)) != 64:
        raise ValueError('Schedule admission contains repeated exact teams')
    return result


def verify_provenance(frame, job, admitted_identity=None):
    provenance = frame['provenance']
    if (provenance.get('reference_commit') != SHOWDOWN_PIN or
            provenance.get('split') != 'development' or provenance.get('swap') is not job['swap'] or
            len(provenance.get('teams', [])) != 2 or
            any(team.get('partition') != 'development' for team in provenance['teams'])):
        raise ValueError('F45 simulator/build/partition/swap identity mismatch')
    scenario = provenance.get('scenario', {})
    if (scenario.get('episode_index') != job['episode'] or scenario.get('run_seed') != job['seed'] or
            scenario.get('swap') is not job['swap']):
        raise ValueError('F45 simulator episode/run-seed/swap identity mismatch')
    if admitted_identity is not None and (provenance['teams'] != admitted_identity['teams'] or
            provenance.get('seed') != admitted_identity['mechanics_seed']):
        raise ValueError('F45 simulator teams/mechanics differ from frozen schedule admission')
    return provenance


def run_game(runtime, job, folder, deadline, *, admitted_identity=None,
             policy='Kakuna34-f45-cpu-forms-v1'):
    """Run exactly one fresh game, preserving intent before authoritative ack."""
    from pokemon_worker_watch.transport import Worker
    from .adapter import MetamonAdapter
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    side = job['learner_side']
    other = 'p2' if side == 'p1' else 'p1'
    actor_seed = derived_seed('f45-native-actor-v1', job['seed'], job['episode'], job['swap'])
    actor = runtime.episode(actor_seed)
    adapter = MetamonAdapter(side=side,
        battle_tag=f"battle-gen9randombattle-f45-{job['seed']}-{job['episode']}-{int(job['swap'])}",
        observation_space=runtime.spec.observation_space, action_space=runtime.spec.action_space,
        reward_function=runtime.spec.reward_function)
    worker = None
    frame = None
    decisions = Counter()
    accepted = Counter()
    phases = Counter()
    choices = []
    pending = None
    cleanup = None
    error = None
    with (folder / 'journal.jsonl').open('x') as journal:
        try:
            remaining(deadline)
            worker = Worker(folder / 'worker', timeout=min(60., remaining(deadline)),
                command=['node', 'packages/metamon-runtime/worker.mjs'])
            if (worker.hello.get('integration') != 'f44-metamon-player-v1' or
                    worker.hello.get('reference_commit') != SHOWDOWN_PIN):
                raise ValueError('F45 worker handshake mismatch')
            append(journal, {'kind': 'hello', 'data': worker.hello})

            def request(op, **payload):
                worker.timeout = min(60., remaining(deadline))
                append(journal, {'kind': 'command', 'op': op, **payload})
                response = worker.request(op, **payload)
                append(journal, {'kind': 'response', 'op': op, 'data': response})
                remaining(deadline)
                return response

            frame = request('start', run_seed=job['seed'], episode_index=job['episode'],
                split='development', swap=job['swap'], external_side=side, baseline_side=other)
            provenance = verify_provenance(frame, job, admitted_identity)
            adapter.ingest(frame['external'])
            while frame['outcome'] is None:
                remaining(deadline)
                joint = all(frame['players'][s]['phase'] == 'move' and
                    any(frame['players'][s]['mask']) for s in SIDES)
                if joint and frame['players']['p1']['turn'] >= job['max_turns']:
                    frame = request('cutoff')
                    if frame['outcome']['kind'] != 'administrative_cutoff':
                        raise ValueError('F45 cutoff did not preserve unresolved outcome')
                    break
                if sum(decisions.values()) >= 10000:
                    raise RuntimeError('F45 per-game decision cap reached')
                actions, ids = {}, {}
                own = frame['players'][side]
                prepared = adapter.prepare(own['mask'])
                selected = None
                if prepared is not None:
                    remaining(deadline)
                    selected = actor.step(prepared)
                    # Persist the original sampled output before interpreting or
                    # submitting it. Rejections never cause another actor call.
                    append(journal, {'kind': 'native-choice', 'request_id': prepared.request_id,
                        'decision': selected, 'native_to_local': list(prepared.native_to_local)})
                    remaining(deadline)
                    actions[side] = adapter.map_action(selected['native_action'], prepared.request_id)
                    ids[side] = prepared.request_id
                opposing = frame['players'][other]
                if any(opposing['mask']):
                    action = frame['baseline_actions'][other]
                    if type(action) is not int or not 0 <= action < 14 or not opposing['mask'][action]:
                        raise ValueError('Invalid frozen baseline-v1 choice')
                    actions[other], ids[other] = action, opposing['request_id']
                if not actions:
                    raise RuntimeError('Nonterminal F45 frame has no actionable player')
                pending = {'actions': actions, 'request_ids': ids, 'native_choice': selected}
                for seat in actions:
                    decisions[seat] += 1
                    phases[frame['players'][seat]['phase']] += 1
                after = request('step', actions=actions, request_ids=ids)
                submitted = after.get('submitted')
                if (not isinstance(submitted, list) or len(submitted) != len(actions) or
                        {row.get('side') for row in submitted} != set(actions)):
                    raise ValueError('F45 missing/duplicate authoritative acknowledgment')
                for row in submitted:
                    seat = row['side']
                    if (row.get('action') != actions[seat] or row.get('request_id') != ids[seat] or
                            type(row.get('accepted')) is not bool):
                        raise ValueError('F45 authoritative acknowledgment identity mismatch')
                    if not row['accepted']:
                        raise RuntimeError('F45 choice rejected; no fallback, redraw, or retry')
                    if seat == side:
                        adapter.acknowledge(row)
                    accepted[seat] += 1
                choices.append({'actions': actions, 'request_ids': ids, 'native_choice': selected,
                    'submitted': submitted})
                pending = None
                frame = after
                # Ack must be checked before consuming the next private packet.
                adapter.ingest(frame['external'])
            outcome = frame['outcome']
            if outcome['kind'] not in ('terminal', 'administrative_cutoff'):
                raise ValueError('Unknown F45 outcome')
            result = {'policy': policy, 'spec': job,
                'actor_seed': actor_seed, 'provenance': provenance, 'outcome': outcome,
                'terminal': outcome['kind'] == 'terminal', 'cutoff': outcome['kind'] == 'administrative_cutoff',
                'winner': outcome['winner'], 'learner_score': outcome['rewards'][side]
                    if outcome['kind'] == 'terminal' else None,
                'decisions': sum(decisions.values()), 'decisions_by_side': dict(decisions),
                'candidate_decisions': decisions[side], 'accepted_decisions': sum(accepted.values()),
                'phases': dict(phases), 'choices': choices, 'rejections': 0,
                'native_timesteps': actor.timestep, 'inference_seconds': actor.inference_seconds,
                'protocol_lines': adapter.protocol_lines,
                'protocol_sha256': adapter.protocol_sha256.hexdigest(),
                'revival_requests': adapter.battle.revival_requests,
                'elapsed_seconds': time.perf_counter() - started}
            if actor.timestep != decisions[side] or accepted != decisions:
                raise ValueError('F45 model timestep/decision/acceptance accounting mismatch')
            request('close')
        except BaseException as exc:
            error = exc
            exclusive(folder / 'failure.json', {'status': 'failed', 'error': repr(exc), 'spec': job,
                'decisions_by_side': dict(decisions), 'accepted_by_side': dict(accepted),
                'pending': pending, 'last_frame': frame, 'choices': choices,
                'last_native_attempt': getattr(actor, 'last_attempt', None),
                'elapsed_seconds': time.perf_counter() - started})
            raise
        finally:
            if worker is not None:
                try:
                    cleanup = worker.close()
                except BaseException as exc:
                    if error is None:
                        raise
                    error.add_note('F45 worker cleanup: ' + repr(exc))
                finally:
                    exclusive(folder / 'cleanup.json', cleanup or worker.cleanup_result or
                        {'ok': False, 'error': 'No cleanup result'})
    result['worker_cleanup_ok'] = bool(cleanup and cleanup.get('ok'))
    if not result['worker_cleanup_ok']:
        raise RuntimeError('F45 worker cleanup not confirmed')
    exclusive(folder / 'game.json', result)
    return result


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--deadline-unix', required=True, type=float)
    parser.add_argument('--schedule-admission', type=Path)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--pairs', type=int)
    return parser.parse_args()


def main():
    args = arguments(__doc__)
    plan = validate_plan(json.loads(args.plan.read_text()))
    jobs = specs(plan, engineering=args.engineering, pairs=args.pairs)
    if not args.engineering and (plan['schema_version'] != 'f45-metamon-forms-plan-v1' or
            plan.get('candidate') != 'Kakuna34-f45-cpu-forms-v1'):
        raise ValueError('Science requires admitted v2 legal-conditioned candidate plan')
    identities = (None if args.engineering else
        load_schedule_admission(args.schedule_admission, args.plan, plan))
    remaining(args.deadline_unix)
    args.output.mkdir(parents=True, exist_ok=False)
    exclusive(args.output / 'launch.json', {'pid': os.getpid(), 'started_unix': time.time(),
        'deadline_unix': args.deadline_unix, 'plan_sha256': digest(args.plan),
        'engineering': args.engineering, 'specs': jobs,
        'schedule_admission_sha256': None if identities is None else digest(args.schedule_admission),
        'engineering_schedule_admission_bypass': args.engineering})
    started, games, runtime = time.perf_counter(), [], None
    try:
        from pokemon_metamon_runtime.runtime import KakunaRuntime, CHECKPOINT, CHECKPOINT_SHA256
        runtime = KakunaRuntime()
        exclusive(args.output / 'checkpoint.json', {'path': str(CHECKPOINT.relative_to(ROOT)),
            'sha256': CHECKPOINT_SHA256, 'state_hash': runtime.initial_state_hash,
            'load_seconds': runtime.load_seconds, 'tensor_keys': runtime.tensor_keys,
            'tensor_elements': runtime.tensor_elements})
        for index, job in enumerate(jobs):
            remaining(args.deadline_unix)
            games.append(run_game(runtime, job, args.output / f'game-{index:03d}', args.deadline_unix,
                admitted_identity=None if identities is None else identities[(job['episode'], job['swap'])],
                policy=plan['candidate']))
            exclusive(args.output / f'progress-{index + 1:03d}.json', {'completed_games': len(games),
                'elapsed_seconds': time.perf_counter() - started})
        final_hash = runtime.verify_frozen()
        if digest(CHECKPOINT) != CHECKPOINT_SHA256:
            raise ValueError('F45 checkpoint bytes changed')
        remaining(args.deadline_unix)
        report = {'status': 'passed', 'engineering': args.engineering,
            'games': len(games), 'terminals': sum(g['terminal'] for g in games),
            'cutoffs': sum(g['cutoff'] for g in games),
            'decisions': sum(g['decisions'] for g in games),
            'candidate_decisions': sum(g['candidate_decisions'] for g in games),
            'revival_requests': sum(g['revival_requests'] for g in games),
            'inference_seconds': sum(g['inference_seconds'] for g in games),
            'wall_seconds': time.perf_counter() - started, 'optimizer_steps': 0,
            'checkpoint_state_hash': final_hash, 'state_unchanged': True,
            'all_workers_cleaned': all(g['worker_cleanup_ok'] for g in games),
            'parent_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                (1024**2 if sys.platform == 'darwin' else 1024),
            'memory_scope': 'Parent peak only; excludes Node worker memory',
            'model': plan['candidate'], 'training_or_strength_claim': False}
        exclusive(args.output / 'report.json', report)
        print(json.dumps(report), flush=True)
    except BaseException as exc:
        exclusive(args.output / 'failure.json', {'status': 'failed', 'error': repr(exc),
            'completed_games': len(games), 'unstarted_or_incomplete_specs': jobs[len(games):],
            'wall_seconds': time.perf_counter() - started, 'optimizer_steps': 0})
        raise


if __name__ == '__main__':
    main()
