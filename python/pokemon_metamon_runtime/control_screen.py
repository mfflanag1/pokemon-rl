"""F44 sealed F41 controls on the candidate's exact fixed development schedules.

The read-only F42 Pool/load_cell/catalog methods are reused without F42's main,
schedule generator, admission, or deadline. Observation-only request journals
record timing/acknowledgments and stop the screen on any rejection.
"""
from collections import Counter
import json
import os
import resource
import sys
import time

from .screen import (arguments, append, digest, derived_seed, exclusive, remaining,
                     specs, validate_plan, verify_provenance, load_schedule_admission)


def instrument(pool, folder, deadline, identities=None):
    """Observe existing requests; never alter actions, frames, RNG or scheduling."""
    times, logs = {}, []
    for index, worker in enumerate(pool.workers):
        log = (folder / f'worker-{index}-requests.jsonl').open('x')
        logs.append(log)
        original = worker.request
        state = {'start': None, 'job': None, 'identity': None}

        def request(op, _original=original, _state=state, _log=log, **payload):
            remaining(deadline)
            if op == 'start':
                _state['start'], _state['job'] = time.perf_counter(), payload
            append(_log, {'kind': 'command', 'op': op, **payload})
            frame = _original(op, **payload)
            append(_log, {'kind': 'response', 'op': op, 'data': frame})
            if op == 'start':
                _state['identity'] = frame['provenance']['episode_id']
                job = {'seed': payload['run_seed'], 'episode': payload['episode_index'],
                    'swap': payload['swap']}
                verify_provenance(frame, job, None if identities is None else
                    identities[(job['episode'], job['swap'])])
            if op == 'step':
                submitted = frame.get('submitted')
                if (not isinstance(submitted, list) or len(submitted) != len(payload['actions']) or
                        {r.get('side') for r in submitted} != set(payload['actions'])):
                    raise ValueError('F44 control acknowledgment inventory mismatch')
                for row in submitted:
                    if (row.get('action') != payload['actions'][row['side']] or
                            row.get('accepted') is not True):
                        raise RuntimeError('F44 control choice rejected or changed; no retry')
            if op in ('start', 'step', 'cutoff') and frame.get('outcome') is not None:
                identity = _state['identity']
                if identity in times:
                    raise ValueError('Duplicate F44 control game outcome')
                times[identity] = time.perf_counter() - _state['start']
            remaining(deadline)
            return frame

        worker.request = request
    return times, logs


def main():
    args = arguments(__doc__)
    plan = validate_plan(json.loads(args.plan.read_text()))
    fixed = specs(plan, engineering=args.engineering, pairs=args.pairs)
    if not args.engineering and (plan['schema_version'] != 'f44-metamon-runtime-plan-v2' or
            plan.get('candidate') != 'Kakuna34-f44-cpu-legal-v1'):
        raise ValueError('Science requires admitted v2 legal-conditioned candidate plan')
    identities = (None if args.engineering else
        load_schedule_admission(args.schedule_admission, args.plan, plan))
    remaining(args.deadline_unix)
    args.output.mkdir(parents=True, exist_ok=False)
    exclusive(args.output / 'launch.json', {'pid': os.getpid(), 'started_unix': time.time(),
        'deadline_unix': args.deadline_unix, 'plan_sha256': digest(args.plan),
        'engineering': args.engineering, 'shared_specs': fixed,
        'control_seeds': plan['control_seeds'], 'workers': 8,
        'schedule_admission_sha256': None if identities is None else digest(args.schedule_admission),
        'engineering_schedule_admission_bypass': args.engineering})
    started, games, completed = time.perf_counter(), [], []
    try:
        from pokemon_sampling_diagnostic.collector import Pool
        from pokemon_sampling_diagnostic.common import load_cell
        from pokemon_sampling_diagnostic.preparation import catalog
        from pokemon_structured_policy.common import state_hash
        cat = catalog()
        profiles = []
        for seed in plan['control_seeds']:
            remaining(args.deadline_unix)
            folder = args.output / str(seed)
            folder.mkdir(exist_ok=False)
            parameters, optimizer, identity = load_cell(seed, 'control_stochastic')
            exclusive(folder / 'checkpoint.json', identity)
            jobs = [job | {'actor_seed': derived_seed('f44-control-actor-v1', seed, job['seed'])}
                for job in fixed]
            logs = []
            pool = None
            try:
                with Pool(folder / 'workers', 8, cat, 'stochastic', args.deadline_unix) as pool:
                    timings, logs = instrument(pool, folder, args.deadline_unix, identities)
                    # Four pairs per chunk preserve meaningful completed evidence
                    # if a later chunk fails; no partial chunk is retried.
                    for first in range(0, len(jobs), 8):
                        remaining(args.deadline_unix)
                        chunk = jobs[first:first + 8]
                        results, profile = pool.collect(parameters, chunk)
                        if len(results) != len(chunk) or any(rows for rows, _ in results):
                            raise ValueError('F44 control game count or unexpected training rows')
                        emitted = []
                        for job, (_, game) in zip(chunk, results):
                            if any(game.get(k) != job[k] for k in
                                    ('episode', 'swap', 'learner_side', 'split', 'opponent')):
                                raise ValueError('F44 control coordinates changed')
                            verify_provenance({'provenance': game['provenance']}, job,
                                None if identities is None else identities[(job['episode'], job['swap'])])
                            if game['unavailable_choices'] or game['rejected_attempts']:
                                raise ValueError('F44 control rejection entered a completed game')
                            terminal = game['outcome']['kind'] == 'terminal'
                            cutoff = game['outcome']['kind'] == 'administrative_cutoff'
                            if not terminal and not cutoff:
                                raise ValueError('Unknown F44 control outcome')
                            item = {'policy': f'F41-control-{seed}-stochastic', 'spec': job,
                                'game': game, 'terminal': terminal, 'cutoff': cutoff,
                                'winner': game['outcome']['winner'],
                                'learner_score': game['outcome']['rewards'][job['learner_side']]
                                    if terminal else None,
                                'elapsed_seconds': timings[game['provenance']['episode_id']]}
                            emitted.append(item)
                        exclusive(folder / f'games-{first:03d}.json', {'games': emitted,
                            'specs': chunk, 'profile': profile})
                        games.extend(emitted)
                        profiles.append(profile)
                if state_hash(parameters, optimizer) != identity['state_hash']:
                    raise ValueError('F44 control changed frozen checkpoint state')
                # load_cell verifies sealed checkpoint/report bytes again.
                _, _, after = load_cell(seed, 'control_stochastic')
                if after != identity:
                    raise ValueError('F44 control checkpoint identity changed')
                cleanup = [worker.cleanup_result for worker in pool.workers]
                if len(cleanup) != 8 or any(not row or not row.get('ok') for row in cleanup):
                    raise ValueError('F44 control worker cleanup not confirmed')
                exclusive(folder / 'report.json', {'status': 'passed', 'games': len(jobs),
                    'state_unchanged': True, 'cleanup': cleanup, 'optimizer_steps': 0})
                completed.append(seed)
            finally:
                for log in logs:
                    log.close()
                if pool is not None:
                    exclusive(folder / 'cleanup.json', {'workers':
                        [worker.cleanup_result for worker in pool.workers]})
        counts = Counter(terminal=sum(g['terminal'] for g in games), cutoff=sum(g['cutoff'] for g in games),
            decisions=sum(g['game']['decisions'] for g in games),
            controlled_decisions=sum(g['game']['accepted_controlled_decisions'] for g in games))
        remaining(args.deadline_unix)
        report = {'status': 'passed', 'engineering': args.engineering, 'games': len(games),
            'completed_seeds': completed, 'counts': dict(counts), 'optimizer_steps': 0,
            'wall_seconds': time.perf_counter() - started,
            'collection_seconds': sum(p['collection_seconds'] for p in profiles),
            'encode_infer_sync_seconds': sum(p['encode_infer_sync_seconds'] for p in profiles),
            'all_states_unchanged': True, 'all_workers_cleaned': True,
            'parent_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                (1024**2 if sys.platform == 'darwin' else 1024),
            'memory_scope': 'Parent peak only; excludes Node workers'}
        exclusive(args.output / 'report.json', report)
        print(json.dumps(report), flush=True)
    except BaseException as exc:
        exclusive(args.output / 'failure.json', {'status': 'failed', 'error': repr(exc),
            'completed_games': len(games), 'completed_seeds': completed,
            'unstarted_or_incomplete_seeds': [s for s in plan['control_seeds'] if s not in completed],
            'wall_seconds': time.perf_counter() - started, 'optimizer_steps': 0})
        raise


if __name__ == '__main__':
    main()
