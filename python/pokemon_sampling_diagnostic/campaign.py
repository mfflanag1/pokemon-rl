"""One fixed F42 frozen-checkpoint evaluation, sampled replay and measured report."""
from collections import Counter
import json
import os
import resource
import time

from pokemon_full_train.storage import ROOT, atomic_json, canonical, digest
from pokemon_structured_policy.common import admit_games, state_hash
from .common import (HERE, RUN, SEEDS, CELLS, read, exclusive, specs, load_cell,
                     verify_inputs, check_time, F41_RECEIPT, RECEIPT_SHA)
from .preparation import PREP, catalog
from .collector import Pool
from .statistics import analyze


def schedule_map():
    rows = [json.loads(line) for line in (PREP / 'schedules/team-identities.jsonl').read_text().splitlines()]
    return {(r['host_seed'], r['opponent'], r['episode']): r for r in rows}


def check_games(results, jobs, identities, seed, quarantine):
    if len(results) != len(jobs) or any(rows for rows, _ in results):
        raise ValueError('F42 game count or unexpected training rows')
    games = [g for _, g in results]
    admit_games(games, 'development', quarantine)
    for job, game in zip(jobs, games):
        if any(game[k] != job[k] for k in ('episode', 'swap', 'learner_side', 'opponent', 'split')):
            raise ValueError('F42 schedule coordinates changed')
        row = identities[(seed, job['opponent'], job['episode'])]
        teams = row['teams'][::-1] if job['swap'] else row['teams']
        if game['provenance']['teams'] != teams or game['provenance']['seed'] != row['mechanics_seed']:
            raise ValueError('F42 predeclared team/mechanics identity mismatch')
    return games


def load_panels(plan):
    panels = {}
    for seed in SEEDS:
        panels[str(seed)] = {}
        for cell in CELLS:
            panels[str(seed)][cell] = {}
            for opponent, pairs in plan['evaluation_pairs'].items():
                games = []
                for first in range(0, pairs, plan['pairs_per_chunk']):
                    chunk = read(RUN / str(seed) / cell / f'{opponent}-{first:03d}.json')
                    wanted = specs(plan, seed, opponent, first, min(plan['pairs_per_chunk'], pairs-first))
                    if chunk['specs'] != wanted or len(chunk['games']) != len(wanted):
                        raise ValueError('Recorded output schedule inventory mismatch')
                    games.extend(chunk['games'])
                panels[str(seed)][cell][opponent] = games
    return panels


def main():
    admitted, inherited = verify_inputs()
    plan, cat = admitted['plan'], catalog()
    launch = read(HERE / 'launcher-claim.json')
    deadline = launch['deadline_unix']
    check_time(deadline)
    exclusive(HERE / 'workflow-claim.json', {'pid': os.getpid(), 'started_unix': time.time(),
        'input_hash': digest(HERE / 'admission/manifest.json'), 'deadline_unix': deadline})
    RUN.mkdir(exist_ok=False)
    begun, count, replayed, completed = time.perf_counter(), 0, 0, []
    profiles, identities = [], schedule_map()
    quarantine = set(inherited['plan']['quarantined_team_keys'])
    try:
        for seed in SEEDS:
            for cell in CELLS:
                check_time(deadline)
                parameters, optimizer, identity = load_cell(seed, cell)
                folder = RUN / str(seed) / cell
                folder.mkdir(parents=True, exist_ok=False)
                exclusive(folder / 'checkpoint-identity.json', identity)
                cell_start, cell_profiles = time.perf_counter(), []
                with Pool(folder / 'workers', plan['workers'], cat, identity['mode'], deadline) as pool:
                    for opponent, pairs in plan['evaluation_pairs'].items():
                        for first in range(0, pairs, plan['pairs_per_chunk']):
                            check_time(deadline)
                            jobs = specs(plan, seed, opponent, first, min(plan['pairs_per_chunk'], pairs-first))
                            results, profile = pool.collect(parameters, jobs)
                            games = check_games(results, jobs, identities, seed, quarantine)
                            exclusive(folder / f'{opponent}-{first:03d}.json', {'specs': jobs,
                                'games': games, 'profile': profile, 'mode': identity['mode']})
                            count += len(games)
                            cell_profiles.append(profile)
                            atomic_json(RUN / 'progress.json', {'stage': 'evaluation', 'seed': seed,
                                'cell': cell, 'opponent': opponent, 'completed_pairs_in_panel': first + len(jobs)//2,
                                'evaluation_games': count, 'completed_cells': completed,
                                'elapsed_seconds': time.perf_counter() - begun})
                if state_hash(parameters, optimizer) != identity['state_hash']:
                    raise ValueError('Frozen parameter/Adam state changed')
                profiles.extend(cell_profiles)
                exclusive(folder / 'report.json', {'status': 'passed', 'elapsed_seconds': time.perf_counter()-cell_start,
                    'collection_seconds': sum(p['collection_seconds'] for p in cell_profiles),
                    'state_unchanged': True, 'games': 768, 'mode': identity['mode']})
                completed.append(f'{seed}/{cell}')
        if count != plan['expected_counts']['evaluation_games'] or len(completed) != 12:
            raise ValueError('Incomplete F42 scientific inventory')
        evaluation_seconds = time.perf_counter() - begun
        verify_inputs()
        replay_start = time.perf_counter()
        for seed in SEEDS:
            for cell in CELLS:
                check_time(deadline)
                parameters, optimizer, identity = load_cell(seed, cell)
                folder = HERE / 'sampled-verification' / str(seed) / cell
                with Pool(folder / 'workers', plan['workers'], cat, identity['mode'], deadline) as pool:
                    for opponent in plan['evaluation_pairs']:
                        original = read(RUN / str(seed) / cell / f'{opponent}-000.json')
                        results, profile = pool.collect(parameters, original['specs'][:2])
                        actual = check_games(results, original['specs'][:2], identities, seed, quarantine)
                        matches = canonical(actual) == canonical(original['games'][:2])
                        exclusive(folder / (opponent + '.json'), {'status': 'passed' if matches else 'failed',
                            'games': actual, 'specs': original['specs'][:2], 'profile': profile})
                        if not matches:
                            raise ValueError(f'F42 fresh same-capacity replay differs: {seed}/{cell}/{opponent}')
                        replayed += len(actual)
                        atomic_json(RUN / 'progress.json', {'stage': 'sampled-verification',
                            'evaluation_games': count, 'replayed_games': replayed,
                            'elapsed_seconds': time.perf_counter() - begun})
                if state_hash(parameters, optimizer) != identity['state_hash']:
                    raise ValueError('Replay changed frozen state')
        if replayed != plan['expected_counts']['sampled_replay_games']:
            raise ValueError('Incomplete replay inventory')
        exclusive(HERE / 'sampled-verification/report.json', {'status': 'passed', 'games': replayed,
            'workers': 8, 'production_workers': 8, 'exact_complete_game_equality': True,
            'elapsed_seconds': time.perf_counter()-replay_start})
        check_time(deadline)
        panels = load_panels(plan)
        analysis = analyze(panels, plan['statistics'])
        games = [g for seed in panels.values() for cell in seed.values() for panel in cell.values() for g in panel]
        action_types = Counter()
        for game in games:
            for row in game['actor_trace']:
                if row['side'] == game['learner_side']:
                    action_types['tera' if 4 <= row['action'] < 8 else 'switch' if row['action'] >= 8 else 'ordinary_move'] += 1
        report = {'status': 'passed', 'input_hash': digest(HERE / 'admission/manifest.json'),
            'counts': analysis['counts'] | {'sampled_replay_games': replayed, 'optimizer_steps': 0,
                'decision_attempts': sum(g['decisions'] for g in games),
                'accepted_decisions': sum(g['accepted_decisions'] for g in games),
                'rejected_attempts': sum(len(g['rejected_attempts']) for g in games)},
            'analysis': analysis, 'learner_action_attempt_types': dict(action_types),
            'seconds': {'evaluation': evaluation_seconds,
                'collection': sum(p['collection_seconds'] for p in profiles),
                'verification': time.perf_counter()-replay_start,
                'workflow': time.perf_counter()-begun},
            'peak_parent_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            'memory_scope': 'macOS parent peak RSS; excludes worker memory',
            'hardware_scope': 'CPU FP32 wall durations, not CPU-core seconds',
            'checkpoint_state_unchanged': True, 'publication_authorized': False}
        if report['counts']['evaluation_games'] != 9216 or report['counts']['total_contrasts'] != 60:
            raise ValueError('Final count mismatch')
        verify_inputs()
        exclusive(RUN / 'report.json', report)
        atomic_json(RUN / 'progress.json', {'stage': 'completed', 'evaluation_games': count,
            'replayed_games': replayed, 'completed_cells': completed})
        exclusive(HERE / 'stages-exit.json', {'exit_code': 0, 'ended_unix': time.time(),
            'elapsed_seconds': time.perf_counter()-begun, 'closed_worker_contexts': 24})
        evidence = {str(p.relative_to(ROOT)): digest(p) for base in [RUN, HERE / 'sampled-verification']
                    for p in sorted(base.rglob('*')) if p.is_file()}
        for p in [HERE/'stages-exit.json', HERE/'workflow-claim.json', HERE/'admission/manifest.json']:
            evidence[str(p.relative_to(ROOT))] = digest(p)
        receipt = {'schema_version': 'f42-sampling-diagnostic-receipt-v1', 'status': 'passed',
            'input_hash': digest(HERE / 'admission/manifest.json'), 'predecessor_receipt_sha256': RECEIPT_SHA,
            'summary_path': str((RUN/'report.json').relative_to(ROOT)), 'summary_sha256': digest(RUN/'report.json'),
            'evidence_files': evidence, 'all_seed_primary_passed': analysis['all_seed_primary_passed'],
            'learning_success_separate_from_execution': True, 'new_training_updates': 0,
            'claims': plan['limits']}
        import hashlib
        receipt['content_hash'] = hashlib.sha256(canonical(receipt)).hexdigest()
        target = ROOT / 'artifacts/reports/f42-sampling-diagnostic.json'
        exclusive(target, receipt)
        exclusive(HERE / 'f42-sampling-diagnostic-receipt.json', receipt)
        exclusive(HERE / 'completion.json', {'status': 'completed', 'receipt_sha256': digest(target),
            'input_hash': receipt['input_hash'], 'completed_unix': time.time()})
        exclusive(HERE / 'workflow-exit.json', {'exit_code': 0, 'ended_unix': time.time(),
            'receipt_sha256': digest(target), 'elapsed_seconds': time.perf_counter()-begun})
        print(json.dumps({'status': 'passed', 'games': count, 'replays': replayed,
            'all_seed_primary_passed': analysis['all_seed_primary_passed']}), flush=True)
    except BaseException as exc:
        unstarted = [f'{s}/{c}' for s in SEEDS for c in CELLS if not (RUN/str(s)/c).exists()]
        failure = {'status': 'failed', 'error': repr(exc), 'evaluation_games': count,
            'replayed_games': replayed, 'completed_cells': completed, 'unstarted_cells': unstarted,
            'elapsed_seconds': time.perf_counter()-begun}
        exclusive(RUN / 'failure.json', failure)
        if not (HERE / 'workflow-exit.json').exists():
            exclusive(HERE / 'workflow-exit.json', {'exit_code': 1, **failure})
        raise


if __name__ == '__main__':
    main()
