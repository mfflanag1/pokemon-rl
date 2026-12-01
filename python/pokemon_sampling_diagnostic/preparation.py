"""Discarded engineering checks and deterministic schedule inspection for F42."""
import argparse
import subprocess
import time

from pokemon_full_train.storage import ROOT, canonical, digest, runtime
from pokemon_terminal_matchup.features import validate_catalog
from pokemon_structured_policy.common import admit_games, state_hash
from .common import (CONTRACT, HERE, SEEDS, CELLS, F41_ADMISSION, ADMISSION_SHA,
                     read, exclusive, specs, load_cell, verify_predecessor)
from .collector import Pool

PREP = ROOT / 'artifacts/reviews/f42-sampling-diagnostic-preparation'
CATALOG = ROOT / 'artifacts/reviews/f17-switch-audit/public-catalog.json'
CATALOG_SHA = 'e218bfd4f4dc377ef6654b2e859f01896d082e6a9a900eebe5bf80e4dcb29510'


def catalog():
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError('Catalog drift')
    result = read(CATALOG)
    validate_catalog(result)
    return result


def preflight():
    inherited = verify_predecessor()
    plan, cat = read(CONTRACT), catalog()
    output = PREP / 'preflight-v2'
    output.mkdir(exist_ok=False)
    begun, count, parity, replayed = time.time(), 0, 0, 0
    deadline = begun + 600
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in
        sorted((ROOT / 'python/pokemon_sampling_diagnostic').glob('*.py'))}
    try:
        for seed in SEEDS:
            for cell in CELLS:
                parameters, optimizer, identity = load_cell(seed, cell)
                folder = output / str(seed) / cell
                with Pool(folder / 'workers', 8, cat, identity['mode'], deadline) as pool:
                    for opponent in plan['evaluation_pairs']:
                        jobs = specs(plan, seed, opponent, 0, 1, engineering=True)
                        results, profile = pool.collect(parameters, jobs)
                        if len(results) != 2 or any(rows for rows, _ in results):
                            raise ValueError('Engineering evaluation row/game inventory')
                        games = [game for _, game in results]
                        admit_games(games, 'development', set(inherited['plan']['quarantined_team_keys']))
                        exclusive(folder / (opponent + '.json'), {'specs': jobs, 'games': games, 'profile': profile})
                        count += len(games)
                    if identity['mode'] == 'stochastic':
                        arm = cell.split('_')[0]
                        original = read(ROOT / f'artifacts/runs/f41-teacher-revival-v1/{seed}/{arm}/final/baseline-v1-000.json')
                        results, profile = pool.collect(parameters, original['specs'][:2])
                        if any(rows for rows, _ in results) or canonical([g for _, g in results]) != canonical(original['games'][:2]):
                            raise ValueError('Original F41 stochastic game parity')
                        exclusive(folder / 'original-parity.json', {'specs': original['specs'][:2],
                            'games': [g for _, g in results], 'profile': profile})
                        parity += len(results)
                with Pool(folder / 'fresh-worker-replay', 8, cat, identity['mode'], deadline) as pool:
                    for opponent in plan['evaluation_pairs']:
                        original = read(folder / (opponent + '.json'))
                        results, profile = pool.collect(parameters, original['specs'])
                        exclusive(folder / (opponent + '-replay.json'), {'games': [g for _, g in results], 'profile': profile})
                        if any(rows for rows, _ in results) or canonical([g for _, g in results]) != canonical(original['games']):
                            raise ValueError('Engineering same-capacity fresh-worker replay differs')
                        replayed += len(results)
                if state_hash(parameters, optimizer) != identity['state_hash']:
                    raise ValueError('Engineering changed frozen checkpoint state')
        if (count, parity, replayed) != (96, 12, 96):
            raise ValueError('Engineering fixed count mismatch')
        verify_predecessor()
        if any(digest(ROOT / p) != h for p, h in source_hashes.items()):
            raise ValueError('F42 source changed during engineering preflight')
        result = {'status': 'passed', 'fresh_engineering_games': count,
            'original_stochastic_parity_games': parity, 'optimizer_updates': 0,
            'fresh_worker_replay_games': replayed,
            'elapsed_seconds': time.time() - begun, 'runtime': runtime(),
            'pinned_build': 'Verified unchanged through inherited admission; no simulator rebuild.',
            'scientific_data_reuse': False,
            'source_files': source_hashes}
        exclusive(output / 'report.json', result)
        return result
    except BaseException as exc:
        exclusive(output / 'failure.json', {'status': 'failed', 'error': repr(exc),
            'fresh_engineering_games': count, 'parity_games': parity, 'elapsed_seconds': time.time() - begun})
        raise


def schedules():
    inherited = verify_predecessor()
    plan = read(CONTRACT)
    output = PREP / 'schedules'
    output.mkdir(exist_ok=False)
    jobs = []
    for seed in SEEDS:
        for opponent, pairs in plan['evaluation_pairs'].items():
            for spec in specs(plan, seed, opponent, 0, pairs)[::2]:
                jobs.append({k: spec[k] for k in ('seed', 'episode', 'split', 'swap')} |
                            {'host_seed': seed, 'opponent': opponent})
    begun = time.time()
    with (output / 'team-identities.jsonl').open('xb') as out, (output / 'stderr.log').open('xb') as err:
        result = subprocess.run(['node', 'packages/teacher-assisted/schedules.mjs'], cwd=ROOT,
            input=canonical(jobs), stdout=out, stderr=err, timeout=300, check=True)
    import json
    records = [json.loads(line) for line in (output / 'team-identities.jsonl').read_text().splitlines()]
    previous = [json.loads(line) for line in (F41_ADMISSION.parent / 'fixed-schedules-v1/team-identities.jsonl').read_text().splitlines()]
    forbidden = {t['team_key'] for r in previous for t in r['teams']} | set(inherited['plan']['quarantined_team_keys'])
    if len(records) != 1152 or len(records) != len(jobs):
        raise ValueError('Fixed F42 schedule inventory')
    keys, collisions = set(), []
    for job, record in zip(jobs, records):
        if any(record[k] != v for k, v in job.items()) or len(record['teams']) != 2:
            raise ValueError('Schedule coordinate mismatch')
        for team in record['teams']:
            if team['partition'] != 'development':
                raise ValueError('Reserved/train partition entered evaluation')
            if team['team_key'] in forbidden:
                collisions.append(team['team_key'])
            keys.add(team['team_key'])
    if collisions:
        exclusive(output / 'failure.json', {'status': 'failed', 'collisions': collisions, 'replacement': False})
        raise ValueError('Fixed evaluation intersects prior F41 teams/quarantine; no replacement')
    report = {'status': 'passed', 'pairs': len(records), 'unique_team_keys': len(keys),
        'prior_f41_and_quarantine_intersections': [], 'elapsed_seconds': time.time() - begun,
        'identity_scope': 'Exact ordered whole-team identity; not unseen species or held-out team-distribution evidence.',
        'identities_sha256': digest(output / 'team-identities.jsonl')}
    exclusive(output / 'report.json', report)
    return report


def freeze():
    inherited = verify_predecessor()
    for p in [PREP / 'preflight-v2/report.json', PREP / 'schedules/report.json', PREP / 'qualification-v2.json', PREP / 'review-dispositions.json']:
        if read(p)['status'] != 'passed':
            raise ValueError('Required qualification did not pass: ' + str(p))
    for p in [PREP / 'preflight-v2/report.json', PREP / 'qualification-v2.json']:
        for rel, expected in read(p)['source_files'].items():
            if digest(ROOT / rel) != expected:
                raise ValueError('Qualification was for different source bytes: ' + rel)
    HERE.mkdir(exist_ok=False)
    files = list((ROOT / 'python/pokemon_sampling_diagnostic').glob('*.py'))
    files += list((ROOT / 'tests').glob('test_f42*.py'))
    files += [ROOT / 'scripts/launch-sampling-diagnostic.py', CONTRACT, CATALOG,
              ROOT / 'artifacts/reviews/f41-teaching-signal-audit-v1/audit-receipt.json']
    files += [p for p in PREP.rglob('*') if p.is_file()]
    hashes = {}
    for p in sorted(set(files)):
        rel = str(p.relative_to(ROOT))
        target = HERE / 'admission/source' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as out:
            out.write(p.read_bytes())
        hashes[rel] = digest(p)
    body = {'schema_version': 'f42-admission-v1', 'plan': read(CONTRACT), 'runtime': runtime(),
        'inherited_admission_sha256': ADMISSION_SHA, 'inherited_files': len(inherited['source_files']),
        'files_sha256': hashes}
    exclusive(HERE / 'admission/manifest.json', body)
    return {'status': 'passed', 'input_hash': digest(HERE / 'admission/manifest.json'), 'new_bound_files': len(hashes)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'schedules', 'freeze'))
    args = parser.parse_args()
    print(globals()[args.action](), flush=True)
