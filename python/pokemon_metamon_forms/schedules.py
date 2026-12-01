"""Admit F45's exact fixed teams without instantiating battles or actors."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .screen import ROOT, canonical, digest, exclusive, specs, validate_plan

F41_MANIFEST = 'artifacts/reviews/f41-teacher-revival/admission/manifest.json'
F41_SHA256 = 'd302552df1a0838362a2ce5460264006848cafb8f4a97d317a3d757149ccfba2'
F42_MANIFEST = 'artifacts/reviews/f42-sampling-diagnostic/admission/manifest.json'
F44_RECEIPT = 'artifacts/reports/f44-metamon-runtime-failure.json'
F44_SHA256 = '75cbf733d84a230cf7d9b679575b9a6f893b35072f590e9fa779461f0aee1c65'
F44_SCHEDULE = 'artifacts/reviews/f44-metamon-runtime/schedule-admission-v2.json'
PRIOR_SCHEDULES = (
    'artifacts/reviews/f35-teacher-assisted/fixed-schedules-v1/team-identities.jsonl',
    'artifacts/reviews/f35-teacher-assisted/engineering-fixed-schedules-v1/team-identities.jsonl',
    'artifacts/reviews/f36-teacher-runtime/fixed-schedules-v1/team-identities.jsonl',
    'artifacts/reviews/f37-teacher-legality/fixed-schedules-v1/team-identities.jsonl',
    'artifacts/reviews/f41-teacher-revival/fixed-schedules-v1/team-identities.jsonl',
    'artifacts/reviews/f42-sampling-diagnostic-preparation/schedules/team-identities.jsonl',
)
RECEIPTS = tuple('artifacts/reports/' + name + '.json' for name in (
    'f35-teacher-assisted-failure', 'f36-teacher-runtime-failure',
    'f37-teacher-legality-failure', 'f41-teacher-revival', 'f42-sampling-diagnostic',
    'f44-metamon-runtime-failure'))
SOURCES = ('python/pokemon_metamon_forms/schedules.py', 'python/pokemon_metamon_forms/screen.py',
    'packages/teacher-assisted/schedules.mjs', 'packages/full-training/session.mjs',
    'packages/teacher-assisted/worker.mjs', 'packages/metamon-runtime/worker.mjs',
    'packages/showdown-panel/policy.mjs', 'packages/showdown-bot/policy.mjs')


def quarantine_keys(value):
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'quarantined_team_keys':
                if not isinstance(child, list) or not all(isinstance(item, str) for item in child):
                    raise ValueError('Malformed admitted quarantine list')
                found.update(child)
            else:
                found.update(quarantine_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.update(quarantine_keys(child))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Exclusive schedule admission already exists')
    started = time.perf_counter()
    plan = validate_plan(json.loads(args.plan.read_text()))
    source_hashes = {name: digest(ROOT / name) for name in SOURCES}
    source_hashes[str(args.plan.resolve().relative_to(ROOT))] = digest(args.plan)
    report = {'schema_version': 'f45-fixed-schedule-admission-v1', 'status': 'failed',
        'source_files': source_hashes, 'new_games': 0, 'new_model_inference_calls': 0,
        'new_optimizer_steps': 0}
    try:
        if digest(ROOT / F41_MANIFEST) != F41_SHA256:
            raise ValueError('F41 admission manifest drift')
        if digest(ROOT / F44_RECEIPT) != F44_SHA256:
            raise ValueError('Sealed F44 failure receipt drift')
        m41 = json.loads((ROOT / F41_MANIFEST).read_text())
        m42 = json.loads((ROOT / F42_MANIFEST).read_text())
        historical_hashes = {F41_MANIFEST: F41_SHA256, F42_MANIFEST: digest(ROOT / F42_MANIFEST)}
        bound = dict(m41['source_files']) | dict(m42['files_sha256'])
        for name in RECEIPTS:
            historical_hashes[name] = digest(ROOT / name)
            receipt = json.loads((ROOT / name).read_text())
            content_hash = receipt.pop('content_hash')
            if hashlib.sha256(canonical(receipt)).hexdigest() != content_hash:
                raise ValueError('Historical receipt content hash mismatch: ' + name)
            bound.update(receipt.get('source_files', {}))
            bound.update(receipt.get('evidence_files', {}))
        if bound.get(F42_MANIFEST) != historical_hashes[F42_MANIFEST]:
            raise ValueError('F42 admission is not bound by historical receipt')
        quarantine = quarantine_keys(m41['plan'])
        plans = [name for name in m41['source_files']
                 if name.startswith('contracts/') and name.endswith('/plan.json')]
        for name in plans:
            actual = digest(ROOT / name)
            if actual != m41['source_files'][name]:
                raise ValueError('Admitted quarantine plan changed: ' + name)
            historical_hashes[name] = actual
            quarantine.update(quarantine_keys(json.loads((ROOT / name).read_text())))
        prior = set(quarantine)
        prior_counts = {}
        for name in PRIOR_SCHEDULES:
            actual = digest(ROOT / name)
            if bound.get(name) != actual:
                raise ValueError('Historical identity metadata is not receipt-bound: ' + name)
            historical_hashes[name] = actual
            rows = [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
            keys = {team['team_key'] for row in rows for team in row['teams']}
            prior.update(keys)
            prior_counts[name] = {'families': len(rows), 'unique_team_keys': len(keys)}
        # Exclude the entire planned F44 scientific panel, not merely its
        # outcome-dependent completed prefix, plus every F44 engineering team.
        extra = [F44_SCHEDULE] + [
            f'artifacts/reviews/f44-metamon-runtime/engineering-candidate-v1/game-{i:03d}/game.json'
            for i in range(8)]
        for name in extra:
            actual = digest(ROOT / name)
            if bound.get(name) != actual:
                raise ValueError('F44 excluded identity is not receipt-bound: ' + name)
            historical_hashes[name] = actual
            value = json.loads((ROOT / name).read_text())
            rows = value['identities'] if name == F44_SCHEDULE else [value['provenance']]
            keys = {team['team_key'] for row in rows for team in row['teams']}
            prior.update(keys)
            prior_counts[name] = {'families': len(rows), 'unique_team_keys': len(keys)}
        profile_root = ROOT / 'artifacts/runs/f45-profile-engineering-v1'
        profile_report = json.loads((profile_root / 'report.json').read_text())
        if profile_report.get('status') != 'passed':
            raise ValueError('F45 profiling must be closed before fixed schedule admission')
        profile_games, profile_keys = 0, set()
        for path in sorted(profile_root.glob('cell-*/*.json')):
            value = json.loads(path.read_text())
            if not isinstance(value, dict) or not isinstance(value.get('games'), list):
                continue
            keys = {t['team_key'] for game in value['games'] for t in game['provenance']['teams']}
            profile_keys.update(keys)
            profile_games += len(value['games'])
            name = str(path.relative_to(ROOT))
            historical_hashes[name] = digest(path)
            prior_counts[name] = {'games': len(value['games']), 'unique_team_keys': len(keys)}
        if profile_games != profile_report['physical_games'] or not profile_keys:
            raise ValueError('Profiling games/excluded team inventory mismatch')
        historical_hashes[str((profile_root / 'report.json').relative_to(ROOT))] = digest(profile_root / 'report.json')
        prior.update(profile_keys)
        report['excluded_profile_games'] = profile_games
        report['excluded_profile_unique_team_keys'] = len(profile_keys)
        engineering_jobs = [{key: job[key] for key in ('seed', 'episode', 'split', 'swap')}
                            for job in specs(plan, engineering=True)[::2]]
        engineering = subprocess.run(['node', 'packages/teacher-assisted/schedules.mjs'], cwd=ROOT,
            input=canonical(engineering_jobs), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=180, check=False)
        if engineering.returncode:
            raise RuntimeError('F45 engineering identity generation failed')
        engineering_rows = [json.loads(line) for line in engineering.stdout.splitlines()]
        if len(engineering_rows) != 4:
            raise ValueError('Engineering identity family inventory mismatch')
        for job, row in zip(engineering_jobs, engineering_rows):
            if any(row.get(k) != v for k, v in job.items()) or len(row['teams']) != 2 or any(
                    t['partition'] != 'development' for t in row['teams']):
                raise ValueError('Engineering schedule coordinate/partition mismatch')
        engineering_keys = {t['team_key'] for row in engineering_rows for t in row['teams']}
        if len(engineering_keys) != 8 or engineering_keys & prior:
            raise ValueError('Engineering exact-team collision with history/quarantine; no replacement')
        prior.update(engineering_keys)
        report['engineering_identities'] = engineering_rows
        report['engineering_unique_team_keys'] = 8
        jobs = [{key: job[key] for key in ('seed', 'episode', 'split', 'swap')}
                for job in specs(plan)[::2]]
        proc = subprocess.run(['node', 'packages/teacher-assisted/schedules.mjs'], cwd=ROOT,
            input=canonical(jobs), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=180, check=False)
        report['generator'] = {'returncode': proc.returncode,
            'stderr': proc.stderr.decode(errors='replace'),
            'stdout_sha256': hashlib.sha256(proc.stdout).hexdigest()}
        if proc.returncode:
            raise RuntimeError('Frozen schedule generator failed')
        identities = [json.loads(line) for line in proc.stdout.splitlines()]
        if len(identities) != 32:
            raise ValueError('Fixed schedule family count changed')
        keys = []
        for job, row in zip(jobs, identities):
            if any(row.get(key) != value for key, value in job.items()) or len(row['teams']) != 2:
                raise ValueError('Fixed schedule order/coordinates/team inventory mismatch')
            if any(t['partition'] != 'development' for t in row['teams']):
                raise ValueError('Nondevelopment team in fixed screen')
            keys.extend(t['team_key'] for t in row['teams'])
        if len(set(keys)) != 64:
            raise ValueError('Repeated exact whole team within F45 screen; no replacement')
        collisions = sorted(set(keys) & prior)
        report['collisions'] = collisions
        if collisions:
            raise ValueError('Fixed F45 exact-team collision with prior/quarantine; no replacement')
        # Independently exercise officialPlan(..., true). This generates only
        # deterministic metadata and does not construct BattleStream/session.
        js = """import fs from 'node:fs';
import {officialPlan} from './packages/full-training/session.mjs';
for (const j of JSON.parse(fs.readFileSync(0,'utf8'))) {
 const p=officialPlan(j.episode,j.seed,j.split,true);
 process.stdout.write(JSON.stringify({...j,swap:true,mechanics_seed:p.seed,
 teams:p.teams.map(t=>({team_key:t.team_key,partition:t.partition,seed:t.seed}))})+'\\n');
}"""
        swaps = subprocess.run(['node', '--input-type=module', '-e', js], cwd=ROOT,
            input=canonical(jobs), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, check=False)
        report['swap_check'] = {'returncode': swaps.returncode,
            'stderr': swaps.stderr.decode(errors='replace'),
            'stdout_sha256': hashlib.sha256(swaps.stdout).hexdigest()}
        reverse = [json.loads(line) for line in swaps.stdout.splitlines()]
        if swaps.returncode or len(reverse) != 32:
            raise ValueError('Fixed swapped schedule metadata failed')
        for row, actual in zip(identities, reverse):
            if actual != (row | {'swap': True, 'teams': row['teams'][::-1]}):
                raise ValueError('Seat swap changed team identity/order or mechanics seed')
        for name, expected in (source_hashes | historical_hashes).items():
            if digest(ROOT / name) != expected:
                raise ValueError('Source/plan changed during schedule admission: ' + name)
        report.update(status='passed', jobs=jobs, identities=identities, swapped_identities=reverse,
            families=32, games_per_policy=64, policies=4, planned_total_games=256,
            historical_files=historical_hashes, prior_schedule_counts=prior_counts,
            admitted_quarantine_plan_count=len(plans), quarantine_team_keys=sorted(quarantine),
            unique_prior_or_quarantine_team_keys=len(prior), unique_f45_team_keys=len(set(keys)),
            all_policies_share_exact_schedule=True, exact_seat_swaps_checked=True,
            baseline_behavior={'shared_class': 'TeacherAssistedSession',
                'construction': "createActor('baseline-v1') -> makePolicy('heuristic', seed) -> chooseHeuristic",
                'baseline_rng_used': False,
                'reason': 'The heuristic branch returns before PRNG construction; the default seed is unused.',
                'limit': 'Same deterministic request/public-state rule, not equal actions on divergent learner trajectories.'},
            boundary='Exact ordered whole-team identity and admitted quarantine only; not held-out species, moves, sets, or distribution.',
            metadata_scope='F35/F36/F37/F41/F42/F44 full scientific and engineering identities, F45 engineering, and F41-admitted quarantine; no predecessor games rerun.',
            scientific_execution_authorized_by_this_record=False)
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - started
        exclusive(args.output, report)
        print(json.dumps({key: report.get(key) for key in
            ('status', 'families', 'unique_f45_team_keys', 'collisions', 'elapsed_seconds', 'error')}), flush=True)


if __name__ == '__main__':
    main()
