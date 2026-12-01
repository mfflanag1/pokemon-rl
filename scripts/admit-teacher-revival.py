#!/usr/bin/env python3
"""Freeze F41 only after readiness, source qualification and time admission."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_full_train.storage import atomic_json, digest, runtime
from pokemon_teacher_revival.common import bind_inputs, before_deadline, read, verify_inputs

REVIEW = ROOT / 'artifacts/reviews/f41-teacher-revival'
PREP = ROOT / 'artifacts/reviews/f41-teacher-revival-preparation'
PLAN = ROOT / 'contracts/teacher-revival-v1/plan.json'
PREDECESSORS = ('f35-teacher-assisted-failure', 'f37-teacher-legality-failure',
                'f39-online-continuation-failure')


def inventory():
    paths = set()
    for name in PREDECESSORS:
        rel = 'artifacts/reports/' + name + '.json'
        record = read(ROOT / rel)
        paths.add(rel)
        for source, expected in record['source_files'].items():
            if digest(ROOT / source) != expected:
                raise ValueError('Preserved input drift: ' + source)
            paths.add(source)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT / 'python/pokemon_teacher_revival').glob('*.py'))
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT / 'scripts').glob('*-teacher-revival.py'))
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT / 'tests').glob('test_f41_*.py'))
    paths.add(str(PLAN.relative_to(ROOT)))
    qualification_path = PREP / 'qualification-final.json'
    qualification = read(qualification_path)
    if qualification.get('status') != 'passed':
        raise ValueError('F41 qualification did not pass')
    for field in ('source_files', 'evidence_files'):
        for rel, expected in qualification[field].items():
            if digest(ROOT / rel) != expected:
                raise ValueError('Qualification binding drift: ' + rel)
            paths.add(rel)
    for rel in read(PLAN)['fixture_qualification_paths']:
        fixture = read(ROOT / rel)
        paths.add(rel)
        for field in ('source_files', 'evidence_files'):
            for item, expected in fixture.get(field, {}).items():
                if digest(ROOT / item) != expected:
                    raise ValueError('Historical fixture binding drift: ' + item)
                paths.add(item)
    paths.add(str(qualification_path.relative_to(ROOT)))
    paths.add(str((PREP / 'authorization.json').relative_to(ROOT)))
    return sorted(paths), qualification


def main():
    before_deadline()
    if REVIEW.exists():
        raise ValueError('F41 review/admission already exists; no overwrite or restart')
    for path in ('artifacts/runs/f41-teacher-data-v1', 'artifacts/runs/f41-teacher-revival-v1',
                 'artifacts/reports/f41-teacher-revival.json'):
        if (ROOT / path).exists():
            raise ValueError('Scientific output already exists: ' + path)
    plan = read(PLAN)
    paths, qualification = inventory()
    timing = read(PREP / 'runtime-admission.json')
    if timing.get('status') != 'passed' or timing.get('deadline_utc') != plan['deadline_utc']:
        raise ValueError('No measured runtime admission')
    current = datetime.now(timezone.utc).timestamp()
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    if current + timing['projected_remaining_seconds'] > deadline:
        raise TimeoutError('Full fixed plan no longer fits remaining authorized time')
    paths.append(str((PREP / 'runtime-admission.json').relative_to(ROOT)))
    spec = importlib.util.spec_from_file_location('f41_checker', ROOT / 'scripts/check-teacher-revival.py')
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    candidate = {'schema_version': 'f41-inputs-v1', 'plan': plan,
                 'source_files': {rel: digest(ROOT / rel) for rel in paths}, 'runtime': runtime()}
    checker.verify_execution(candidate, archives=False)
    input_hash = bind_inputs(REVIEW / 'admission', plan, paths, qualification)
    admitted = verify_inputs(REVIEW / 'admission')
    checker.verify_execution(admitted)
    result = {'schema_version': 'f41-launch-admission-v1', 'status': 'passed',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'input_hash': input_hash,
              'plan_sha256': digest(PLAN), 'source_files': len(admitted['source_files']),
              'deadline_utc': plan['deadline_utc'], 'scientific_stage_started': False}
    atomic_json(REVIEW / 'launch-admission.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true', required=True)
    parser.parse_args()
    main()
