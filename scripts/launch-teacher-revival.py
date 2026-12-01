#!/usr/bin/env python3
"""Exclusive F41 owner with bounded supervision of its driver and descendants."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_teacher_revival.common import DEADLINE, before_deadline, verify_inputs
from pokemon_teacher_runtime.lifecycle import capture_tree
REVIEW = ROOT / 'artifacts/reviews/f41-teacher-revival'


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())


def cleanup(child, snapshot):
    from pokemon_teacher_runtime.lifecycle import terminate_tree
    try:
        return terminate_tree(child, snapshot=snapshot, grace_seconds=10, kill_wait_seconds=5)
    except BaseException as exc:
        errors = [repr(exc)]
        if child.poll() is None:
            try:
                child.terminate(); child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    child.kill(); child.wait(timeout=3)
                except BaseException as direct:
                    errors.append(repr(direct))
            except BaseException as direct:
                errors.append(repr(direct))
        return {'status': 'failed', 'root_pid': child.pid, 'returncode': child.poll(), 'errors': errors,
            'remaining_pids': [child.pid] if child.poll() is None else [],
            'live_descendants_at_cleanup': [], 'descendant_cleanup_unresolved': True}



def main():
    before_deadline()
    admitted = verify_inputs(REVIEW / 'admission')
    relative = 'artifacts/reviews/f41-teacher-revival-preparation/runtime-admission.json'
    timing = json.loads((ROOT / relative).read_text())
    if timing['status'] != 'passed' or time.time() + timing['projected_remaining_seconds'] > DEADLINE:
        raise TimeoutError('Full fixed F41 plan no longer fits remaining time')
    if relative not in admitted['source_files']:
        raise ValueError('Runtime admission is not frozen')
    started = time.time()
    write(REVIEW / 'launcher-claim.json', {'schema_version': 'f41-launcher-claim-v1',
        'pid': os.getpid(), 'started_unix': started})
    child, snapshot, error, cleaned, code = None, None, None, None, 1
    command = [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/run-teacher-revival.py')]
    try:
        with (REVIEW / 'driver-launch.json').open('x') as launch, (REVIEW / 'driver.log').open('xb') as log:
            child = subprocess.Popen(command, cwd=ROOT, env={**os.environ,
                'PYTHONPATH': str(ROOT / 'python'), 'JAX_PLATFORMS': 'cpu', 'OMP_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            json.dump({'schema_version': 'f41-driver-launch-v1', 'launcher_pid': os.getpid(),
                'driver_pid': child.pid, 'command': command, 'started_unix': started}, launch)
            launch.flush(); os.fsync(launch.fileno())
            while child.poll() is None:
                snapshot = capture_tree(child, snapshot)
                remaining = DEADLINE + 45 - time.time()
                if remaining <= 0:
                    raise TimeoutError('F41 driver exceeded cutoff plus bounded cleanup grace')
                try:
                    child.wait(timeout=min(1., remaining))
                except subprocess.TimeoutExpired:
                    pass
            code = child.returncode
    except BaseException as exc:
        error = repr(exc)
    finally:
        if child is not None:
            cleaned = cleanup(child, snapshot)
            if cleaned['status'] != 'passed' or cleaned.get('live_descendants_at_cleanup'):
                code = 1
        if error:
            code = 1
        write(REVIEW / 'driver-exit.json', {'schema_version': 'f41-driver-exit-v1',
            'exit_code': code, 'elapsed_seconds': time.time() - started, 'ended_unix': time.time(),
            'error': error, 'cleanup': cleaned})
    return code


if __name__ == '__main__':
    raise SystemExit(main())
