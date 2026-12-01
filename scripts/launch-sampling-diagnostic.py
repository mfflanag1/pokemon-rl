#!/usr/bin/env python3
"""Exclusive, bounded owner of one F42 evaluation process and its descendants."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_sampling_diagnostic.common import HERE, read, exclusive, verify_inputs
from pokemon_teacher_runtime.lifecycle import capture_tree, terminate_tree


def main():
    admitted, _ = verify_inputs()
    started = time.time()
    deadline = started + admitted['plan']['execution_cap_seconds']
    exclusive(HERE / 'launcher-claim.json', {'pid': os.getpid(), 'started_unix': started,
        'deadline_unix': deadline})
    child = snapshot = error = cleaned = None
    code = 1
    try:
        command = [str(ROOT / '.venv/bin/python'), '-m', 'pokemon_sampling_diagnostic.campaign']
        with (HERE / 'driver.log').open('xb') as log:
            child = subprocess.Popen(command, cwd=ROOT, env={**os.environ,
                'PYTHONPATH': str(ROOT / 'python'), 'JAX_PLATFORMS': 'cpu',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            exclusive(HERE / 'driver-launch.json', {'launcher_pid': os.getpid(), 'driver_pid': child.pid,
                'command': command, 'started_unix': started, 'deadline_unix': deadline})
            while child.poll() is None:
                snapshot = capture_tree(child, snapshot)
                if time.time() >= deadline + 30:
                    raise TimeoutError('F42 execution cap plus cleanup grace exhausted')
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            code = child.returncode
    except BaseException as exc:
        error = repr(exc)
    finally:
        if child is not None:
            try:
                cleaned = terminate_tree(child, snapshot=snapshot, grace_seconds=10, kill_wait_seconds=5)
            except BaseException as exc:
                cleaned = {'status': 'failed', 'error': repr(exc), 'descendant_cleanup_unresolved': True}
            if cleaned['status'] != 'passed' or cleaned.get('live_descendants_at_cleanup'):
                code = 1
        if error:
            code = 1
        exclusive(HERE / 'driver-exit.json', {'exit_code': code, 'error': error, 'cleanup': cleaned,
            'elapsed_seconds': time.time()-started, 'ended_unix': time.time()})
    return code


if __name__ == '__main__':
    raise SystemExit(main())
