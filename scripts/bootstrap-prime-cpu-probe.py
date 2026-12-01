#!/usr/bin/env python3
"""Install the pinned Linux runtime and run only the approved F47 engineering plan.

No Prime API access or credentials. The local supervisor owns instance deletion.
This file is importable for fake-download tests; execution requires Linux x86_64
and an exact, user-approved plan binding supplied by the local supervisor.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import stat
import subprocess
import sys
import time
import traceback
import urllib.request

PREPARED = 'artifacts/reviews/f47-prime-cpu-preparation'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def verify_payload(root, allowed_extra_files=()):
    manifest = read(root / 'payload-manifest.json')
    extras = set(allowed_extra_files) | {'payload-manifest.json'}
    require(all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in extras), 'Unsafe extra path')
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Linked payload entry: ' + str(path.relative_to(root)))
        require(path.is_file() or path.is_dir(), 'Nonregular payload entry: ' + str(path.relative_to(root)))
        if path.is_file():
            actual.add(str(path.relative_to(root)))
    require(actual == set(manifest['files']) | extras, 'Unexpected or missing payload inventory')
    for name, item in manifest['files'].items():
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe payload path')
        path = root / rel
        require(path.is_file() and not path.is_symlink(), 'Missing/linked payload file: ' + name)
        require(sha(path) == item['sha256'], 'Payload hash mismatch: ' + name)
        require(path.stat().st_size == item['size_bytes'] and stat.S_IMODE(path.stat().st_mode) == item['mode'],
                'Payload size/mode mismatch: ' + name)
    return manifest


def validate_authorization(root, authorization, current=None):
    current = time.time() if current is None else current
    auth = read(authorization)
    plan = root / PREPARED / 'probe-prepared/plan.json'
    require(auth.get('user_approved') is True and auth.get('purpose') == 'f47-cpu-throughput-only',
            'Separate explicit approval required')
    require(auth.get('plan_sha256') == sha(plan), 'Approved plan binding mismatch')
    stamp = datetime.fromisoformat(auth['deadline_utc'].replace('Z', '+00:00'))
    require(stamp.tzinfo is not None and stamp.utcoffset().total_seconds() == 0, 'UTC deadline required')
    require(stamp.timestamp() > current, 'Authorization expired')
    return stamp.timestamp()


def download(item, destination, deadline):
    require(item['url'].startswith('https://'), 'HTTPS runtime URL required')
    require(not destination.exists(), 'Exclusive runtime download required')
    require(time.time() < deadline, 'Install deadline exceeded')
    with urllib.request.urlopen(item['url'], timeout=min(30, max(1, deadline - time.time()))) as source:
        with destination.open('xb') as target:
            while True:
                require(time.time() < deadline, 'Install deadline exceeded')
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)
    require(sha(destination) == item['sha256'], 'Runtime download SHA256 mismatch')


def command(argv, deadline, *, cwd, env):
    remaining = deadline - time.time()
    require(remaining > 0, 'No new work after deadline')
    process = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True)
    try:
        code = process.wait(timeout=remaining)
        if code:
            raise subprocess.CalledProcessError(code, argv)
    finally:
        # Each bounded command owns a process group. Clear any grandchildren even
        # when its leader exited or the bootstrap received its outer TERM signal.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def main(root, authorization, output):
    started = time.monotonic()
    require(root.is_absolute() and authorization.is_absolute() and output.is_absolute(), 'Absolute paths required')
    require(output.is_relative_to(root), 'Output must be inside private payload directory')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Linux x86_64 instance required')
    deadline = validate_authorization(root, authorization)
    require(authorization.is_relative_to(root), 'Authorization must be in the private payload directory')
    manifest = verify_payload(root, (str(authorization.relative_to(root)), 'payload.tar',
                                    str((output / 'bootstrap.log').relative_to(root))))
    config = read(root / PREPARED / 'linux-runtime-lock.json')
    require(config['python_version'] == '3.14.3' and config['node_version'] == 'v25.6.1', 'Runtime pin drift')
    wheels = root / PREPARED / 'linux-requirements.lock'
    require(sha(wheels) == config['wheel_lock_sha256'], 'Wheel lock mismatch')
    install_stop = min(deadline, time.time() + 1800)
    runtime = root / '.runtime'
    runtime.mkdir(exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               JAX_PLATFORMS='cpu', JAX_ENABLE_X64='0', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', GIT_OPTIONAL_LOCKS='0',
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_CONFIG_FILE=os.devnull)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'XLA_FLAGS', 'JAX_PLATFORM_NAME', 'JAX_PLATFORM_VERSION',
                 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_TRUSTED_HOST'):
        env.pop(name, None)
    for name in ('python', 'node'):
        item = config[name]
        archive = runtime / item['filename']
        download(item, archive, install_stop)
        # Both archive identities are pinned before tar sees any input.
        command(['tar', '-xf', str(archive), '-C', str(runtime)], install_stop, cwd=root, env=env)
    python = runtime / config['python']['executable']
    node = runtime / config['node']['executable']
    env['PATH'] = str(node.parent) + ':' + env.get('PATH', '/usr/bin:/bin')
    command([str(python), '-c', "import sys; assert sys.version_info[:3] == (3,14,3)"], install_stop, cwd=root, env=env)
    command([str(node), '-e', "if(process.version !== 'v25.6.1') process.exit(1)"], install_stop, cwd=root, env=env)
    command([str(python), '-m', 'venv', str(runtime / 'venv')], install_stop, cwd=root, env=env)
    vpython = runtime / 'venv/bin/python'
    command([str(vpython), '-m', 'pip', 'install', '--no-deps', '--only-binary=:all:',
             '--require-hashes', '-r', str(wheels)], install_stop, cwd=root, env=env)
    env['PYTHONPATH'] = str(root / 'python')
    command([str(vpython), '-m', 'pip', 'check'], install_stop, cwd=root, env=env)
    for name in ('plan.json', 'input-hashes.json'):
        with (output / name).open('xb') as target:
            target.write((root / PREPARED / 'probe-prepared' / name).read_bytes())
    with (output / 'bootstrap-runtime.json').open('x') as target:
        json.dump({'schema': 'f47-bootstrap-v1', 'platform': platform.platform(),
                   'machine': platform.machine(), 'install_wall_seconds': time.monotonic() - started,
                   'payload_file_count': len(manifest['files']), 'runtime_lock': config,
                   'deadline_utc': datetime.fromtimestamp(deadline, timezone.utc).isoformat()}, target, indent=2)
    command([str(vpython), 'scripts/prime-cpu-probe.py', 'run', '--output', str(output),
             '--authorization', str(authorization)], min(deadline, time.time() + 660), cwd=root, env=env)
    command([str(vpython), 'scripts/prime-cpu-probe.py', 'check', '--output', str(output),
             '--check-output', str(output / 'postcheck.json')], deadline, cwd=root, env=env)


if __name__ == '__main__':
    root, authorization, output = map(lambda s: Path(s).resolve(), sys.argv[1:])
    def stop(_number, _frame):
        raise TimeoutError('Outer bootstrap termination')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        main(root, authorization, output)
    except BaseException as error:
        with (output / 'bootstrap-failure.json').open('x') as target:
            json.dump({'status': 'failed', 'error': repr(error), 'traceback': traceback.format_exc()}, target, indent=2)
        raise
