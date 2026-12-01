#!/usr/bin/env python3
"""Build one explicit, credential-free F47 payload; no network or provider calls."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PREPARED = 'artifacts/reviews/f47-prime-cpu-preparation'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def collect(root):
    inputs = json.loads((root / PREPARED / 'probe-prepared/input-hashes.json').read_text())
    files = {}

    def add(path):
        relative = path.relative_to(root)
        linked = any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1))
        if linked or not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or '..' in relative.parts:
            raise ValueError('Nonregular payload file: ' + str(relative))
        files[str(relative)] = path

    exact_inputs = {
        'package.json', 'package-lock.json', 'showdown.pin.json',
        'scripts/profile-specialist-local.py', 'scripts/prime-cpu-probe.py', 'tests/test_f47_cpu_probe.py',
        'artifacts/reviews/f45-specialist-profile/plan.json',
        'artifacts/reviews/f45-specialist-milestone/pinned-build-current.json',
        'artifacts/reviews/f17-switch-audit/public-catalog.json',
        'artifacts/reports/f34-policy-reset.json', 'artifacts/runs/f34-policy-reset-v1/report.json',
        'artifacts/reports/f32-observed-continuation.json', 'artifacts/runs/f32-observed-continuation-v1/report.json',
        'artifacts/runs/f34-policy-reset-v1/7103/checkpoints/512/latest.json',
        'artifacts/runs/f34-policy-reset-v1/7103/checkpoints/512/cohort-00512-1793129293578438000.npz',
        'artifacts/runs/f32-observed-continuation-v1/7103/nonlinear/checkpoints/1024/latest.json',
        'artifacts/runs/f32-observed-continuation-v1/7103/nonlinear/checkpoints/1024/cohort-01024-1793068822022115000.npz',
    }
    for name, digest in inputs.items():
        if not Path(name).parts or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe prepared input: ' + name)
        path = root / name
        source = (Path(name).parts[0] in ('python', 'packages', 'contracts') and path.suffix in ('.py', '.mjs', '.json')
                  and 'pokemon_fast_encoder' not in Path(name).parts)
        if name not in exact_inputs and not source:
            raise ValueError('Unapproved input category: ' + name)
        add(path)
        if sha(path) != digest:
            raise ValueError('Prepared input drift: ' + name)
    for name in ('scripts/bootstrap-prime-cpu-probe.sh', 'scripts/bootstrap-prime-cpu-probe.py',
                 'scripts/prepare-prime-cpu-payload.py', 'requirements-contract.txt',
                 'requirements-learner.txt', 'requirements-jax.txt'):
        add(root / name)
    for name in ('probe-prepared/plan.json', 'probe-prepared/input-hashes.json',
                 'linux-runtime-lock.json', 'linux-requirements.lock', 'linux-wheels.json'):
        add(root / PREPARED / name)
    vendor = root / 'vendor/pokemon-showdown'
    tracked = subprocess.check_output(['git', '-C', str(vendor), 'ls-files', '-z']).decode().split('\0')
    for name in filter(None, tracked):
        add(vendor / name)
    for name in ('HEAD', 'index', 'shallow', 'packed-refs'):
        path = vendor / '.git' / name
        if path.exists():
            add(path)
    for name in ('objects', 'refs'):
        for path in sorted((vendor / '.git' / name).rglob('*')):
            if path.is_file() or path.is_symlink():
                add(path)
    for base in (vendor / 'dist', vendor / 'node_modules/ts-chacha20'):
        for path in sorted(base.rglob('*')):
            if path.is_file() or path.is_symlink():
                add(path)
    add(vendor / '.reference-build.json')
    lock = json.loads((root / 'package-lock.json').read_text())
    for name in lock['packages']:
        if not name:
            continue
        if not name.startswith('node_modules/') or '..' in Path(name).parts:
            raise ValueError('Unexpected dependency path')
        for path in sorted((root / name).rglob('*')):
            if path.is_file() or path.is_symlink():
                add(path)
    # Preserve only vendor object/index identity, with no original Git configuration,
    # hooks, logs, remotes, credentials, alternates or main project Git history.
    synthetic = {
        'vendor/pokemon-showdown/.git/config': b'[core]\nrepositoryformatversion = 0\nfilemode = true\nbare = false\nlogallrefupdates = false\n',
        'vendor/pokemon-showdown/.git/info/exclude': b'/.reference-build.json\n',
    }
    for name in files:
        parts = Path(name).parts
        if any(x in parts for x in ('.env', '.ssh', '.aws', '.venv', '__pycache__')):
            raise ValueError('Forbidden payload file: ' + name)
        if '.git' in parts and not name.startswith('vendor/pokemon-showdown/.git/'):
            raise ValueError('Only public vendor Git identity is permitted')
        if name.startswith('vendor/pokemon-showdown/.git/objects/info/'):
            raise ValueError('Git alternates/auxiliary object configuration forbidden')
    return files, synthetic


def build(root, output, manifest_output):
    if output.exists() or manifest_output.exists():
        raise ValueError('Payload and manifest must be exclusive')
    files, synthetic = collect(root)
    manifest = {'schema': 'f47-private-payload-v1', 'purpose': 'f47-cpu-throughput-only',
                'scope': 'Original pipeline and required F34/F32 checkpoint inputs; no account credentials or failed-run data',
                'files': {}}
    for name, path in sorted(files.items()):
        manifest['files'][name] = {'sha256': sha(path), 'size_bytes': path.stat().st_size,
                                   'mode': stat.S_IMODE(path.stat().st_mode)}
    for name, data in sorted(synthetic.items()):
        manifest['files'][name] = {'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data), 'mode': 0o644}
    data = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w|') as archive:
            for name, item in sorted(manifest['files'].items()):
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = item['size_bytes'], item['mode'], 0
                if name in synthetic:
                    archive.addfile(info, io.BytesIO(synthetic[name]))
                else:
                    with files[name].open('rb') as source:
                        archive.addfile(info, source)
                    if sha(files[name]) != item['sha256']:
                        raise ValueError('Source changed during packaging: ' + name)
            info = tarfile.TarInfo('payload-manifest.json')
            info.size, info.mode = len(data), 0o644
            archive.addfile(info, io.BytesIO(data))
    with manifest_output.open('xb') as target:
        target.write(data)
    return {'schema': 'f47-payload-build-v1', 'archive': str(output), 'sha256': sha(output),
            'size_bytes': output.stat().st_size, 'manifest_sha256': sha(manifest_output),
            'files': len(manifest['files']), 'uncompressed_bytes': sum(x['size_bytes'] for x in manifest['files'].values()),
            'uploaded': False, 'provider_calls': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute() or not args.manifest.is_absolute():
        parser.error('Absolute output paths required')
    print(json.dumps(build(ROOT, args.output, args.manifest), indent=2))
