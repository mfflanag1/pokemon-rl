"""Offline payload/bootstrap guards; fake downloads and Git listings only."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tarfile
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


b = module('f47_bootstrap', 'bootstrap-prime-cpu-probe.py')
p = module('f47_payload', 'prepare-prime-cpu-payload.py')


def put(root, name, content=b'fixture\n'):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def skeleton(root, extra_input=None):
    inputs = {'python/fixture.py': put(root, 'python/fixture.py', b'x = 1\n')}
    if extra_input:
        inputs[extra_input] = put(root, extra_input)
    prepared = p.PREPARED
    for name in ('scripts/bootstrap-prime-cpu-probe.sh', 'scripts/bootstrap-prime-cpu-probe.py',
                 'scripts/prepare-prime-cpu-payload.py', 'requirements-contract.txt',
                 'requirements-learner.txt', 'requirements-jax.txt',
                 'vendor/pokemon-showdown/.reference-build.json'):
        put(root, name)
    for name in ('probe-prepared/plan.json', 'linux-runtime-lock.json',
                 'linux-requirements.lock', 'linux-wheels.json'):
        put(root, prepared + '/' + name, b'{}\n')
    put(root, 'package-lock.json', json.dumps({'packages': {'': {}}}).encode())
    put(root, prepared + '/probe-prepared/input-hashes.json',
        json.dumps({name: p.sha(path) for name, path in inputs.items()}).encode())


def payload_manifest(root, files):
    manifest = {'schema': 'f47-private-payload-v1', 'purpose': 'f47-cpu-throughput-only',
                'files': {name: {'sha256': b.sha(root / name), 'size_bytes': (root / name).stat().st_size,
                                 'mode': 0o644} for name in files}}
    put(root, 'payload-manifest.json', json.dumps(manifest).encode())
    return manifest


class BootstrapTests(unittest.TestCase):
    def test_approval_expiry_wrong_plan_and_false_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = put(root, b.PREPARED + '/probe-prepared/plan.json', b'{}')
            auth = {'user_approved': True, 'purpose': 'f47-cpu-throughput-only',
                    'plan_sha256': b.sha(plan), 'deadline_utc': '2030-01-01T00:00:00Z'}
            path = put(root, 'authorization.json', json.dumps(auth).encode())
            self.assertGreater(b.validate_authorization(root, path, current=0), 0)
            for key, value in [('user_approved', 1), ('purpose', 'other'), ('plan_sha256', '0' * 64),
                               ('deadline_utc', '2030-01-01T00:00:00'), ('deadline_utc', '1970-01-01T00:00:00Z')]:
                path.write_text(json.dumps({**auth, key: value}))
                with self.assertRaises(ValueError): b.validate_authorization(root, path, current=1)

    def test_payload_tamper_and_unlisted_code_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = put(root, 'python/fixture.py', b'x = 1\n')
            payload_manifest(root, ['python/fixture.py'])
            b.verify_payload(root)
            source.write_text('x = 2\n')
            with self.assertRaisesRegex(ValueError, 'hash'): b.verify_payload(root)
            source.write_text('x = 1\n')
            put(root, 'python/sitecustomize.py', b'# unexpected\n')
            with self.assertRaises(ValueError): b.verify_payload(root)

    def test_payload_final_symlink_and_parent_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'payload'; root.mkdir()
            outside = put(Path(tmp), 'external/file.py', b'x = 1\n')
            (root / 'linked.py').symlink_to(outside)
            payload_manifest(root, ['linked.py'])
            with self.assertRaises(ValueError): b.verify_payload(root)
            (root / 'linked.py').unlink()
            (root / 'python').symlink_to(outside.parent, target_is_directory=True)
            payload_manifest(root, ['python/file.py'])
            with self.assertRaises(ValueError): b.verify_payload(root)

    def test_fake_download_hash_exclusive_and_https(self):
        data = b'fake pinned archive'; item = {'url': 'https://example.invalid/runtime',
                                               'sha256': hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.urllib.request, 'urlopen', return_value=io.BytesIO(data)):
            path = Path(tmp) / 'runtime.tar'
            b.download(item, path, time.time() + 60)
            self.assertEqual(path.read_bytes(), data)
            with self.assertRaises(ValueError): b.download(item, path, time.time() + 60)
            with self.assertRaises(ValueError): b.download({**item, 'url': 'http://example.invalid'}, Path(tmp) / 'bad', time.time() + 60)
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.urllib.request, 'urlopen', return_value=io.BytesIO(b'wrong')):
            with self.assertRaisesRegex(ValueError, 'SHA256'): b.download(item, Path(tmp) / 'bad', time.time() + 60)

    def test_expired_install_command_does_not_spawn(self):
        with patch.object(b.subprocess, 'Popen') as process:
            with self.assertRaisesRegex(ValueError, 'deadline'):
                b.command(['unreachable'], 0, cwd=Path('/tmp'), env={})
            process.assert_not_called()

    def test_timeout_and_success_both_clear_owned_process_group(self):
        for failure in (False, True):
            with self.subTest(timeout=failure):
                process = MagicMock(pid=12345)
                process.wait.side_effect = [subprocess.TimeoutExpired(['fixture'], .1), 0, 0] if failure else [0, 0, 0]
                with patch.object(b.subprocess, 'Popen', return_value=process) as spawn, patch.object(b.os, 'killpg') as kill:
                    if failure:
                        with self.assertRaises(subprocess.TimeoutExpired):
                            b.command(['fixture'], time.time() + 60, cwd=Path('/tmp'), env={})
                    else:
                        b.command(['fixture'], time.time() + 60, cwd=Path('/tmp'), env={})
                    self.assertTrue(spawn.call_args.kwargs['start_new_session'])
                    self.assertEqual(kill.call_args_list[0].args, (12345, signal.SIGTERM))
                    self.assertEqual(kill.call_args_list[1].args, (12345, signal.SIGKILL))

    def test_payload_rejects_special_entry_and_mode_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = put(root, 'python/fixture.py', b'x = 1\n')
            payload_manifest(root, ['python/fixture.py'])
            source.chmod(0o600)
            with self.assertRaises(ValueError): b.verify_payload(root)
            source.chmod(0o644)
            os.mkfifo(root / 'extra-pipe')
            with self.assertRaises(ValueError): b.verify_payload(root)


class PayloadTests(unittest.TestCase):
    def test_archive_contains_only_regular_allowlisted_files_and_synthetic_git_config(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.subprocess, 'check_output', return_value=b''):
            root = Path(tmp) / 'root'; root.mkdir(); skeleton(root)
            put(root, '.env.production', b'NEVER INCLUDE')
            put(root, '.git/config', b'NEVER INCLUDE')
            put(root, 'vendor/pokemon-showdown/.git/config', b'NEVER INCLUDE')
            result = p.build(root, Path(tmp) / 'payload.tar.gz', Path(tmp) / 'manifest.json')
            self.assertFalse(result['uploaded']); self.assertEqual(result['provider_calls'], 0)
            with tarfile.open(result['archive'], 'r:gz') as archive:
                entries = archive.getmembers()
                self.assertTrue(all(e.isfile() and not e.issym() and not e.islnk() for e in entries))
                names = [e.name for e in entries]
                self.assertNotIn('.env.production', names); self.assertNotIn('.git/config', names)
                self.assertNotIn(b'NEVER INCLUDE', archive.extractfile('vendor/pokemon-showdown/.git/config').read())
            with self.assertRaises(ValueError): p.build(root, Path(tmp) / 'payload.tar.gz', Path(tmp) / 'manifest.json')

    def test_prepared_input_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.subprocess, 'check_output', return_value=b''):
            root = Path(tmp); skeleton(root)
            (root / 'python/fixture.py').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'drift'): p.collect(root)

    def test_forbidden_prepared_paths_cannot_expand_payload(self):
        for name in ('.env.production', '.ssh/key', 'artifacts/runs/f35-teacher-data-v1/labels.json',
                     'artifacts/runs/f37-teacher-data-v1/labels.json', '.git/config'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, patch.object(p.subprocess, 'check_output', return_value=b''):
                root = Path(tmp); skeleton(root, name)
                with self.assertRaises(ValueError): p.collect(root)

    def test_symlinked_parent_cannot_include_external_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.subprocess, 'check_output', return_value=b''):
            root = Path(tmp) / 'root'; root.mkdir(); skeleton(root)
            (root / 'python/fixture.py').unlink(); (root / 'python').rmdir()
            outside = put(Path(tmp), 'external/fixture.py', b'x = 1\n')
            (root / 'python').symlink_to(outside.parent, target_is_directory=True)
            with self.assertRaises(ValueError): p.collect(root)


if __name__ == '__main__':
    unittest.main()
