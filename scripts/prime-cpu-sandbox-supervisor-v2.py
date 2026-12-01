#!/usr/bin/env python3
"""One explicitly approved F47 engineering sandbox; check is offline and free.

Provider TTL is a requested safeguard, not experimentally verified billing proof.
Recovery can export/delete an existing owned intent only, never create or run.
No secrets, raw provider exceptions or command/gateway responses are journaled.
"""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import stat
import tarfile
import time
import uuid

SCHEMA = 'f47-prime-cpu-sandbox-plan-v2'
STATE_SCHEMA = 'f47-prime-cpu-sandbox-state-v2'
PURPOSE = 'f47-cpu-throughput-only'
IMAGE = 'python@sha256:815dd89cd46d15d8677cb9ab1101450d5af2a103c2735577ade547b1735416ab'
PAYLOAD_SHA = 'ea07869beefebacc6bb81fe89788241794b430d87380c6ea2e8ae5618de259bb'
RUNNER_SHA = 'e9c6d511054f6cf40243562910b60849ea4a998fe40e89016b617546a59ecf51'
RESOURCES = dict(cpu_cores=8, memory_gb=32, disk_size_gb=100, gpu_count=0, arch='amd64', vm=True, timeout_minutes=120)
LIMITS = dict(lifetime_seconds=7200, workload_seconds=600, bootstrap_seconds=2500,
              export_reserve_seconds=180, cleanup_grace_seconds=300, max_total_usd=3, max_hourly_usd=.58)
REMOTE = '/workspace/f47'
CONTROL = '/workspace/f47-control'
OUTPUT = 'artifacts/runs/f47-prime-cpu-probe-v1'
TERMINAL = {'TERMINATED', 'TIMEOUT'}
PRICE_EXPIRES = '2026-12-22T00:00:00Z'

SAFE_REASONS = frozenset(['Conflicting metadata aliases', 'Invalid provider configuration metadata', 'Unexpected provider architecture', 'Unknown provider configuration metadata', 'Custom sandbox network policy refused', 'Invalid provider metadata telemetry', 'Ambiguous sandbox identities require manual cleanup', 'Approval clock bounds changed', 'Approval expired or cleanup reserve unavailable', 'Approval must bind this exact plan', 'Authenticated personal owner mismatch', 'Background launch marker absent', 'Canonical exclusive state directory required', 'Competing process timer', 'Conflicting provider field aliases', 'Creation result unresolved', 'Engineering bootstrap returned failure', 'Exclusive export archive required', 'Exclusive export destination required', 'Existing active sandbox refused', 'Explicit UTC timestamp required', 'Explicit approval file required', 'Explicit fixed budget and instruction required', 'Explicit spend and private upload approval required', 'Export archive exceeds limits', 'Export archive hash mismatch', 'Fixed image resources or budget changed', 'Frozen input binding changed', 'Frozen input bytes changed', 'Invalid export hash', 'Invalid runtime observation', 'Invalid sandbox identity', 'Invalid sandbox listing', 'Invalid sandbox pagination', 'Invalid sandbox response', 'Invalid state ownership directory', 'Linked or special export member refused', 'Official personal API required', 'Operation deadline exhausted', 'Operation finished after deadline', 'Persistent volumes refused', 'Personal disposable sandbox required', 'Personal owner binding required', 'Prepared price quote expired', 'Price quote expiry binding required', 'Recovery binding mismatch', 'Recovery create body binding mismatch', 'Recovery deadline binding mismatch', 'Recovery resource name binding mismatch', 'Remote command failed', 'Requalify changed sandbox SDK', 'Resource types changed', 'Runtime bootstrap requirements missing', 'Runtime capacity mismatch', 'Runtime platform mismatch', 'Sandbox VM or image mismatch', 'Sandbox creation timestamp mismatch', 'Sandbox failed before readiness', 'Sandbox name mismatch', 'Sandbox ownership mismatch', 'Sandbox pagination exceeded', 'Sandbox permissions missing', 'Sandbox remains listed', 'Sandbox resource contract mismatch', 'Second sandbox identity refused', 'Supervisor source binding changed', 'TTL and billing limitations must be acknowledged', 'Unexpected idle timeout', 'Unexpected sandbox configuration', 'Unsafe archive member mode or size', 'Unsafe export archive path', 'Wrong plan'])

class Refused(ValueError):
    pass

class RemoteFailure(RuntimeError):
    def __init__(self, status=None):
        super().__init__('Bounded provider operation failed')
        self.status = status if type(status) is int and 100 <= status <= 599 else None

class Clock:
    def __init__(self):
        self.wall_origin, self.monotonic_origin = time.time(), time.monotonic()
        self.last = self.wall_origin
    def now(self):
        self.last = max(self.last, time.time(), self.wall_origin + time.monotonic() - self.monotonic_origin)
        return self.last
    sleep = staticmethod(time.sleep)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()

def epoch(value):
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if t.tzinfo is None or t.utcoffset().total_seconds() != 0:
        raise Refused('Explicit UTC timestamp required')
    return t.timestamp()

def provider_timestamp(value):
    """Compatibility assumption: provider-naive timestamps are interpreted as UTC.

    This is not asserted as a verified provider contract. Readback evidence keeps
    timezone_explicit=False; approval timestamps never use this parser.
    """
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    explicit = t.tzinfo is not None
    if not explicit:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp(), explicit

def save(path, value, exclusive=False):
    path = Path(path)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    temp = path if exclusive else path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    if not exclusive:
        os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def read(path):
    return json.loads(Path(path).read_text())

def require(condition, message):
    if not condition:
        raise Refused(message)

@contextlib.contextmanager
def bounded(seconds):
    require(seconds > 0, 'Operation deadline exhausted')
    require(signal.getitimer(signal.ITIMER_REAL)[0] == 0, 'Competing process timer')
    previous = signal.getsignal(signal.SIGALRM)
    def timeout(*_):
        raise TimeoutError('Whole-call deadline exhausted')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

def validate_plan(p, files=True):
    require(p.get('schema') == SCHEMA and p.get('purpose') == PURPOSE, 'Wrong plan')
    require(type(p.get('owner_user_id')) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', p['owner_user_id']), 'Personal owner binding required')
    require(p.get('image') == IMAGE and p.get('resources') == RESOURCES and p.get('limits') == LIMITS, 'Fixed image resources or budget changed')
    require(all(type(p['resources'][k]) is type(v) for k, v in RESOURCES.items()), 'Resource types changed')
    require(p.get('price_quote_expires_at_utc') == PRICE_EXPIRES, 'Price quote expiry binding required')
    require(p.get('team_id') is None and p.get('volumes', []) == [] and p.get('checkpoints', []) == [], 'Personal disposable sandbox required')
    state = Path(p['state_directory'])
    require(state.is_absolute() and state == state.resolve(), 'Canonical exclusive state directory required')
    for key, expected in (('payload', PAYLOAD_SHA), ('runner_plan', RUNNER_SHA)):
        item = p[key]
        require(item.get('sha256') == expected and Path(item['path']).is_absolute(), 'Frozen input binding changed')
        if files:
            require(Path(item['path']).is_file() and sha(item['path']) == expected, 'Frozen input bytes changed')
    if files:
        require(p.get('supervisor_sha256') == sha(__file__), 'Supervisor source binding changed')

def validate_approval(p, plan_sha, a, now, recovering=False):
    require(a.get('user_approved') is True and a.get('private_payload_upload_approved') is True, 'Explicit spend and private upload approval required')
    require(a.get('purpose') == PURPOSE and a.get('plan_sha256') == plan_sha, 'Approval must bind this exact plan')
    require(a.get('acknowledge_unverified_provider_ttl') is True and a.get('acknowledge_no_provider_hard_cap') is True, 'TTL and billing limitations must be acknowledged')
    require(a.get('max_total_usd') == 3 and bool(a.get('user_instruction_reference')), 'Explicit fixed budget and instruction required')
    start, launch, end = (epoch(a[k]) for k in ('approved_at_utc', 'launch_before_utc', 'hard_deadline_utc'))
    require(start <= launch <= start + 900 and launch < end <= start + 7200, 'Approval clock bounds changed')
    if not recovering:
        require(now < epoch(PRICE_EXPIRES) and end <= epoch(PRICE_EXPIRES), 'Prepared price quote expired')
        require(start <= now < launch and now + 480 < end, 'Approval expired or cleanup reserve unavailable')

def field(row, snake, camel=None):
    camel = camel or snake
    if snake in row and camel in row:
        require(row[snake] == row[camel], 'Conflicting provider field aliases')
    return row.get(snake, row.get(camel))

def identity(row, p, state, now, require_time=True):
    require(isinstance(row, dict), 'Invalid sandbox response')
    resource_id = row.get('id')
    require(type(resource_id) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', resource_id), 'Invalid sandbox identity')
    require(row.get('name') == state['name'], 'Sandbox name mismatch')
    require(field(row, 'user_id', 'userId') == p['owner_user_id'] and field(row, 'team_id', 'teamId') is None, 'Sandbox ownership mismatch')
    if require_time:
        created, _ = provider_timestamp(field(row, 'created_at', 'createdAt'))
        require(epoch(state['create_intent_at_utc']) - 5 <= created <= now + 5, 'Sandbox creation timestamp mismatch')
    if state.get('sandbox_id'):
        require(resource_id == state['sandbox_id'], 'Second sandbox identity refused')
    return resource_id

# Conservative local response whitelist, not the provider's complete schema.
ADVANCED_KEYS = frozenset({'vm_arch', 'vmEgressPolicy'})
POLICY_KEYS = frozenset({'allowlist', 'denylist', 'rules', 'egressProxy',
                         'lanEnabled', 'accepted', 'generation', 'appliedGeneration'})
NETWORK_FIELDS = (('network_allowlist', 'networkAllowlist', 'allowlist'),
                  ('network_denylist', 'networkDenylist', 'denylist'),
                  ('network_rules', 'networkRules', 'rules'))

def metadata_alias(row, snake, camel):
    # Canonical JSON distinguishes bool/int equality, including nested values.
    if snake in row and camel in row:
        try:
            equal = digest(row[snake]) == digest(row[camel])
        except (TypeError, ValueError, OverflowError):
            equal = False
        require(equal, 'Conflicting metadata aliases')
    return row.get(snake, row.get(camel))

def default_network_value(key, value):
    if value is None:
        return True
    if key == 'denylist':
        return type(value) is list and not value
    if key == 'rules':
        return type(value) is dict and not value
    # An empty allowlist blocks all internet; it is not the default policy.
    return False

def metadata_integer(value):
    # Defensive representation bound only; no desired/applied-state inference.
    return type(value) is int and -(2**63) <= value < 2**63

def configuration_metadata(row):
    advanced = metadata_alias(row, 'advanced_configs', 'advancedConfigs')
    require(advanced is None or type(advanced) is dict, 'Invalid provider configuration metadata')
    if advanced is not None:
        require(not set(advanced) - ADVANCED_KEYS, 'Unknown provider configuration metadata')
        if 'vm_arch' in advanced:
            require(type(advanced['vm_arch']) is str and advanced['vm_arch'] == 'amd64', 'Unexpected provider architecture')
        policy = advanced.get('vmEgressPolicy')
        require(policy is None or type(policy) is dict, 'Invalid provider configuration metadata')
        if policy is not None:
            require(not set(policy) - POLICY_KEYS, 'Unknown provider configuration metadata')
            for key in ('allowlist', 'denylist', 'rules', 'egressProxy'):
                require(default_network_value(key, policy.get(key)), 'Custom sandbox network policy refused')
            if 'lanEnabled' in policy:
                require(policy['lanEnabled'] is False, 'Custom sandbox network policy refused')
            if 'accepted' in policy:
                require(type(policy['accepted']) is bool, 'Invalid provider metadata telemetry')
            for key in ('generation', 'appliedGeneration'):
                if key in policy:
                    require(metadata_integer(policy[key]), 'Invalid provider metadata telemetry')
    for snake, camel, key in NETWORK_FIELDS:
        require(default_network_value(key, metadata_alias(row, snake, camel)), 'Custom sandbox network policy refused')
    # accepted/counters are descriptive only: neither status nor counter equality
    # establishes that guest networking is applied. The bounded guest checks remain.

def metadata_observation(row):
    """Retain diagnostic hashes/types without raw strings, destinations or secrets."""
    def shape(value):
        return {type(None): 'null', bool: 'boolean', int: 'integer', float: 'number',
                str: 'string', list: 'array', dict: 'object'}.get(type(value), 'invalid')
    def hashed(value):
        try:
            return digest(value)
        except (TypeError, ValueError, OverflowError):
            return None
    def policy_summary(value):
        result = dict(value_type=shape(value))
        if type(value) is not dict:
            return result
        result['unknown_key_count'] = len(set(value) - POLICY_KEYS)
        result['fields'] = {key: dict(value_type=shape(value[key]),
                           default_configuration=default_network_value(key, value[key]))
                           for key in ('allowlist', 'denylist', 'rules', 'egressProxy') if key in value}
        for key in ('lanEnabled', 'accepted'):
            if key in value:
                result['fields'][key] = dict(value_type=shape(value[key]),
                    value=value[key] if type(value[key]) is bool else None)
        for key in ('generation', 'appliedGeneration'):
            if key in value:
                result['fields'][key] = dict(value_type=shape(value[key]),
                    value=value[key] if metadata_integer(value[key]) else None)
        return result
    advanced = {}
    for alias in ('advanced_configs', 'advancedConfigs'):
        if alias not in row:
            continue
        value = row[alias]
        info = dict(value_type=shape(value), sha256=hashed(value))
        if type(value) is dict:
            info['unknown_key_count'] = len(set(value) - ADVANCED_KEYS)
            if 'vm_arch' in value:
                arch = value['vm_arch']
                info['vm_arch'] = dict(value_type=shape(arch), matches_requested=type(arch) is str and arch == 'amd64')
            if 'vmEgressPolicy' in value:
                info['vmEgressPolicy'] = policy_summary(value['vmEgressPolicy'])
        advanced[alias] = info
    networks = {}
    for snake, camel, key in NETWORK_FIELDS:
        for alias in (snake, camel):
            if alias in row:
                networks[alias] = dict(value_type=shape(row[alias]), sha256=hashed(row[alias]),
                                       default_configuration=default_network_value(key, row[alias]))
    selected = {key: row[key] for key in (*advanced, *networks)}
    return dict(sha256=hashed(selected), advanced=advanced, network=networks,
                policy_application_verified=False)

def resources(row, p):
    checks = (('cpu_cores', 'cpuCores', 8), ('memory_gb', 'memoryGB', 32), ('disk_size_gb', 'diskSizeGB', 100),
              ('gpu_count', 'gpuCount', 0), ('timeout_minutes', 'timeoutMinutes', 120))
    for snake, camel, wanted in checks:
        value = field(row, snake, camel)
        require(type(value) in (int, float) and math.isfinite(value) and value == wanted, 'Sandbox resource contract mismatch')
    require(row.get('vm') is True and field(row, 'docker_image', 'dockerImage') == p['image'], 'Sandbox VM or image mismatch')
    require(field(row, 'idle_timeout_minutes', 'idleTimeoutMinutes') is None, 'Unexpected idle timeout')
    for snake, camel in (('team_id', 'teamId'), ('checkpoint_id', 'checkpointId'), ('gpu_type', 'gpuType'),
                         ('start_command', 'startCommand')):
        require(field(row, snake, camel) in (None, {}), 'Unexpected sandbox configuration')
    require(row.get('volumes') in (None, []), 'Persistent volumes refused')
    configuration_metadata(row)

def safe_number(value):
    return value if type(value) in (int, float) and abs(value) < 10**15 and math.isfinite(value) else None

def resource_observation(row, p):
    observed = dict(configuration_metadata=metadata_observation(row),
                    id=row.get('id'), name=row.get('name'), user_id=p['owner_user_id'],
                    vm=row.get('vm') if type(row.get('vm')) is bool else None,
                    image_matches=field(row,'docker_image','dockerImage') == p['image'])
    for snake, camel in (('cpu_cores','cpuCores'),('memory_gb','memoryGB'),('disk_size_gb','diskSizeGB'),('gpu_count','gpuCount'),('timeout_minutes','timeoutMinutes')):
        observed[snake] = safe_number(field(row,snake,camel))
    observed['status'] = row.get('status') if row.get('status') in {'PENDING','PROVISIONING','RUNNING','PAUSED','ERROR','TERMINATED','TIMEOUT'} else None
    observed['region'] = row.get('region') if type(row.get('region')) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',row['region']) else None
    try:
        created, explicit = provider_timestamp(field(row,'created_at','createdAt'))
        observed.update(created_at_utc=utc(created), provider_created_timezone_explicit=explicit)
    except (ValueError, TypeError, AttributeError, OverflowError):
        observed.update(created_at_utc=None, provider_created_timezone_explicit=None)
    return observed

def runtime_observation(value):
    require(isinstance(value,dict),'Invalid runtime observation')
    observed = {key: value.get(key) if value.get(key) in choices else None for key,choices in
                (('system',('Linux','Darwin','Windows')),('machine',('x86_64','aarch64','arm64')))}
    for key in ('cpus','memory_bytes','bits','https_ca_count'):
        observed[key] = safe_number(value.get(key))
    for key in ('ssl','bin_ps'):
        observed[key] = value.get(key) if type(value.get(key)) is bool else None
    version = value.get('python')
    observed['python'] = version if isinstance(version,list) and len(version)==2 and all(type(v) is int and 0<=v<=99 for v in version) else None
    tools = value.get('tools') if isinstance(value.get('tools'),dict) else {}
    observed['tools'] = {k: tools.get(k) if type(tools.get(k)) is bool else None for k in ('bash','tar','xz','gzip','git','ps','timeout','sha256sum','nohup')}
    return observed

def create_body(p, s):
    return dict(name=s['name'], docker_image=p['image'], **RESOURCES, idempotency_key=s['idempotency_key'],
                team_id=None, labels=['f47-engineering-only'], environment_vars={}, secrets={}, volumes=[])

def safe_extract(archive, destination, max_bytes=2_000_000_000):
    """Untrusted output archives may contain only bounded regular files/directories."""
    destination = Path(destination)
    require(not destination.exists(), 'Exclusive export destination required')
    with tarfile.open(archive, 'r:*') as tar:
        members = tar.getmembers()
        require(len(members) <= 20000 and sum(m.size for m in members) <= max_bytes, 'Export archive exceeds limits')
        names = set()
        for member in members:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts and '\\' not in member.name and member.name not in names, 'Unsafe export archive path')
            require(member.isfile() or member.isdir(), 'Linked or special export member refused')
            require(not member.mode & 0o7000 and member.size >= 0, 'Unsafe archive member mode or size')
            names.add(member.name)
        destination.mkdir(mode=0o700)
        for member in members:
            path = destination / member.name
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, path.open('xb') as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
                path.chmod(member.mode & 0o777)

class API:
    """Raw single-attempt control requests; installed SDK only for file/exec gateway."""
    def __init__(self, p):
        from prime_sandboxes.core.client import APIClient
        from prime_sandboxes import SandboxClient
        require(importlib.metadata.version('prime-sandboxes') == '0.5.8', 'Requalify changed sandbox SDK')
        self.client = APIClient()
        require(self.client.base_url == 'https://api.primeintellect.ai' and self.client.config.team_id is None, 'Official personal API required')
        self.gateway = SandboxClient(self.client)
        self.owner = p['owner_user_id']
    def request(self, method, path, **kwargs):
        try:
            response = self.client.client.request(method, self.client.base_url + '/api/v1' + path, timeout=20, **kwargs)
            if response.status_code >= 400:
                raise RemoteFailure(response.status_code)
            return {} if response.status_code == 204 else response.json()
        except RemoteFailure:
            raise
        except Exception:
            raise RemoteFailure() from None
    def whoami(self):
        return self.request('GET', '/user/whoami')
    def listing(self):
        found, cursor = [], None
        for _ in range(100):
            params = {'user_id': self.owner, 'per_page': 100}
            if cursor:
                params['cursor'] = cursor
            page = self.request('GET', '/sandbox', params=params)
            require(isinstance(page.get('sandboxes'), list), 'Invalid sandbox listing')
            found.extend(page['sandboxes'])
            if field(page, 'has_next', 'hasNext') is False:
                return found
            nxt = field(page, 'next_cursor', 'nextCursor')
            require(type(nxt) is str and nxt and nxt != cursor, 'Invalid sandbox pagination')
            cursor = nxt
        raise Refused('Sandbox pagination exceeded')
    def create(self, body):
        return self.request('POST', '/sandbox', json=body)
    def get(self, sid):
        return self.request('GET', '/sandbox/' + sid)
    def delete(self, sid):
        return self.request('DELETE', '/sandbox/' + sid)
    def execute(self, sid, command, timeout=30):
        return self.gateway.execute_command(sid, command, timeout=timeout).model_dump()
    def upload(self, sid, local, remote, timeout=120):
        return self.gateway.upload_file(sid, remote, str(local), timeout=timeout).model_dump()
    def download(self, sid, remote, local, timeout=120):
        return self.gateway.download_file(sid, remote, str(local), timeout=timeout)

RUNTIME_CODE = """import json,os,platform,shutil,ssl,struct,sys
m=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemTotal:')))*1024
print(json.dumps({'system':platform.system(),'machine':platform.machine(),'cpus':len(os.sched_getaffinity(0)),'memory_bytes':m,'bits':struct.calcsize('P')*8,'python':[sys.version_info.major,sys.version_info.minor],'tools':{x:bool(shutil.which(x)) for x in ('bash','tar','xz','gzip','git','ps','timeout','sha256sum','nohup')},'ssl':bool(ssl.OPENSSL_VERSION),'https_ca_count':ssl.create_default_context().cert_store_stats()['x509_ca'],'bin_ps':os.path.isfile('/bin/ps')}))"""

def python_command(code):
    return 'python3 -c ' + shlex.quote(code)

def launch_command():
    # The atomic marker is outside the payload inventory. Gateway retries can
    # repeat this command, but only its first successful mkdir can start a run.
    body = ('set +e; bash ' + REMOTE + '/scripts/bootstrap-prime-cpu-probe.sh ' + REMOTE + ' ' + REMOTE +
            '/runtime-authorization.json ' + REMOTE + '/' + OUTPUT + '; result=$?; printf "%s\\n" "$result" > ' + CONTROL + '/exit-code; exit "$result"')
    return ('mkdir ' + CONTROL + '/started || exit 75; nohup /bin/bash -c ' + shlex.quote(body) + ' >' + CONTROL +
            '/launcher.log 2>&1 </dev/null & echo $! >' + CONTROL + '/pid')

class Supervisor:
    def __init__(self, p, plan_sha, a, approval_sha, api, clock=None):
        self.plan, self.plan_sha, self.approval, self.approval_sha, self.api = p, plan_sha, a, approval_sha, api
        self.clock = clock or Clock()
        self.directory = Path(p['state_directory'])
        self.state = {}
        self.deadline = 0
    def persist(self):
        save(self.directory / 'state.json', self.state)
    def event(self, name, **values):
        line = json.dumps(dict(at_utc=utc(self.clock.now()), event=name, **values), sort_keys=True) + '\n'
        with (self.directory / 'journal.jsonl').open('a') as f:
            f.write(line); f.flush(); os.fsync(f.fileno())
    def error(self, phase, error):
        fields = dict(phase=phase, error_type=type(error).__name__, http_status=error.status if isinstance(error, RemoteFailure) else None)
        if type(error) is Refused and len(error.args)==1 and error.args[0] in SAFE_REASONS:
            fields['reason'] = error.args[0]
        self.event('operation_failed', **fields)
    def call(self, name, *args, seconds=30, **kwargs):
        remaining = min(seconds, self.deadline - self.clock.now())
        with bounded(remaining):
            result = getattr(self.api, name)(*args, **kwargs)
        require(self.clock.now() <= self.deadline, 'Operation finished after deadline')
        return result
    def bind(self, row, direct=False):
        sid = identity(row, self.plan, self.state, self.clock.now(), require_time=not direct)
        self.state['sandbox_id'] = sid
        self.persist()
        return row
    def reconcile(self):
        matches = []
        for row in self.call('listing'):
            if row.get('name') == self.state['name']:
                identity(row, self.plan, self.state, self.clock.now())
                matches.append(row)
        require(len(matches) <= 1, 'Ambiguous sandbox identities require manual cleanup')
        return self.bind(matches[0]) if matches else None
    def command(self, text, seconds=30):
        result = self.call('execute', self.state['sandbox_id'], text, timeout=max(1, int(min(seconds, self.deadline-self.clock.now()))), seconds=seconds)
        require(type(result.get('exit_code')) is int and result['exit_code'] == 0, 'Remote command failed')
        return result.get('stdout', '')
    def check_runtime(self):
        observed = runtime_observation(json.loads(self.command(python_command(RUNTIME_CODE))))
        self.state['runtime'] = observed
        self.persist()
        require(observed.get('system') == 'Linux' and observed.get('machine') == 'x86_64' and observed.get('bits') == 64, 'Runtime platform mismatch')
        require(observed.get('cpus') == 8 and type(observed.get('memory_bytes')) in (int,float) and 30*1024**3 <= observed['memory_bytes'] <= 34*1024**3, 'Runtime capacity mismatch')
        require(isinstance(observed.get('python'),list) and observed['python'] >= [3, 11] and observed.get('ssl') is True and type(observed.get('https_ca_count')) in (int,float) and observed['https_ca_count'] > 0 and observed.get('bin_ps') is True and all(observed.get('tools', {}).get(k) is True for k in ('bash','tar','xz','gzip','git','ps','timeout','sha256sum','nohup')), 'Runtime bootstrap requirements missing')
        self.state['runtime'] = observed
        self.persist()
    def transfer_and_run(self):
        self.check_runtime()
        self.command('mkdir -p /workspace && mkdir -m 700 ' + REMOTE + ' ' + CONTROL)
        auth = dict(user_approved=True, purpose=PURPOSE, plan_sha256=RUNNER_SHA,
                    deadline_utc=utc(self.deadline), supervisor_approval_sha256=self.approval_sha, sandbox_id=self.state['sandbox_id'])
        auth_path = self.directory / 'runtime-authorization.json'
        save(auth_path, auth, exclusive=True)
        for local, remote in ((self.plan['payload']['path'], REMOTE+'/payload.tar'), (auth_path, REMOTE+'/runtime-authorization.json')):
            self.call('upload', self.state['sandbox_id'], local, remote, seconds=120, timeout=120)
        self.state['payload_uploaded'] = True
        self.persist()
        extract = 'cd ' + REMOTE + ' && test "$(sha256sum payload.tar | cut -d\' \' -f1)" = ' + PAYLOAD_SHA + ' && tar --same-permissions -xf payload.tar'
        self.command(extract, seconds=60)
        self.state['workload_launch_attempted'] = True
        self.persist()  # Before the one gateway launch invocation.
        try:
            self.command(launch_command())
        except Exception as error:
            self.error('background_launch_response', error)
        end = min(self.deadline, self.clock.now() + 2530)
        poll = python_command("import json,pathlib;p=pathlib.Path('"+CONTROL+"');f=p/'exit-code';print(json.dumps({'started':(p/'started').is_dir(),'exit_code':int(f.read_text()) if f.exists() else None}))")
        while self.clock.now() < end:
            status = json.loads(self.command(poll))
            require(status.get('started') is True, 'Background launch marker absent')
            if status.get('started') is True:
                self.state['workload_started'] = True
                self.persist()
            if type(status.get('exit_code')) is int:
                self.state['workload_exit_code'] = status['exit_code']
                self.persist()
                require(status['exit_code'] == 0, 'Engineering bootstrap returned failure')
                return
            self.clock.sleep(max(0, min(5, end-self.clock.now())))
        raise TimeoutError('Engineering bootstrap deadline exhausted')
    def export(self):
        if self.state.get('export_attempted') or not self.state.get('payload_uploaded'):
            return
        self.state['export_attempted'] = True
        self.persist()
        code = "import tarfile,pathlib; r=pathlib.Path('"+REMOTE+"');c=pathlib.Path('"+CONTROL+"');t=tarfile.open(c/'output.tar.gz','w:gz');o=r/'"+OUTPUT+"'; t.add(o,arcname='output') if o.exists() else None; [t.add(x,arcname='control/'+x.name) for x in c.iterdir() if x.is_file() and x.name!='output.tar.gz']; t.close()"
        self.command(python_command(code), seconds=60)
        remote_hash = self.command('sha256sum ' + CONTROL + '/output.tar.gz').split()[0]
        require(re.fullmatch('[a-f0-9]{64}', remote_hash), 'Invalid export hash')
        archive = self.directory / 'output.tar.gz'
        require(not archive.exists(), 'Exclusive export archive required')
        self.call('download', self.state['sandbox_id'], CONTROL+'/output.tar.gz', archive, seconds=120, timeout=120)
        require(sha(archive) == remote_hash, 'Export archive hash mismatch')
        safe_extract(archive, self.directory / 'exported')
        self.state.update(export_sha256=remote_hash, export_succeeded=True)
        self.persist()
    def cleanup(self, recovering=False):
        if not self.state.get('create_intent'):
            self.state['termination_confirmed'] = True
            self.state['manual_cleanup_required'] = False
            self.persist()
            return
        # Execution cutoff never prevents a bounded owned-resource DELETE after
        # a late wake. Skip export unless its full reserve plus cleanup remains.
        now = self.clock.now()
        export_seconds = 180 if epoch(self.state['hard_deadline_utc']) - now >= 480 else 0
        cleanup_end = now + export_seconds + 300
        self.deadline = now + export_seconds
        if export_seconds and self.state.get('sandbox_id'):
            try:
                self.export()
            except Exception as error:
                self.error('evidence_export', error)
        self.deadline = min(cleanup_end, self.clock.now()+300)
        while self.clock.now() < self.deadline:
            try:
                if not self.state.get('sandbox_id'):
                    self.reconcile()
                if self.state.get('sandbox_id'):
                    sid = self.state['sandbox_id']
                    try:
                        row = self.call('get', sid)
                        identity(row, self.plan, self.state, self.clock.now(), require_time=False)
                        if row.get('status') in TERMINAL:
                            self.state['termination_confirmed'] = True
                            self.state['manual_cleanup_required'] = False
                            self.state['termination_status'] = row['status']
                            self.state['terminated_at_utc'] = field(row, 'terminated_at', 'terminatedAt')
                            self.persist()
                            return
                    except RemoteFailure as error:
                        if error.status == 404:
                            listed = self.call('listing')
                            require(not any(x.get('id') == sid for x in listed), 'Sandbox remains listed')
                            self.state['termination_confirmed'] = True
                            self.state['manual_cleanup_required'] = False
                            self.state['termination_status'] = 'absent_get_and_list'
                            self.persist()
                            return
                        self.error('termination_read', error)
                    except (TimeoutError, OSError) as error:
                        self.error('termination_read', error)
                    self.call('delete', sid)
                    self.event('termination_requested')
            except Exception as error:
                self.error('cleanup', error)
            self.clock.sleep(max(0, min(5, self.deadline-self.clock.now())))
        self.state['manual_cleanup_required'] = True
        self.persist()
    def launch(self):
        self.deadline = min(self.clock.now()+120, epoch(self.approval['launch_before_utc']))
        who = self.call('whoami').get('data', {})
        require(who.get('id') == self.plan['owner_user_id'], 'Authenticated personal owner mismatch')
        scope = who.get('scope', {}).get('sandbox', {})
        require(scope.get('read') is True and scope.get('write') is True, 'Sandbox permissions missing')
        require(not [r for r in self.call('listing') if r.get('status') not in TERMINAL], 'Existing active sandbox refused')
        validate_approval(self.plan, self.plan_sha, self.approval, self.clock.now())
        now = self.clock.now()
        self.state.update(create_intent=True, create_intent_at_utc=utc(now),
                          hard_deadline_utc=utc(min(now+7200, epoch(self.approval['hard_deadline_utc']))))
        self.state['create_body_sha256'] = digest(create_body(self.plan, self.state))
        self.persist()
        self.deadline = epoch(self.state['hard_deadline_utc'])-480
        try:
            validate_approval(self.plan, self.plan_sha, self.approval, self.clock.now())
        except (Exception, KeyboardInterrupt):
            self.state['create_intent'] = False  # Definitively before the single POST.
            self.persist()
            raise
        self.event('creation_request')
        try:
            row = self.call('create', create_body(self.plan, self.state), seconds=120)
            self.bind(row, direct=True)
        except Exception as error:
            self.error('creation_response', error)
            until = min(self.deadline, self.clock.now()+120)
            row = None
            while self.clock.now() < until:
                row = self.reconcile()
                if row:
                    break
                self.clock.sleep(max(0, min(5, until-self.clock.now())))
            require(row is not None, 'Creation result unresolved')
        self.state['resource_observation'] = resource_observation(row,self.plan)
        self.persist()
        identity(row, self.plan, self.state, self.clock.now())
        resources(row, self.plan)
        while row.get('status') != 'RUNNING':
            require(row.get('status') not in TERMINAL | {'ERROR'}, 'Sandbox failed before readiness')
            self.clock.sleep(min(5, max(0,self.deadline-self.clock.now())))
            row = self.call('get', self.state['sandbox_id'])
            identity(row, self.plan, self.state, self.clock.now())
            self.state['resource_observation'] = resource_observation(row,self.plan)
            self.persist()
            resources(row, self.plan)
        self.state['resource_contract_verified'] = True
        created, timezone_explicit = provider_timestamp(field(row, 'created_at', 'createdAt'))
        self.state['admitted_resource'] = dict(id=row['id'], name=row['name'], user_id=self.plan['owner_user_id'],
            created_at_utc=utc(created), provider_created_timezone_explicit=timezone_explicit,
            naive_provider_timestamp_assumption='UTC when timezone omitted', image=self.plan['image'],
            cpu_cores=8, memory_gb=32, disk_size_gb=100, gpu_count=0, vm=True, timeout_minutes=120,
            configuration_metadata=self.state['resource_observation']['configuration_metadata'],
            status=row['status'], region=row.get('region') if type(row.get('region')) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',row['region']) else None)
        self.persist()
        self.transfer_and_run()
        self.state['workload_passed'] = True
        self.persist()
    def run(self, recovering=False):
        validate_plan(self.plan, files=not recovering)
        validate_approval(self.plan, self.plan_sha, self.approval, self.clock.now(), recovering)
        if not recovering:
            self.directory.mkdir(mode=0o700, exist_ok=False)
        require(self.directory.is_dir() and not self.directory.is_symlink(), 'Invalid state ownership directory')
        with (self.directory/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if recovering:
                self.state = read(self.directory/'state.json')
                require(self.state.get('schema') == STATE_SCHEMA, 'Recovery binding mismatch')
                require(self.state.get('plan_sha256') == self.plan_sha and self.state.get('approval_sha256') == self.approval_sha, 'Recovery binding mismatch')
                token = self.state.get('idempotency_key')
                require(type(token) is str and re.fullmatch('[a-f0-9]{32}', token) and self.state.get('name') == 'f47-sandbox-'+token, 'Recovery resource name binding mismatch')
                if self.state.get('create_intent'):
                    require(self.state.get('create_body_sha256') == digest(create_body(self.plan, self.state)), 'Recovery create body binding mismatch')
                    created, end = epoch(self.state['create_intent_at_utc']), epoch(self.state['hard_deadline_utc'])
                    require(epoch(self.approval['approved_at_utc']) <= created < end <= min(created+7200, epoch(self.approval['hard_deadline_utc'])), 'Recovery deadline binding mismatch')
                if self.state.get('termination_confirmed'):
                    return self.state
            else:
                token = uuid.uuid4().hex
                self.state = dict(schema=STATE_SCHEMA, name='f47-sandbox-'+token,
                                  idempotency_key=token, plan_sha256=self.plan_sha, approval_sha256=self.approval_sha,
                                  owner_pid=os.getpid(), create_intent=False, workload_passed=False, termination_confirmed=False)
                self.persist()
            try:
                if not recovering:
                    self.launch()
            except (Exception, KeyboardInterrupt) as error:
                self.error('launch_or_workload', error)
                self.state['failure_type'] = type(error).__name__
                self.persist()
            finally:
                self.cleanup(recovering)
            self.state['status'] = ('finished_pending_evidence_verification' if all(self.state.get(k) for k in ('workload_passed','export_succeeded','termination_confirmed')) else 'failed_or_inconclusive')
            self.state['finished_at_utc'] = utc(self.clock.now())
            self.persist()
            return self.state

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check','launch','recover'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args(argv)
    p = read(args.plan)
    validate_plan(p, files=args.mode!='recover')
    if args.mode == 'check':
        print(json.dumps(dict(status='prepared_not_authorized', api_calls=0, plan_sha256=sha(args.plan))))
        return 0
    require(args.approval is not None, 'Explicit approval file required')
    a = read(args.approval)
    validate_approval(p, sha(args.plan), a, time.time(), args.mode=='recover')
    def interrupt(*_):
        raise InterruptedError('Supervisor interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    s = Supervisor(p, sha(args.plan), a, sha(args.approval), API(p)).run(args.mode=='recover')
    print(json.dumps({k:s.get(k) for k in ('status','sandbox_id','termination_confirmed','export_succeeded','manual_cleanup_required')}))
    return 0 if s['status']=='finished_pending_evidence_verification' else 1

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps(dict(status='refused_or_failed', error_type=type(error).__name__)))
        raise SystemExit(2)
