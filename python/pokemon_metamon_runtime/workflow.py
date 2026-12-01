"""Single fixed F44 evaluation launch; no retries, training, or receipt mutation."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .screen import ROOT, digest, exclusive, remaining

REVIEW=ROOT/'artifacts/reviews/f44-metamon-runtime'
RUN=ROOT/'artifacts/runs/f44-metamon-screen-v1'
PLAN=REVIEW/'plan-v2.json'
SCHEDULE=REVIEW/'schedule-admission-v2.json'


def process_snapshot(*, timeout=1.):
    """Read process identities, including detached descendants' own sessions."""
    result = subprocess.run(
        ['ps', '-axo', 'pid=,ppid=,pgid=,lstart=,stat=,command='],
        capture_output=True, text=True, check=True, timeout=timeout)
    rows = {}
    for line in result.stdout.splitlines():
        parts = line.split(None, 9)
        if len(parts) != 10:
            continue
        pid, ppid, pgid = map(int, parts[:3])
        rows[pid] = {'pid': pid, 'ppid': ppid, 'pgid': pgid,
                     'lstart': ' '.join(parts[3:8]), 'stat': parts[8],
                     'command': parts[9]}
    return rows


def same_process(current, recorded):
    # PPID can change when a stage exits; it is evidence, not an identity key.
    if current is None or any(current[k] != recorded[k]
                              for k in ('pid', 'pgid', 'lstart')):
        return False
    # macOS replaces an already-owned zombie's command with '(Python)'/'(node)'.
    # Keep strict command equality for live processes, including reused PIDs.
    return current['stat'].startswith('Z') or current['command'] == recorded['command']


def observe_tree(root_pid, observed, *, timeout=1.):
    rows = process_snapshot(timeout=timeout)
    if not observed and root_pid in rows:
        observed[root_pid] = dict(rows[root_pid])
    owned = {pid for pid, identity in observed.items()
             if same_process(rows.get(pid), identity)}
    while True:
        children = {pid for pid, row in rows.items()
                    if row['ppid'] in owned and pid not in observed}
        if not children:
            break
        for pid in children:
            observed[pid] = dict(rows[pid])
        owned.update(children)
    return rows


def owned_remaining(rows, observed):
    return [rows[pid] for pid, identity in observed.items()
            if same_process(rows.get(pid), identity)]


def inspect_with_retry(root_pid, observed, errors, phase, *, until=None):
    """A missing snapshot is unknown, never an empty process inventory."""
    until = time.monotonic() + 3.2 if until is None else until
    for attempt in range(3):
        left = until - time.monotonic()
        if left <= 0:
            break
        try:
            return observe_tree(root_pid, observed, timeout=min(1., left))
        except Exception as exc:
            errors.append({'phase': phase, 'attempt': attempt + 1,
                           'error': repr(exc), 'observed_unix': time.time()})
            if attempt < 2:
                time.sleep(min(.05, max(0., until - time.monotonic())))
    return None


def signal_owned(root_pid, observed, sig, events, errors=None):
    # Refresh ancestry immediately before signaling. Never signal a reused PID
    # or a group containing a process whose ownership has not been established.
    rows = inspect_with_retry(root_pid, observed, errors if errors is not None else [],
                              'before_' + sig.name)
    if rows is None:
        events.append({'signal': sig.name, 'sent': False,
                       'reason': 'Process inspection unavailable; ownership unverified'})
        return
    owned = owned_remaining(rows, observed)
    for pgid in sorted({row['pgid'] for row in owned}):
        members = [row for row in rows.values() if row['pgid'] == pgid]
        verified = all(row['pid'] in observed and
                       same_process(row, observed[row['pid']]) for row in members)
        if not verified:
            events.append({'signal': sig.name, 'pgid': pgid,
                           'sent': False, 'reason': 'Unverified process-group member',
                           'members': members})
            continue
        if all(row['stat'].startswith('Z') for row in members):
            continue
        event = {'signal': sig.name, 'pgid': pgid, 'members': members}
        try:
            os.killpg(pgid, sig)
            event['sent'] = True
        except ProcessLookupError:
            event.update(sent=False, reason='Group exited before signal')
        events.append(event)


def supervise(proc, deadline, *, term_grace=5., kill_grace=5., poll_interval=.1):
    """Boundedly clean observed identities; polling cannot capture every fast fork."""
    observed, events, inspection_errors = {}, [], []
    timed_out, interrupted = False, None
    try:
        while True:
            if time.time() >= deadline:
                timed_out = True
                break
            rows = inspect_with_retry(proc.pid, observed, inspection_errors, 'monitor',
                until=time.monotonic() + min(3.2, max(.01, deadline - time.time())))
            if rows is None:
                if time.time() >= deadline:
                    timed_out = True
                    break
                raise RuntimeError('Process inspection unavailable after bounded retries')
            code = proc.poll()
            if code is not None:
                break
            if time.time() >= deadline:
                timed_out = True
                break
            time.sleep(min(poll_interval, max(0., deadline - time.time())))
    except BaseException as exc:
        interrupted = exc
    # Capture detached workers before any signal, even after stage parent exit.
    rows = inspect_with_retry(proc.pid, observed, inspection_errors, 'before_cleanup')
    initial_survivors = None if rows is None else owned_remaining(rows, observed)
    for sig, grace in ((signal.SIGTERM, term_grace), (signal.SIGKILL, kill_grace)):
        if rows is not None and not owned_remaining(rows, observed):
            break
        signal_owned(proc.pid, observed, sig, events, inspection_errors)
        until = time.monotonic() + grace
        while time.monotonic() < until:
            proc.poll()  # Reap the stage if it has exited.
            rows = inspect_with_retry(proc.pid, observed, inspection_errors,
                                      'after_' + sig.name, until=until)
            if rows is not None and not owned_remaining(rows, observed):
                break
            time.sleep(min(poll_interval, max(0., until - time.monotonic())))
    proc.poll()
    rows = inspect_with_retry(proc.pid, observed, inspection_errors, 'final')
    survivors = None if rows is None else owned_remaining(rows, observed)
    uncertain = rows is None or not observed
    report = {'exit_code': proc.returncode, 'timed_out': timed_out,
              'ended_unix': time.time(), 'observed_processes': list(observed.values()),
              'survivors_before_cleanup': initial_survivors,
              'signals': events, 'survivors_after_cleanup': survivors,
              'all_observed_identities_absent': not uncertain and not survivors,
              'cleanup_uncertain': uncertain, 'inspection_errors': inspection_errors,
              'identity_scope': 'PID, PGID, lstart and live command; known zombies may change command; PPID tracks ancestry',
              'polling_limitation': 'A descendant reparented before its ancestry is first observed may be missed. Absence covers observed identities, not all possible descendants.',
              'inspection_policy': {'attempts_per_snapshot': 3, 'timeout_per_attempt_seconds': 1.,
                                    'maximum_snapshot_retry_window_seconds': 3.2},
              'poll_interval_seconds': poll_interval,
              'supervision_error': None if interrupted is None else repr(interrupted)}
    if interrupted is not None:
        # Return evidence to the caller before it propagates stage failure.
        report['exit_code'] = report['exit_code'] or 1
    return report


def verify(admission):
    for name, expected in admission['source_files'].items():
        if digest(ROOT/name)!=expected or digest(ROOT/admission['archive_root']/name)!=expected:
            raise ValueError('Admitted source changed: '+name)
    for name,expected in admission['qualification_files'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Qualification changed: '+name)


def main():
    admission=json.loads((REVIEW/'admission/manifest.json').read_text())
    if admission['status']!='passed':raise ValueError('Missing F44 admission')
    verify(admission)
    RUN.mkdir(parents=True,exist_ok=False)
    deadline=time.time()+3600
    exclusive(REVIEW/'workflow-claim.json',{'pid':os.getpid(),'started_unix':time.time(),
        'deadline_unix':deadline,'admission_sha256':digest(REVIEW/'admission/manifest.json'),
        'run_root':str(RUN.relative_to(ROOT)),'no_restarts':True})
    base=os.environ.copy();base.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='python',
        TORCHDYNAMO_DISABLE='1',METAMON_CACHE_DIR=str(ROOT/'artifacts/vendor/metamon-f44-cache'),
        WANDB_MODE='disabled',HF_HUB_OFFLINE='1',JAX_PLATFORMS='cpu')
    stages=[('candidate',ROOT/'.venv-metamon-f43/bin/python','pokemon_metamon_runtime.screen'),
            ('controls',ROOT/'.venv/bin/python','pokemon_metamon_runtime.control_screen')]
    completed=[];started=time.perf_counter()
    try:
        for name,python,module in stages:
            verify(admission);remaining(deadline)
            command=[str(python),'-m',module,'--plan',str(PLAN),'--output',str(RUN/name),
                '--schedule-admission',str(SCHEDULE),'--deadline-unix',str(deadline)]
            with (REVIEW/(name+'-science.log')).open('xb') as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                exclusive(REVIEW/(name+'-science-launch.json'),{'pid':proc.pid,'pgid':proc.pid,
                    'command':command,'started_unix':time.time(),'deadline_unix':deadline})
                exit_record = supervise(proc, deadline)
                exclusive(REVIEW/(name+'-science-exit.json'), exit_record)
                if (exit_record['exit_code'] != 0 or exit_record['timed_out'] or
                        exit_record['supervision_error'] or
                        exit_record['survivors_before_cleanup'] or
                        not exit_record['all_observed_identities_absent']):
                    raise RuntimeError(name+' scientific stage failed')
            report=json.loads((RUN/name/'report.json').read_text())
            if report['status']!='passed' or report['engineering'] or report['games']!=(64 if name=='candidate' else 192):
                raise ValueError('Incomplete scientific report: '+name)
            completed.append(name);verify(admission)
        exclusive(REVIEW/'workflow-exit.json',{'status':'passed','exit_code':0,'completed_stages':completed,
            'wall_seconds':time.perf_counter()-started,'ended_unix':time.time(),'optimizer_steps':0})
    except BaseException as exc:
        exclusive(REVIEW/'workflow-failure.json',{'status':'failed','error':repr(exc),'completed_stages':completed,
            'unstarted_or_incomplete_stages':[x[0] for x in stages if x[0] not in completed],
            'wall_seconds':time.perf_counter()-started,'ended_unix':time.time()})
        raise

if __name__=='__main__':main()
