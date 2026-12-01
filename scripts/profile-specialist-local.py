#!/usr/bin/env python3
"""Disposable local CPU whole-cycle profile; no historical inputs are edited.

Run uses a declared fixed engineering schedule and saves raw records. --check is
read-only except for an exclusive postcheck report. Timers overlap only where
explicitly labelled: per-worker request totals must never be added to wall time.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
REVIEW = ROOT / 'artifacts/reviews/f45-specialist-profile'
RUN = ROOT / 'artifacts/runs/f45-profile-engineering-v1'
PLAN = REVIEW / 'plan.json'
STREAMS = {'self_play': None, 'frozen_f32': 'frozen_f32', 'tactical': 'tactical'}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def now():
    return datetime.now(timezone.utc).isoformat()


def source_inventory():
    paths = []
    for base in ('python', 'packages', 'contracts', 'tests'):
        paths.extend(p for p in (ROOT / base).rglob('*') if p.is_file() and p.suffix in ('.py', '.mjs', '.json'))
    paths.extend(p for p in (ROOT / 'vendor/pokemon-showdown/dist').rglob('*') if p.is_file())
    paths.extend(ROOT / p for p in ('package.json', 'package-lock.json', 'showdown.pin.json',
        'vendor/pokemon-showdown/.reference-build.json', 'scripts/profile-specialist-local.py'))
    for folder in ('artifacts/runs/f34-policy-reset-v1/7103/checkpoints/512',
                   'artifacts/runs/f32-observed-continuation-v1/7103/nonlinear/checkpoints/1024'):
        paths.extend(p for p in (ROOT / folder).iterdir() if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


class Timers:
    def __init__(self):
        self.c = Counter()
        self.lock = threading.Lock()
        self.originals = []

    def wrap(self, target, name, label, synchronize=False):
        original = getattr(target, name)
        self.originals.append((target, name, original))
        def wrapped(*args, **kwargs):
            started = time.perf_counter()
            result = original(*args, **kwargs)
            if synchronize:
                import jax
                jax.block_until_ready(result)
            elapsed = time.perf_counter() - started
            with self.lock:
                self.c[label + '_seconds'] += elapsed
                self.c[label + '_calls'] += 1
            return result
        setattr(target, name, wrapped)

    def snapshot(self):
        with self.lock:
            return dict(self.c)

    def delta(self, previous):
        current = self.snapshot()
        return {key: value - previous.get(key, 0) for key, value in current.items()}


class Memory:
    """Sample only this Python process and its explicitly owned Node workers."""
    def __init__(self, workers):
        self.parent = os.getpid()
        self.pids = [self.parent] + [w.process.pid for w in workers]
        self.stop = threading.Event()
        self.samples = []
        self.errors = []
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            try:
                result = subprocess.run(['/bin/ps', '-p', ','.join(map(str, self.pids)), '-o', 'pid=,rss='],
                    text=True, capture_output=True, timeout=1, check=True)
                rows = {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
                        if len(parts := line.split()) == 2}
                self.samples.append({'monotonic': time.monotonic(), 'rss_kib': rows})
            except Exception as exc:
                self.errors.append(repr(exc))
            self.stop.wait(.25)

    def start(self):
        self.thread.start()
        return self

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError('Memory sampler failed to stop')
        return {'sample_interval_seconds': .25, 'samples': self.samples, 'errors': self.errors,
            'parent_sampled_peak_mib': max((s['rss_kib'].get(self.parent, 0) / 1024 for s in self.samples), default=0),
            'workers_summed_sampled_peak_mib': max((sum(v for pid, v in s['rss_kib'].items()
                if pid != self.parent) / 1024 for s in self.samples), default=0),
            'scope': 'Sampled current RSS of profiler parent and explicit Node workers only; not a continuous high-water mark, not unrelated processes.'}


def specs(stream, count, *, warmup=False, evaluation=False):
    from pokemon_full_train.learning import derived_seed
    namespace = 'f45-profile-warmup-v1' if warmup else 'f45-profile-measured-v1'
    if evaluation:
        return [dict(seed=derived_seed(namespace, 'baseline-teams', 7103), episode=i,
            max_turns=240, split='development', swap=swap, opponent='baseline-v1',
            learner_side='p2' if swap else 'p1', actor_seed=derived_seed(namespace, 'baseline-actor', 7103))
            for i in range(count // 2) for swap in (False, True)]
    return [dict(seed=derived_seed(namespace, 'teams', 7103, stream), episode=i,
        max_turns=12 if warmup else 240, split='train', swap=False, opponent=STREAMS[stream],
        learner_side='p2' if i % 2 else 'p1', actor_seed=derived_seed(namespace, 'actor', 7103, stream))
        for i in range(count)]


def counts(collection):
    games = [game for _, game in collection]
    return {'games': len(games), 'terminal_games': sum(g['outcome']['kind'] == 'terminal' for g in games),
        'cutoff_games': sum(g['outcome']['kind'] == 'administrative_cutoff' for g in games),
        'decisions': sum(g['decisions'] for g in games),
        'accepted_decisions': sum(g['accepted_decisions'] for g in games),
        'accepted_controlled_decisions': sum(g['accepted_controlled_decisions'] for g in games),
        'rejected_decisions': sum(g['unavailable_choices'] for g in games),
        'collected_rows': sum(len(rows) for rows, _ in collection)}


def action_digest(games):
    return hashlib.sha256(canonical([{'episode': g['episode'], 'swap': g['swap'],
        'opponent': g['opponent'], 'provenance': g['provenance'], 'outcome': g['outcome'],
        'trace': [row[:3] for row in g['trace']], 'decisions': g['decisions'],
        'rejected_attempts': g['rejected_attempts']} for g in games])).hexdigest()


def prepare():
    if PLAN.exists() or RUN.exists():
        raise ValueError('Existing plan/run: do not overwrite or duplicate')
    plan = {'schema': 'f45-local-profile-v1', 'created_utc': now(),
        'purpose': 'Discarded engineering throughput profile, no competitive or learning claim',
        'cell_order_workers': [1, 4, 4, 1], 'host_seed': 7103,
        'fixed_games_per_stream_per_cell': {'self_play': 16, 'frozen_f32': 24, 'tactical': 32},
        'selected_rows_per_stream_per_cell': {'self_play': 256, 'frozen_f32': 256, 'tactical': 512},
        'evaluation_games_per_cell': 8, 'warmup_games_per_cell': {'self_play': 4, 'frozen_f32': 4},
        'warmup_max_turns': 12, 'measured_max_turns': 240,
        'optimizer_steps_per_cell': 8, 'additional_compile_warmup_steps': 8,
        'expected_physical_games': 352, 'expected_optimizer_steps': 40,
        'expected_measured_selected_rows': 4096, 'execution_wall_cap_seconds': 600,
        'phase_deadline_utc': '2026-11-09T20:55:02Z',
        'initialization': 'Read-only F34 seed7103 cohort512 parameters and Adam step4096; same frozen F32. All cells and compile warmup start from identical states. Updated states are discarded.',
        'schedules': {'warmup': {s: specs(s, 4, warmup=True) for s in ('self_play', 'frozen_f32')},
            'measured': {s: specs(s, n) for s, n in {'self_play':16, 'frozen_f32':24, 'tactical':32}.items()},
            'evaluation': specs('baseline-v1', 8, evaluation=True)},
        'limits': {'spend': 0, 'network': False, 'teacher': False, 'model_downloads': False,
                   'production_checkpoint_writes': False, 'new_training_campaign': False},
        'timer_caveats': ['Worker read time combines simulation, Node serialization, pipe wait and host scheduling; it is not pure simulation.',
            'Summed per-worker durations overlap in parallel and are not additive wall-time components.',
            'Python JSON decoding and protocol checks remain in request residual time, not separately isolated.',
            'Runtime wrappers and 250ms process memory sampling add overhead. Same instrumentation in every cell.',
            'ABBA order limits but does not eliminate shared-machine load and thermal confounding.'],
        'readiness': {'psutil_available': False, 'fallback': 'stdlib bounded ps sampler; no installation'}}
    write(PLAN, plan)
    write(REVIEW / 'input-hashes.json', source_inventory())
    print(json.dumps({'status': 'prepared', 'games': 352, 'optimizer_steps': 40, 'plan_sha256': sha(PLAN)}))


def run():
    import jax
    import numpy as np
    from pokemon_fit.data import fingerprint
    from pokemon_full.learner import parameter_hash
    from pokemon_full_train.learning import derived_seed
    from pokemon_full_train.storage import runtime
    import pokemon_structured_policy.actor as actor
    import pokemon_nonlinear_policy.actor as frozen_actor
    from pokemon_structured_policy.learning import optimize_batch
    from pokemon_online_continuation.common import load_initial, state_hash
    from pokemon_online_continuation.campaign import annotate_selection
    from pokemon_teacher_assisted.collector import Pool
    from pokemon_worker_watch.transport import Worker
    from pokemon_transfer.common import select

    plan = json.loads(PLAN.read_text())
    hashes = json.loads((REVIEW / 'input-hashes.json').read_text())
    for rel, expected in hashes.items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Input changed before execution: ' + rel)
    RUN.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    stop = min(time.time() + plan['execution_wall_cap_seconds'],
               datetime.fromisoformat(plan['phase_deadline_utc'].replace('Z', '+00:00')).timestamp())
    def timeout(_sig, _frame):
        raise TimeoutError('F45 bounded engineering execution deadline')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.01, stop - time.time()))
    cells, completed, pool = [], [], None
    try:
        execution = runtime()
        if execution['backend'] != 'cpu' or execution['x64']:
            raise ValueError('Expected CPU FP32 runtime')
        parameters, optimizer, catalog, frozen, identity = load_initial(7103)
        initial = state_hash(parameters, optimizer)
        timers = Timers()
        timers.wrap(actor, 'encode_packed', 'structured_feature_encoding')
        timers.wrap(actor, 'infer', 'structured_jax_infer_sync', synchronize=True)
        timers.wrap(frozen_actor, 'infer', 'frozen_jax_infer_sync', synchronize=True)
        timers.wrap(Worker, '_write_all', 'worker_write_sum')
        timers.wrap(Worker, '_read_line', 'worker_read_wait_sum')
        timers.wrap(Worker, 'request', 'worker_request_sum')
        compile_warmup = None
        batch_reference = None
        for index, workers in enumerate(plan['cell_order_workers']):
            if time.time() >= stop:
                raise TimeoutError('No next cell after profile cutoff')
            folder = RUN / f'cell-{index}-workers-{workers}'
            folder.mkdir()
            cell_start = time.perf_counter()
            startup = time.perf_counter()
            pool = Pool(folder / 'workers', workers, catalog, frozen)
            startup_seconds = time.perf_counter() - startup
            memory = Memory(pool.workers).start()
            pids = [w.process.pid for w in pool.workers]
            try:
                warmup = []
                for stream, schedule in plan['schedules']['warmup'].items():
                    before = timers.snapshot()
                    result, profile = pool.collect(parameters, schedule)
                    record = {'stream': stream, 'specs': schedule, 'games': [g for _, g in result],
                        'counts': counts(result), 'profile': profile, 'subtimers': timers.delta(before)}
                    write(folder / f'warmup-{stream}.json', record)
                    warmup.append(record)
                    completed.extend({'cell': index, 'phase': 'warmup', 'stream': stream, 'episode': g['episode']} for _, g in result)
                measured_started = time.perf_counter()
                batches, stream_records = [], []
                batch_assembly_seconds = 0.
                for stream, schedule in plan['schedules']['measured'].items():
                    before = timers.snapshot()
                    result, profile = pool.collect(parameters, schedule)
                    subtimers = timers.delta(before)
                    tick = time.perf_counter()
                    selected, selection = select(result, derived_seed('f45-profile-selection-v1', stream),
                        0, plan['selected_rows_per_stream_per_cell'][stream])
                    rejected_selection = annotate_selection(result, selection)
                    batch_assembly_seconds += time.perf_counter() - tick
                    games = [g for _, g in result]
                    record = {'stream': stream, 'specs': schedule, 'games': games, 'counts': counts(result),
                        'profile': profile, 'subtimers': subtimers, 'selection': selection,
                        'rejected_selection': rejected_selection, 'action_outcome_sha256': action_digest(games)}
                    write(folder / f'measured-{stream}.json', record)
                    stream_records.append(record)
                    batches.append(selected)
                    completed.extend({'cell': index, 'phase': 'measured', 'stream': stream, 'episode': g['episode']} for g in games)
                tick = time.perf_counter()
                batch = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
                batch_assembly_seconds += time.perf_counter() - tick
                with (folder / 'batch.npz').open('xb') as out:
                    np.savez_compressed(out, **batch)
                parity = {}
                if batch_reference is None:
                    batch_reference = {k: v.copy() for k, v in batch.items()}
                for key in batch:
                    a, b = batch_reference[key], batch[key]
                    parity[key] = {'equal': bool(np.array_equal(a, b)),
                        'max_abs_difference': float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))}
                if index == 0:
                    tick = time.perf_counter()
                    _, warm_opt, warm_metrics = optimize_batch(parameters, optimizer, batch,
                        derived_seed('f45-profile-optimizer-v1', 7103))
                    compile_warmup = {'seconds': time.perf_counter() - tick, 'steps': len(warm_metrics),
                        'initial_step': int(optimizer[2]), 'final_step': int(warm_opt[2])}
                    write(RUN / 'update-compile-warmup.json', compile_warmup)
                tick = time.perf_counter()
                disposable, disposable_opt, metrics = optimize_batch(parameters, optimizer, batch,
                    derived_seed('f45-profile-optimizer-v1', 7103))
                update_seconds = time.perf_counter() - tick
                if len(metrics) != 8 or int(disposable_opt[2]) != int(optimizer[2]) + 8:
                    raise ValueError('Disposable optimizer count mismatch')
                training_cycle_seconds = sum(r['profile']['collection_seconds'] for r in stream_records) + batch_assembly_seconds + update_seconds
                before = timers.snapshot()
                evaluation, evaluation_profile = pool.collect(parameters, plan['schedules']['evaluation'])
                evaluation_record = {'specs': plan['schedules']['evaluation'], 'games': [g for _, g in evaluation],
                    'counts': counts(evaluation), 'profile': evaluation_profile, 'subtimers': timers.delta(before),
                    'action_outcome_sha256': action_digest([g for _, g in evaluation])}
                if evaluation_record['counts']['collected_rows'] != 0:
                    raise ValueError('Evaluation learner rows')
                write(folder / 'evaluation.json', evaluation_record)
                completed.extend({'cell': index, 'phase': 'evaluation', 'episode': g['episode']} for _, g in evaluation)
                memory_record = memory.finish()
                tick = time.perf_counter()
                pool.close()
                cleanup_seconds = time.perf_counter() - tick
                cleanup = [w.cleanup_result for w in pool.workers]
                if any(w.process.poll() is None for w in pool.workers):
                    raise ValueError('Owned worker survived close')
                write(folder / 'memory.json', memory_record)
                write(folder / 'cleanup.json', cleanup)
                count = dict(sum((Counter(r['counts']) for r in stream_records), Counter()))
                selected_rows = sum(r['selection']['selected_rows'] for r in stream_records)
                collection_seconds = sum(r['profile']['collection_seconds'] for r in stream_records)
                cell = {'cell': index, 'workers': workers, 'worker_pids': pids, 'startup_seconds': startup_seconds,
                    'warmup_collection_seconds': sum(r['profile']['collection_seconds'] for r in warmup),
                    'training': count, 'evaluation': evaluation_record['counts'], 'selected_rows': selected_rows,
                    'excluded_rows': count['collected_rows'] - selected_rows, 'collection_seconds': collection_seconds,
                    'batch_assembly_seconds': batch_assembly_seconds, 'update_seconds': update_seconds,
                    'training_cycle_seconds': training_cycle_seconds, 'measured_elapsed_seconds': time.perf_counter() - measured_started,
                    'accepted_decisions_per_collection_second': count['accepted_decisions'] / collection_seconds,
                    'accepted_controlled_decisions_per_collection_second': count['accepted_controlled_decisions'] / collection_seconds,
                    'selected_rows_per_training_cycle_second': selected_rows / training_cycle_seconds,
                    'completed_training_games_per_collection_hour': count['games'] * 3600 / collection_seconds,
                    'evaluation_seconds': evaluation_profile['collection_seconds'],
                    'optimizer_steps': len(metrics), 'batch_sha256': fingerprint(batch), 'batch_numeric_parity_to_cell0': parity,
                    'disposable_parameter_hash': parameter_hash(disposable), 'disposable_state_hash': state_hash(disposable, disposable_opt),
                    'initial_state_unchanged': state_hash(parameters, optimizer) == initial,
                    'action_outcome_hashes': {r['stream']: r['action_outcome_sha256'] for r in stream_records},
                    'evaluation_action_outcome_hash': evaluation_record['action_outcome_sha256'],
                    'cleanup_seconds': cleanup_seconds, 'cell_elapsed_seconds': time.perf_counter() - cell_start,
                    'parent_process_cumulative_peak_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == 'darwin' else 1024),
                    'parent_sampled_peak_mib': memory_record['parent_sampled_peak_mib'],
                    'workers_summed_sampled_peak_mib': memory_record['workers_summed_sampled_peak_mib']}
                if not cell['initial_state_unchanged']:
                    raise ValueError('Initial state was mutated')
                write(folder / 'summary.json', cell)
                cells.append(cell)
                print(json.dumps({'cell': index, 'workers': workers, 'collection_seconds': collection_seconds,
                    'update_seconds': update_seconds, 'games': count['games'], 'accepted_decisions': count['accepted_decisions']}), flush=True)
            finally:
                if memory.thread.is_alive():
                    memory.finish()
                pool.close()
                pool = None
        drift = [rel for rel, expected in hashes.items() if sha(ROOT / rel) != expected]
        if drift:
            raise ValueError('Bound input changed: ' + repr(drift))
        actions_equal = all(c['action_outcome_hashes'] == cells[0]['action_outcome_hashes']
            and c['evaluation_action_outcome_hash'] == cells[0]['evaluation_action_outcome_hash'] for c in cells)
        report = {'status': 'passed' if actions_equal else 'completed-with-action-divergence',
            'schema': 'f45-profile-report-v1', 'created_utc': now(), 'plan_sha256': sha(PLAN),
            'input_hashes_sha256': sha(REVIEW / 'input-hashes.json'), 'runtime': execution, 'initial_identity': identity,
            'initial_state_hash': initial, 'cells': cells, 'compile_warmup': compile_warmup,
            'physical_games': len(completed), 'optimizer_steps': sum(c['optimizer_steps'] for c in cells) + compile_warmup['steps'],
            'measured_selected_rows': sum(c['selected_rows'] for c in cells),
            'action_outcome_parity': actions_equal, 'all_selected_batches_bit_identical': all(c['batch_sha256'] == cells[0]['batch_sha256'] for c in cells),
            'all_disposable_updates_bit_identical': all(c['disposable_state_hash'] == cells[0]['disposable_state_hash'] for c in cells),
            'elapsed_seconds': time.perf_counter() - started, 'unchanged_bound_files': len(hashes),
            'production_weights_written': False, 'spend': 0, 'network_used': False,
            'caveats': plan['timer_caveats'] + ['All repetitions share fixed games and one frozen host seed; no statistical population or strength claim.',
                'Selected-row throughput is workload-specific because fixed engineering games deliberately overcollect per-stream quotas.',
                'PPO minibatch KL/clip are pre-update descriptive statistics; no full-batch post-update KL claim.']}
        if report['physical_games'] != plan['expected_physical_games'] or report['optimizer_steps'] != plan['expected_optimizer_steps']:
            raise ValueError('Total execution counts differ from plan')
        write(RUN / 'report.json', report)
        outputs = {str(p.relative_to(ROOT)): sha(p) for p in RUN.rglob('*') if p.is_file()}
        write(REVIEW / 'output-hashes.json', outputs)
        print(json.dumps({'status': report['status'], 'seconds': report['elapsed_seconds'], 'games': report['physical_games'],
            'batch_parity': report['all_selected_batches_bit_identical'], 'action_parity': actions_equal}), flush=True)
    except BaseException as exc:
        write(RUN / 'failure.json', {'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc(),
            'completed_cells': cells, 'completed_games': completed, 'elapsed_seconds': time.perf_counter() - started})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if pool is not None:
            pool.close()


def check():
    import numpy as np
    plan = json.loads(PLAN.read_text())
    report = json.loads((RUN / 'report.json').read_text())
    inputs = json.loads((REVIEW / 'input-hashes.json').read_text())
    outputs = json.loads((REVIEW / 'output-hashes.json').read_text())
    checked = 0
    for inventory in (inputs, outputs):
        for rel, expected in inventory.items():
            if sha(ROOT / rel) != expected:
                raise ValueError('Postcheck hash mismatch: ' + rel)
            checked += 1
    physical, selected, decisions = 0, 0, 0
    action_hashes, batch_arrays = [], []
    for index, workers in enumerate(plan['cell_order_workers']):
        folder = RUN / f'cell-{index}-workers-{workers}'
        action_hash = {}
        for kind, stream_sizes in [('warmup', plan['warmup_games_per_cell']), ('measured', plan['fixed_games_per_stream_per_cell'])]:
            for stream, expected_games in stream_sizes.items():
                rec = json.loads((folder / f'{kind}-{stream}.json').read_text())
                games = rec['games']
                assert len(games) == expected_games == rec['counts']['games']
                assert rec['specs'] == plan['schedules'][kind][stream]
                for game in games:
                    assert game['accepted_decisions'] + game['unavailable_choices'] == game['decisions']
                    assert len(game['trace']) == game['decisions']
                    assert game['eligible_learner_rows'] >= game['accepted_controlled_decisions']
                    decisions += game['decisions']
                physical += len(games)
                if kind == 'measured':
                    selection = rec['selection']
                    assert selection['collected_rows'] == sum(g['eligible_learner_rows'] for g in games)
                    assert selection['selected_rows'] + selection['excluded_rows'] == selection['collected_rows']
                    assert len(set(selection['selected_indices'])) == selection['selected_rows'] == plan['selected_rows_per_stream_per_cell'][stream]
                    selected += selection['selected_rows']
                    action_hash[stream] = action_digest(games)
                    assert action_hash[stream] == rec['action_outcome_sha256']
        rec = json.loads((folder / 'evaluation.json').read_text())
        assert rec['specs'] == plan['schedules']['evaluation']
        assert len(rec['games']) == plan['evaluation_games_per_cell']
        assert rec['counts']['collected_rows'] == 0
        physical += len(rec['games'])
        decisions += sum(g['decisions'] for g in rec['games'])
        action_hash['evaluation'] = action_digest(rec['games'])
        action_hashes.append(action_hash)
        with np.load(folder / 'batch.npz', allow_pickle=False) as arrays:
            batch_arrays.append({key: arrays[key].copy() for key in arrays.files})
        cleanup = json.loads((folder / 'cleanup.json').read_text())
        assert len(cleanup) == workers
        for item in cleanup:
            assert item['ok'] is True and not item['errors'] and item['returncode'] is not None
    assert physical == plan['expected_physical_games'] == report['physical_games']
    assert selected == plan['expected_measured_selected_rows'] == report['measured_selected_rows']
    assert report['optimizer_steps'] == plan['expected_optimizer_steps']
    parity = all(a == action_hashes[0] for a in action_hashes)
    exact = all(all(np.array_equal(b[k], batch_arrays[0][k]) for k in b) for b in batch_arrays)
    assert parity == report['action_outcome_parity'] and exact == report['all_selected_batches_bit_identical']
    result = {'status': 'passed', 'created_utc': now(), 'checked_file_hashes': checked,
        'physical_games': physical, 'measured_selected_rows': selected, 'all_physical_decisions': decisions,
        'action_outcome_parity': parity, 'selected_batch_parity': exact,
        'scope': 'Separate invocation recomputed raw-game accounting, selected-row budgets, action hashes and array equality; rehashed every bound input and saved output. No games or updates executed.'}
    write(REVIEW / 'postcheck.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'check'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'check': check}[args.mode]()
