#!/usr/bin/env python3
"""F47 portable, disposable CPU throughput probe; never provisions a resource.

prepare is offline and does not execute games. run requires a separately supplied
approval bound to the prepared plan. check reads evidence without new rollouts.
The unchanged F45 schedules are repeated at capacities 4/8/8/4. Only within-
capacity exactness is required; differences across capacities remain visible.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
spec = importlib.util.spec_from_file_location('f47_original_helpers', ROOT / 'scripts/profile-specialist-local.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
write, sha, canonical, now = old.write, old.sha, old.canonical, old.now
ORDER = [4, 8, 8, 4]
F45_PLAN = 'artifacts/reviews/f45-specialist-profile/plan.json'
F45_BUILD = 'artifacts/reviews/f45-specialist-milestone/pinned-build-current.json'
PURPOSE = 'f47-cpu-throughput-only'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def absolute(path):
    path = Path(path)
    require(path.is_absolute(), 'Output and authorization paths must be absolute')
    return path.resolve()


def file_inventory(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def verify_inventory(folder, expected, *, exact=True):
    if exact:
        require(set(file_inventory(folder)) == set(expected), 'Output inventory mismatch')
    for name, digest in expected.items():
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe inventory path')
        path = folder / rel
        require(path.is_file() and not path.is_symlink() and sha(path) == digest, 'Hash mismatch: ' + name)


def dependency_paths():
    """Conservative portable source/data list; excludes the rejected fast encoder.

    Showdown additionally needs its clean Git checkout and matching Node runtime;
    the packaging layer owns those and installed Python dependencies.
    """
    paths = []
    for name in ('python', 'packages', 'contracts'):
        paths += [p for p in (ROOT / name).rglob('*') if p.is_file()
                  and p.suffix in ('.py', '.mjs', '.json')
                  and 'pokemon_fast_encoder' not in p.parts]
    paths += [ROOT / name for name in ('scripts/profile-specialist-local.py',
        'scripts/prime-cpu-probe.py', 'tests/test_f47_cpu_probe.py', F45_PLAN, F45_BUILD,
        'package.json', 'package-lock.json', 'showdown.pin.json',
        'artifacts/reports/f34-policy-reset.json', 'artifacts/runs/f34-policy-reset-v1/report.json',
        'artifacts/reports/f32-observed-continuation.json',
        'artifacts/runs/f32-observed-continuation-v1/report.json')]
    for folder in ('artifacts/runs/f34-policy-reset-v1/7103/checkpoints/512',
                   'artifacts/runs/f32-observed-continuation-v1/7103/nonlinear/checkpoints/1024'):
        paths += [p for p in (ROOT / folder).iterdir() if p.is_file()]
    paths.append(ROOT / read(ROOT / 'contracts/observed-continuation-v1/plan.json')['catalog'])
    return sorted(set(str(p.relative_to(ROOT)) for p in paths))


def budget(plan):
    n = len(plan['order_workers'])
    schedules = plan['schedules']
    training = sum(map(len, schedules['measured'].values()))
    warmup = sum(map(len, schedules['warmup'].values()))
    evaluation = len(schedules['evaluation'])
    selected = sum(plan['selected_rows_per_stream_per_cell'].values())
    require(selected % plan['minibatch_rows'] == 0, 'Nonintegral minibatch count')
    steps = plan['epochs'] * (selected // plan['minibatch_rows'])
    return {'physical_games': n * (training + warmup + evaluation),
        'training_games': n * training, 'warmup_games': n * warmup,
        'evaluation_games': n * evaluation, 'measured_selected_rows': n * selected,
        'measured_presentations': n * selected * plan['epochs'],
        'measured_optimizer_steps': n * steps, 'compile_warmup_steps': steps,
        'disposable_optimizer_steps': (n + 1) * steps}


def validate_plan(plan):
    former = read(ROOT / F45_PLAN)
    fixed = {'schema': 'f47-cpu-probe-plan-v1', 'purpose': PURPOSE,
        'order_workers': ORDER, 'host_seed': 7103, 'encoder': 'original-structured',
        'epochs': 2, 'minibatch_rows': 256, 'execution_cap_seconds': 600,
        'resource_lifetime_cap_seconds': 7200,
        'selected_rows_per_stream_per_cell': former['selected_rows_per_stream_per_cell'],
        'schedules': former['schedules'], 'f45_schedule_plan_sha256': sha(ROOT / F45_PLAN),
        'selection_namespace': 'f45-profile-selection-v1',
        'optimizer_namespace': 'f45-profile-optimizer-v1'}
    require(all(plan.get(k) == v for k, v in fixed.items()), 'Fixed F47 plan drift')
    expected = budget(plan)
    require(expected == plan.get('expected_counts'), 'Derived count mismatch')
    require((expected['physical_games'], expected['disposable_optimizer_steps'],
             expected['measured_selected_rows']) == (352, 40, 4096), 'Fixed workload budget')
    return plan


def authorized_stop(plan, plan_sha, authorization, wall_time=None):
    wall_time = time.time() if wall_time is None else wall_time
    require(authorization.get('user_approved') is True, 'Separate explicit user approval required')
    require(authorization.get('purpose') == PURPOSE, 'Authorization purpose mismatch')
    require(authorization.get('plan_sha256') == plan_sha, 'Authorization plan binding')
    value = datetime.fromisoformat(authorization['deadline_utc'].replace('Z', '+00:00'))
    require(value.tzinfo is not None and value.utcoffset().total_seconds() == 0,
            'Authorization deadline must be absolute UTC')
    require(value.timestamp() > wall_time, 'Authorization expired; no new work')
    return min(value.timestamp(), wall_time + plan['execution_cap_seconds'])


def prepare(output):
    output = absolute(output)
    require(not output.exists(), 'Existing prepared output; do not overwrite')
    former = read(ROOT / F45_PLAN)
    plan = {'schema': 'f47-cpu-probe-plan-v1', 'created_utc': now(), 'purpose': PURPOSE,
        'order_workers': ORDER, 'host_seed': 7103, 'encoder': 'original-structured',
        'epochs': 2, 'minibatch_rows': 256, 'execution_cap_seconds': 600,
        'resource_lifetime_cap_seconds': 7200,
        'schedules': former['schedules'],
        'selected_rows_per_stream_per_cell': former['selected_rows_per_stream_per_cell'],
        'f45_schedule_plan_sha256': sha(ROOT / F45_PLAN),
        'selection_namespace': 'f45-profile-selection-v1',
        'optimizer_namespace': 'f45-profile-optimizer-v1',
        'scope': 'Disposable repeated engineering workload, no strength claim or production updates',
        'timing_caveats': former['timer_caveats'] + [
            'Cycle includes measured collection, batch assembly and update, excluding setup, warmup, evaluation, serialization and cleanup.',
            'Same-capacity repeats must be exact. Across-capacity differences are reported, not silently cast or tolerated.',
            'One in-memory compile update is compared with restored-checkpoint next update; no hidden recomputation steps.',
            'Memory covers parent and explicit Node workers at 250 ms intervals, not the full process tree.',
            'This process does not provision resources or control provider billing. A separate supervisor owns resource termination.']}
    plan['expected_counts'] = budget(plan)
    validate_plan(plan)
    inputs = {name: sha(ROOT / name) for name in dependency_paths()}
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'plan.json', plan)
    write(output / 'input-hashes.json', inputs)
    return {'status': 'prepared-not-authorized', 'plan_sha256': sha(output / 'plan.json'),
            'input_files': len(inputs), 'expected_counts': plan['expected_counts']}


def build_manifest():
    result = subprocess.run(['node', 'packages/reference-node/cli.mjs', 'describe'], cwd=ROOT,
                            capture_output=True, text=True, check=True, timeout=30)
    actual, prior = json.loads(result.stdout), read(ROOT / F45_BUILD)
    # The original build verifier still checks clean Git source, lock, dist,
    # PRNG and exact Node version. The old OS/arch receipt is not this runtime.
    stable = set(prior) - {'build', 'manifest_id'}
    require(all(actual.get(k) == prior[k] for k in stable), 'Pinned simulator/format/source identity')
    keys = ('commit', 'lock_sha256', 'dist_sha256', 'prng_dependency_sha256')
    require(all(actual['build'].get(k) == prior['build'][k] for k in keys), 'Pinned build content identity')
    return actual


def compare_arrays(first, second, label):
    import numpy as np
    require(set(first) == set(second), label + ': array inventory')
    for key in first:
        a, b = np.asarray(first[key]), np.asarray(second[key])
        require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                label + ': exact mismatch ' + key)


def array_differences(first, second):
    import numpy as np
    require(set(first) == set(second), 'Across-capacity array inventory differs')
    out = {}
    for key in first:
        a, b = np.asarray(first[key]), np.asarray(second[key])
        same_layout = a.shape == b.shape and a.dtype == b.dtype
        out[key] = {'shape_equal': a.shape == b.shape, 'dtype_equal': a.dtype == b.dtype,
                    'bit_equal': same_layout and a.tobytes() == b.tobytes(),
                    'max_abs_difference': float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                    if same_layout and a.size else None}
    return out


def save_arrays(path, arrays):
    import numpy as np
    with path.open('xb') as out:
        np.savez_compressed(out, **arrays)


def load_arrays(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def state_arrays(parameters, optimizer):
    import numpy as np
    arrays = {prefix + '/' + key: np.asarray(value).copy()
              for prefix, group in [('p', parameters), ('m', optimizer[0]), ('v', optimizer[1])]
              for key, value in group.items()}
    arrays['step'] = np.asarray(optimizer[2]).copy()
    return arrays


def row_arrays(collection):
    import numpy as np
    from pokemon_throughput.collector import merge_rows
    rows = merge_rows(collection)
    return {key: np.asarray([r[key] for r in rows], dtype=dtype) for key, dtype in
        [('features', np.float32), ('mask', bool), ('action', np.int32), ('old_logp', np.float32),
         ('value', np.float32), ('reward', np.float32), ('next_index', np.int32),
         ('bootstrap', np.float32), ('terminal', bool), ('trajectory', np.int32)]}


def reconstruct_batch(rows):
    import numpy as np
    n = len(rows['action'])
    advantages = np.zeros(n, np.float32)
    for i in range(n - 1, -1, -1):
        nxt, terminal = int(rows['next_index'][i]), bool(rows['terminal'][i])
        require(nxt == -1 or i < nxt < n, 'Saved row linkage')
        require(not terminal or (nxt == -1 and rows['bootstrap'][i] == 0), 'Terminal bootstrap')
        if nxt >= 0:
            require(rows['trajectory'][i] == rows['trajectory'][nxt] and rows['bootstrap'][i] == 0,
                    'Cross-player trajectory or internal bootstrap')
        value = np.float32(0) if terminal else rows['value'][nxt] if nxt >= 0 else rows['bootstrap'][i]
        delta = rows['reward'][i] + value - rows['value'][i]
        advantages[i] = delta + (np.float32(.95) * advantages[nxt] if nxt >= 0 else np.float32(0))
    return {'features': rows['features'], 'mask': rows['mask'], 'actions': rows['action'],
        'old_logp': rows['old_logp'], 'advantages': advantages, 'returns': advantages + rows['value']}


def counts_from_games(games):
    return {'games': len(games), 'terminal_games': sum(g['outcome']['kind'] == 'terminal' for g in games),
        'cutoff_games': sum(g['outcome']['kind'] == 'administrative_cutoff' for g in games),
        'decisions': sum(g['decisions'] for g in games),
        'accepted_decisions': sum(g['accepted_decisions'] for g in games),
        'accepted_controlled_decisions': sum(g['accepted_controlled_decisions'] for g in games),
        'rejected_decisions': sum(g['unavailable_choices'] for g in games),
        'collected_rows': sum(g['eligible_learner_rows'] for g in games)}


def clean_pool(pool, folder):
    pool.close()
    records = [w.cleanup_result for w in pool.workers]
    if not (folder / 'cleanup.json').exists():
        write(folder / 'cleanup.json', records)
    require(all(w.process.poll() is not None for w in pool.workers), 'Worker survived cleanup')
    require(all(r['ok'] and not r['errors'] and r['returncode'] is not None for r in records), 'Worker cleanup failure')


def run(output, authorization_path):
    output, authorization_path = absolute(output), absolute(authorization_path)
    plan, inputs = validate_plan(read(output / 'plan.json')), read(output / 'input-hashes.json')
    authorization = read(authorization_path)
    stop = authorized_stop(plan, sha(output / 'plan.json'), authorization)
    verify_inventory(ROOT, inputs, exact=False)
    run_dir = output / 'run'
    run_dir.mkdir(exist_ok=False)
    write(run_dir / 'authorization.json', authorization)
    started, started_utc = time.perf_counter(), now()
    previous = signal.getsignal(signal.SIGALRM)
    def timeout(_signal, _frame):
        raise TimeoutError('F47 bounded CPU probe deadline')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.01, stop - time.time()))
    pool = memory = timers = None
    cells, completed = [], []
    try:
        import numpy as np
        import pokemon_structured_policy.actor as actor
        import pokemon_nonlinear_policy.actor as frozen_actor
        from pokemon_teacher_assisted.collector import Pool
        from pokemon_worker_watch.transport import Worker
        from pokemon_full_train.storage import runtime
        from pokemon_full_train.learning import derived_seed
        from pokemon_online_continuation.common import load_initial, state_hash
        from pokemon_online_continuation.campaign import annotate_selection
        from pokemon_structured_policy.learning import optimize_batch
        from pokemon_structured_policy.checkpoint import save, load
        from pokemon_transfer.common import select
        from pokemon_fit.data import fingerprint
        require(actor.encode_packed.__module__ == 'pokemon_structured_policy.features', 'Original encoder required')
        execution = runtime()
        require(execution['backend'] == 'cpu' and not execution['x64'], 'CPU FP32 runtime required')
        write(run_dir / 'runtime.json', {'runtime': execution, 'platform': platform.platform(),
            'machine': platform.machine(), 'cpu_count': os.cpu_count(),
            'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'python_executable': sys.executable, 'showdown': build_manifest(),
            'environment': {k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'JAX_ENABLE_X64',
                'XLA_FLAGS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}})
        parameters, optimizer, catalog, frozen, identity = load_initial(plan['host_seed'])
        initial_hash, initial_arrays = state_hash(parameters, optimizer), state_arrays(parameters, optimizer)
        require(int(optimizer[2]) == 4096, 'Original Adam step4096 required')
        write(run_dir / 'initial-identity.json', identity)
        save_arrays(run_dir / 'initial-state.npz', initial_arrays)
        timers = old.Timers()
        timers.wrap(actor, 'encode_packed', 'structured_feature_encoding')
        timers.wrap(actor, 'infer', 'structured_jax_infer_sync', synchronize=True)
        timers.wrap(frozen_actor, 'infer', 'frozen_jax_infer_sync', synchronize=True)
        for method, label in [('_write_all', 'worker_write_sum'), ('_read_line', 'worker_read_wait_sum'), ('request', 'worker_request_sum')]:
            timers.wrap(Worker, method, label)
        compile_record = None
        capacity_records, capacity_batches, capacity_states, capacity_rows = {}, {}, {}, {}
        for index, workers in enumerate(plan['order_workers']):
            require(time.time() < stop, 'No next cell after deadline')
            folder = run_dir / f'cell-{index}-workers-{workers}'
            folder.mkdir()
            # The ordinary qualified checkpoint path is exercised. Updated states
            # are never handed to another cell or written into production inputs.
            metadata = identity['f34_metadata']
            save(folder / 'restored-input', parameters, optimizer, metadata)
            restored, restored_opt, restored_metadata = load(folder / 'restored-input', metadata)
            compare_arrays(initial_arrays, state_arrays(restored, restored_opt), 'Checkpoint roundtrip')
            require(restored_metadata == metadata and state_hash(restored, restored_opt) == initial_hash,
                    'Restored checkpoint identity')
            tick = time.perf_counter()
            pool = Pool(folder / 'workers', workers, catalog, frozen)
            startup_seconds = time.perf_counter() - tick
            memory = old.Memory(pool.workers).start()
            pids = [w.process.pid for w in pool.workers]
            stream_records, batches, records, all_rows = [], [], {}, {}
            assembly_seconds = 0.
            try:
                for phase in ('warmup', 'measured', 'evaluation'):
                    schedules = {'baseline-v1': plan['schedules'][phase]} if phase == 'evaluation' else plan['schedules'][phase]
                    for stream, schedule in schedules.items():
                        require(time.time() < stop, 'No collection after deadline')
                        mark = timers.snapshot()
                        collection, profile = pool.collect(restored, schedule)
                        games = [g for _, g in collection]
                        completed.extend({'cell': index, 'phase': phase, 'stream': stream,
                                          'episode': g['episode']} for g in games)
                        key = phase + '-' + stream
                        record = {'specs': schedule, 'games': games, 'counts': old.counts(collection),
                                  'profile': profile, 'subtimers': timers.delta(mark)}
                        if phase == 'measured':
                            tick = time.perf_counter()
                            batch, selection = select(collection, derived_seed(plan['selection_namespace'], stream),
                                0, plan['selected_rows_per_stream_per_cell'][stream])
                            rejected = annotate_selection(collection, selection)
                            assembly_seconds += time.perf_counter() - tick
                            rows = row_arrays(collection)
                            ids = np.asarray(selection['selected_indices'])
                            compare_arrays({k: v[ids] for k, v in reconstruct_batch(rows).items()}, batch, 'Independent selected GAE')
                            save_arrays(folder / (key + '-rows.npz'), rows)
                            all_rows[stream] = rows
                            record.update(selection=selection, rejected_selection=rejected, rows_sha256=fingerprint(rows))
                            batches.append(batch)
                            stream_records.append(record)
                        require(phase != 'evaluation' or record['counts']['collected_rows'] == 0, 'Evaluation rows')
                        record['action_outcome_sha256'] = old.action_digest(games)
                        write(folder / (key + '.json'), record)
                        records[key] = json.loads(canonical(games))
                    if phase == 'measured':
                        tick = time.perf_counter()
                        batch = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
                        assembly_seconds += time.perf_counter() - tick
                        save_arrays(folder / 'batch.npz', batch)
                        seed = derived_seed(plan['optimizer_namespace'], plan['host_seed'])
                        if index == 0:
                            tick = time.perf_counter()
                            expected_p, expected_opt, warm_metrics = optimize_batch(parameters, optimizer, batch, seed)
                            expected_state = state_arrays(expected_p, expected_opt)
                            compile_record = {'seconds': time.perf_counter() - tick, 'steps': len(warm_metrics),
                                'initial_step': int(optimizer[2]), 'final_step': int(expected_opt[2]), 'metrics': warm_metrics}
                            save_arrays(run_dir / 'compile-expected-state.npz', expected_state)
                            write(run_dir / 'compile-warmup.json', compile_record)
                        require(time.time() < stop, 'No update after deadline')
                        tick = time.perf_counter()
                        updated, updated_opt, metrics = optimize_batch(restored, restored_opt, batch, seed)
                        update_seconds = time.perf_counter() - tick
                        state = state_arrays(updated, updated_opt)
                        require(len(metrics) == 8 and int(updated_opt[2]) == 4104, 'Disposable update budget')
                        if index == 0:
                            compare_arrays(expected_state, state, 'Original next update recovery')
                            require(metrics == warm_metrics, 'Original next update metrics')
                        save_arrays(folder / 'disposable-state.npz', state)
                        write(folder / 'update.json', {'steps': len(metrics), 'metrics': metrics,
                            'state_hash': state_hash(updated, updated_opt)})
                if workers in capacity_records:
                    require(records == capacity_records[workers], 'Same-capacity game mismatch')
                    compare_arrays(capacity_batches[workers], batch, 'Same-capacity selected batch')
                    compare_arrays(capacity_states[workers], state, 'Same-capacity full next-update state')
                    for stream, rows in all_rows.items():
                        compare_arrays(capacity_rows[workers][stream], rows, 'Same-capacity every collected row')
                else:
                    capacity_records[workers], capacity_batches[workers], capacity_states[workers] = records, batch, state
                    capacity_rows[workers] = all_rows
                mem = memory.finish(); memory = None
                require(mem['samples'] and not mem['errors'], 'Memory sample failure')
                write(folder / 'memory.json', mem)
                tick = time.perf_counter(); clean_pool(pool, folder)
                cleanup_seconds = time.perf_counter() - tick
                count = dict(sum((Counter(r['counts']) for r in stream_records), Counter()))
                selected = sum(r['selection']['selected_rows'] for r in stream_records)
                collection_seconds = sum(r['profile']['collection_seconds'] for r in stream_records)
                cycle = collection_seconds + assembly_seconds + update_seconds
                cell = {'cell': index, 'workers': workers, 'worker_pids': pids,
                    'startup_seconds': startup_seconds, 'training': count,
                    'selected_rows': selected, 'excluded_rows': count['collected_rows'] - selected,
                    'selected_rejected_attempts': sum(r['rejected_selection']['rejected_selected_rows'] for r in stream_records),
                    'collection_seconds': collection_seconds, 'batch_assembly_seconds': assembly_seconds,
                    'update_seconds': update_seconds, 'training_cycle_seconds': cycle,
                    'selected_rows_per_training_cycle_second': selected / cycle,
                    'accepted_decisions_per_collection_second': count['accepted_decisions'] / collection_seconds,
                    'optimizer_steps': len(metrics), 'batch_sha256': fingerprint(batch),
                    'disposable_state_hash': state_hash(updated, updated_opt),
                    'initial_state_unchanged': state_hash(parameters, optimizer) == initial_hash,
                    'restored_state_unchanged': state_hash(restored, restored_opt) == initial_hash,
                    'checkpoint_roundtrip_exact': True, 'original_next_update_recovery': index == 0,
                    'parent_sampled_peak_mib': mem['parent_sampled_peak_mib'],
                    'workers_summed_sampled_peak_mib': mem['workers_summed_sampled_peak_mib'],
                    'cleanup_seconds': cleanup_seconds}
                require(cell['initial_state_unchanged'] and cell['restored_state_unchanged'], 'Initial state mutated')
                write(folder / 'summary.json', cell); cells.append(cell)
                print(json.dumps({'cell': index, 'workers': workers, 'cycle_seconds': cycle}), flush=True)
            finally:
                primary, errors = sys.exception(), []
                if memory is not None:
                    try:
                        mem = memory.finish()
                        if not (folder / 'memory.json').exists(): write(folder / 'memory.json', mem)
                    except BaseException as exc: errors.append(repr(exc))
                    memory = None
                if pool is not None:
                    try: clean_pool(pool, folder)
                    except BaseException as exc: errors.append(repr(exc))
                    pool = None
                if errors:
                    write(folder / 'cleanup-failure.json', {'errors': errors})
                    if primary is not None: primary.add_note('F47 cleanup: ' + repr(errors))
                    else: raise RuntimeError('F47 cleanup failed: ' + repr(errors))
        verify_inventory(ROOT, inputs, exact=False)
        counts = {'physical_games': len(completed), 'measured_selected_rows': sum(c['selected_rows'] for c in cells),
            'disposable_optimizer_steps': sum(c['optimizer_steps'] for c in cells) + compile_record['steps']}
        require(all(v == plan['expected_counts'][k] for k, v in counts.items()), 'Actual budget mismatch')
        across = {'games_equal': capacity_records[4] == capacity_records[8],
            'batch': array_differences(capacity_batches[4], capacity_batches[8]),
            'state': array_differences(capacity_states[4], capacity_states[8]),
            'all_collected_rows': {s: array_differences(capacity_rows[4][s], capacity_rows[8][s])
                                   for s in capacity_rows[4]}}
        report = {'schema': 'f47-cpu-probe-report-v1', 'status': 'passed', 'created_utc': now(),
            'plan_sha256': sha(output / 'plan.json'), 'inputs_sha256': sha(output / 'input-hashes.json'),
            'authorization_sha256': sha(run_dir / 'authorization.json'), 'counts': counts, 'cells': cells,
            'compile_warmup': compile_record, 'checkpoint_roundtrips': 4, 'original_next_update_recoveries': 1,
            'same_capacity_repeats_exact': True, 'across_capacity': across,
            'started_utc': started_utc, 'execution_deadline_utc': datetime.fromtimestamp(stop, timezone.utc).isoformat(),
            'elapsed_seconds': time.perf_counter() - started, 'production_weights_written': False,
            'network_used_by_runner': False, 'provider_cost': 'Reported separately by lifecycle supervisor',
            'scope': plan['scope'], 'caveats': plan['timing_caveats']}
        write(run_dir / 'report.json', report)
        write(output / 'output-hashes.json', file_inventory(run_dir))
        return {'status': 'passed', 'counts': counts, 'elapsed_seconds': report['elapsed_seconds']}
    except BaseException as exc:
        write(run_dir / 'failure.json', {'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc(),
            'completed_cells': cells, 'completed_games': completed, 'elapsed_seconds': time.perf_counter() - started})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if timers:
            for target, name, original in reversed(timers.originals): setattr(target, name, original)


def check(output, check_output):
    import numpy as np
    from pokemon_fit.data import fingerprint
    output, check_output = absolute(output), absolute(check_output)
    require(not check_output.exists() and not check_output.is_relative_to(output / 'run'), 'Postcheck must be exclusive outside run')
    plan, inputs = validate_plan(read(output / 'plan.json')), read(output / 'input-hashes.json')
    run_dir = output / 'run'
    report, inventory = read(run_dir / 'report.json'), read(output / 'output-hashes.json')
    verify_inventory(ROOT, inputs, exact=False); verify_inventory(run_dir, inventory)
    require(report['status'] == 'passed' and report['plan_sha256'] == sha(output / 'plan.json')
            and report['inputs_sha256'] == sha(output / 'input-hashes.json')
            and report['authorization_sha256'] == sha(run_dir / 'authorization.json'), 'Report linkage')
    # The approved deadline may have expired by postcheck; validate approval/binding
    # against an instant immediately before its deadline rather than authorize work.
    auth = read(run_dir / 'authorization.json')
    authorized_stop(plan, sha(output / 'plan.json'), auth,
                    datetime.fromisoformat(auth['deadline_utc'].replace('Z', '+00:00')).timestamp() - 1)
    phases, streams, cells, batches, states, all_games, full_rows = {}, {}, [], [], [], [], []
    initial = load_arrays(run_dir / 'initial-state.npz')
    physical = selected = 0
    for index, workers in enumerate(plan['order_workers']):
        folder = run_dir / f'cell-{index}-workers-{workers}'
        cell = read(folder / 'summary.json'); cells.append(cell)
        require(cell == report['cells'][index] and cell['workers'] == workers, 'Cell linkage/order')
        batch, state = load_arrays(folder / 'batch.npz'), load_arrays(folder / 'disposable-state.npz')
        batches.append(batch); states.append(state)
        games_by_key, cell_rows, offset, rejected = {}, {}, 0, 0
        for phase in ('warmup', 'measured', 'evaluation'):
            schedules = {'baseline-v1': plan['schedules'][phase]} if phase == 'evaluation' else plan['schedules'][phase]
            for stream, schedule in schedules.items():
                key = phase + '-' + stream
                record = read(folder / (key + '.json')); games = record['games']
                require(record['specs'] == schedule and len(games) == len(schedule), 'Schedule/game count')
                require(record['counts'] == counts_from_games(games), 'Raw game accounting')
                require(record['action_outcome_sha256'] == old.action_digest(games), 'Saved action hash')
                for game in games:
                    require(game['accepted_decisions'] + game['unavailable_choices'] == game['decisions'] == len(game['trace']), 'Decision accounting')
                phases.setdefault(phase, Counter()).update(record['counts'])
                physical += len(games); games_by_key[key] = games
                if phase != 'measured': continue
                rows = load_arrays(folder / (key + '-rows.npz'))
                cell_rows[stream] = rows
                require(fingerprint(rows) == record['rows_sha256'], 'Collected row hash')
                selection = record['selection']; ids = np.asarray(selection['selected_indices'])
                quota = plan['selected_rows_per_stream_per_cell'][stream]
                require(len(ids) == len(set(ids.tolist())) == selection['selected_rows'] == quota, 'Selected row quota')
                require(selection['collected_rows'] == len(rows['action']) == record['counts']['collected_rows'], 'Collected row count')
                require(selection['excluded_rows'] + quota == len(rows['action']), 'Excluded row count')
                require(np.all(ids >= 0) and np.all(ids < len(rows['action'])), 'Selection bounds')
                compare_arrays({k: v[ids] for k, v in reconstruct_batch(rows).items()},
                    {k: v[offset:offset + quota] for k, v in batch.items()}, 'Saved selected GAE')
                bad = sum(bool(a['selected_for_update']) for g in games for a in g['rejected_attempts'])
                require(bad == record['rejected_selection']['rejected_selected_rows'], 'Rejected selection attribution')
                streams.setdefault(stream, Counter()).update(record['counts'])
                streams[stream].update(selected_rows=quota, excluded_rows=selection['excluded_rows'], selected_rejected_attempts=bad)
                offset += quota; selected += quota; rejected += bad
        all_games.append(games_by_key); full_rows.append(cell_rows)
        require(offset == len(batch['actions']) == cell['selected_rows'] and rejected == cell['selected_rejected_attempts'], 'Cell row totals')
        update = read(folder / 'update.json')
        require(update['steps'] == len(update['metrics']) == cell['optimizer_steps'] == 8
                and int(state['step']) == int(initial['step']) + 8 == 4104, 'Saved optimizer count')
        require(fingerprint(batch) == cell['batch_sha256'], 'Batch fingerprint')
        # Parse checkpoint bytes read-only, without importing/re-executing a learner.
        pointer = read(folder / 'restored-input/latest.json')
        require(Path(pointer['file']).name == pointer['file'], 'Unsafe checkpoint pointer')
        path = folder / 'restored-input' / pointer['file']
        require(sha(path) == pointer['sha256'], 'Checkpoint byte hash')
        raw = load_arrays(path)
        meta = json.loads(raw.pop('metadata').tobytes())
        recovered = {k.replace('__', '/', 1): v for k, v in raw.items()}
        recovered['step'] = np.asarray(meta['optimizer_step'], np.int32)
        compare_arrays(initial, recovered, 'Saved initial checkpoint roundtrip')
        mem, cleanup = read(folder / 'memory.json'), read(folder / 'cleanup.json')
        require(mem['samples'] and not mem['errors'], 'Memory sampling failed')
        require(len(cleanup) == workers and all(c['ok'] and not c['errors'] and c['returncode'] is not None for c in cleanup), 'Cleanup evidence')
    for a, b in ((0, 3), (1, 2)):
        require(all_games[a] == all_games[b], 'Same-capacity game parity')
        compare_arrays(batches[a], batches[b], 'Same-capacity batch parity')
        compare_arrays(states[a], states[b], 'Same-capacity update parity')
        for stream, rows in full_rows[a].items():
            compare_arrays(rows, full_rows[b][stream], 'Same-capacity all collected rows')
    compare_arrays(load_arrays(run_dir / 'compile-expected-state.npz'), states[0], 'Original next update recovery')
    compile_record = read(run_dir / 'compile-warmup.json')
    require(compile_record == report['compile_warmup'] and compile_record['steps'] == len(compile_record['metrics']) == 8
            and compile_record['metrics'] == read(run_dir / 'cell-0-workers-4/update.json')['metrics'], 'Compile/recovery accounting')
    counts = {'physical_games': physical, 'measured_selected_rows': selected,
              'disposable_optimizer_steps': sum(c['optimizer_steps'] for c in cells) + compile_record['steps']}
    require(counts == report['counts'] and all(v == plan['expected_counts'][k] for k, v in counts.items()), 'Aggregate budget')
    across = {'games_equal': all_games[0] == all_games[1],
        'batch': array_differences(batches[0], batches[1]), 'state': array_differences(states[0], states[1]),
        'all_collected_rows': {s: array_differences(full_rows[0][s], full_rows[1][s]) for s in full_rows[0]}}
    require(across == report['across_capacity'], 'Across-capacity evidence drift')
    stamp = lambda value: datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    require(stamp(report['started_utc']) <= stamp(report['created_utc']) <= stamp(report['execution_deadline_utc'])
            <= stamp(auth['deadline_utc']) and 0 <= report['elapsed_seconds'] <= plan['execution_cap_seconds'],
            'Execution timing outside authorization')
    require(stamp(report['execution_deadline_utc']) <= stamp(report['started_utc']) + plan['execution_cap_seconds'],
            'Workload cap extended')
    result = {'schema': 'f47-cpu-probe-postcheck-v1', 'status': 'passed', 'created_utc': now(),
        'report_sha256': sha(run_dir / 'report.json'), 'bound_input_files': len(inputs), 'run_output_files': len(inventory),
        'counts': counts, 'phase_counts': {k: dict(v) for k, v in phases.items()},
        'stream_counts': {k: dict(v) for k, v in streams.items()}, 'same_capacity_repeats_exact': True,
        'checkpoint_roundtrips': 4, 'original_next_update_recoveries': 1, 'across_capacity': across,
        'scope': 'Read-only inventory, hash, raw accounting, GAE and array verification; no new games or optimizer steps'}
    write(check_output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'check'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--authorization')
    parser.add_argument('--check-output')
    args = parser.parse_args()
    if args.mode == 'prepare':
        result = prepare(args.output)
    elif args.mode == 'run':
        parser.error('run requires --authorization') if not args.authorization else None
        result = run(args.output, args.authorization)
    else:
        parser.error('check requires --check-output') if not args.check_output else None
        result = check(args.output, args.check_output)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
