#!/usr/bin/env python3
"""F46 single bounded, disposable four-worker encoder comparison.

Only this additive runner and candidate package differ. Reference sources, policy,
RNG, rejected-attempt convention, complete-trajectory GAE and optimizer stay fixed.
The check mode reads saved evidence; it executes no games, inference or updates.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
REVIEW = ROOT / 'artifacts/reviews/f46-encoder-optimization'
RUN = ROOT / 'artifacts/runs/f46-encoder-engineering-v1'
SCOPE = REVIEW / 'PLAN.json'
PLAN = REVIEW / 'benchmark-plan.json'
OLD_PLAN = ROOT / 'artifacts/reviews/f45-specialist-profile/plan.json'
_spec = importlib.util.spec_from_file_location('f45_profile_helpers', ROOT / 'scripts/profile-specialist-local.py')
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
write, sha, canonical, now = old.write, old.sha, old.canonical, old.now


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def budget(plan):
    cells = len(plan['order'])
    train = sum(map(len, plan['schedules']['measured'].values()))
    warm = sum(map(len, plan['schedules']['warmup'].values()))
    evaluation = len(plan['schedules']['evaluation'])
    selected = sum(plan['selected_rows_per_stream_per_cell'].values())
    steps = plan['epochs'] * (selected // plan['minibatch_rows'])
    require(selected % plan['minibatch_rows'] == 0, 'Nonintegral minibatch budget')
    return {'physical_games': cells * (train + warm + evaluation),
        'training_games': cells * train, 'warmup_games': cells * warm,
        'evaluation_games': cells * evaluation, 'measured_selected_rows': cells * selected,
        'measured_optimizer_steps': cells * steps, 'compile_warmup_steps': steps,
        'disposable_optimizer_steps': (cells + 1) * steps}


def compare_arrays(first, second, label):
    import numpy as np
    require(set(first) == set(second), label + ': array inventory')
    for key in first:
        a, b = np.asarray(first[key]), np.asarray(second[key])
        require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                label + ': exact array mismatch ' + key)


def save_arrays(path, arrays):
    import numpy as np
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def load_arrays(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def state_arrays(parameters, optimizer):
    import numpy as np
    arrays = {prefix + '/' + key: np.asarray(value).copy()
              for prefix, group in [('p', parameters), ('m', optimizer[0]), ('v', optimizer[1])]
              for key, value in group.items()}
    arrays['step'] = np.asarray(optimizer[2]).copy()
    return arrays


def row_arrays(collection):
    """Retain every collected row, including unselected and rejected attempts."""
    import numpy as np
    from pokemon_throughput.collector import merge_rows
    rows = merge_rows(collection)
    return {key: np.asarray([r[key] for r in rows], dtype=dtype) for key, dtype in
        [('features', np.float32), ('mask', bool), ('action', np.int32),
         ('old_logp', np.float32), ('value', np.float32), ('reward', np.float32),
         ('next_index', np.int32), ('bootstrap', np.float32), ('terminal', bool),
         ('trajectory', np.int32)]}


def reconstructed_batch(rows):
    """Independent NumPy reconstruction of saved same-player GAE inputs."""
    import numpy as np
    n = len(rows['action'])
    advantage = np.zeros(n, np.float32)
    for i in range(n - 1, -1, -1):
        nxt, terminal = int(rows['next_index'][i]), bool(rows['terminal'][i])
        require(nxt == -1 or i < nxt < n, 'Saved row linkage')
        require(not terminal or (nxt == -1 and rows['bootstrap'][i] == 0), 'Terminal row bootstrap')
        if nxt >= 0:
            require(rows['trajectory'][i] == rows['trajectory'][nxt] and rows['bootstrap'][i] == 0,
                    'Cross-player trajectory or internal bootstrap')
        value = np.float32(0) if terminal else rows['value'][nxt] if nxt >= 0 else rows['bootstrap'][i]
        delta = rows['reward'][i] + value - rows['value'][i]
        advantage[i] = delta + (np.float32(.95) * advantage[nxt] if nxt >= 0 else np.float32(0))
    return {'features': rows['features'], 'mask': rows['mask'], 'actions': rows['action'],
        'old_logp': rows['old_logp'], 'advantages': advantage, 'returns': advantage + rows['value']}


def input_hashes():
    files = old.source_inventory()
    for rel in ['scripts/profile-fast-encoder.py', 'tests/test_f46_profile.py',
                str(SCOPE.relative_to(ROOT)), str(OLD_PLAN.relative_to(ROOT)),
                'artifacts/reviews/f45-specialist-milestone/pinned-build-current.json',
                'artifacts/reviews/f46-encoder-optimization/build-check.json',
                'artifacts/reports/f34-policy-reset.json', 'artifacts/runs/f34-policy-reset-v1/report.json',
                'artifacts/reports/f32-observed-continuation.json',
                'artifacts/runs/f32-observed-continuation-v1/report.json',
                'artifacts/reviews/f46-encoder-optimization/qualification-v2.json',
                'artifacts/reviews/f46-encoder-optimization/qualification-v2.log']:
        path = ROOT / rel
        require(path.is_file(), 'Missing required input: ' + rel)
        files[rel] = sha(path)
    qualification = read(REVIEW / 'qualification-v2.json')
    require(qualification['status'] == 'passed', 'Candidate qualification did not pass')
    for rel, expected in qualification['source_and_log_sha256'].items():
        require(sha(ROOT / rel) == expected, 'Qualified input drift: ' + rel)
        files[rel] = expected
    catalog_path = read(ROOT / 'contracts/observed-continuation-v1/plan.json')['catalog']
    files[catalog_path] = sha(ROOT / catalog_path)
    for path in sorted(REVIEW.glob('*qualification*.json')):
        files[str(path.relative_to(ROOT))] = sha(path)
    for path in sorted(REVIEW.glob('*qualification*.log')):
        files[str(path.relative_to(ROOT))] = sha(path)
    return dict(sorted(files.items()))


def verify_hashes(files):
    for name, digest in files.items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        require(path.is_file() and sha(path) == digest, 'Hash drift: ' + name)


def imported_sources():
    files = {}
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.suffix in ('.pyc', '.pyo'):
            try:
                path = Path(importlib.util.source_from_cache(str(path)))
            except ValueError:
                pass
        if path.is_file() and path.suffix in ('.py', '.so', '.dylib'):
            files[str(path)] = sha(path)
    return dict(sorted(files.items()))


def build_manifest():
    result = subprocess.run(['node', 'packages/reference-node/cli.mjs', 'describe'], cwd=ROOT,
                            capture_output=True, text=True, check=True, timeout=30)
    actual = json.loads(result.stdout)
    require(actual == read(ROOT / 'artifacts/reviews/f45-specialist-milestone/pinned-build-current.json'),
            'Pinned Showdown build differs from admitted F45 build')
    return actual


def prepare():
    require(not PLAN.exists() and not RUN.exists(), 'Existing benchmark plan/run; no duplication')
    scope, former = read(SCOPE), read(OLD_PLAN)
    require(scope['benchmark']['order'] == ['reference', 'optimized', 'optimized', 'reference'], 'Order drift')
    require(scope['benchmark']['workers'] == 4, 'Worker budget drift')
    plan = {'schema': 'f46-benchmark-plan-v1', 'created_utc': now(), 'scope_sha256': sha(SCOPE),
        'f45_schedule_plan_sha256': sha(OLD_PLAN), 'order': scope['benchmark']['order'], 'workers': 4,
        'schedules': former['schedules'], 'selected_rows_per_stream_per_cell': former['selected_rows_per_stream_per_cell'],
        'epochs': 2, 'minibatch_rows': 256, 'host_seed': former['host_seed'],
        'selection_namespace': 'f45-profile-selection-v1', 'optimizer_namespace': 'f45-profile-optimizer-v1',
        'hard_deadline_utc': scope['hard_deadline_utc'],
        'execution_cap_seconds': scope['benchmark']['execution_cap_seconds'],
        'retention_gate': scope['retention_gate'],
        'scope': 'Repeated F45 engineering schedules, no independent replication, production training or strength claim',
        'timer_caveats': former['timer_caveats'] + [
            'Exact actor-output hashing and saved-row verification add equal instrumentation to all cells.',
            'Whole training cycle excludes startup, warmup, evaluation, evidence serialization and cleanup.',
            'Sampled memory is parent and explicitly owned Node workers, not a continuous or full-descendant peak.']}
    plan['expected_counts'] = budget(plan)
    for key in ('physical_games', 'disposable_optimizer_steps', 'measured_selected_rows'):
        require(plan['expected_counts'][key] == scope['benchmark'][key], 'Authorized budget drift: ' + key)
    require(datetime.fromisoformat(plan['hard_deadline_utc']).timestamp() > time.time(), 'Authorization expired')
    write(REVIEW / 'benchmark-build.json', build_manifest())
    write(PLAN, plan)
    write(REVIEW / 'benchmark-input-hashes.json', input_hashes())
    print(json.dumps({'status': 'prepared', 'plan_sha256': sha(PLAN), 'counts': plan['expected_counts']}))


class ActorCapture:
    def __init__(self, original, reference_encoder=None, candidate_encoder=None):
        self.original, self.calls = original, []
        self.reference_encoder, self.candidate_encoder = reference_encoder, candidate_encoder
        self.differential = False

    def __call__(self, parameters, players, histories, seeds, counters, capacity, catalog):
        import numpy as np
        outputs = self.original(parameters, players, histories, seeds, counters, capacity, catalog)
        differential_rows = 0
        if self.differential:
            for player, history in zip(players, histories):
                reference = self.reference_encoder(player, catalog, history)
                candidate = self.candidate_encoder(player, catalog, history)
                compare_arrays({'features': reference[0], 'mask': reference[1]},
                               {'features': candidate[0], 'mask': candidate[1]},
                               'Warmup same-observation encoder parity')
                differential_rows += 1
        h = hashlib.sha256()
        for x, mask, action, logp, value in outputs:
            for a in (np.asarray(x), np.asarray(mask), np.asarray(action, np.int32),
                      np.asarray(logp, np.float64), np.asarray(value, np.float64)):
                h.update(str((a.shape, str(a.dtype))).encode()); h.update(a.tobytes())
        self.calls.append({'rows': len(outputs), 'capacity': capacity,
            'inputs_sha256': hashlib.sha256(canonical([players, histories, list(map(int, seeds)), list(map(int, counters))])).hexdigest(),
            'all_outputs_sha256': h.hexdigest(), 'differential_rows': differential_rows})
        return outputs


def game_snapshot(games):
    return json.loads(canonical(games))


def finalize_record(record):
    # Selection annotation mutates rejected-attempt metadata; hash only afterward.
    record['action_outcome_sha256'] = old.action_digest(record['games'])
    return record


def counts_from_games(games):
    return {'games': len(games),
        'terminal_games': sum(g['outcome']['kind'] == 'terminal' for g in games),
        'cutoff_games': sum(g['outcome']['kind'] == 'administrative_cutoff' for g in games),
        'decisions': sum(g['decisions'] for g in games),
        'accepted_decisions': sum(g['accepted_decisions'] for g in games),
        'accepted_controlled_decisions': sum(g['accepted_controlled_decisions'] for g in games),
        'rejected_decisions': sum(g['unavailable_choices'] for g in games),
        'collected_rows': sum(g['eligible_learner_rows'] for g in games)}


def retention(cells, gate):
    pairs = []
    for first, second in [(0, 1), (3, 2)]:
        reference, optimized = cells[first], cells[second]
        reduction = 1 - optimized['training_cycle_seconds'] / reference['training_cycle_seconds']
        memory = {}
        for field in ('parent_sampled_peak_mib', 'workers_summed_sampled_peak_mib'):
            baseline, candidate = reference[field], optimized[field]
            require(baseline > 0 and candidate > 0, 'Missing positive memory samples')
            growth = candidate - baseline
            memory[field] = {'reference': baseline, 'optimized': candidate, 'growth_mib': growth,
                'growth_fraction': growth / baseline,
                'passed': not (growth > gate['parent_and_workers_sampled_peak_memory_increase_allowance_mib'] and
                               growth / baseline > gate['parent_and_workers_sampled_peak_memory_increase_max_fraction'])}
        pairs.append({'reference_cell': first, 'optimized_cell': second, 'time_reduction_fraction': reduction,
            'time_passed': reduction >= gate['whole_cycle_time_reduction_each_paired_comparison_min'],
            'memory': memory, 'passed': reduction >= gate['whole_cycle_time_reduction_each_paired_comparison_min'] and
                all(r['passed'] for r in memory.values())})
    return {'retained': all(p['passed'] for p in pairs), 'pairs': pairs}


def run():
    import numpy as np
    import pokemon_structured_policy.actor as actor
    import pokemon_nonlinear_policy.actor as frozen_actor
    import pokemon_teacher_assisted.collector as collector
    from pokemon_fast_encoder.features import encode_packed as candidate
    from pokemon_fit.data import fingerprint
    from pokemon_full_train.learning import derived_seed
    from pokemon_full_train.storage import runtime
    from pokemon_online_continuation.common import load_initial, state_hash
    from pokemon_online_continuation.campaign import annotate_selection
    from pokemon_structured_policy.learning import optimize_batch
    from pokemon_transfer.common import select
    from pokemon_worker_watch.transport import Worker

    plan, inputs = read(PLAN), read(REVIEW / 'benchmark-input-hashes.json')
    require(plan['scope_sha256'] == sha(SCOPE) and plan['expected_counts'] == budget(plan), 'Plan linkage/count drift')
    verify_hashes(inputs)
    build_manifest()
    require(not RUN.exists(), 'Existing benchmark run; no restart')
    stop = min(time.time() + plan['execution_cap_seconds'], datetime.fromisoformat(plan['hard_deadline_utc']).timestamp())
    require(time.time() < stop, 'No work after deadline')
    execution = runtime()
    require(execution['backend'] == 'cpu' and not execution['x64'], 'Expected CPU FP32 runtime')
    parameters, optimizer, catalog, frozen, identity = load_initial(plan['host_seed'])
    initial_hash = state_hash(parameters, optimizer)
    RUN.mkdir(parents=True, exist_ok=False)
    write(RUN / 'imported-sources-before.json', imported_sources())
    started = time.perf_counter()
    previous_handler = signal.getsignal(signal.SIGALRM)
    def timeout(_sig, _frame):
        raise TimeoutError('F46 bounded engineering deadline')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.01, stop - time.time()))
    original_encoder, original_actor = actor.encode_packed, collector.batched_actor
    capture = ActorCapture(original_actor, original_encoder, candidate)
    collector.batched_actor = capture
    timers = old.Timers()
    cells, completed, pool, memory = [], [], None, None
    reference_rows, reference_batch, reference_state, reference_calls, reference_games = {}, None, None, {}, {}
    try:
        timers.wrap(actor, 'infer', 'structured_jax_infer_sync', synchronize=True)
        timers.wrap(frozen_actor, 'infer', 'frozen_jax_infer_sync', synchronize=True)
        for method, label in [('_write_all', 'worker_write_sum'), ('_read_line', 'worker_read_wait_sum'), ('request', 'worker_request_sum')]:
            timers.wrap(Worker, method, label)
        compile_warmup = None
        for index, mode in enumerate(plan['order']):
            require(time.time() < stop, 'No next cell after cutoff')
            folder = RUN / f'cell-{index}-{mode}'
            folder.mkdir()
            actor.encode_packed = original_encoder if mode == 'reference' else candidate
            timers.wrap(actor, 'encode_packed', 'structured_feature_encoding')
            cell_start = time.perf_counter()
            pool = collector.Pool(folder / 'workers', plan['workers'], catalog, frozen)
            startup_seconds = time.perf_counter() - cell_start
            memory = old.Memory(pool.workers).start()
            worker_pids = [w.process.pid for w in pool.workers]
            stream_records, batches, assembly_seconds = [], [], 0.
            try:
                for phase in ('warmup', 'measured', 'evaluation'):
                    capture.differential = phase == 'warmup'
                    if phase == 'evaluation':
                        schedules = {'baseline-v1': plan['schedules'][phase]}
                    else:
                        schedules = plan['schedules'][phase]
                    for stream, schedule in schedules.items():
                        mark, call_first = timers.snapshot(), len(capture.calls)
                        collection, profile = pool.collect(parameters, schedule)
                        subtimers = timers.delta(mark)
                        calls = capture.calls[call_first:]
                        games = [g for _, g in collection]
                        completed.extend({'cell': index, 'phase': phase, 'stream': stream, 'episode': g['episode']} for g in games)
                        key = phase + '-' + stream
                        # Exact full actor output comparison includes waiting and noncontrolled rows.
                        if index == 0:
                            reference_calls[key], reference_games[key] = calls, game_snapshot(games)
                        else:
                            require(calls == reference_calls[key], 'Semantic mismatch: actor calls ' + key)
                            require(games == reference_games[key], 'Semantic mismatch: game records ' + key)
                        record = {'specs': schedule, 'games': games, 'counts': old.counts(collection),
                                  'profile': profile, 'subtimers': subtimers, 'actor_calls': calls,
                                  'action_outcome_sha256': old.action_digest(games)}
                        if phase == 'measured':
                            tick = time.perf_counter()
                            selected, selection = select(collection, derived_seed(plan['selection_namespace'], stream),
                                0, plan['selected_rows_per_stream_per_cell'][stream])
                            rejected = annotate_selection(collection, selection)
                            assembly_seconds += time.perf_counter() - tick
                            rows = row_arrays(collection)
                            if index == 0:
                                reference_rows[stream] = rows
                            else:
                                compare_arrays(reference_rows[stream], rows, 'All collected rows: ' + stream)
                            reconstructed = reconstructed_batch(rows)
                            ids = np.asarray(selection['selected_indices'])
                            compare_arrays({k: a[ids] for k, a in reconstructed.items()}, selected, 'Independent selected GAE')
                            save_arrays(folder / (key + '-rows.npz'), rows)
                            record.update(selection=selection, rejected_selection=rejected,
                                full_collected_row_fingerprint=fingerprint(rows),
                                full_reconstructed_batch_fingerprint=fingerprint(reconstructed))
                            batches.append(selected)
                            stream_records.append(record)
                        require(phase != 'evaluation' or record['counts']['collected_rows'] == 0, 'Evaluation learner rows')
                        write(folder / (key + '.json'), finalize_record(record))
                    if phase == 'measured':
                        tick = time.perf_counter()
                        batch = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
                        assembly_seconds += time.perf_counter() - tick
                        if reference_batch is None:
                            reference_batch = batch
                        else:
                            compare_arrays(reference_batch, batch, 'Selected batch')
                        save_arrays(folder / 'batch.npz', batch)
                        if index == 0:
                            tick = time.perf_counter()
                            _, warm_opt, warm_metrics = optimize_batch(parameters, optimizer, batch,
                                derived_seed(plan['optimizer_namespace'], plan['host_seed']))
                            compile_warmup = {'seconds': time.perf_counter() - tick, 'steps': len(warm_metrics),
                                'initial_step': int(optimizer[2]), 'final_step': int(warm_opt[2])}
                            write(RUN / 'update-compile-warmup.json', compile_warmup)
                        tick = time.perf_counter()
                        disposable, disposable_opt, metrics = optimize_batch(parameters, optimizer, batch,
                            derived_seed(plan['optimizer_namespace'], plan['host_seed']))
                        update_seconds = time.perf_counter() - tick
                        expected_steps = plan['expected_counts']['measured_optimizer_steps'] // len(plan['order'])
                        require(len(metrics) == expected_steps and int(disposable_opt[2]) == int(optimizer[2]) + expected_steps,
                                'Disposable optimizer budget')
                        state = state_arrays(disposable, disposable_opt)
                        if reference_state is None:
                            reference_state = state
                        else:
                            compare_arrays(reference_state, state, 'Exact next-update state including Adam')
                        save_arrays(folder / 'disposable-state.npz', state)
                        write(folder / 'update.json', {'metrics': metrics, 'steps': len(metrics),
                            'state_hash': state_hash(disposable, disposable_opt), 'parameter_and_adam_arrays': len(state)})
                mem = memory.finish(); memory = None
                require(mem['samples'] and not mem['errors'], 'Missing or erroneous memory samples')
                tick = time.perf_counter()
                pool.close()
                cleanup_seconds = time.perf_counter() - tick
                cleanup = [w.cleanup_result for w in pool.workers]
                require(all(w.process.poll() is not None for w in pool.workers), 'Owned worker survived cleanup')
                require(all(c['ok'] and not c['errors'] for c in cleanup), 'Worker cleanup failure')
                write(folder / 'memory.json', mem); write(folder / 'cleanup.json', cleanup)
                count = dict(sum((Counter(r['counts']) for r in stream_records), Counter()))
                selected = sum(r['selection']['selected_rows'] for r in stream_records)
                rejected_selected = sum(r['rejected_selection']['rejected_selected_rows'] for r in stream_records)
                collection_seconds = sum(r['profile']['collection_seconds'] for r in stream_records)
                cycle_seconds = collection_seconds + assembly_seconds + update_seconds
                cell = {'cell': index, 'mode': mode, 'workers': plan['workers'], 'worker_pids': worker_pids,
                    'startup_seconds': startup_seconds, 'training': count, 'selected_rows': selected,
                    'selected_rejected_attempts': rejected_selected, 'selected_accepted_rows': selected - rejected_selected,
                    'excluded_rows': count['collected_rows'] - selected, 'collection_seconds': collection_seconds,
                    'batch_assembly_seconds': assembly_seconds, 'update_seconds': update_seconds,
                    'training_cycle_seconds': cycle_seconds, 'optimizer_steps': len(metrics),
                    'accepted_decisions_per_collection_second': count['accepted_decisions'] / collection_seconds,
                    'selected_rows_per_training_cycle_second': selected / cycle_seconds,
                    'selected_accepted_rows_per_training_cycle_second': (selected - rejected_selected) / cycle_seconds,
                    'batch_sha256': fingerprint(batch), 'disposable_state_hash': state_hash(disposable, disposable_opt),
                    'all_collected_rows_exact': True, 'all_actor_outputs_exact': True,
                    'initial_state_unchanged': state_hash(parameters, optimizer) == initial_hash,
                    'parent_sampled_peak_mib': mem['parent_sampled_peak_mib'],
                    'workers_summed_sampled_peak_mib': mem['workers_summed_sampled_peak_mib'],
                    'cleanup_seconds': cleanup_seconds, 'cell_elapsed_seconds': time.perf_counter() - cell_start}
                require(cell['initial_state_unchanged'], 'Initial state mutated')
                write(folder / 'summary.json', cell); cells.append(cell)
                print(json.dumps({'cell': index, 'mode': mode, 'cycle_seconds': cycle_seconds, 'parity': 'exact'}), flush=True)
            finally:
                primary = sys.exception()
                cleanup_errors = []
                if memory is not None:
                    try:
                        remaining_memory = memory.finish()
                        if not (folder / 'memory.json').exists(): write(folder / 'memory.json', remaining_memory)
                    except BaseException as error:
                        cleanup_errors.append(repr(error))
                    memory = None
                if pool is not None:
                    try:
                        pool.close()
                        if not (folder / 'cleanup.json').exists():
                            write(folder / 'cleanup.json', [w.cleanup_result for w in pool.workers])
                    except BaseException as error:
                        cleanup_errors.append(repr(error))
                    pool = None
                actor.encode_packed = original_encoder
                if cleanup_errors:
                    write(folder / 'cleanup-failure.json', {'errors': cleanup_errors})
                    if primary is not None:
                        primary.add_note('F46 cleanup: ' + repr(cleanup_errors))
                    else:
                        raise RuntimeError('F46 cleanup failed: ' + repr(cleanup_errors))
        verify_hashes(inputs)
        imported_before = read(RUN / 'imported-sources-before.json')
        verify_hashes(imported_before)
        imported_after = imported_sources()
        require(set(imported_before).issubset(imported_after), 'Imported source disappeared')
        write(RUN / 'imported-sources-after.json', imported_after)
        actual = {'physical_games': len(completed), 'measured_selected_rows': sum(c['selected_rows'] for c in cells),
            'disposable_optimizer_steps': sum(c['optimizer_steps'] for c in cells) + compile_warmup['steps']}
        require(all(actual[k] == plan['expected_counts'][k] for k in actual), 'Actual total budget mismatch')
        report = {'schema': 'f46-profile-report-v1', 'status': 'passed', 'created_utc': now(),
            'plan_sha256': sha(PLAN), 'input_hashes_sha256': sha(REVIEW / 'benchmark-input-hashes.json'),
            'runtime': execution, 'initial_identity': identity, 'initial_state_hash': initial_hash,
            'counts': actual, 'cells': cells, 'compile_warmup': compile_warmup,
            'exact_parity': True, 'retention': retention(cells, plan['retention_gate']),
            'elapsed_seconds': time.perf_counter() - started,
            'scope': plan['scope'], 'caveats': plan['timer_caveats'],
            'production_weights_written': False, 'spend_usd': 0, 'network_used': False}
        write(RUN / 'report.json', report)
        write(REVIEW / 'benchmark-output-hashes.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(RUN.rglob('*')) if p.is_file()})
        print(json.dumps({'status': 'passed', 'retained': report['retention']['retained'], 'counts': actual}))
    except BaseException as exc:
        cleanup_error = None
        if pool is not None:
            try:
                pool.close()
                write(RUN / 'failure-cleanup.json', [w.cleanup_result for w in pool.workers])
            except BaseException as caught:
                cleanup_error = repr(caught)
        write(RUN / 'failure.json', {'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc(),
            'completed_cells': cells, 'completed_games': completed, 'cleanup_error': cleanup_error,
            'elapsed_seconds': time.perf_counter() - started, 'scientific_result': False})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        for target, name, original in reversed(timers.originals):
            setattr(target, name, original)
        actor.encode_packed, collector.batched_actor = original_encoder, original_actor


def check():
    import numpy as np
    from pokemon_fit.data import fingerprint
    plan, report = read(PLAN), read(RUN / 'report.json')
    require(report['status'] == 'passed' and report['plan_sha256'] == sha(PLAN), 'Report/plan linkage')
    inputs, outputs = read(REVIEW / 'benchmark-input-hashes.json'), read(REVIEW / 'benchmark-output-hashes.json')
    require(report['input_hashes_sha256'] == sha(REVIEW / 'benchmark-input-hashes.json'), 'Input inventory linkage')
    require(set(outputs) == {str(p.relative_to(ROOT)) for p in RUN.rglob('*') if p.is_file()}, 'Output inventory completeness')
    for inventory in (inputs, outputs, read(RUN / 'imported-sources-before.json'), read(RUN / 'imported-sources-after.json')):
        verify_hashes(inventory)
    require(plan['scope_sha256'] == sha(SCOPE) and plan['expected_counts'] == budget(plan), 'Scope/count linkage')
    physical, selected, all_decisions, states, batches, cells = 0, 0, 0, [], [], []
    reference = {}
    by_phase, by_stream = {}, {}
    for index, mode in enumerate(plan['order']):
        folder = RUN / f'cell-{index}-{mode}'
        cell = read(folder / 'summary.json'); cells.append(cell)
        require(cell == report['cells'][index], 'Cell report linkage')
        batch = load_arrays(folder / 'batch.npz'); batches.append(batch)
        state = load_arrays(folder / 'disposable-state.npz'); states.append(state)
        offset, selected_rejected = 0, 0
        for phase in ('warmup', 'measured', 'evaluation'):
            schedules = {'baseline-v1': plan['schedules'][phase]} if phase == 'evaluation' else plan['schedules'][phase]
            for stream, schedule in schedules.items():
                key = phase + '-' + stream
                record = read(folder / (key + '.json'))
                games = record['games']
                require(record['specs'] == schedule and len(games) == len(schedule), 'Schedule/game count')
                require(record['action_outcome_sha256'] == old.action_digest(games), 'Action digest')
                require(record['counts'] == counts_from_games(games), 'Raw game count report')
                for game in games:
                    require(game['accepted_decisions'] + game['unavailable_choices'] == game['decisions'] == len(game['trace']),
                            'Accepted/rejected decision accounting')
                physical += len(games); all_decisions += sum(g['decisions'] for g in games)
                by_phase.setdefault(phase, Counter()).update(record['counts'])
                if phase == 'measured':
                    by_stream.setdefault(stream, Counter()).update(record['counts'])
                if index == 0:
                    reference[key] = record
                else:
                    require(record['games'] == reference[key]['games'] and record['actor_calls'] == reference[key]['actor_calls'],
                            'Saved full actor/game parity')
                if phase != 'measured':
                    continue
                rows = load_arrays(folder / (key + '-rows.npz'))
                require(fingerprint(rows) == record['full_collected_row_fingerprint'], 'All collected row fingerprint')
                reconstructed = reconstructed_batch(rows)
                require(fingerprint(reconstructed) == record['full_reconstructed_batch_fingerprint'], 'Reconstructed full GAE fingerprint')
                selection = record['selection']; ids = np.asarray(selection['selected_indices'])
                quota = plan['selected_rows_per_stream_per_cell'][stream]
                require(len(ids) == len(set(ids.tolist())) == quota == selection['selected_rows'], 'Selection budget/duplicates')
                require(selection['collected_rows'] == len(rows['action']) == sum(g['eligible_learner_rows'] for g in games), 'Collected row count')
                require(selection['selected_rows'] + selection['excluded_rows'] == selection['collected_rows'], 'Row exclusion accounting')
                compare_arrays({k: v[ids] for k, v in reconstructed.items()}, {k: v[offset:offset + quota] for k, v in batch.items()}, 'Saved selected GAE')
                if index:
                    compare_arrays(load_arrays(RUN / 'cell-0-reference' / (key + '-rows.npz')), rows, 'All saved collected rows')
                selected += len(ids); offset += len(ids)
                rejected = sum(bool(a['selected_for_update']) for g in games for a in g['rejected_attempts'])
                require(rejected == record['rejected_selection']['rejected_selected_rows'], 'Selected rejection attribution')
                selected_rejected += rejected
                by_stream[stream].update(selected_rows=quota, excluded_rows=selection['excluded_rows'], selected_rejected_attempts=rejected)
        require(offset == len(batch['actions']) == cell['selected_rows'], 'Combined selected row budget')
        require(selected_rejected == cell['selected_rejected_attempts'], 'Cell selected rejection count')
        update = read(folder / 'update.json')
        require(int(state['step']) == report['compile_warmup']['initial_step'] + update['steps'] == report['compile_warmup']['final_step'], 'Saved Adam counter')
        require(update['steps'] == len(update['metrics']) == cell['optimizer_steps'], 'Update budget')
        require(fingerprint(batch) == cell['batch_sha256'], 'Saved batch fingerprint')
        memory = read(folder / 'memory.json')
        require(memory['samples'] and not memory['errors'], 'Memory sampling unavailable')
        worker_ids = {str(pid) for pid in cell['worker_pids']}
        parent_peak = max(sum(v for pid, v in s['rss_kib'].items() if str(pid) not in worker_ids) / 1024 for s in memory['samples'])
        workers_peak = max(sum(v for pid, v in s['rss_kib'].items() if str(pid) in worker_ids) / 1024 for s in memory['samples'])
        require(parent_peak == cell['parent_sampled_peak_mib'] and workers_peak == cell['workers_summed_sampled_peak_mib'], 'Memory summary mismatch')
        cleanups = read(folder / 'cleanup.json')
        require(len(cleanups) == plan['workers'] and all(c['ok'] and not c['errors'] and c['returncode'] is not None for c in cleanups), 'Worker cleanup')
    for b in batches[1:]: compare_arrays(batches[0], b, 'All selected batches')
    for s in states[1:]: compare_arrays(states[0], s, 'All full update states')
    expected = budget(plan)
    actual = {'physical_games': physical, 'measured_selected_rows': selected,
              'disposable_optimizer_steps': sum(c['optimizer_steps'] for c in cells) + report['compile_warmup']['steps']}
    require(actual == report['counts'] and all(actual[k] == expected[k] for k in actual), 'Aggregate budget')
    gate = retention(cells, plan['retention_gate']); require(gate == report['retention'], 'Retention recalculation')
    result = {'status': 'passed', 'created_utc': now(), 'counts': actual, 'all_physical_decisions': all_decisions,
        'phase_counts': {k: dict(v) for k, v in by_phase.items()}, 'stream_counts': {k: dict(v) for k, v in by_stream.items()},
        'exact_all_collected_rows_actor_outputs_selected_batches_and_full_adam_states': True,
        'selected_gae_reconstructed': selected, 'retention': gate,
        'bound_input_files': len(inputs), 'output_files': len(outputs),
        'report_sha256': sha(RUN / 'report.json'),
        'scope': 'Separate read-only hash, inventory, raw accounting, GAE and exact-array check; no games or updates rerun.'}
    write(REVIEW / 'benchmark-postcheck.json', result)
    print(json.dumps({'status': 'passed', 'retained': gate['retained'], 'counts': actual}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'check'])
    arguments = parser.parse_args()
    {'prepare': prepare, 'run': run, 'check': check}[arguments.mode]()
