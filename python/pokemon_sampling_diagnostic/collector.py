"""Evaluation-only F42 coordinator using inherited F41 episode semantics."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np

from pokemon_full_train.learning import SIDES
from pokemon_worker_watch.collector import Pool as ObservedPool
from pokemon_worker_watch.transport import Worker as ObservedWorker
from pokemon_teacher_revival.collector import Episode, BaselineEpisode
from pokemon_structured_policy.network import SHAPES
from .actor import MODES, batched_actor

OPPONENTS = ('baseline-v1', 'tactical', 'base_power', 'random')


def remaining(deadline):
    """Validate this run's absolute Unix deadline; never consult predecessor clocks."""
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        raise ValueError('F42 requires a finite numeric deadline')
    left = deadline - time.time()
    if left <= 0:
        raise TimeoutError('F42 execution deadline reached')
    return left


def freeze_parameters(parameters):
    """Own immutable JAX leaves, independent of any caller-owned NumPy buffers."""
    if not isinstance(parameters, dict) or set(parameters) != set(SHAPES):
        raise ValueError('F42 parameter inventory')
    frozen = {}
    for name, shape in SHAPES.items():
        value = np.asarray(parameters[name])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('F42 parameter shape/dtype/finite: ' + name)
        frozen[name] = jnp.asarray(value.copy())
    return frozen


class Worker(ObservedWorker):
    def __init__(self, evidence, deadline):
        self.deadline = deadline
        timeout = min(60., remaining(deadline))
        super().__init__(evidence, timeout=timeout, command=['node', 'packages/teacher-assisted/worker.mjs'])

    def request(self, op, **payload):
        self.timeout = min(60., remaining(self.deadline))
        frame = super().request(op, **payload)
        remaining(self.deadline)
        if op in ('start', 'step', 'cutoff'):
            histories = frame.get('observable_history')
            if not isinstance(histories, dict) or set(histories) != set(SIDES) or any(
                    not isinstance(histories[s], dict) or
                    histories[s].get('schema_version') != 'structured-public-history-v1' for s in SIDES):
                self.close()
                raise ValueError('Missing/unknown player-local observable history')
        return frame


class Pool(ObservedPool):
    def __init__(self, evidence, workers, catalog, mode, deadline):
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError('Expected 1..16 workers')
        if mode not in MODES:
            raise ValueError('Unknown F42 action-selection mode')
        remaining(deadline)
        self.evidence = Path(evidence)
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.catalog, self.mode, self.deadline = catalog, mode, deadline
        self.workers, self.feedback_logs, self.closed = [], [], False
        self.executor = ThreadPoolExecutor(max_workers=workers)
        try:
            for index in range(workers):
                remaining(deadline)
                self.workers.append(Worker(self.evidence / f'worker-{index}', deadline))
        except BaseException:
            self.close()
            raise

    def collect(self, parameters, specs):
        if self.closed or not specs:
            raise ValueError('Closed pool or empty collection')
        remaining(self.deadline)
        for spec in specs:
            if not isinstance(spec, dict) or spec.get('split') != 'development' or spec.get('opponent') not in OPPONENTS:
                raise ValueError('F42 admits development opponent evaluation only')
            if type(spec.get('swap', False)) is not bool:
                raise ValueError('F42 swap must be boolean')
            for key in ('seed', 'episode'):
                if type(spec.get(key)) is not int or not 0 <= spec[key] < 2**32:
                    raise ValueError('F42 invalid ' + key)
            if spec.get('actor_seed') is not None and (type(spec['actor_seed']) is not int or not 0 <= spec['actor_seed'] < 2**32):
                raise ValueError('F42 invalid actor seed')
        episodes = [(BaselineEpisode if s['opponent'] == 'baseline-v1' else Episode)(**s) for s in specs]
        parameters = freeze_parameters(parameters)
        slots, next_job, results = {}, 0, [None] * len(specs)
        profile, begun = Counter(), time.perf_counter()
        try:
            while next_job < len(episodes) or slots:
                remaining(self.deadline)
                commands = []
                for slot in range(len(self.workers)):
                    remaining(self.deadline)
                    if slot not in slots and next_job < len(episodes):
                        slots[slot] = next_job
                        commands.append((slot, 'start', episodes[next_job].start))
                        next_job += 1
                self._requests(commands, slots, episodes, profile)
                players, histories, seeds, counters = [], [], [], []
                order = sorted(slots)
                for slot in order:
                    ep = episodes[slots[slot]]
                    players.extend(ep.frame['players'][s] for s in SIDES)
                    histories.extend(ep.frame['observable_history'][s] for s in SIDES)
                    seeds.extend(ep.seeds)
                    counters.extend(ep.counts)
                remaining(self.deadline)
                started = time.perf_counter()
                outputs = batched_actor(parameters, players, histories, seeds, counters,
                                        2 * len(self.workers), self.catalog, self.mode)
                profile['encode_infer_sync_seconds'] += time.perf_counter() - started
                profile['inference_calls'] += 1
                profile['active_actor_rows'] += len(players)
                profile['padded_actor_rows'] += 2 * len(self.workers) - len(players)
                remaining(self.deadline)
                commands = []
                started = time.perf_counter()
                for index, slot in enumerate(order):
                    ep = episodes[slots[slot]]
                    command = ep.advance(outputs[2 * index:2 * index + 2])
                    if command:
                        commands.append((slot, *command))
                profile['coordinator_seconds'] += time.perf_counter() - started
                self._requests(commands, slots, episodes, profile)
                for slot in order:
                    index = slots[slot]
                    if episodes[index].result is not None:
                        if episodes[index].result[0]:
                            raise ValueError('F42 evaluator unexpectedly produced training rows')
                        results[index] = episodes[index].result
                        del slots[slot]
            remaining(self.deadline)
            profile['collection_seconds'] = time.perf_counter() - begun
            return results, dict(profile)
        except BaseException as exc:
            try:
                path = self.evidence / f'collection-failure-{time.time_ns()}.json'
                with path.open('x') as file:
                    json.dump({'error': repr(exc), 'specs': specs, 'mode': self.mode,
                        'deadline': self.deadline, 'slots': slots, 'last_frames': [w.last for w in self.workers],
                        'inflight_episodes': [{'index': index, 'start': episodes[index].start,
                            'decisions': episodes[index].decisions, 'actor_counters': episodes[index].counts,
                            'trace': episodes[index].trace, 'rejected_attempts': episodes[index].rejected_attempts,
                            'pending_attempts': episodes[index].pending_attempts} for index in slots.values()]}, file, allow_nan=False)
            except BaseException as evidence_error:
                exc.add_note('Failure evidence: ' + repr(evidence_error))
            self.close()
            raise

    def _requests(self, commands, slots, episodes, profile):
        remaining(self.deadline)
        return super()._requests(commands, slots, episodes, profile)
