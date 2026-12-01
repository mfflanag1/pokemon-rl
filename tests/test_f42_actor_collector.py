"""F42 actor mathematics and synthetic transport checks; no simulator or games."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from pokemon_full.policy import distribution
from pokemon_sampling_diagnostic import actor, collector
from pokemon_structured_policy import actor as original_actor
from pokemon_structured_policy.features import FEATURES


class ActorTests(unittest.TestCase):
    def test_waiting_forced_illegal_and_lowest_slot_tie(self):
        logits = jnp.zeros((4, 14), jnp.float32)
        mask = np.zeros((4, 14), bool)
        mask[1, 12] = True
        mask[2, [2, 3]] = True
        mask[3, [0, 1]] = True
        logits = logits.at[3, 13].set(1000.)
        np.testing.assert_array_equal(actor.greedy_from_logits(logits, jnp.asarray(mask)), [-1, 12, 2, 0])

    def test_greedy_selects_original_distribution_even_when_logit_order_differs(self):
        logits = jnp.array([[10., 0.] + [0.] * 12])
        mask = jnp.array([[True, True] + [False] * 12])
        p = jnp.array([[.2, .8] + [0.] * 12])
        with patch.object(actor, 'distribution', return_value=(p, jnp.zeros_like(p))):
            np.testing.assert_array_equal(actor.greedy_from_logits(logits, mask), [1])

    def test_extreme_logits_follow_finite_word_probabilities(self):
        logits = jnp.array([np.linspace(-1000, 1000, 14), np.zeros(14), np.arange(14)], jnp.float32)
        mask = jnp.array([[i % 2 == 0 for i in range(14)], [True] * 14, [False] * 14])
        p, _ = distribution(logits, mask)
        expected = np.argmax(np.where(mask, p, -np.inf), axis=1)
        expected[2] = -1
        np.testing.assert_array_equal(actor.greedy_from_logits(logits, mask), expected)

    @staticmethod
    def encoded(player, catalog, history):
        return np.zeros(FEATURES, np.float32), np.asarray(player['mask'], bool)

    def test_stochastic_real_inference_equals_original_for_same_words(self):
        parameters = {key: jnp.zeros(shape, jnp.float32) for key, shape in collector.SHAPES.items()}
        players = [{'mask': [True] * 14}, {'mask': [i == 9 for i in range(14)]}, {'mask': [False] * 14}]
        args = (parameters, players, [{}, {}, {}], [13, 17, 19], [0, 16, 32], 4, {})
        with patch.object(original_actor, 'encode_packed', side_effect=self.encoded):
            expected = original_actor.batched_actor(*args)
            actual = actor.batched_actor(*args, 'stochastic')
        for a, b in zip(actual, expected):
            for left, right in zip(a, b):
                np.testing.assert_array_equal(left, right)

    def test_greedy_batched_waiting_behavior_logp_and_legality(self):
        players = [{'mask': [i in (2, 3) for i in range(14)]}, {'mask': [False] * 14}]
        parameters = {key: jnp.zeros(shape, jnp.float32) for key, shape in collector.SHAPES.items()}
        with patch.object(actor, 'encode_packed', side_effect=self.encoded):
            actual = actor.batched_actor(parameters, players, [{}, {}], [1, 2], [0, 0], 4, {}, 'greedy')
        self.assertEqual([row[2] for row in actual], [2, -1])
        self.assertEqual([row[3] for row in actual], [0., 0.])
        self.assertTrue(all(0 <= row[4] <= 1 for row in actual))

    def test_invalid_mode_shape_and_rng_rejected(self):
        args = ({}, [{'mask': [True] * 14}], [{}], [1], [0], 1, {})
        with self.assertRaises(ValueError):
            actor.batched_actor(*args, 'temperature')
        for index, value in ((5, 0), (3, [True]), (4, [-1]), (2, [])):
            changed = list(args)
            changed[index] = value
            with self.assertRaises(ValueError):
                actor.batched_actor(*changed, 'greedy')

    def test_parameter_snapshot_has_immutable_independent_leaves(self):
        parameters = {key: np.zeros(shape, np.float32) for key, shape in collector.SHAPES.items()}
        frozen = collector.freeze_parameters(parameters)
        key = next(k for k, shape in collector.SHAPES.items() if shape)
        parameters[key].flat[0] = 17.
        self.assertEqual(float(np.asarray(frozen[key]).flat[0]), 0.)
        with self.assertRaises(TypeError):
            frozen[key][0] = 1.
        for bad in ({}, {**parameters, key: parameters[key].astype(np.float64)}):
            with self.assertRaises(ValueError):
                collector.freeze_parameters(bad)


class SyntheticWorker:
    def __init__(self, evidence, deadline):
        self.requests, self.close_calls, self.last = [], 0, None
        self.index, self.split = 0, 'development'

    def request(self, op, **payload):
        self.requests.append((op, copy.deepcopy(payload)))
        if op == 'start':
            self.index, self.split = 0, payload['split']
        elif op == 'step':
            self.index += 1
        elif op != 'cutoff':
            raise AssertionError(op)
        terminal = self.index == 3
        players = {}
        for side in collector.SIDES:
            waiting = terminal or (self.index == 1 and side == 'p2')
            players[side] = {'side': side, 'request_id': self.index + 1,
                'turn': self.index + 1, 'phase': 'wait' if waiting else 'move',
                'mask': [not waiting] * 14}
        self.last = {'players': players, 'observable_history': {s: {'side': s} for s in collector.SIDES},
            'provenance': {'teams': [{'partition': self.split}] * 2},
            'baseline_actions': {'p1': 4, 'p2': 4}, 'tactical_actions': {'p1': 5, 'p2': 5},
            'outcome': {'kind': 'terminal', 'winner': 'Full p1', 'turns': 3,
                'rewards': {'p1': 1., 'p2': 0.}} if terminal else None,
            'submitted': [{'side': s, 'accepted': True, 'action': action}
                for s, action in payload.get('actions', {}).items()]}
        if op == 'cutoff':
            self.last['outcome'] = {'kind': 'administrative_cutoff', 'rewards': {'p1': 0., 'p2': 0.}}
        return self.last

    def close(self):
        self.close_calls += 1
        return {'ok': True}


def synthetic_actor(parameters, players, histories, seeds, counters, capacity, catalog, mode):
    return [(np.array([i, p['request_id'], c], np.float32), np.asarray(p['mask'], bool),
        0 if any(p['mask']) else -1, 0., .4)
        for i, (p, c) in enumerate(zip(players, counters))]


class CollectorTests(unittest.TestCase):
    def spec(self, **changes):
        return {'seed': 42, 'episode': 0, 'max_turns': 20, 'split': 'development',
                'swap': False, 'opponent': 'baseline-v1', 'learner_side': 'p1', **changes}

    def test_mock_collection_keeps_order_traces_counters_and_clean_workers(self):
        for mode in actor.MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, \
                 patch.object(collector, 'Worker', SyntheticWorker), \
                 patch.object(collector, 'freeze_parameters', side_effect=lambda p: p), \
                 patch.object(collector, 'batched_actor', side_effect=synthetic_actor):
                with collector.Pool(temp, 2, {}, mode, time.time() + 60) as pool:
                    result, profile = pool.collect({}, [self.spec(episode=i) for i in range(3)])
                pool.close()
                self.assertEqual([g['episode'] for _, g in result], [0, 1, 2])
                for rows, game in result:
                    self.assertEqual(rows, [])
                    self.assertEqual(game['opponent'], 'baseline-v1')
                    self.assertEqual(game['decisions'], 5)
                    self.assertEqual(game['accepted_decisions'], 5)
                    self.assertEqual(game['accepted_controlled_decisions'], 3)
                    self.assertEqual(game['eligible_learner_rows'], 0)
                    self.assertEqual(len(game['actor_trace']), 3)
                    self.assertEqual(game['rejected_attempts'], [])
                    self.assertEqual([x[2] for x in game['trace'] if x[0] == 'p2'], [4, 4])
                self.assertEqual(profile['worker_requests'], 12)
                self.assertTrue(pool.executor._shutdown)
                self.assertTrue(all(w.close_calls == 1 for w in pool.workers))

    def test_training_selfplay_frozen_invalid_budgets_rejected_before_start(self):
        invalid = [self.spec(split='train'), self.spec(opponent='self_play'), self.spec(opponent='frozen_f32'),
            self.spec(opponent=None), self.spec(max_turns=1), self.spec(max_turns=241), self.spec(max_turns=True),
            self.spec(seed=True), self.spec(episode=-1), self.spec(actor_seed=2**32), self.spec(swap=1)]
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', SyntheticWorker):
            with collector.Pool(temp, 1, {}, 'greedy', time.time() + 60) as pool:
                for spec in invalid:
                    with self.subTest(spec=spec), self.assertRaises((ValueError, TypeError)):
                        pool.collect({}, [spec])
                self.assertEqual(pool.workers[0].requests, [])

    def test_worker_count_mode_and_deadline_rejected_without_workers(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker') as worker:
            for count in (0, 17, True, 1.0):
                with self.assertRaises(ValueError):
                    collector.Pool(temp, count, {}, 'greedy', time.time() + 60)
            for deadline in (None, True, float('inf'), float('nan'), 'tomorrow'):
                with self.assertRaises(ValueError):
                    collector.Pool(temp, 1, {}, 'greedy', deadline)
            with self.assertRaises(ValueError):
                collector.Pool(temp, 1, {}, 'other', time.time() + 60)
            with self.assertRaises(TimeoutError):
                collector.Pool(temp, 1, {}, 'greedy', time.time() - 1)
            worker.assert_not_called()

    def test_expired_live_pool_admits_no_start(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', SyntheticWorker):
            with collector.Pool(temp, 1, {}, 'greedy', time.time() + 60) as pool:
                pool.deadline = time.time() - 1
                with self.assertRaises(TimeoutError):
                    pool.collect({}, [self.spec()])
                self.assertEqual(pool.workers[0].requests, [])
            self.assertEqual(pool.workers[0].close_calls, 1)

    def test_actor_failure_preserves_evidence_and_closes(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', SyntheticWorker), \
             patch.object(collector, 'freeze_parameters', side_effect=lambda p: p), \
             patch.object(collector, 'batched_actor', side_effect=RuntimeError('inference failed')):
            pool = collector.Pool(temp, 1, {}, 'greedy', time.time() + 60)
            with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                pool.collect({}, [self.spec()])
            self.assertTrue(pool.closed)
            self.assertEqual(pool.workers[0].close_calls, 1)
            files = list(Path(temp).glob('collection-failure-*.json'))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())['inflight_episodes'][0]['index'], 0)

    def test_rejected_action_attribution_and_terminal_value_survive(self):
        class RejectOnce(SyntheticWorker):
            def request(self, op, **payload):
                frame = super().request(op, **payload)
                if op == 'step' and self.index == 1:
                    for submitted in frame['submitted']:
                        if submitted['side'] == 'p1':
                            submitted.update(accepted=False, feedback=['[Unavailable choice] synthetic rejection'])
                return frame
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', RejectOnce), \
             patch.object(collector, 'freeze_parameters', side_effect=lambda p: p), \
             patch.object(collector, 'batched_actor', side_effect=synthetic_actor):
            with collector.Pool(temp, 1, {}, 'greedy', time.time() + 60) as pool:
                results, _ = pool.collect({}, [self.spec(opponent='tactical')])
        rows, game = results[0]
        self.assertEqual(rows, [])
        self.assertEqual(game['unavailable_choices'], 1)
        self.assertEqual(game['accepted_decisions'], 4)
        rejected = game['rejected_attempts'][0]
        self.assertEqual((rejected['side'], rejected['actor_counter'], rejected['learner_row_index']), ('p1', 0, None))
        self.assertEqual(rejected['selected_for_update'], None)
        self.assertAlmostEqual(game['terminal_value_mse'], .36)

    def test_administrative_cutoff_remains_distinct_from_terminal(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', SyntheticWorker), \
             patch.object(collector, 'freeze_parameters', side_effect=lambda p: p), \
             patch.object(collector, 'batched_actor', side_effect=synthetic_actor):
            with collector.Pool(temp, 1, {}, 'greedy', time.time() + 60) as pool:
                results, _ = pool.collect({}, [self.spec(max_turns=2)])
                self.assertEqual(pool.workers[0].requests[-1][0], 'cutoff')
        self.assertEqual(results[0][1]['outcome']['kind'], 'administrative_cutoff')
        self.assertIsNone(results[0][1]['terminal_value_mse'])

    def test_deadline_after_inference_prevents_step_and_closes(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collector, 'Worker', SyntheticWorker), \
             patch.object(collector, 'freeze_parameters', side_effect=lambda p: p):
            pool = collector.Pool(temp, 1, {}, 'greedy', time.time() + 60)
            def expire(*args):
                outputs = synthetic_actor(*args)
                pool.deadline = time.time() - 1
                return outputs
            with patch.object(collector, 'batched_actor', side_effect=expire), self.assertRaises(TimeoutError):
                pool.collect({}, [self.spec()])
            self.assertEqual([op for op, _ in pool.workers[0].requests], ['start'])
            self.assertTrue(pool.closed)
            self.assertEqual(pool.workers[0].close_calls, 1)

    def test_worker_uses_own_deadline_caps_transport_and_checks_histories(self):
        worker = collector.Worker.__new__(collector.Worker)
        worker.deadline = time.time() + 2
        frame = {'observable_history': {s: {'schema_version': 'structured-public-history-v1'} for s in collector.SIDES}}
        with patch.object(collector.ObservedWorker, 'request', return_value=frame) as request:
            self.assertIs(worker.request('start'), frame)
            self.assertTrue(0 < worker.timeout <= 2)
            request.assert_called_once_with('start')
        worker.deadline = time.time() - 1
        with patch.object(collector.ObservedWorker, 'request') as request, self.assertRaises(TimeoutError):
            worker.request('step')
        request.assert_not_called()
        worker.deadline = time.time() + 60
        with patch.object(collector.ObservedWorker, 'request', return_value={}), patch.object(worker, 'close') as close:
            with self.assertRaises(ValueError):
                worker.request('step')
            close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
