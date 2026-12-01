"""F43 recorded-input compatibility checks; no games, policy inference, or training.

The revival test asserts a recognized native incompatibility and fail-closed
handling. A green suite does not establish native Revival Blessing support,
checkpoint execution, recurrent model reset, or battle strength.
"""
from copy import deepcopy
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from metamon.env.metamon_battle import MetamonBackendBattle
from metamon.interface import (
    AggressiveShapedReward, DefaultActionSpace, MinimalActionSpace,
    OpponentMoveObservationSpace, TokenizedObservationSpace,
    UniversalAction, UniversalState,
)
from metamon.tokenizer import UNKNOWN_TOKEN, get_tokenizer
from pokemon_metamon_compatibility.adapter import MetamonAdapter, order_to_local_action


ROOT = Path(__file__).resolve().parents[1]
REVIVAL_FIXTURE = ROOT / 'artifacts/reviews/f41-teacher-revival-preparation/teacher-boundary-v2/worker-rpc.jsonl'
SECOND_SEAT_FIXTURE = ROOT / 'artifacts/reviews/f34-policy-reset/external-integration/timing-smoke-001/transcript.jsonl'
TAG = 'battle-gen9randombattle-f43-recorded-fixture'


def observation_space():
    return TokenizedObservationSpace(OpponentMoveObservationSpace(),
                                    get_tokenizer('DefaultObservationSpace-v1'))


def make_adapter(side='p1', obs=None, **overrides):
    args = dict(side=side, battle_tag=TAG,
                observation_space=obs or observation_space(),
                action_space=DefaultActionSpace(), reward_function=AggressiveShapedReward())
    args.update(overrides)
    return MetamonAdapter(**args)


def fixture_packets():
    return {index: row['response'] for index, line in enumerate(REVIVAL_FIXTURE.read_text().splitlines())
            if 'external' in (row := json.loads(line)).get('response', {})}


def ingest_through(adapter, packets, last):
    for index, packet in packets.items():
        if index <= last:
            adapter.ingest(deepcopy(packet['external']))
    return packets[last]['frame']['players'][adapter.side]['mask']


def direct_native_parse(external, side='p1'):
    battle = MetamonBackendBattle(battle_tag=TAG, username=f'Full {side}',
        logger=logging.getLogger('f43.native.fixture'), save_replays=False, gen=9)
    # Native MetamonPlayer order: replay parser, then private own request update.
    for line in external['protocol']:
        pieces = line.split('|')
        if len(pieces) > 1 and pieces[0] == '':
            battle.parse_message(pieces)
        if line.startswith('|request|'):
            battle.parse_request(json.loads(line[len('|request|'):]))
        if len(pieces) > 1 and pieces[1] == 'turn':
            battle._mm_battle.turnlist = battle._mm_battle.turnlist[-2:]
    return battle


class NativeRecordedCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets = fixture_packets()
        cls.initial = cls.packets[1]

    def prepared(self):
        adapter = make_adapter()
        adapter.ingest(deepcopy(self.initial['external']))
        return adapter, adapter.prepare(self.initial['frame']['players']['p1']['mask'])

    def test_native_observation_parity_and_unrevealed_opponent(self):
        adapter, prepared = self.prepared()
        expected = UniversalState.from_Battle(direct_native_parse(self.initial['external']))
        self.assertEqual(prepared.state, expected)
        obs = observation_space()
        obs.reset()
        native = obs.state_to_obs(expected)
        for key in native:
            np.testing.assert_array_equal(prepared.observation[key], native[key])
            self.assertEqual(prepared.observation[key].dtype, native[key].dtype)
        self.assertEqual(prepared.observation['numbers'].shape, (55,))
        self.assertEqual(prepared.observation['text_tokens'].shape, (106,))
        self.assertEqual(prepared.state.opponent_teampreview, [])
        opponent = prepared.state.opponent_active_pokemon
        self.assertEqual(opponent.name, 'carbink')
        self.assertEqual(opponent.moves, [])
        self.assertEqual(opponent.item, 'unknownitem')
        self.assertEqual(opponent.ability, 'unknownability')
        self.assertEqual(len(adapter.battle.opponent_team), 1)

    def test_actual_random_format_is_preserved_and_unknown_to_tokenizer(self):
        _, prepared = self.prepared()
        self.assertEqual(prepared.state.format, 'gen9randombattle')
        self.assertEqual(prepared.state.agent_format, 'gen9randombattle')
        self.assertEqual(UNKNOWN_TOKEN, -1)
        self.assertEqual(int(prepared.observation['text_tokens'][0]), UNKNOWN_TOKEN)

    def test_native_orders_map_by_current_identity_not_native_index(self):
        adapter, prepared = self.prepared()
        self.assertEqual(prepared.native_to_local,
                         (2, 1, 0, 3, 9, 11, 10, 13, 12, 6, 5, 4, 7))
        self.assertEqual(set(prepared.native_to_local),
                         set(np.flatnonzero(self.initial['frame']['players']['p1']['mask'])))
        for action in UniversalAction.definitely_valid_actions(prepared.state, adapter.battle):
            order = action.to_BattleOrder(adapter.battle)
            self.assertTrue(order.message.startswith('/choose '))
            self.assertEqual(order_to_local_action(order, prepared.request,
                self.initial['frame']['players']['p1']['mask'], action.action_idx),
                prepared.native_to_local[action.action_idx])

    def test_second_seat_native_state_uses_only_its_projected_protocol(self):
        external = json.loads(SECOND_SEAT_FIXTURE.read_text().splitlines()[0])['external']
        adapter = make_adapter('p2')
        adapter.ingest(external)
        state = UniversalState.from_Battle(adapter.battle)
        self.assertEqual(state.opponent_active_pokemon.name, 'dragonite')
        self.assertEqual(state.opponent_active_pokemon.moves, [])
        self.assertEqual(len(adapter.battle.opponent_team), 1)
        self.assertEqual(state.opponent_teampreview, [])

    def test_recorded_disabled_moves_and_normal_forced_replacement(self):
        for index, expected in [(2, {0, 4, 9, 10, 11, 12, 13}),
                                (4, {9, 10, 11, 12, 13})]:
            with self.subTest(recorded_line_index=index):
                adapter = make_adapter()
                mask = ingest_through(adapter, self.packets, index)
                prepared = adapter.prepare(mask)
                self.assertEqual({x for x in prepared.native_to_local if x >= 0}, expected)
                self.assertEqual(prepared.state.forced_switch, index == 4)

    def test_recorded_wait_does_not_advance_observation_or_reward(self):
        adapter = make_adapter()
        mask = ingest_through(adapter, self.packets, 8)
        before = deepcopy(adapter.observation_space.base_obs_space.__dict__)
        self.assertFalse(adapter.pending)
        self.assertIsNone(adapter.prepare(mask))
        self.assertEqual(adapter.observation_space.base_obs_space.__dict__, before)
        self.assertIsNone(adapter.previous_state)
        self.assertEqual(adapter.prepared_request_ids, set())
        with self.assertRaisesRegex(ValueError, 'Waiting'):
            adapter.prepare([True] + [False] * 13)

    def test_recognized_native_revival_gap_stops_without_fallback(self):
        adapter = make_adapter()
        mask = ingest_through(adapter, self.packets, 20)
        state = UniversalState.from_Battle(adapter.battle)
        self.assertTrue(adapter.battle.reviving)
        self.assertTrue(state.forced_switch)
        self.assertEqual([p.name for p in state.available_switches],
                         ['noivern', 'stantler', 'volcarona'])
        self.assertEqual(adapter.battle.available_switches, [])
        self.assertEqual(sorted(x.action_idx for x in UniversalAction.maybe_valid_actions(state)), [4, 5, 6])
        self.assertEqual(UniversalAction.definitely_valid_actions(state, adapter.battle), set())
        self.assertEqual(np.flatnonzero(mask).tolist(), [10, 11, 12])
        with self.assertRaisesRegex(ValueError, 'no legal actions'):
            adapter.prepare(mask)
        self.assertTrue(adapter.failed)
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            adapter.prepare(mask)

    def test_new_battle_resets_copied_native_observation_history(self):
        used, _ = self.prepared()
        used.observation_space.base_obs_space.revealed_opponents.add('fixturepreviousbattle')
        fresh = make_adapter(obs=used.observation_space)
        fresh.ingest(deepcopy(self.initial['external']))
        actual = fresh.prepare(self.initial['frame']['players']['p1']['mask'])
        _, clean = self.prepared()
        for key in clean.observation:
            np.testing.assert_array_equal(actual.observation[key], clean.observation[key])
        self.assertNotIn('fixturepreviousbattle', fresh.observation_space.base_obs_space.revealed_opponents)
        self.assertIn('fixturepreviousbattle', used.observation_space.base_obs_space.revealed_opponents)
        self.assertEqual(actual.reward, 0.0)

    def test_foreign_private_or_coordinator_fields_fail_before_parsing(self):
        invalid = [dict(self.initial['external'], opponent_private={}),
                   dict(self.initial['external'], side='p2'),
                   dict(self.initial['external'], protocol=['|request|{"side":{"id":"p2"}}']),
                   dict(self.initial['external'], protocol=['|split|p1']),
                   dict(self.initial['external'], protocol=['|turn|1\n|request|{}'])]
        for external in invalid:
            with self.subTest(external=external):
                adapter = make_adapter()
                with self.assertRaises(ValueError):
                    adapter.ingest(external)
                self.assertEqual(adapter.protocol_lines, 0)
                self.assertEqual(adapter.request_id, -1)

    def test_constructor_and_action_mask_reject_contract_changes(self):
        for args in [dict(side='p3'), dict(battle_tag='battle-gen9ou-aliased'),
                     dict(action_space=MinimalActionSpace())]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                make_adapter(**args)
        for mask in [[False] * 13, [0] * 14]:
            with self.assertRaises(ValueError):
                make_adapter().prepare(mask)

    def test_duplicate_preparation_selection_and_stale_request_fail(self):
        adapter, prepared = self.prepared()
        mask = self.initial['frame']['players']['p1']['mask']
        with self.assertRaisesRegex(RuntimeError, 'already prepared'):
            adapter.prepare(mask)
        with self.assertRaisesRegex(RuntimeError, 'request ID'):
            adapter.map_action(0, prepared.request_id + 1)
        action = adapter.map_action(0, prepared.request_id)
        with self.assertRaisesRegex(RuntimeError, 'resampling'):
            adapter.map_action(1, prepared.request_id)
        with self.assertRaisesRegex(RuntimeError, 'acknowledged'):
            adapter.prepare(mask)
        adapter.acknowledge(dict(side='p1', request_id=prepared.request_id, action=action, accepted=True))
        with self.assertRaisesRegex(RuntimeError, 'already prepared'):
            adapter.prepare(mask)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            adapter.ingest(dict(self.initial['external'], request_id=0))

    def test_duplicate_protocol_and_request_id_jump_fail_before_mutation(self):
        adapter = make_adapter()
        adapter.ingest(deepcopy(self.initial['external']))
        before = (adapter.protocol_lines, adapter.protocol_sha256.hexdigest(), adapter.request_count)
        for external in [deepcopy(self.initial['external']),
                         dict(self.initial['external'], request_id=2, protocol=[])]:
            with self.assertRaisesRegex(ValueError, 'cursor/request ID'):
                adapter.ingest(external)
            self.assertEqual((adapter.protocol_lines, adapter.protocol_sha256.hexdigest(), adapter.request_count), before)

    def test_next_packet_requires_acknowledgment_of_outstanding_choice(self):
        adapter, prepared = self.prepared()
        action = adapter.map_action(0, prepared.request_id)
        with self.assertRaisesRegex(RuntimeError, 'Acknowledge'):
            adapter.ingest(deepcopy(self.packets[2]['external']))
        self.assertEqual(adapter.request_id, 1)
        adapter.acknowledge(dict(side='p1', request_id=1, action=action, accepted=True))
        adapter.ingest(deepcopy(self.packets[2]['external']))
        self.assertEqual(adapter.request_id, 2)

    def test_null_request_control_event_advances_cursor_without_decision(self):
        adapter = make_adapter()
        adapter.ingest(deepcopy(self.initial['external']))
        adapter.ingest(dict(self.initial['external'], request_id=2, pending=False,
                            protocol=['|request|null']))
        self.assertEqual(adapter.request_count, 2)
        self.assertEqual(adapter.request_id, 2)
        self.assertIsNone(adapter.request)
        self.assertIsNone(adapter.prepare([False] * 14))
        self.assertIsNone(adapter.previous_state)

    def test_prepared_unselected_decision_blocks_next_packet_before_mutation(self):
        adapter, prepared = self.prepared()
        self.assertIsNone(adapter.outstanding)
        self.assertIs(adapter.prepared, prepared)
        self.assertIsNotNone(adapter.previous_state)
        self.assertEqual(adapter.prepared_request_ids, {1})
        before_cursor = (adapter.request_id, adapter.request_count, adapter.protocol_lines,
                         adapter.protocol_sha256.hexdigest())
        before_previous = deepcopy(adapter.previous_state)
        before_parser = UniversalState.from_Battle(adapter.battle)
        before_observation = deepcopy(adapter.observation_space.base_obs_space.__dict__)
        with self.assertRaises(RuntimeError):
            adapter.ingest(deepcopy(self.packets[2]['external']))
        self.assertEqual((adapter.request_id, adapter.request_count, adapter.protocol_lines,
                          adapter.protocol_sha256.hexdigest()), before_cursor)
        self.assertEqual(adapter.previous_state, before_previous)
        self.assertEqual(UniversalState.from_Battle(adapter.battle), before_parser)
        self.assertEqual(adapter.observation_space.base_obs_space.__dict__, before_observation)
        self.assertIs(adapter.prepared, prepared)
        self.assertIsNone(adapter.outstanding)
        self.assertFalse(adapter.failed)
        # Lifecycle check only: no model draw or new engine action occurs.
        action = adapter.map_action(2, prepared.request_id)
        adapter.acknowledge(dict(side='p1', request_id=1, action=action, accepted=True))
        adapter.ingest(deepcopy(self.packets[2]['external']))
        self.assertEqual(adapter.request_id, 2)
        next_prepared = adapter.prepare(self.packets[2]['frame']['players']['p1']['mask'])
        self.assertEqual(next_prepared.request_id, 2)
        self.assertEqual(adapter.prepared_request_ids, {1, 2})

    def test_rejected_or_mismatched_acknowledgment_aborts_lifecycle(self):
        for accepted, wrong in [(False, False), (True, True)]:
            with self.subTest(accepted=accepted, wrong=wrong):
                adapter, prepared = self.prepared()
                action = adapter.map_action(0, prepared.request_id)
                with self.assertRaises((RuntimeError, ValueError)):
                    adapter.acknowledge(dict(side='p1', request_id=prepared.request_id,
                        action=action + int(wrong), accepted=accepted))
                self.assertTrue(adapter.failed)
                with self.assertRaisesRegex(RuntimeError, 'failed'):
                    adapter.ingest(self.initial['external'])


class PureOrderBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.request = {'active': [{'moves': [{'id': 'uturn'}, {'id': 'boomburst'}]}],
                        'side': {'pokemon': [{'ident': 'p1: Umbreon', 'details': 'Umbreon, L84'},
                                             {'ident': 'p1: Noivern', 'details': 'Noivern, L82'}]}}
        self.mask = [True] * 14

    def order(self, message):
        return SimpleNamespace(message=message)

    def test_request_reordering_controls_move_tera_and_switch_identity(self):
        self.assertEqual(order_to_local_action(self.order('/choose move boomburst'), self.request, self.mask), 1)
        self.assertEqual(order_to_local_action(self.order('/choose move boomburst terastallize'), self.request, self.mask, 9), 5)
        self.assertEqual(order_to_local_action(self.order('/choose switch Noivern'), self.request, self.mask), 9)
        self.request['side']['pokemon'].reverse()
        self.assertEqual(order_to_local_action(self.order('/choose switch Noivern'), self.request, self.mask), 8)

    def test_unknown_ambiguous_unsupported_and_coerced_orders_rejected(self):
        for message in ['/choose move surf', '/choose move uturn mega',
                        '/choose move uturn dynamax', '/choose pass', '/forfeit']:
            with self.subTest(message=message), self.assertRaises(ValueError):
                order_to_local_action(self.order(message), self.request, self.mask)
        with self.assertRaisesRegex(ValueError, 'silently converted'):
            order_to_local_action(self.order('/choose move uturn'), self.request, self.mask, 9)
        self.request['side']['pokemon'].append(deepcopy(self.request['side']['pokemon'][0]))
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            order_to_local_action(self.order('/choose switch Umbreon'), self.request, self.mask)

    def test_authoritative_disabled_move_and_forced_request_take_precedence(self):
        self.mask[0] = False
        with self.assertRaisesRegex(ValueError, 'authoritative'):
            order_to_local_action(self.order('/choose move uturn'), self.request, self.mask)
        self.mask[0] = True
        self.request['forceSwitch'] = [True]
        with self.assertRaisesRegex(ValueError, 'non-move'):
            order_to_local_action(self.order('/choose move uturn'), self.request, self.mask)


if __name__ == '__main__':
    unittest.main()
