"""F44 recorded and synthetic native-boundary checks, without policy inference.

These tests do not play games or establish authoritative engine acceptance.
F43 files and the upstream parser are read-only references, never patched.
"""
from copy import deepcopy
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from metamon.env.metamon_battle import MetamonBackendBattle
from metamon.interface import (AggressiveShapedReward, DefaultActionSpace,
    OpponentMoveObservationSpace, TokenizedObservationSpace, UniversalAction, UniversalState)
from metamon.tokenizer import UNKNOWN_TOKEN, get_tokenizer
from poke_env.environment import Pokemon
from poke_env.player import Player

from pokemon_metamon_runtime.adapter import MetamonAdapter, order_to_local_action

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'artifacts/reviews/f41-teacher-revival-preparation/teacher-boundary-v2/worker-rpc.jsonl'
OTHER_SEAT = ROOT / 'artifacts/reviews/f34-policy-reset/external-integration/timing-smoke-001/transcript.jsonl'
TAG = 'battle-gen9randombattle-f44-recorded-qualification'


def packets():
    return {i: row['response'] for i, line in enumerate(FIXTURE.read_text().splitlines())
            if 'external' in (row := json.loads(line)).get('response', {})}


def obs_space():
    return TokenizedObservationSpace(OpponentMoveObservationSpace(),
                                    get_tokenizer('DefaultObservationSpace-v1'))


def adapter(side='p1', observation=None):
    return MetamonAdapter(side=side, battle_tag=TAG,
        observation_space=observation or obs_space(), action_space=DefaultActionSpace(),
        reward_function=AggressiveShapedReward())


def through(target, rows, last):
    for index, packet in rows.items():
        if index <= last:
            target.ingest(deepcopy(packet['external']))
    return rows[last]['frame']['players'][target.side]['mask']


def edit_request(external, change):
    external = deepcopy(external)
    for index, line in enumerate(external['protocol']):
        if line.startswith('|request|'):
            request = json.loads(line[9:])
            change(request)
            external['protocol'][index] = '|request|' + json.dumps(request)
    return external


def native_through(rows, last):
    battle = MetamonBackendBattle(battle_tag=TAG, username='Full p1',
        logger=logging.getLogger('f44.native-reference'), save_replays=False, gen=9)
    for index, packet in rows.items():
        if index > last:
            break
        for line in packet['external']['protocol']:
            pieces = line.split('|')
            battle.parse_message(pieces)
            if line.startswith('|request|'):
                request = json.loads(line[9:])
                if request is not None:
                    battle.parse_request(request)
            if len(pieces) > 1 and pieces[1] == 'turn':
                battle._mm_battle.turnlist = battle._mm_battle.turnlist[-2:]
    return battle


def special_request(initial, move, tera=False):
    def change(request):
        active = request['active'][0]
        active['moves'] = [dict(id=move, move=move.title(), pp=1, maxpp=1, disabled=False)]
        active['trapped'] = True
        if not tera:
            active.pop('canTerastallize', None)
    return edit_request(initial, change)


class RecordedNativeBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = packets()

    def prepared(self, index=1):
        a = adapter()
        mask = through(a, self.rows, index)
        return a, a.prepare(mask)

    def test_revival_exposes_every_target_and_native_index_selects_each(self):
        # The three requests are independently parsed; no policy is sampled.
        for native_index, expected_local in [(4, 12), (5, 10), (6, 11)]:
            with self.subTest(native_index=native_index):
                a, p = self.prepared(20)
                self.assertEqual(p.native_to_local, (-1, -1, -1, -1, 12, 10, 11, -1, -1, -1, -1, -1, -1))
                self.assertEqual(sorted(x.action_idx for x in UniversalAction.definitely_valid_actions(p.state, a.battle)), [4, 5, 6])
                self.assertEqual(a.map_action(native_index, p.request_id), expected_local)
                self.assertEqual(a.battle.active_pokemon.species, 'rabsca')
                self.assertEqual(a.battle.revival_requests, 1)
                self.assertEqual([x['local_action'] for x in a.battle.last_revival_targets], [10, 11, 12])

    def test_revival_preserves_native_state_observation_and_existing_objects(self):
        a = adapter()
        through(a, self.rows, 19)
        own_before = {p.unique_id: p for p in a.battle._current_turn.get_pokemon(True) if p is not None}
        a.ingest(deepcopy(self.rows[20]['external']))
        raw = native_through(self.rows, 20)
        actual_state = UniversalState.from_Battle(a.battle)
        expected_state = UniversalState.from_Battle(raw)
        self.assertEqual(actual_state, expected_state)
        self.assertEqual(raw.available_switches, [])
        self.assertEqual({p.species for p in a.battle.available_switches}, {'noivern', 'stantler', 'volcarona'})
        for p in a.battle._available_switches:
            self.assertIs(p, own_before[p.unique_id])
        x, y = obs_space(), obs_space()
        x.reset(); y.reset()
        expected_observation = y.state_to_obs(expected_state)
        for key, value in x.state_to_obs(actual_state).items():
            np.testing.assert_array_equal(value, expected_observation[key])

    def test_reordered_revival_request_preserves_native_target_identity(self):
        a = adapter()
        through(a, self.rows, 19)
        def reorder(request):
            party = request['side']['pokemon']
            party[2], party[4] = party[4], party[2]
        a.ingest(edit_request(self.rows[20]['external'], reorder))
        p = a.prepare(self.rows[20]['frame']['players']['p1']['mask'])
        self.assertEqual(p.native_to_local[4:7], (10, 12, 11))

    def test_revival_rejects_authoritative_mask_disagreement(self):
        a = adapter(); through(a, self.rows, 20)
        mask = np.zeros(14, bool); mask[[10, 11]] = True
        with self.assertRaises(ValueError):
            a.prepare(mask)
        self.assertTrue(a.failed)

    def test_revival_rejects_foreign_duplicate_or_stale_target(self):
        def foreign(q): q['side']['pokemon'][2]['ident'] = 'p2: Noivern'
        def duplicate(q): q['side']['pokemon'][4] = deepcopy(q['side']['pokemon'][2])
        def stale(q): q['side']['pokemon'][1]['condition'] = '0 fnt'
        for mutation in (foreign, duplicate, stale):
            with self.subTest(mutation=mutation.__name__):
                a = adapter(); through(a, self.rows, 19)
                with self.assertRaises(ValueError):
                    a.ingest(edit_request(self.rows[20]['external'], mutation))
                self.assertTrue(a.failed)

    def test_revival_requires_active_reviver_and_forced_boundary(self):
        def inactive(q): q['side']['pokemon'][0]['active'] = False
        def no_force(q): q.pop('forceSwitch')
        def extra_user(q): q['side']['pokemon'][1]['reviving'] = True
        for mutation in (inactive, no_force, extra_user):
            with self.subTest(mutation=mutation.__name__):
                a = adapter(); through(a, self.rows, 19)
                with self.assertRaises(ValueError):
                    a.ingest(edit_request(self.rows[20]['external'], mutation))

    def test_normal_observation_and_action_mapping_match_native(self):
        a, p = self.prepared()
        native = UniversalState.from_Battle(native_through(self.rows, 1))
        self.assertEqual(p.state, native)
        space = obs_space(); space.reset()
        for key, value in space.state_to_obs(native).items():
            np.testing.assert_array_equal(p.observation[key], value)
        self.assertEqual(p.native_to_local, (2, 1, 0, 3, 9, 11, 10, 13, 12, 6, 5, 4, 7))
        self.assertEqual(a.battle.revival_requests, 0)

    def test_disabled_and_normal_forced_switch_preserve_authoritative_choices(self):
        for index in (2, 4):
            a, p = self.prepared(index)
            self.assertEqual({x for x in p.native_to_local if x >= 0},
                             set(np.flatnonzero(self.rows[index]['frame']['players']['p1']['mask'])))
            self.assertEqual(p.state.forced_switch, index == 4)
            self.assertFalse(a.battle.reviving)
            self.assertEqual(a.battle.revival_requests, 0)

    def test_private_unknown_opponent_and_format_condition_remain_visible(self):
        a, p = self.prepared()
        self.assertEqual(len(a.battle.opponent_team), 1)
        self.assertEqual(p.state.opponent_active_pokemon.moves, [])
        self.assertEqual(p.state.opponent_active_pokemon.item, 'unknownitem')
        self.assertEqual(p.state.opponent_active_pokemon.ability, 'unknownability')
        self.assertEqual(p.state.opponent_teampreview, [])
        self.assertEqual(p.state.agent_format, 'gen9randombattle')
        self.assertEqual(p.observation['text_tokens'][0], UNKNOWN_TOKEN)
        other = adapter('p2')
        other.ingest(json.loads(OTHER_SEAT.read_text().splitlines()[0])['external'])
        self.assertEqual(UniversalState.from_Battle(other.battle).opponent_active_pokemon.name, 'dragonite')
        self.assertEqual(len(other.battle.opponent_team), 1)

    def test_foreign_extra_private_and_unsplit_envelopes_fail_before_mutation(self):
        initial = self.rows[1]['external']
        for external in [dict(initial, opponent_private={}), dict(initial, side='p2'),
                         dict(initial, protocol=['|request|{"side":{"id":"p2"}}']),
                         dict(initial, protocol=['|split|p1']),
                         dict(initial, protocol=['|turn|1\n|request|null'])]:
            with self.subTest(external=external):
                a = adapter()
                with self.assertRaises(ValueError): a.ingest(external)
                self.assertEqual(a.protocol_lines, 0)


class LifecycleAndAliases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rows = packets()

    def test_prepared_unselected_and_outstanding_block_packet_advance(self):
        a = adapter(); mask = through(a, self.rows, 1); p = a.prepare(mask)
        before = (a.request_count, a.protocol_lines, a.protocol_sha256.hexdigest(), deepcopy(a.previous_state))
        with self.assertRaises(RuntimeError): a.ingest(self.rows[2]['external'])
        self.assertEqual((a.request_count, a.protocol_lines, a.protocol_sha256.hexdigest(), a.previous_state), before)
        local = a.map_action(2, p.request_id)
        with self.assertRaises(RuntimeError): a.ingest(self.rows[2]['external'])
        a.acknowledge(dict(side='p1', request_id=1, action=local, accepted=True))
        a.ingest(self.rows[2]['external'])
        self.assertEqual(a.request_id, 2)

    def test_rejected_and_mismatched_ack_stop_without_retry(self):
        for wrong in (False, True):
            a = adapter(); mask = through(a, self.rows, 1); p = a.prepare(mask)
            local = a.map_action(2, p.request_id)
            with self.assertRaises((ValueError, RuntimeError)):
                a.acknowledge(dict(side='p1', request_id=1, action=local + int(wrong), accepted=wrong))
            self.assertTrue(a.failed)
            with self.assertRaises(RuntimeError): a.prepare(mask)

    def test_cursor_duplicate_null_and_recorded_wait_do_not_make_decisions(self):
        a = adapter(); through(a, self.rows, 1)
        with self.assertRaises(ValueError): a.ingest(self.rows[1]['external'])
        with self.assertRaises(ValueError): a.ingest(dict(self.rows[1]['external'], request_id=2, protocol=[]))
        a.ingest(dict(self.rows[1]['external'], request_id=2, pending=False, protocol=['|request|null']))
        self.assertIsNone(a.prepare([False] * 14))
        self.assertIsNone(a.previous_state)
        wait = adapter(); mask = through(wait, self.rows, 8)
        before = deepcopy(wait.observation_space.base_obs_space.__dict__)
        self.assertIsNone(wait.prepare(mask))
        self.assertEqual(wait.observation_space.base_obs_space.__dict__, before)
        self.assertEqual(wait.prepared_request_ids, set())

    def test_fresh_adapter_resets_observation_history_only_not_claimed_model_cache(self):
        used = adapter(); p = used.prepare(through(used, self.rows, 1))
        used.observation_space.base_obs_space.revealed_opponents.add('priorbattlemarker')
        fresh = adapter(observation=used.observation_space)
        q = fresh.prepare(through(fresh, self.rows, 1))
        for key in p.observation: np.testing.assert_array_equal(q.observation[key], p.observation[key])
        self.assertNotIn('priorbattlemarker', fresh.observation_space.base_obs_space.revealed_opponents)
        self.assertIn('priorbattlemarker', used.observation_space.base_obs_space.revealed_opponents)

    def test_native_struggle_aliases_preserve_all_policy_indices(self):
        for tera in (False, True):
            with self.subTest(tera=tera):
                a = adapter(); a.ingest(special_request(self.rows[1]['external'], 'struggle', tera))
                mask = np.zeros(14, bool); mask[0] = True; mask[4] = tera
                p = a.prepare(mask)
                self.assertEqual(p.native_to_local[:4], (0, 0, 0, 0))
                self.assertEqual(p.native_to_local[4:9], (-1,) * 5)
                self.assertEqual(p.native_to_local[9:], (4,) * 4 if tera else (-1,) * 4)

    def test_native_recharge_numeric_order_preserves_aliases_without_heuristic(self):
        a = adapter(); a.ingest(special_request(self.rows[1]['external'], 'recharge'))
        mask = np.zeros(14, bool); mask[0] = True
        p = a.prepare(mask)
        self.assertEqual(p.native_to_local, (0,) * 9 + (-1,) * 4)
        for native in range(9):
            order = UniversalAction(native).to_BattleOrder(a.battle)
            self.assertEqual(order.message, '/choose move 1')
            self.assertEqual(order_to_local_action(order, p.request, mask, native), 0)

    def test_recharge_requires_exact_singleton_request_and_ordinary_mask(self):
        request = {'active': [{'moves': [{'id': 'recharge'}]}]}
        order = SimpleNamespace(message='/choose move 1')
        for extra in ('tera', 'switch', 'second_move', 'ordinary_move'):
            with self.subTest(extra=extra):
                q = deepcopy(request); mask = np.zeros(14, bool); mask[0] = True
                if extra == 'tera': q['active'][0]['canTerastallize'] = 'Normal'
                if extra == 'switch': mask[9] = True
                if extra == 'second_move': q['active'][0]['moves'].append({'id': 'tackle'})
                if extra == 'ordinary_move': q['active'][0]['moves'][0]['id'] = 'tackle'
                with self.assertRaises(ValueError): order_to_local_action(order, q, mask, 0)
        a = adapter()
        a.ingest(special_request(self.rows[1]['external'], 'recharge', tera=True))
        mask = np.zeros(14, bool); mask[[0, 4]] = True
        with self.assertRaises(ValueError): a.prepare(mask)
        self.assertTrue(a.failed)

    def test_forme_switch_order_uses_current_request_species_and_rejects_guess(self):
        # Real native order encoding, synthetic request: this is not a live switch proof.
        order = Player.create_order(Pokemon(gen=9, species='palafinhero'))
        request = {'side': {'pokemon': [{'ident': 'p1: Dolphin', 'details': 'Palafin-Hero, L80'}]}}
        mask = np.zeros(14, bool); mask[8] = True
        self.assertEqual(order_to_local_action(order, request, mask, 4), 8)
        base_order = Player.create_order(Pokemon(gen=9, species='palafin'))
        with self.assertRaises(ValueError): order_to_local_action(base_order, request, mask, 4)
        request['side']['pokemon'].append(deepcopy(request['side']['pokemon'][0])); mask[9] = True
        with self.assertRaises(ValueError): order_to_local_action(order, request, mask, 4)


if __name__ == '__main__': unittest.main()
