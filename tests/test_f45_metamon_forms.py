"""F45 recorded-protocol form/identity checks; no simulator or model inference."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from metamon.interface import UniversalState, UniversalAction
from metamon.tokenizer import get_tokenizer

from pokemon_metamon_forms.adapter import MetamonAdapter, OwnRosterBattle
from pokemon_metamon_runtime.adapter import MetamonAdapter as FrozenAdapter

ROOT = Path(__file__).resolve().parents[1]
# A private module instance reuses frozen test behavior with a local factory.
# Neither the original source nor a globally imported runtime module is patched.
_spec = importlib.util.spec_from_file_location('f45_frozen_boundaries', ROOT / 'tests/test_f44_metamon_runtime.py')
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)


def adapter(side='p1', observation=None, cls=MetamonAdapter):
    return cls(side=side, battle_tag='battle-gen9randombattle-f45-recorded-qualification',
        observation_space=observation or legacy.obs_space(), action_space=legacy.DefaultActionSpace(),
        reward_function=legacy.AggressiveShapedReward())


legacy.adapter = adapter


class PreservedRecordedBoundaries(legacy.RecordedNativeBoundaries):
    pass


class PreservedLifecycleAndAliases(legacy.LifecycleAndAliases):
    pass


CRAMORANT = ROOT / 'artifacts/runs/f44-metamon-screen-v1/candidate/game-022'
PALAFIN = ROOT / 'artifacts/reviews/f44-metamon-runtime/engine-boundaries-v1/forme-switch'


def cramorant_packets():
    return [row['data'] for line in (CRAMORANT / 'journal.jsonl').read_text().splitlines()
            if (row := json.loads(line))['kind'] == 'response' and 'external' in row['data']]


def own(a, base):
    return next(p for p in a.battle._current_turn.get_pokemon(a.side == 'p1')
                if p is not None and p.had_name == base)


def request_record(a, base):
    return next(p for p in a.request['side']['pokemon'] if p['ident'] == a.side + ': ' + base)


def replay_cramorant(cls=MetamonAdapter):
    a = adapter(cls=cls)
    for packet in cramorant_packets():
        a.ingest(deepcopy(packet['external']))
    mask = json.loads((CRAMORANT / 'failure.json').read_text())['last_frame']['players']['p1']['mask']
    return a, mask


class FormAndIdentity(unittest.TestCase):
    def test_exact_recorded_f44_failure_now_maps_all_actions_and_correct_tokens(self):
        old, mask = replay_cramorant(FrozenAdapter)
        with self.assertRaisesRegex(ValueError, 'switch identity'):
            old.prepare(mask)
        new, mask = replay_cramorant()
        self.assertEqual(new.request_id, 6)
        self.assertEqual(own(new, 'Cramorant').name, 'Cramorant')
        p = new.prepare(mask)
        self.assertEqual(p.native_to_local[5], 12)
        self.assertEqual({x for x in p.native_to_local if x >= 0}, set(np.flatnonzero(mask)))
        self.assertEqual(UniversalAction(5).to_BattleOrder(new.battle).message, '/choose switch cramorant')
        tokenizer = get_tokenizer('DefaultObservationSpace-v1')
        normal = tokenizer.tokenize('cramorant')[0]
        stale = tokenizer.tokenize('cramorantgorging')[0]
        self.assertNotEqual(normal, stale)
        self.assertIn(normal, p.observation['text_tokens'])
        self.assertNotIn(stale, p.observation['text_tokens'])
        self.assertEqual(new.battle.form_syncs[-1],
                         {'ident': 'p1: Cramorant', 'from': 'Cramorant-Gorging', 'to': 'Cramorant'})

    def test_recorded_uuid_survives_base_gorging_base_and_turn_deepcopies(self):
        a = adapter(); ids, names, objects = [], [], []
        for packet in cramorant_packets():
            a.ingest(deepcopy(packet['external']))
            if a.battle.own_ident_to_uuid:
                native = own(a, 'Cramorant')
                ids.append(native.unique_id); names.append(native.name); objects.append(native)
                self.assertEqual(a.battle.own_ident_to_uuid['p1: Cramorant'], native.unique_id)
        self.assertEqual(len(set(ids)), 1)
        self.assertIn('Cramorant-Gorging', names)
        self.assertEqual(names[0], 'Cramorant'); self.assertEqual(names[-1], 'Cramorant')
        self.assertIsNot(objects[0], objects[-1])

    def test_synthetic_gulping_sync_preserves_uuid_and_encodes_new_form(self):
        a, _ = replay_cramorant()
        native = own(a, 'Cramorant'); before_uuid = native.unique_id
        record = deepcopy(request_record(a, 'Cramorant')); record['details'] = 'Cramorant-Gulping, L' + str(native.lvl)
        name, _ = native.identify_from_details(record['details'], gen=9)
        entry = native._lookup_pokedex_info(name, gen=9)
        a.battle._sync_form(record, native, name, entry)
        self.assertEqual(native.unique_id, before_uuid)
        self.assertEqual(native.name, 'Cramorant-Gulping')
        tokens = legacy.obs_space().state_to_obs(UniversalState.from_Battle(a.battle))['text_tokens']
        self.assertIn(get_tokenizer('DefaultObservationSpace-v1').tokenize('cramorantgulping')[0], tokens)

    def test_recorded_palafin_hero_stats_observation_and_return_switch(self):
        before = json.loads((PALAFIN / 'before.json').read_text())
        after = json.loads((PALAFIN / 'after.json').read_text())
        a = adapter(); a.ingest(before['external'])
        native = own(a, 'Palafin'); uid = native.unique_id
        self.assertEqual(native.name, 'Palafin-Hero')
        self.assertEqual(native.base_stats['atk'], 160)
        self.assertEqual(native.base_stats['spa'], 106)
        p = a.prepare(before['frame']['players']['p1']['mask'])
        self.assertEqual(p.native_to_local[5], 9)
        self.assertIn(get_tokenizer('DefaultObservationSpace-v1').tokenize('palafinhero')[0], p.observation['text_tokens'])
        local = a.map_action(5, p.request_id)
        a.acknowledge(dict(side='p1', request_id=p.request_id, action=local, accepted=True))
        a.ingest(after['external'])
        self.assertEqual(own(a, 'Palafin').unique_id, uid)
        self.assertEqual(own(a, 'Palafin').name, 'Palafin-Hero')
        self.assertEqual(own(a, 'Palafin').base_stats['atk'], 160)
        self.assertEqual(a.battle.active_pokemon.species, 'palafinhero')

    def test_reordered_request_changes_local_slot_not_native_sorted_target(self):
        packets = cramorant_packets(); a = adapter()
        for packet in packets[:-1]: a.ingest(deepcopy(packet['external']))
        def change(q): q['side']['pokemon'][1], q['side']['pokemon'][4] = q['side']['pokemon'][4], q['side']['pokemon'][1]
        a.ingest(legacy.edit_request(packets[-1]['external'], change))
        mask = np.ones(14, bool); mask[8] = False
        p = a.prepare(mask)
        self.assertEqual(p.native_to_local[5], 9)
        self.assertEqual(own(a, 'Cramorant').unique_id, a.battle.own_ident_to_uuid['p1: Cramorant'])

    def test_foreign_duplicate_ambiguous_and_changed_base_fail_closed(self):
        def foreign(q): q['side']['pokemon'][1]['ident'] = 'p2: Cramorant'
        def duplicate(q): q['side']['pokemon'][1]['ident'] = q['side']['pokemon'][0]['ident']
        def ambiguous(q): q['side']['pokemon'][1]['details'] = q['side']['pokemon'][0]['details']
        def changed_base(q): q['side']['pokemon'][4]['details'] = 'Pikachu, L80'
        for mutation in (foreign, duplicate, ambiguous, changed_base):
            with self.subTest(mutation=mutation.__name__):
                a = adapter(); packets = cramorant_packets()
                for packet in packets[:-1]: a.ingest(deepcopy(packet['external']))
                with self.assertRaises(ValueError):
                    a.ingest(legacy.edit_request(packets[-1]['external'], mutation))
                self.assertTrue(a.failed)

    def test_request_active_identity_mismatch_fails_closed(self):
        packets = cramorant_packets(); a = adapter()
        for packet in packets[:-1]: a.ingest(deepcopy(packet['external']))
        def mutation(q):
            q['side']['pokemon'][0]['active'] = False
            q['side']['pokemon'][4]['active'] = True
        with self.assertRaisesRegex(ValueError, 'active identity'):
            a.ingest(legacy.edit_request(packets[-1]['external'], mutation))
        self.assertTrue(a.failed)

    def test_unchanged_form_transform_and_dynamic_types_preserve_legacy_observation(self):
        packet = cramorant_packets()[0]['external']
        repaired, frozen = adapter(), adapter(cls=FrozenAdapter)
        for a in (repaired, frozen):
            a.ingest(deepcopy(packet))
            native = own(a, 'Cramorant')
            opponent = next(p for p in a.battle._current_turn.get_pokemon(False) if p is not None)
            native.transform(opponent)
            native.type = ['Dark', 'Flying']
            a.battle.parse_request(deepcopy(a.request))
        self.assertIsNotNone(own(repaired, 'Cramorant').transformed_into)
        self.assertEqual(own(repaired, 'Cramorant').type, ['Dark', 'Flying'])
        left = UniversalState.from_Battle(repaired.battle)
        right = UniversalState.from_Battle(frozen.battle)
        self.assertEqual(left, right)
        expected = legacy.obs_space().state_to_obs(right)
        for key, value in legacy.obs_space().state_to_obs(left).items():
            np.testing.assert_array_equal(value, expected[key])

    def test_missing_duplicate_foreign_uuid_fail_closed_before_observation(self):
        for mode in ('missing', 'duplicate', 'foreign', 'bound_duplicate'):
            with self.subTest(mode=mode):
                a, mask = replay_cramorant()
                party = a.battle._current_turn.get_pokemon(True)
                if mode == 'missing': party[0] = None
                elif mode == 'duplicate': party[1].unique_id = party[0].unique_id
                elif mode == 'foreign': party[0].unique_id = 'foreign-uuid'
                else:
                    keys = list(a.battle.own_ident_to_uuid)
                    a.battle.own_ident_to_uuid[keys[0]] = a.battle.own_ident_to_uuid[keys[1]]
                with self.assertRaises(ValueError): a.prepare(mask)
                self.assertTrue(a.failed)
                self.assertIsNone(a.previous_state)

    def test_wrong_sorted_order_cannot_select_arbitrary_uuid(self):
        a, mask = replay_cramorant()
        with self.assertRaisesRegex(ValueError, 'sorted UUID'):
            a.battle.local_switch_action(5, SimpleNamespace(message='/choose switch jirachi'),
                                        a.request, np.asarray(mask, bool))

    def test_form_sync_does_not_reveal_or_reset_dynamic_ability_item_or_tera(self):
        a, _ = replay_cramorant(); native = own(a, 'Cramorant')
        native.name = 'Cramorant-Gorging'
        native.active_ability = 'mummy'; native.had_ability = 'gulp missile'
        native.active_item = 'leftovers'; native.had_item = 'oranberry'; native.tera_type = 'Fire'
        saved = {k: deepcopy(getattr(native, k)) for k in ('unique_id', 'had_name', 'had_type',
            'active_ability', 'had_ability', 'active_item', 'had_item', 'tera_type',
            'current_hp', 'max_hp', 'moves', 'had_moves', 'effects')}
        saved_boosts = native.boosts.to_dict()
        record = request_record(a, 'Cramorant')
        a.battle._sync_form(record, native, 'Cramorant', native._lookup_pokedex_info('Cramorant', 9))
        for key, value in saved.items(): self.assertEqual(getattr(native, key), value, key)
        self.assertEqual(native.boosts.to_dict(), saved_boosts)

    def test_unchanged_form_preserves_dynamic_type_and_transform_state(self):
        a, _ = replay_cramorant(); native = own(a, 'Cramorant')
        native.type = ['Fire']; native.transformed_into = own(a, 'Jirachi')
        native.transformed_this_turn = True
        saved = dict(native.__dict__)
        a.battle._sync_form(request_record(a, 'Cramorant'), native, 'Cramorant',
                           native._lookup_pokedex_info('Cramorant', 9))
        self.assertEqual(native.__dict__, saved)

    def test_transform_with_form_mismatch_fails_closed(self):
        a, _ = replay_cramorant(); native = own(a, 'Cramorant')
        native.name = 'Cramorant-Gorging'; native.transform(own(a, 'Jirachi'))
        with self.assertRaisesRegex(ValueError, 'transformed'):
            a.battle._sync_form(request_record(a, 'Cramorant'), native, 'Cramorant',
                               native._lookup_pokedex_info('Cramorant', 9))

    def test_dynamic_type_plus_form_mismatch_fails_closed_without_tera_evidence(self):
        a, _ = replay_cramorant(); native = own(a, 'Cramorant')
        native.name = 'Cramorant-Gorging'; native.type = ['Fire']
        with self.assertRaisesRegex(ValueError, 'dynamic type'):
            a.battle._sync_form(request_record(a, 'Cramorant'), native, 'Cramorant',
                               native._lookup_pokedex_info('Cramorant', 9))

    def test_authoritative_tera_survives_form_reversion_and_requires_consistency(self):
        a, _ = replay_cramorant(); native = own(a, 'Cramorant')
        record = deepcopy(request_record(a, 'Cramorant'))
        record.update(terastallized='Fire', teraType='Fire')
        native.name = 'Cramorant-Gorging'; native.type = ['Fire']; native.tera_type = 'Fire'
        a.battle._sync_form(record, native, 'Cramorant', native._lookup_pokedex_info('Cramorant', 9))
        self.assertEqual(native.type, ['Fire']); self.assertEqual(native.tera_type, 'Fire')
        native.name = 'Cramorant-Gorging'; native.tera_type = 'Water'
        with self.assertRaisesRegex(ValueError, 'Tera identity'):
            a.battle._sync_form(record, native, 'Cramorant', native._lookup_pokedex_info('Cramorant', 9))


if __name__ == '__main__': unittest.main()
