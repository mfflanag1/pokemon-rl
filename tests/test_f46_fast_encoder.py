"""Additive exact-output and validation checks; no games or optimizer updates."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_fast_encoder.features import encode, encode_packed
from pokemon_structured_policy import features as reference
from pokemon_terminal_matchup.features import encode as old_base
from pokemon_fast_encoder.features import base_encode

spec = importlib.util.spec_from_file_location('f34_fixture', ROOT / 'tests/test_f34_features.py')
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)
fixture = fixture_module.fixture


class FastEncoderParity(unittest.TestCase):
    def assert_parity(self, player, catalog, history):
        before = copy.deepcopy((player, catalog, history))
        x, mask = reference.encode_packed(player, catalog, history)
        y, other_mask = encode_packed(player, catalog, history)
        self.assertEqual(x.dtype, y.dtype)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(x.tobytes(), y.tobytes())
        self.assertEqual(mask.dtype, other_mask.dtype)
        self.assertEqual(mask.tobytes(), other_mask.tobytes())
        self.assertEqual((player, catalog, history), before)
        tensors, _ = encode(player, catalog, history)
        original, _ = reference.encode(player, catalog, history)
        for key in original:
            self.assertEqual(tensors[key].dtype, original[key].dtype)
            self.assertEqual(tensors[key].tobytes(), original[key].tobytes())

    def assert_same_failure(self, player, catalog, history):
        outcomes = []
        for function in (reference.encode_packed, encode_packed):
            try:
                function(player, catalog, history)
            except Exception as error:
                outcomes.append((type(error), str(error)))
            else:
                self.fail('Invalid fixture was accepted')
        self.assertEqual(*outcomes)

    def test_base_typed_packing_and_no_mutation(self):
        self.assert_parity(*fixture())

    def test_type_and_tera_combinations(self):
        for types in (None, ['Electric'], ['???'], ['???', '???'], ['Fire', 'Flying', 'Grass']):
            for tera in (None, 'Water', 'Stellar'):
                for prospective in ('Electric', 'Water', 'Stellar'):
                    with self.subTest(types=types, tera=tera, prospective=prospective):
                        p, c, h = fixture()
                        p['own'][0].update(types=types, tera=tera, tera_type=prospective)
                        p['opponent'][0].update(types=types, tera=tera)
                        self.assert_parity(p, c, h)

    def test_wait_revival_replace_and_no_foe(self):
        for phase in ('wait', 'replace', 'revival'):
            for foe_present in (False, True):
                p, c, h = fixture()
                p.update(phase=phase, active_moves=[], mask=[False] * 14)
                if phase != 'wait':
                    p['mask'][9] = True
                if phase == 'revival':
                    p['own'][1].update(reviving=True, condition='0 fnt')
                if not foe_present:
                    p['opponent'] = [None] * 6
                self.assert_parity(p, c, h)

    def test_zero_power_and_recharge(self):
        p, c, h = fixture()
        c['moves']['recharge'] = {'type': '???', 'category': 'Status', 'base_power': 0}
        p['active_moves'][0].update(id='recharge', **c['moves']['recharge'])
        p['own'][0]['moves'] = ['recharge']
        p['opponent'][0]['moves'] = ['recharge']
        self.assert_parity(p, c, h)

    def test_boosts_health_status_and_chart(self):
        for boost in (-6, -2, 0, 1, 6):
            for condition in ('0 fnt', '0', '25/100 tox', '200/200', None):
                p, c, h = fixture()
                for mon in p['own']:
                    mon['condition'] = condition
                    mon['boosts'] = {name: boost for name in reference.BOOSTS}
                c['effectiveness']['Electric']['Fire'] = 0
                c['effectiveness']['Normal']['Electric'] = .5
                self.assert_parity(p, c, h)

    def test_stable_tie_move_order_and_unused_invalid_stats(self):
        p, c, h = fixture()
        p['opponent'] = [None] * 6
        p['own'][1]['moves'] = ['tackle', 'thunderbolt']
        p['own'][0]['stats']['spe'] = 99999
        p['mask'] = [False] * 14
        p['mask'][9] = True
        self.assert_parity(p, c, h)
        for arm in ('zero', 'matchup'):
            x, xm = old_base(p, c, arm)
            y, ym = base_encode(p, c, arm)
            self.assertEqual(x.tobytes(), y.tobytes())
            self.assertEqual(xm.tobytes(), ym.tobytes())

    def test_observation_and_catalog_changes_are_not_cached_across_calls(self):
        p, c, h = fixture()
        self.assert_parity(p, c, h)
        for key, value in [('condition', '1/200 par'), ('types', ['Water']), ('tera', 'Fire')]:
            p['own'][0][key] = value
            self.assert_parity(p, c, h)
        c['moves']['thunderbolt']['base_power'] = 170
        c['effectiveness']['Electric']['Fire'] = 2
        self.assert_parity(p, c, h)
        c['effectiveness']['Electric']['Fire'] = .75
        self.assert_same_failure(p, c, h)

    def test_invalid_public_records_even_when_masked(self):
        changes = [
            lambda p, c, h: p['own'][5].update(types=['Water', 'Water']),
            lambda p, c, h: p['own'][5].update(types=['Fire', 'Grass', 'Water', 'Normal']),
            lambda p, c, h: p['own'][5].update(tera='NotAType'),
            lambda p, c, h: p['opponent'][0].update(stats={'atk': 100}),
            lambda p, c, h: c['species'].pop('pikachu'),
            lambda p, c, h: c['moves']['tackle'].update(base_power=float('nan')),
            lambda p, c, h: p['active_moves'][0].update(category='Unknown'),
            lambda p, c, h: p['own'][0].pop('species'),
            lambda p, c, h: c.update(schema_version='wrong'),
        ]
        for mutate in changes:
            p, c, h = fixture()
            p.update(mask=[False] * 14, phase='wait')
            mutate(p, c, h)
            with self.subTest(mutation=changes.index(mutate)):
                self.assert_same_failure(p, c, h)

    def test_legal_action_metadata_failures(self):
        changes = [
            lambda p, c, h: p['own'][0]['stats'].pop('spe'),
            lambda p, c, h: p['own'][0]['boosts'].update(atk=.5),
            lambda p, c, h: p['own'][0]['stats'].update(atk=True),
            lambda p, c, h: p['own'][0].update(tera_type=None),
            lambda p, c, h: p['own'][1].update(active=True),
            lambda p, c, h: p['own'][0].update(active=False),
            lambda p, c, h: p['mask'].__setitem__(3, True),
            lambda p, c, h: c['effectiveness']['Electric'].update(Fire=.75),
        ]
        for mutate in changes:
            p, c, h = fixture()
            mutate(p, c, h)
            with self.subTest(mutation=changes.index(mutate)):
                self.assert_same_failure(p, c, h)

    def test_history_rejections_and_order_of_multiple_invalid_fields(self):
        changes = [
            lambda p, c, h: h.update(side='p2'),
            lambda p, c, h: h.update(private={}),
            lambda p, c, h: h['events'][0]['numeric'].__setitem__(0, 8),
            lambda p, c, h: h['events'][0]['ids'].__setitem__(0, True),
            lambda p, c, h: h['public_move_counts'][1].append(h['public_move_counts'][1][0]),
        ]
        for mutate in changes:
            p, c, h = fixture()
            mutate(p, c, h)
            self.assert_same_failure(p, c, h)
            p['own'][0]['stats']['atk'] = -1
            self.assert_same_failure(p, c, h)
            c['moves']['tackle']['base_power'] = float('nan')
            self.assert_same_failure(p, c, h)

    def test_reference_accepted_iterable_move_ids(self):
        p, c, h = fixture()
        p['own'][0]['moves'].append(list('tackle'))
        # Fifth revealed entry is validated by the prefix, outside typed slots.
        p['own'][0]['moves'] = ['thunderbolt', 'tackle', 'tackle', 'tackle', list('tackle')]
        self.assert_parity(p, c, h)

    def test_reference_dependencies_are_not_patched(self):
        import pokemon_structured_policy.actor as actor
        import pokemon_terminal_matchup.features as terminal
        self.assertIs(actor.encode_packed, reference.encode_packed)
        self.assertIs(reference.base_encode, terminal.encode)
        self.assertIsNot(reference.encode_packed, encode_packed)


if __name__ == '__main__':
    unittest.main()
