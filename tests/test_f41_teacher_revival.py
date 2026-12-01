"""F41 deterministic own-request heuristic, cache and ordinary-path isolation."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_teacher_revival.selection import select_revival_action, update_known_max_hp
from pokemon_teacher_revival.teacher import RevivalFoulPlayAdapter
from pokemon_teacher_legality.teacher import LegalFoulPlayAdapter
from pokemon_teacher_revival import TEACHER_POLICY


def mask(*actions):
    return [i in actions for i in range(14)]


def request():
    return {'rqid': 7, 'forceSwitch': [True], 'side': {'id': 'p1', 'pokemon': [
        {'ident': 'p1: Rabsca', 'active': True, 'reviving': True, 'condition': '8/200'},
        {'ident': 'p1: Stantler', 'active': False, 'reviving': False, 'condition': '0 fnt'},
        {'ident': 'p1: Noivern', 'active': False, 'reviving': False, 'condition': '0 fnt'}]}}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.request = request()
        self.known = {'p1: Rabsca': 200, 'p1: Stantler': 278, 'p1: Noivern': 274}

    def test_max_observed_hp_and_deterministic_repeat(self):
        selected = select_revival_action(self.request, mask(9, 10), self.known)
        self.assertEqual(selected['action'], 9)
        self.assertEqual(selected, select_revival_action(deepcopy(self.request), mask(9, 10), dict(self.known)))
        self.assertFalse(selected['audit']['native_search_invoked'])
        self.assertEqual(selected['audit']['selection_rng_draws'], 0)

    def test_tie_breaks_numeric_slot(self):
        self.known['p1: Noivern'] = 278
        self.assertEqual(select_revival_action(self.request, mask(9, 10), self.known)['slot'], 2)

    def test_singleton_uses_same_explicit_revival_policy(self):
        self.assertEqual(select_revival_action(self.request, mask(10), self.known)['action'], 10)

    def test_mask_excludes_higher_hp_target(self):
        self.assertEqual(select_revival_action(self.request, mask(10), self.known)['action'], 10)

    def test_missing_hp_fails_without_guessing(self):
        del self.known['p1: Noivern']
        with self.assertRaisesRegex(ValueError, 'exact observed'):
            select_revival_action(self.request, mask(9, 10), self.known)

    def test_fainted_request_preserves_prior_maxhp_and_no_new_value(self):
        self.assertEqual(update_known_max_hp(self.request, self.known), self.known)
        fresh = update_known_max_hp(self.request, {})
        self.assertEqual(fresh, {'p1: Rabsca': 200})

    def test_current_own_request_updates_maxhp(self):
        self.request['side']['pokemon'][1]['condition'] = '139/280 par'
        self.assertEqual(update_known_max_hp(self.request, self.known)['p1: Stantler'], 280)
        self.assertEqual(self.known['p1: Stantler'], 278)

    def test_numeric_slot_reorder_retains_identity_hp(self):
        rows = self.request['side']['pokemon']
        rows[1], rows[2] = rows[2], rows[1]
        self.assertEqual(select_revival_action(self.request, mask(9, 10), self.known)['action'], 10)

    def test_nonrevival_request_has_no_heuristic(self):
        self.request['side']['pokemon'][0]['reviving'] = False
        self.assertIsNone(select_revival_action(self.request, mask(9, 10), self.known))

    def test_malformed_revival_flag_is_error(self):
        self.request['side']['pokemon'][0]['reviving'] = 'true'
        with self.assertRaisesRegex(ValueError, 'boolean'):
            select_revival_action(self.request, mask(9), self.known)

    def test_inactive_reviver_is_error(self):
        self.request['side']['pokemon'][0]['active'] = False
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            select_revival_action(self.request, mask(9), self.known)

    def test_nonforced_revival_is_error(self):
        self.request['forceSwitch'] = [False]
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            select_revival_action(self.request, mask(9), self.known)

    def test_move_in_revival_mask_is_error(self):
        with self.assertRaisesRegex(ValueError, 'target slots'):
            select_revival_action(self.request, mask(0, 9), self.known)

    def test_alive_target_is_error(self):
        self.request['side']['pokemon'][1]['condition'] = '139/278'
        with self.assertRaisesRegex(ValueError, 'fainted'):
            select_revival_action(self.request, mask(9), self.known)

    def test_duplicate_ident_cache_is_error(self):
        self.request['side']['pokemon'][2]['ident'] = 'p1: Stantler'
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            update_known_max_hp(self.request, self.known)

    def test_malformed_hp_fails_without_cache_mutation(self):
        self.request['side']['pokemon'][0]['condition'] = '201/200'
        before = dict(self.known)
        with self.assertRaisesRegex(ValueError, 'bounds'):
            update_known_max_hp(self.request, self.known)
        self.assertEqual(before, self.known)

    def test_boolean_maxhp_is_rejected(self):
        self.known['p1: Stantler'] = True
        with self.assertRaisesRegex(ValueError, 'exact observed'):
            select_revival_action(self.request, mask(9), self.known)


class AdapterTests(unittest.TestCase):
    def adapter(self, req):
        adapter = RevivalFoulPlayAdapter.__new__(RevivalFoulPlayAdapter)
        adapter.battle = NS(started=True, wait=False, rqid=7, request_json=req,
            user=NS(last_selected_move=('rabsca', 'revivalblessing', 3)), opponent=NS(reserve=[], active=None))
        adapter.pending, adapter.request_count, adapter.last_decided_request = True, 7, -1
        adapter.search_time_ms = 100
        adapter.known_own_max_hp = {'p1: Rabsca': 200, 'p1: Stantler': 278, 'p1: Noivern': 274}
        adapter.set_request_legality(mask(9, 10), 7)
        return adapter

    def test_revival_never_calls_ordinary_search_path_and_keeps_move(self):
        adapter = self.adapter(request())
        previous = deepcopy(adapter.battle.user.last_selected_move)
        with patch.object(LegalFoulPlayAdapter, 'choose', side_effect=AssertionError('Native ordinary path forbidden')):
            response = adapter.choose()
        self.assertEqual(response['action'], 9)
        self.assertEqual(response['selection']['kind'], 'revival-max-own-maxhp')
        self.assertEqual(response['teacher_policy'], TEACHER_POLICY)
        self.assertEqual(adapter.battle.user.last_selected_move, previous)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            adapter.choose()

    def test_nonrevival_uses_original_path_without_altering_choice(self):
        req = request(); req['side']['pokemon'][0]['reviving'] = False
        adapter = self.adapter(req)
        expected = {'action': 10, 'teacher_policy': 'old', 'selection': {'kind': 'native-legal-root'}}
        with patch.object(LegalFoulPlayAdapter, 'choose', return_value=deepcopy(expected)) as original:
            response = adapter.choose()
        original.assert_called_once()
        expected['teacher_policy'] = TEACHER_POLICY
        self.assertEqual(response, expected)

    def test_ordinary_search_failure_propagates_without_heuristic(self):
        req = request(); req['side']['pokemon'][0]['reviving'] = False
        with patch.object(LegalFoulPlayAdapter, 'choose', side_effect=ValueError('zero legal roots')) as original:
            with self.assertRaisesRegex(ValueError, 'zero legal roots'):
                self.adapter(req).choose()
        original.assert_called_once()

    def test_stale_mask_rejected_before_any_selection(self):
        adapter = self.adapter(request()); adapter.legal_request_id = 6
        with self.assertRaisesRegex(ValueError, 'stale'):
            adapter.choose()

    def test_ingest_cache_commit_only_after_valid_parent_ingestion(self):
        adapter = self.adapter(request()); adapter.side = 'p1'
        envelope = {'schema_version': 'f34-external-player-v1', 'side': 'p1', 'request_id': 8,
                    'pending': True, 'protocol': ['|request|' + json.dumps(request())]}
        previous = dict(adapter.known_own_max_hp)
        with patch.object(LegalFoulPlayAdapter, 'ingest', side_effect=ValueError('bad protocol')):
            with self.assertRaisesRegex(ValueError, 'bad protocol'):
                adapter.ingest(envelope)
        self.assertEqual(adapter.known_own_max_hp, previous)


if __name__ == '__main__':
    unittest.main()
