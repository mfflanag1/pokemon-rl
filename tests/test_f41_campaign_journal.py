"""F41 raw response join rejects tampering before accepted demonstrations load."""
from copy import deepcopy
import unittest
from pokemon_teacher_revival import TEACHER_POLICY, RESPONSE_JOURNAL
from pokemon_teacher_revival.data import json_hash, validate_response_journal
from pokemon_teacher_revival.demonstrations import schedule
from pokemon_teacher_revival.common import read


def fixture(kind='revival-max-own-maxhp'):
    mask = [False] * 14
    mask[10] = True
    response = {'action': 10, 'request_id': 4, 'teacher_policy': TEACHER_POLICY,
                'selection': {'kind': kind}}
    frames = [{'frame': {'players': {'p2': {'request_id': 4, 'mask': mask}}},
               'external': {'side': 'p2', 'request_id': 4}}]
    counts = dict(forced_request=0, native_legal_root=0, revival_max_own_maxhp=1, waiting=0, errors=0)
    record = {'external_side': 'p2', 'teacher_policy': TEACHER_POLICY,
              'teacher_response_journal': RESPONSE_JOURNAL,
              'teacher_policy_counts': counts, 'steps': [{'external': response}]}
    journal = [{'schema_version': 'f41-teacher-response-v1', 'step_index': 0,
                'request_id': 4, 'legal_mask': mask, 'external_input_sha256': json_hash(frames[0]['external']),
                'status': 'response', 'raw_response': response}]
    return record, frames, journal


class JournalAdmission(unittest.TestCase):
    def test_complete_revival_join_passes(self):
        r, f, j = fixture()
        self.assertEqual(validate_response_journal(r, f, j)['revival_max_own_maxhp'], 1)

    def test_response_tampering_or_missing_row_fails(self):
        for field, value in [('step_index', 1), ('request_id', 9), ('status', 'error'),
                             ('external_input_sha256', 'b' * 64), ('raw_response', {'action': 9})]:
            r, f, j = fixture(); j = deepcopy(j); j[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_response_journal(r, f, j)
        r, f, j = fixture()
        with self.assertRaises(ValueError): validate_response_journal(r, f, [])

    def test_wrong_policy_or_selection_tag_fails_even_when_joined(self):
        for field, value in [('teacher_policy', 'old-teacher'), ('selection', {'kind': 'fallback'})]:
            r, f, j = fixture(); r['steps'][0]['external'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_response_journal(r, f, j)

    def test_count_tampering_fails(self):
        r, f, j = fixture(); r['teacher_policy_counts']['revival_max_own_maxhp'] = 0
        with self.assertRaises(ValueError): validate_response_journal(r, f, j)

    def test_waiting_on_actionable_request_fails(self):
        r, f, j = fixture(); r['steps'][0]['external'] = j[0]['raw_response'] = {'waiting': True}
        with self.assertRaises(ValueError): validate_response_journal(r, f, j)

    def test_complete_fixed_teacher_inventory_and_roles(self):
        plan = read('contracts/teacher-revival-v1/plan.json')
        rows = schedule(plan)
        self.assertEqual(len(rows), 480)
        self.assertEqual(sum(r['role'] == 'train' for r in rows), 384)
        self.assertEqual(sum(r['role'] == 'probe' for r in rows), 96)
        self.assertEqual(len({r['game_id'] for r in rows}), 480)
        self.assertTrue(all(r['split'] == ('train' if r['role'] == 'train' else 'development') for r in rows))


if __name__ == '__main__': unittest.main()
