"""Journal/acknowledgment/label joins fail on copied-evidence corruption."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_teacher_revival import TEACHER_POLICY
from pokemon_teacher_revival.qualification import validate_teacher_game, validate_teacher_journals, json_hash
from pokemon_teacher_revival.selection import select_revival_action


def mask(*actions):
    return [i in actions for i in range(14)]


def write(path, value):
    Path(path).write_text(json.dumps(value))


def fixture(folder):
    folder.mkdir()
    roster = [{'ident': 'p1: Rabsca', 'condition': '200/200', 'active': True, 'reviving': False},
              {'ident': 'p1: Stantler', 'condition': '278/278', 'active': False, 'reviving': False},
              {'ident': 'p1: Noivern', 'condition': '274/274', 'active': False, 'reviving': False}]
    first = {'rqid': 1, 'side': {'id': 'p1', 'pokemon': roster}}
    revival = deepcopy(first); revival['rqid'] = 2; revival['forceSwitch'] = [True]
    revival['side']['pokemon'][0]['reviving'] = True
    for row in revival['side']['pokemon'][1:]: row['condition'] = '0 fnt'
    audit = select_revival_action(revival, mask(9, 10), {'p1: Stantler': 278, 'p1: Noivern': 274})['audit']
    forced = {'schema_version': 'f37-forced-request-v1', 'action': 0, 'legal_action_count': 1,
              'native_search_invoked': False, 'selection_rng_draws': 0,
              'reason': 'Exactly one authoritative legal action.'}
    raw = []
    for index, req in enumerate((first, revival)):
        legal = mask(0) if index == 0 else mask(9, 10)
        action = 0 if index == 0 else 9
        kind = 'forced-request' if index == 0 else 'revival-max-own-maxhp'
        choice = {'action': action, 'request_id': index + 1, 'teacher_policy': TEACHER_POLICY,
                  'search_time_ms': 100, 'sampled_worlds': 0, 'per_world_ms': 0, 'configured_search_total_ms': 0,
                  'decision': 'surf' if index == 0 else 'revival slot 2',
                  'command': '/choose move surf' if index == 0 else '/switch 2',
                  'selection': {'kind': kind, 'legal_mask': legal, 'request_id': index + 1,
                                'search_calls': 0, 'audit': forced if index == 0 else audit}}
        frame = {'players': {'p1': {'mask': legal, 'request_id': index + 1},
                             'p2': {'mask': mask(), 'request_id': index + 1}}}
        envelope = {'protocol': ['|request|' + json.dumps(req)], 'side': 'p1', 'request_id': index + 1,
                    'pending': True, 'schema_version': 'f34-external-player-v1'}
        submission = {'side': 'p1', 'action': action, 'request_id': index + 1, 'accepted': True}
        step = {'index': index, 'external': choice, 'actions': {'p1': action}, 'request_ids': {'p1': index + 1},
                'submitted': [submission], 'teacher_feedback': {'acknowledged': True, 'request_id': index + 1, 'accepted': True}}
        row = {'schema_version': 'f41-teacher-response-v1', 'status': 'response', 'step_index': index,
               'request_id': index + 1, 'legal_mask': legal, 'external_input_sha256': json_hash(envelope),
               'raw_response': choice}
        raw.append(({'frame': frame, 'external': envelope}, step, row))
    transcript = [row[0] for row in raw] + [{'frame': {'submitted': raw[-1][1]['submitted']}}]
    transcript[1]['frame']['submitted'] = raw[0][1]['submitted']
    record = {'status': 'completed', 'teacher_policy': TEACHER_POLICY, 'teacher_response_journal': 'teacher-responses.jsonl',
              'external_side': 'p1', 'steps': [row[1] for row in raw], 'capture_demonstrations': True,
              'accepted_labels': 2, 'teacher_policy_counts': {'forced_request': 1, 'native_legal_root': 0,
                 'revival_max_own_maxhp': 1, 'waiting': 0, 'errors': 0}}
    labels = {'schema_version': 'f41-teacher-labels-v1', 'teacher_policy': TEACHER_POLICY,
              'labels': [{'row': i, 'step_index': i, 'submission_index': 0, 'action': step['external']['action'],
                          'request_id': i + 1, 'teacher_policy': TEACHER_POLICY,
                          'teacher_selection_kind': step['external']['selection']['kind']} for i, (_, step, _) in enumerate(raw)]}
    write(folder / 'result.json', record); write(folder / 'labels.json', labels)
    (folder / 'transcript.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in transcript))
    (folder / 'teacher-responses.jsonl').write_text(''.join(json.dumps(row[2]) + '\n' for row in raw))
    return deepcopy(record), deepcopy(labels), deepcopy(transcript), deepcopy([row[2] for row in raw])


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.folder = self.root / 'game'
        self.record, self.labels, self.transcript, self.journal = fixture(self.folder)

    def flush(self):
        write(self.folder / 'result.json', self.record); write(self.folder / 'labels.json', self.labels)
        (self.folder / 'transcript.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in self.transcript))
        (self.folder / 'teacher-responses.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in self.journal))

    def test_valid_revival_and_forced_response_joins(self):
        result = validate_teacher_game(self.folder)
        self.assertEqual((result['responses'], result['forced_request'], result['revival_max_own_maxhp']), (2, 1, 1))

    def test_changed_max_hp_audit_fails(self):
        for response in [self.journal[1]['raw_response'], self.record['steps'][1]['external']]:
            response['selection']['audit']['candidates'][0]['observed_own_max_hp'] = 300
        self.flush()
        with self.assertRaisesRegex(ValueError, 'Revival choice audit'):
            validate_teacher_game(self.folder)

    def test_fake_native_kind_on_revival_fails(self):
        for response in [self.journal[1]['raw_response'], self.record['steps'][1]['external']]:
            response['selection']['kind'] = 'native-legal-root'
        self.flush()
        with self.assertRaisesRegex(ValueError, 'selection identity'):
            validate_teacher_game(self.folder)

    def test_unacknowledged_label_fails(self):
        self.record['steps'][1]['teacher_feedback']['accepted'] = False; self.flush()
        with self.assertRaisesRegex(ValueError, 'acknowledgement'):
            validate_teacher_game(self.folder)

    def test_raw_journal_response_mismatch_fails(self):
        self.journal[1]['raw_response']['command'] = '/switch 3'; self.flush()
        with self.assertRaisesRegex(ValueError, 'journal/frame/step'):
            validate_teacher_game(self.folder)

    def test_missing_label_fails(self):
        self.labels['labels'].pop(); self.flush()
        with self.assertRaisesRegex(ValueError, 'accepted-label linkage'):
            validate_teacher_game(self.folder)

    def test_label_policy_kind_mismatch_fails(self):
        self.labels['labels'][1]['teacher_selection_kind'] = 'forced-request'; self.flush()
        with self.assertRaisesRegex(ValueError, 'policy/selection'):
            validate_teacher_game(self.folder)

    def test_changed_policy_counts_fail(self):
        self.record['teacher_policy_counts']['revival_max_own_maxhp'] = 0; self.flush()
        with self.assertRaisesRegex(ValueError, 'counters'):
            validate_teacher_game(self.folder)

    def test_missing_protocol_request_cannot_forge_current_id(self):
        self.transcript[1]['external']['protocol'] = []
        self.journal[1]['external_input_sha256'] = json_hash(self.transcript[1]['external'])
        self.flush()
        with self.assertRaisesRegex(ValueError, 'request counter'):
            validate_teacher_game(self.folder)

    def test_raw_rqid_absent_uses_counted_request_identity(self):
        for index in range(2):
            envelope = self.transcript[index]['external']
            request = json.loads(envelope['protocol'][0][9:]); request.pop('rqid')
            envelope['protocol'] = ['|request|' + json.dumps(request)]
            self.journal[index]['external_input_sha256'] = json_hash(envelope)
        self.flush()
        self.assertEqual(validate_teacher_game(self.folder)['responses'], 2)

    def test_wait_without_new_request_keeps_protocol_counter(self):
        envelope = {'schema_version': 'f34-external-player-v1', 'side': 'p1', 'request_id': 1,
                    'pending': False, 'protocol': []}
        frame = {'players': {'p1': {'mask': mask(), 'request_id': 1},
                             'p2': {'mask': mask(), 'request_id': 1}},
                 'submitted': self.record['steps'][0]['submitted']}
        self.transcript[1]['frame']['submitted'] = []
        self.transcript.insert(1, {'frame': frame, 'external': envelope})
        self.record['steps'][1]['index'] = 2
        self.record['steps'].insert(1, {'index': 1, 'external': {'waiting': True},
            'actions': {}, 'request_ids': {}, 'submitted': []})
        self.journal[1]['step_index'] = 2
        self.journal.insert(1, {'schema_version': 'f41-teacher-response-v1', 'status': 'response',
            'step_index': 1, 'request_id': 1, 'legal_mask': mask(),
            'external_input_sha256': json_hash(envelope), 'raw_response': {'waiting': True}})
        self.labels['labels'][1]['step_index'] = 2
        self.record['teacher_policy_counts']['waiting'] = 1
        self.flush()
        self.assertEqual(validate_teacher_game(self.folder)['waiting'], 1)

    def test_incomplete_journal_fails(self):
        self.journal.pop(); self.flush()
        with self.assertRaisesRegex(ValueError, 'Incomplete raw'):
            validate_teacher_game(self.folder)

    def test_acquisition_inventory_joins(self):
        write(self.root / 'report.json', {'status': 'passed', 'games': [{'directory': 'game'}]})
        self.assertEqual(validate_teacher_journals(self.root)['groups']['acquisition']['games'], 1)

    def test_duplicate_game_inventory_fails(self):
        write(self.root / 'report.json', {'status': 'passed', 'games': [{'directory': 'game'}, {'directory': 'game'}]})
        with self.assertRaisesRegex(ValueError, 'reuse/escape'):
            validate_teacher_journals(self.root)

    def test_path_escape_inventory_fails(self):
        write(self.root / 'report.json', {'status': 'passed', 'games': [{'directory': '../other'}]})
        with self.assertRaisesRegex(ValueError, 'reuse/escape'):
            validate_teacher_journals(self.root)


if __name__ == '__main__':
    unittest.main()
