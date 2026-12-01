"""F41 declared heuristic only for recognized own Revival Blessing target requests."""
from __future__ import annotations
import json
import logging
import sys
import time
from pokemon_external_benchmark.foul_play import validate_input
from pokemon_teacher_legality.teacher import (LegalFoulPlayAdapter, AcceptedTeacher as LegalAcceptedTeacher)
from . import TEACHER_POLICY
from .selection import update_known_max_hp, select_revival_action


class RevivalFoulPlayAdapter(LegalFoulPlayAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.known_own_max_hp = {}

    def ingest(self, envelope):
        validate_input(envelope, self.side)
        known = dict(self.known_own_max_hp)
        for line in envelope['protocol']:
            if line.startswith('|request|'):
                request = json.loads(line[9:])
                if request is not None and request.get('side'):
                    known = update_known_max_hp(request, known)
        super().ingest(envelope)
        self.known_own_max_hp = known

    def choose(self):
        if not self.pending or not self.battle.started or self.battle.wait:
            raise ValueError('Foul Play cannot choose while waiting')
        if self.last_decided_request == self.request_count:
            raise ValueError('Duplicate Foul Play decision for request')
        if (self.battle.rqid != self.request_count or not isinstance(self.battle.request_json, dict)
                or self.battle.request_json.get('rqid') != self.request_count
                or getattr(self, 'legal_request_id', None) != self.request_count):
            raise ValueError('Foul Play request state or authoritative legality is stale')
        started = time.perf_counter()
        chosen = select_revival_action(self.battle.request_json, list(self.legal_mask), self.known_own_max_hp)
        if chosen is None:
            response = super().choose()
            response['teacher_policy'] = TEACHER_POLICY
            return response
        # Revival is a target subchoice, not a move or ordinary switch: preserve
        # last_selected_move. The next authoritative request updates HP/state.
        self.last_decided_request = self.request_count
        return {'action': chosen['action'], 'decision': 'revival slot ' + str(chosen['slot']),
                'command': '/switch ' + str(chosen['slot']), 'request_id': self.request_count,
                'seconds': time.perf_counter() - started, 'search_time_ms': self.search_time_ms,
                'sampled_worlds': 0, 'per_world_ms': 0, 'configured_search_total_ms': 0,
                'opponent_revealed': len(self.battle.opponent.reserve) + int(self.battle.opponent.active is not None),
                'teacher_policy': TEACHER_POLICY,
                'selection': {'kind': 'revival-max-own-maxhp', 'legal_mask': list(self.legal_mask),
                              'request_id': self.request_count, 'search_calls': 0, 'audit': chosen['audit']}}


class AcceptedTeacher(LegalAcceptedTeacher):
    def __init__(self, side, search_time_ms=100, seed=0, *, adapter=None):
        super().__init__(side, search_time_ms, seed,
            adapter=adapter if adapter is not None else RevivalFoulPlayAdapter(side, search_time_ms, seed))


def main():
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    teacher = None
    fields = {'start': {'op', 'id', 'side', 'search_time_ms', 'seed'},
              'choose': {'op', 'id', 'input', 'legal_mask', 'request_id'},
              'feedback': {'op', 'id', 'request_id', 'accepted'}, 'close': {'op', 'id'}}
    for raw in sys.stdin:
        command = None
        try:
            command = json.loads(raw)
            if not isinstance(command, dict) or set(command) != fields.get(command.get('op')):
                raise ValueError('Teacher command inventory')
            op = command['op']
            if op == 'start':
                if teacher is not None:
                    raise ValueError('Teacher already started')
                teacher = AcceptedTeacher(command['side'], command['search_time_ms'], command['seed'])
                data = {'started': True, 'teacher_policy': TEACHER_POLICY}
            elif op == 'choose' and teacher:
                data = teacher.choose(command['input'], command['legal_mask'], command['request_id'])
            elif op == 'feedback' and teacher:
                data = teacher.feedback(command['request_id'], command['accepted'])
            elif op == 'close':
                teacher = None
                data = {'closed': True}
            else:
                raise ValueError('Missing teacher or unsupported operation')
            print(json.dumps({'id': command['id'], 'ok': True, 'data': data}, allow_nan=False), flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            reply = {'id': command.get('id') if isinstance(command, dict) else None,
                     'ok': False, 'error': str(exc), 'error_type': type(exc).__name__,
                     'teacher_policy': TEACHER_POLICY}
            if getattr(exc, 'audit', None) is not None:
                reply['selection_audit'] = exc.audit
            print(json.dumps(reply, allow_nan=False), flush=True)
            teacher = None


if __name__ == '__main__':
    main()
