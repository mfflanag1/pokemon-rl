"""Rebuild one F51 player's own observation and accepted-action memory."""
import json
import random
import sys
import traceback

from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_revival.teacher import AcceptedTeacher


def ingest_accepted(adapter, entry):
    seat = entry['seat']
    adapter.set_request_legality(seat['mask'], seat['input']['request_id'])
    adapter.ingest(seat['input'])
    choice = entry['choice']
    assert bool(choice) == adapter.pending
    if choice:
        from fp.battle.state import LastUsedMove
        assert seat['mask'][choice['action']]
        if choice['kind'] != 'revival-max-own-maxhp':
            # Original F41 records the native choice string on accepted actions.
            move = choice['decision'].removesuffix('-tera').removesuffix('-mega')
            adapter.battle.user.last_selected_move = LastUsedMove(adapter.battle.user.active.name, move, adapter.battle.turn)
        adapter.last_decided_request = adapter.request_count


def main():
    legal.select_legal_from_mcts_results = select_top_mass
    for line in sys.stdin:
        cmd = json.loads(line)
        try:
            if cmd['op'] == 'start':
                teacher = AcceptedTeacher(cmd['side'], 100, cmd['seed'])
                for entry in cmd['history']:
                    ingest_accepted(teacher.adapter, entry)
                result = {'history_length':len(cmd['history'])}
            elif cmd['op'] == 'choose':
                random.seed(cmd['seed'])
                v = cmd['seat']
                reply = teacher.choose(v['input'], v['mask'], v['input']['request_id'])
                if 'action' in reply:
                    sel = reply['selection']
                    if sel['kind'] == 'native-legal-root':
                        assert reply['decision'] == max(sel['audit']['retained'],key=lambda r:r['mass'])['choice']
                    result = {'action':reply['action'],'kind':sel['kind'],'ms':reply['configured_search_total_ms']}
                else:
                    result = reply
            elif cmd['op'] == 'feedback':
                result = teacher.feedback(cmd['request_id'],cmd['accepted'])
            else:
                raise ValueError('Unsupported operation')
            print(json.dumps({'id':cmd['id'],'data':result,'ok':True}),flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'id':cmd['id'],'ok':False,'error':repr(exc)}),flush=True)


if __name__=='__main__':
    main()
