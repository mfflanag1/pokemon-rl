"""F50 worker. Override root selection only within this hybrid worker process."""
import json
import math
import sys
import traceback

from pokemon_teacher_legality import teacher as legal
from pokemon_teacher_revival.teacher import AcceptedTeacher

native_selector = legal.select_legal_from_mcts_results


def rank_retained(result, scores):
    audit = result['audit']
    retained = audit['retained']
    native = audit['decision']
    if len(scores) != 14 or any(not math.isfinite(p) or p < 0 for p in scores):
        raise ValueError('Invalid policy probabilities')
    top = max(scores[r['action']] for r in retained)
    tied = [r for r in retained if scores[r['action']] == top]
    best = next((r for r in tied if r['choice'] == native), tied[0])
    audit.update(native_choice=native, native_action=audit['decision_action'],
                 decision=best['choice'], decision_action=best['action'])
    result['decision'] = best['choice']
    return result


def main():
    teacher = None
    for line in sys.stdin:
        command = json.loads(line)
        try:
            op = command['op']
            if op == 'start' and teacher is None:
                teacher = AcceptedTeacher(command['side'], command['search_time_ms'], command['seed'])
                data = {'started': True}
            elif op == 'choose' and teacher:
                def select(*args, **kwargs):
                    return rank_retained(native_selector(*args, **kwargs), command['scores'])
                legal.select_legal_from_mcts_results = select
                try:
                    data = teacher.choose(command['input'], command['legal_mask'], command['request_id'])
                finally:
                    legal.select_legal_from_mcts_results = native_selector
            elif op == 'feedback' and teacher:
                data = teacher.feedback(command['request_id'], command['accepted'])
            elif op == 'close':
                data = {'closed': True}
                teacher = None
            else:
                raise ValueError('Unexpected operation')
            reply = {'id': command['id'], 'ok': True, 'data': data}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {'id': command['id'], 'ok': False, 'error': str(exc)}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
