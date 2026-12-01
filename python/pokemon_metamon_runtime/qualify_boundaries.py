"""Bounded discarded actual-engine acceptance, without checkpoint inference."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from metamon.interface import (AggressiveShapedReward, DefaultActionSpace,
    OpponentMoveObservationSpace, TokenizedObservationSpace, UniversalAction)
from metamon.tokenizer import get_tokenizer
from pokemon_external_benchmark.transport import JsonWorker
from .adapter import MetamonAdapter

ROOT = Path(__file__).resolve().parents[2]
CASES = [('revival-noivern', 'revival', 4), ('revival-stantler', 'revival', 5),
         ('revival-volcarona', 'revival', 6), ('recharge', 'recharge', 8),
         ('forced-switch', 'forced-switch', 4), ('struggle', 'struggle', 3),
         ('forme-switch', 'forme-switch', None)]


def exclusive(path, value):
    with path.open('x') as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False); out.write('\n')


def verify_transition(kind, before, after, local):
    """Check the action's effect, allowing queued damage after a revival."""
    before_own = before['frame']['players']['p1']['own']
    after_own = after['frame']['players']['p1']['own']
    target = before_own[local - 8]['species'] if local >= 8 else None
    after_team = after['proof_only_never_actor_input']['p1']
    lines = after['external']['protocol']
    if kind == 'revival':
        revived = [x for x in after_team if x['species'] == target]
        if len(revived) != 1 or revived[0]['hp'] <= 0 or revived[0]['fainted'] or revived[0]['active']:
            raise ValueError('Selected revival target was not revived on the bench')
        if not any(line.startswith('|-heal|p1: ') and f'|p1: {target}|' in line and
                   '[from] move: Revival Blessing' in line for line in lines):
            raise ValueError('Missing target-specific Revival Blessing healing event')
        before_active = [x['ident'] for x in before_own if x['active']]
        after_active = [x['ident'] for x in after_own if x['active']]
        if before_active != after_active or any(line.startswith(('|switch|p1', '|drag|p1')) for line in lines):
            raise ValueError('Revival changed the own active identity')
        return {'target': target, 'hp_after': revived[0]['hp'], 'target_stays_inactive': True,
                'player_visible_active_identity_unchanged': before_active,
                'queued_faint_events': [line for line in lines if line.startswith('|faint|p1')]}
    if kind in ('forced-switch', 'forme-switch'):
        if not any(x['active'] and x['species'] == target for x in after_team):
            raise ValueError('Native selected switch did not become active')
        if not any(line.startswith('|switch|p1') and f'|{target},' in line for line in lines):
            raise ValueError('Missing target-specific accepted switch event')
        return {'target': target, 'target_became_active': True}
    if kind == 'recharge':
        if not any('|recharge' in line and line.startswith('|cant|p1') for line in lines):
            raise ValueError('Accepted Recharge lacks executed recharge event')
        return {'recharge_event': True}
    if kind == 'struggle':
        if not any(line.startswith('|move|p1') and '|Struggle|' in line for line in lines):
            raise ValueError('Accepted Struggle lacks executed move event')
        return {'struggle_event': True}
    raise ValueError('Unknown boundary case')


def verify_existing():
    """Read saved live-engine evidence only; no engine or policy execution."""
    folder = ROOT / 'artifacts/reviews/f44-metamon-runtime/engine-boundaries-v1'
    original = json.loads((folder / 'report.json').read_text())
    for rel, expected in original['evidence_sha256'].items():
        if hashlib.sha256((folder / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Original evidence changed: ' + rel)
    archived = folder.parent / 'engine-boundaries-v1-verifier.py'
    for rel, expected in original['source_hashes'].items():
        source = archived if rel == str(Path(__file__).relative_to(ROOT)) else ROOT / rel
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError('Original source changed: ' + rel)
    results = []
    for label, kind, native_index in CASES:
        case = folder / label
        before = json.loads((case / 'before.json').read_text())
        after = json.loads((case / 'after.json').read_text())
        choice = json.loads((case / 'native-choice.json').read_text())
        hello = json.loads((case / 'hello.json').read_text())
        selected = choice['local_action']
        if native_index is not None and choice['native_index'] != native_index:
            raise ValueError('Fixed native index changed')
        if choice['native_to_local'][choice['native_index']] != selected:
            raise ValueError('Native/local mapping mismatch')
        if not before['frame']['players']['p1']['mask'][selected]:
            raise ValueError('Selected action outside authoritative mask')
        if choice['request_id'] != before['external']['request_id'] or choice['request_id'] != before['frame']['players']['p1']['request_id']:
            raise ValueError('Selected request identity mismatch')
        rows = [r for r in after['frame']['submitted'] if r['side'] == 'p1']
        expected_command = f'switch {selected - 7}' if selected >= 8 else f'move {selected + 1}'
        if len(rows) != 1 or rows[0]['request_id'] != choice['request_id'] or rows[0]['action'] != selected or rows[0]['command'] != expected_command:
            raise ValueError('Missing exact authoritative action/request acknowledgment')
        if any(not r['accepted'] or r['feedback'] for r in after['frame']['submitted']):
            raise ValueError('Engine rejected a submitted fixture action')
        results.append({'case': label, 'status': 'passed', 'choice': choice,
                        'acknowledgment': rows[0], 'proof': verify_transition(kind, before, after, selected),
                        'reference_commit': hello['reference_commit']})
    if len({x['reference_commit'] for x in results}) != 1:
        raise ValueError('Engine pin differs across fixtures')
    report = {'status': 'passed', 'verified_at': datetime.now(timezone.utc).isoformat(),
        'original_execution_report_status': original['status'], 'cases': results,
        'actual_engine_executions': original['executions_attempted'], 'new_engine_executions': 0,
        'model_inference_calls': 0, 'optimizer_steps': 0, 'discarded_engineering': True,
        'correction': 'Original verifier wrongly equated engine isActive after queued opponent damage with active identity. Each revival target is healed while inactive; no own switch/drag occurs. Queued Moonblast then faints Rabsca, and its player-visible active identity remains pending ordinary forced replacement. Original failures and bytes are preserved.',
        'original_elapsed_seconds': original['elapsed_seconds'],
        'original_report_sha256': hashlib.sha256((folder / 'report.json').read_bytes()).hexdigest(),
        'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_verifier_sha256': hashlib.sha256(archived.read_bytes()).hexdigest(),
        'consumed_evidence_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob('*')) if p.is_file()}}
    output = folder.parent / 'engine-boundaries-v2-verification.json'
    exclusive(output, report)
    print(json.dumps({'status': report['status'], 'verified_cases': len(results), 'new_engine_executions': 0,
                      'output': str(output.relative_to(ROOT))}))


def main():
    folder = ROOT / 'artifacts/reviews/f44-metamon-runtime/engine-boundaries-v1'
    folder.mkdir(exist_ok=False)
    started = time.monotonic(); deadline = started + 600
    paths = [Path(__file__), ROOT / 'packages/metamon-runtime/qualify-boundaries.mjs',
             ROOT / 'python/pokemon_metamon_runtime/adapter.py',
             ROOT / 'artifacts/reviews/f41-teacher-revival-preparation/teacher-boundary-v2/worker-rpc.jsonl']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    exclusive(folder / 'launch.json', {'started_at': datetime.now(timezone.utc).isoformat(),
        'cases': CASES, 'max_executions': 12, 'configured_executions': len(CASES),
        'timeout_seconds': 600, 'source_hashes': hashes, 'discarded_engineering': True})
    summaries = []
    for label, kind, native_index in CASES:
        if time.monotonic() >= deadline: break
        case = folder / label; case.mkdir()
        status = {'case': label, 'kind': kind, 'status': 'failed'}
        try:
            with JsonWorker(['node', 'packages/metamon-runtime/qualify-boundaries.mjs'],
                            case / 'worker.stderr', timeout=min(90, deadline - time.monotonic())) as worker:
                hello = worker.request('hello'); exclusive(case / 'hello.json', hello)
                before = worker.request('start_case', kind=kind); exclusive(case / 'before.json', before)
                a = MetamonAdapter(side='p1', battle_tag='battle-gen9randombattle-f44-engine-' + label,
                    observation_space=TokenizedObservationSpace(OpponentMoveObservationSpace(), get_tokenizer('DefaultObservationSpace-v1')),
                    action_space=DefaultActionSpace(), reward_function=AggressiveShapedReward())
                a.ingest(before['external']); p = a.prepare(before['frame']['players']['p1']['mask'])
                if native_index is None:
                    matches = [i for i, local in enumerate(p.native_to_local) if local >= 8 and
                        p.request['side']['pokemon'][local - 8]['details'].split(',')[0] == 'Palafin-Hero']
                    if len(matches) != 1: raise ValueError('Expected exactly one native Palafin-Hero switch')
                    native_index = matches[0]
                command = UniversalAction(native_index).to_BattleOrder(a.battle).message
                local = a.map_action(native_index, p.request_id)
                choice = {'native_index': native_index, 'native_command': command, 'local_action': local,
                          'request_id': p.request_id, 'native_to_local': p.native_to_local}
                exclusive(case / 'native-choice.json', choice)
                actions = {'p1': local}
                players = before['frame']['players']
                if any(players['p2']['mask']): actions['p2'] = int(np.flatnonzero(players['p2']['mask'])[0])
                ids = {side: players[side]['request_id'] for side in actions}
                after = worker.request('step', actions=actions, request_ids=ids); exclusive(case / 'after.json', after)
                accepted = [row for row in after['frame']['submitted'] if row['side'] == 'p1']
                if len(accepted) != 1: raise ValueError('Missing unique native authoritative acknowledgment')
                a.acknowledge(accepted[0])
                if any(not row['accepted'] for row in after['frame']['submitted']): raise ValueError('Fixture partner choice rejected')
                proof = verify_transition(kind, before, after, local)
                close = worker.request('close'); exclusive(case / 'close.json', close)
                status.update(status='passed', choice=choice, acknowledgment=accepted[0], proof=proof,
                              reference_commit=hello['reference_commit'])
        except Exception as exc:
            status['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        exclusive(case / 'report.json', status); summaries.append(status)
    for rel, expected in hashes.items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected: raise ValueError('Boundary qualification source drift: ' + rel)
    report = {'status': 'passed' if len(summaries) == len(CASES) and all(x['status'] == 'passed' for x in summaries) else 'failed',
        'finished_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic() - started,
        'executions_attempted': len(summaries), 'max_executions': 12, 'cases': summaries,
        'unstarted_cases': [c[0] for c in CASES[len(summaries):]], 'discarded_engineering': True,
        'model_inference_calls': 0, 'optimizer_steps': 0, 'scientific_data_reuse': False,
        'method': 'Actual pinned Showdown executions. Revival re-executes fixed old engineering commands; other cases use disclosed constructed teams and forced faint/PP interventions. Native adapter outputs submitted live and joined to authoritative acknowledgments and observed engine transitions.',
        'source_hashes': hashes,
        'evidence_sha256': {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob('*')) if p.is_file()}}
    exclusive(folder / 'report.json', report)
    print(json.dumps({'status': report['status'], 'executions': len(summaries), 'cases': [{k:v for k,v in x.items() if k in ('case','status','error')} for x in summaries], 'seconds': report['elapsed_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    verify_existing() if args.verify_existing else main()
