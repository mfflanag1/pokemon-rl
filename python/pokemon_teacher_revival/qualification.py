"""F41 response/acceptance validator and bounded discarded engineering qualification."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch
from . import TEACHER_POLICY
from .selection import update_known_max_hp, select_revival_action
def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def append_response(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'artifacts/runs/f37-teacher-data-v1/train/9311/053-1'


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_selection_audit(response, legal):
    selection = response['selection']
    audit = selection.get('audit')
    action = response['action']
    if len(legal) == 1:
        expected = {'schema_version': 'f37-forced-request-v1', 'action': action,
            'legal_action_count': 1, 'native_search_invoked': False,
            'selection_rng_draws': 0, 'reason': 'Exactly one authoritative legal action.'}
        if audit != expected:
            raise ValueError('Forced-request selection audit mismatch')
        return
    if (not isinstance(audit, dict) or audit.get('schema') != 'f37-legal-selection-v1'
            or audit.get('outcome') != 'selected' or audit.get('decision') != response.get('decision')
            or audit.get('decision_action') != action or audit.get('mask_true_count') != len(legal)
            or audit.get('threshold_fraction') != .75 or 'failure' in audit):
        raise ValueError('Native legal-root selection audit identity')
    worlds, candidates = audit.get('worlds'), audit.get('candidates')
    if (not isinstance(worlds, list) or len(worlds) != response['sampled_worlds']
            or not isinstance(candidates, list) or not candidates):
        raise ValueError('Native legal-root world/candidate inventory')
    for position, world in enumerate(worlds):
        if (world.get('position') != position or type(world.get('index')) is not int
                or type(world.get('option_count')) is not int or world['option_count'] < 1):
            raise ValueError('Native legal-root world identity')
        for field in ('chance', 'total_visits'):
            value = world.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (field == 'total_visits' and value == 0):
                raise ValueError('Native legal-root world mass/visits')
    choices, indices, legal_candidates = set(), set(), []
    for candidate in candidates:
        choice, mass, index = candidate.get('choice'), candidate.get('mass'), candidate.get('insertion_index')
        if (not isinstance(choice, str) or not choice or choice in choices or type(index) is not int
                or index in indices or type(mass) not in (int, float) or not math.isfinite(mass) or mass < 0
                or type(candidate.get('allowed')) is not bool):
            raise ValueError('Native legal-root candidate mass/identity')
        choices.add(choice); indices.add(index)
        mapped, reason = candidate.get('action'), candidate.get('reason')
        if type(mapped) is int and mapped in legal:
            legal_candidates.append(candidate)
        elif type(mapped) is int and 0 <= mapped < 14:
            if reason != 'illegal_action' or candidate['allowed']:
                raise ValueError('Illegal native candidate retained')
        elif type(mapped) is int:
            if reason != 'action_out_of_range' or candidate['allowed']:
                raise ValueError('Out-of-range native candidate retained')
        elif mapped is not None or reason not in ('unmappable_choice', 'boolean_action', 'non_integer_action') or candidate['allowed']:
            raise ValueError('Unmappable native candidate retained')
    if (indices != set(range(len(candidates))) or not legal_candidates
            or candidates != sorted(candidates, key=lambda c: (-c['mass'], c['insertion_index']))):
        raise ValueError('Native candidate ordering/legal inventory')
    highest = legal_candidates[0]['mass']; threshold = highest * .75
    retained = []
    for candidate in legal_candidates:
        mass = candidate['mass']
        reason = 'non_positive_mass' if mass <= 0 else 'below_threshold' if mass < threshold else None
        if candidate['reason'] != reason or candidate['allowed'] is not (reason is None):
            raise ValueError('Native threshold must follow authoritative legality')
        if reason is None:
            retained.append({key: candidate[key] for key in ('choice', 'action', 'mass')})
    if not retained or audit.get('retained') != retained:
        raise ValueError('Native legal-root retained population')
    selected = [c for c in retained if c['choice'] == response['decision'] and c['action'] == action]
    if len(selected) != 1:
        raise ValueError('Native decision is outside retained legal population')
    expected = {'aggregated_count': len(candidates), 'aggregated_mass': sum(c['mass'] for c in candidates),
        'legal_count': len(legal_candidates), 'highest_legal_mass': highest, 'threshold': threshold,
        'retained_count': len(retained), 'retained_mass': sum(c['mass'] for c in retained),
        'excluded_count': len(candidates) - len(retained),
        'excluded_mass': sum(c['mass'] for c in candidates if not c['allowed'])}
    for field, value in expected.items():
        if type(audit.get(field)) not in (int, float) or audit[field] != value:
            raise ValueError('Native legal-root aggregate linkage: ' + field)


def validate_submissions(frame, step):
    actions, request_ids, submissions = step.get('actions'), step.get('request_ids'), step.get('submitted')
    if (not isinstance(actions, dict) or not set(actions).issubset({'p1', 'p2'})
            or not isinstance(request_ids, dict) or set(request_ids) != set(actions)
            or not isinstance(submissions, list) or len(submissions) != len(actions)):
        raise ValueError('Action/submission inventory mismatch')
    seen = set()
    for submission in submissions:
        if not isinstance(submission, dict):
            raise ValueError('Invalid submission record')
        side = submission.get('side')
        if side not in actions or side in seen:
            raise ValueError('Duplicate or extraneous submission side')
        seen.add(side)
        player = frame['players'].get(side)
        if not isinstance(player, dict):
            raise ValueError('Submitted side missing player projection')
        mask, action = player.get('mask'), actions[side]
        if (not isinstance(mask, list) or len(mask) != 14 or any(type(bit) is not bool for bit in mask)
                or type(action) is not int or not 0 <= action < 14 or not mask[action]
                or type(request_ids[side]) is not int or request_ids[side] != player.get('request_id')
                or type(submission.get('action')) is not int or submission['action'] != action
                or type(submission.get('request_id')) is not int or submission['request_id'] != request_ids[side]
                or type(submission.get('accepted')) is not bool):
            raise ValueError('Submitted action/request does not match authoritative projection')


def validate_teacher_game(folder, *, capture_demonstrations=True):
    folder = Path(folder)
    record = json.loads((folder / 'result.json').read_text())
    if (record.get('status') != 'completed' or record.get('teacher_policy') != TEACHER_POLICY
            or record.get('teacher_response_journal') != 'teacher-responses.jsonl'):
        raise ValueError('Missing adapted-teacher record/journal identity')
    journal = [json.loads(row) for row in (folder / 'teacher-responses.jsonl').read_text().splitlines()]
    transcript = [json.loads(row) for row in (folder / 'transcript.jsonl').read_text().splitlines()]
    steps = record['steps']
    if len(journal) != len(steps) or len(transcript) < len(steps) + 1:
        raise ValueError('Incomplete raw teacher response journal')
    counts = dict(forced_request=0, native_legal_root=0, revival_max_own_maxhp=0, waiting=0, errors=0)
    accepted_teacher = []
    teacher = record['external_side']
    known, request, request_count = {}, None, 0
    for index, (row, step) in enumerate(zip(journal, steps)):
        for line in transcript[index]['external']['protocol']:
            if line.startswith('|request|'):
                request_count += 1  # Same counter as the Node projection and teacher adapter, including null requests.
                current = json.loads(line[9:])
                if current is not None:
                    request = current
                    request['rqid'] = request_count  # Raw Showdown requests need not contain rqid.
                    if request.get('side'):
                        known = update_known_max_hp(request, known)
        frame = transcript[index]['frame']; player = frame['players'][teacher]
        envelope = transcript[index]['external']
        if envelope.get('request_id') != request_count or player.get('request_id') != request_count:
            raise ValueError('Teacher request counter differs from own protocol history')
        if envelope.get('side') != teacher or envelope.get('pending') is not bool(any(player['mask'])):
            raise ValueError('Teacher envelope side/pending differs from authoritative player')
        if len(player['mask']) != 14 or any(type(bit) is not bool for bit in player['mask']):
            raise ValueError('Authoritative legal mask must contain 14 booleans')
        if (row.get('schema_version') != 'f41-teacher-response-v1' or row.get('status') != 'response'
                or row.get('step_index') != index or step['index'] != index
                or row.get('request_id') != player['request_id'] or row.get('legal_mask') != player['mask']
                or row.get('external_input_sha256') != json_hash(transcript[index]['external'])
                or row.get('raw_response') != step['external']):
            raise ValueError('Teacher journal/frame/step identity mismatch')
        if step.get('submitted') != transcript[index + 1]['frame'].get('submitted'):
            raise ValueError('Teacher submission/transcript mismatch')
        response = row['raw_response']; legal = [i for i, allowed in enumerate(player['mask']) if allowed]
        if not legal:
            if response != {'waiting': True} or teacher in step['actions']:
                raise ValueError('Waiting teacher response mismatch')
            if ('teacher_feedback' in step or any(isinstance(sub, dict) and sub.get('side') == teacher
                    for sub in step['submitted'])):
                raise ValueError('Waiting teacher submission/feedback is forbidden')
        validate_submissions(frame, step)
        if not legal:
            counts['waiting'] += 1
            continue
        action = response.get('action'); selection = response.get('selection', {})
        if (type(action) is not int or action not in legal or response.get('request_id') != player['request_id']
                or response.get('teacher_policy') != TEACHER_POLICY or selection.get('legal_mask') != player['mask']
                or selection.get('request_id') != player['request_id'] or step['actions'].get(teacher) != action):
            raise ValueError('Teacher response authoritative legality mismatch')
        if request is None:
            raise ValueError('Missing own request for teacher response audit')
        if request.get('rqid') != request_count:
            raise ValueError('Current own request is stale relative to protocol counter')
        revival = select_revival_action(request, player['mask'], known)
        forced = len(legal) == 1
        no_search = forced or revival is not None
        expected_kind = 'revival-max-own-maxhp' if revival is not None else 'forced-request' if forced else 'native-legal-root'
        if (selection.get('kind') != expected_kind or type(selection.get('search_calls')) is not int
                or selection['search_calls'] != (0 if no_search else 1)):
            raise ValueError('Teacher forced/native selection identity')
        if response.get('search_time_ms') != 100:
            raise ValueError('Teacher configured search budget drift')
        if no_search and any(response.get(field) != 0 for field in ['sampled_worlds', 'per_world_ms', 'configured_search_total_ms']):
            raise ValueError('Forced teacher request performed native search')
        if not no_search:
            if (any(type(response.get(field)) is not int or response[field] <= 0 for field in
                    ('sampled_worlds', 'per_world_ms', 'configured_search_total_ms'))
                    or response['configured_search_total_ms'] != response['sampled_worlds'] * response['per_world_ms']):
                raise ValueError('Native teacher configured search arithmetic')
        if revival is not None:
            if selection.get('audit') != revival['audit'] or action != revival['action']:
                raise ValueError('Revival choice audit differs from observed own HP and legal slots')
            if response.get('command') != '/switch ' + str(revival['slot']) or response.get('decision') != 'revival slot ' + str(revival['slot']):
                raise ValueError('Revival command/decision mismatch')
        else:
            validate_selection_audit(response, legal)
        counts['revival_max_own_maxhp' if revival is not None else 'forced_request' if forced else 'native_legal_root'] += 1
        submissions = [(i, s) for i, s in enumerate(step['submitted']) if s['side'] == teacher]
        if len(submissions) != 1:
            raise ValueError('Teacher submission inventory')
        sub_index, submission = submissions[0]
        if (submission['action'] != action or submission['request_id'] != player['request_id']
                or type(submission['accepted']) is not bool):
            raise ValueError('Teacher submission decision mismatch')
        if step.get('teacher_feedback') != {'acknowledged': True, 'request_id': player['request_id'],
                'accepted': submission['accepted']}:
            raise ValueError('Teacher feedback/submission acknowledgement mismatch')
        if submission['accepted']:
            accepted_teacher.append((index, sub_index, action, player['request_id']))
    if (record.get('teacher_policy_counts') != counts
            or any(type(value) is not int for value in record['teacher_policy_counts'].values())):
        raise ValueError('Teacher per-game policy counters')
    if record.get('capture_demonstrations') is not capture_demonstrations:
        raise ValueError('Teacher corpus/evaluation role mismatch')
    if capture_demonstrations:
        labels = json.loads((folder / 'labels.json').read_text())
        if labels.get('schema_version') != 'f41-teacher-labels-v1' or labels.get('teacher_policy') != TEACHER_POLICY:
            raise ValueError('F41 label document identity')
        for label in labels['labels']:
            response = steps[label['step_index']]['external']
            if label.get('teacher_policy') != TEACHER_POLICY or label.get('teacher_selection_kind') != response['selection']['kind']:
                raise ValueError('F41 accepted label teacher policy/selection mismatch')
        actual = [(x['step_index'], x['submission_index'], x['action'], x['request_id']) for x in labels['labels']]
        if actual != accepted_teacher or record['accepted_labels'] != len(actual):
            raise ValueError('Raw teacher reply/accepted-label linkage')
    return {'games': 1, 'responses': len(journal), **counts}



def validate_teacher_journals(demonstrations):
    demonstrations = Path(demonstrations)
    data = json.loads((demonstrations / 'report.json').read_text())
    if data.get('status') != 'passed' or not isinstance(data.get('games'), list) or not data['games']:
        raise ValueError('Incomplete F41 teacher acquisition inventory')
    counts = dict(games=0, responses=0, forced_request=0, native_legal_root=0,
                  revival_max_own_maxhp=0, waiting=0, errors=0)
    seen = set()
    for game in data['games']:
        relative = Path(game['directory'])
        folder = demonstrations / relative
        key = str(folder.resolve())
        if relative.is_absolute() or '..' in relative.parts or not folder.resolve().is_relative_to(demonstrations.resolve()) or key in seen:
            raise ValueError('Teacher journal path reuse/escape')
        seen.add(key)
        for field, value in validate_teacher_game(folder, capture_demonstrations=True).items():
            counts[field] += value
    return {'teacher_policy': TEACHER_POLICY, 'groups': {'acquisition': counts}}


def qualify_boundary(output, *, deadline_epoch):
    """Replay frozen actions, then execute only the new target choice and continuation."""
    from .teacher import AcceptedTeacher, RevivalFoulPlayAdapter
    from pokemon_teacher_runtime.transport import JsonWorker
    from fp.battle.state import LastUsedMove
    import fp.search.main as native
    import random
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    record = json.loads((FIXTURE / 'result.json').read_text())
    transcript = [json.loads(line) for line in (FIXTURE / 'transcript.jsonl').read_text().splitlines()]
    if len(record['steps']) != 19 or len(transcript) != 20 or record['status'] != 'failed':
        raise ValueError('Unexpected F38 preserved boundary fixture')
    report = {'schema_version': 'f41-teacher-boundary-qualification-v1', 'status': 'running',
        'teacher_policy': TEACHER_POLICY, 'scientific_games': 0,
        'fixture_files': {str((FIXTURE / name).relative_to(ROOT)): hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest()
                          for name in ('result.json', 'transcript.jsonl')}}
    try:
        side = record['external_side']
        adapter = RevivalFoulPlayAdapter(side, 100, record['fp_seed'])
        with patch.object(native, 'find_best_move', side_effect=AssertionError('No historical native search')) as historical:
            for bundle, step in zip(transcript[:-1], record['steps']):
                player = bundle['frame']['players'][side]
                adapter.set_request_legality(player['mask'], player['request_id'])
                adapter.ingest(bundle['external'])
                submissions = [row for row in step['submitted'] if row['side'] == side]
                if submissions:
                    adapter.last_decided_request = player['request_id']
                    if submissions[0]['accepted']:
                        adapter.battle.user.last_selected_move = LastUsedMove(adapter.battle.user.active.name,
                            step['external']['decision'].removesuffix('-tera').removesuffix('-mega'), adapter.battle.turn)
            historical.assert_not_called()
        teacher = AcceptedTeacher(side, adapter=adapter)
        with JsonWorker(['node', 'packages/teacher-assisted/external-worker.mjs'], output / 'showdown.stderr', timeout=30.) as node:
            def rpc(op, **payload):
                remaining = deadline_epoch - time.time()
                if remaining <= 0:
                    raise TimeoutError('F41 readiness deadline reached')
                node.timeout = min(30., remaining)
                response = node.request(op, **payload)
                append_response(output / 'worker-rpc.jsonl', {'op': op, 'payload': payload, 'response': response})
                return response
            if rpc('hello') != record['worker']:
                raise ValueError('Pinned Showdown worker identity mismatch')
            bundle = rpc('start', run_seed=record['run_seed'], episode_index=record['episode_index'],
                         swap=record['swap'], external_side=side, split=record['split'], tactical_side=None)
            for index, step in enumerate(record['steps']):
                if bundle != transcript[index]:
                    raise ValueError('Historical full bundle replay mismatch: ' + str(index))
                bundle = rpc('step', actions=step['actions'], request_ids=step['request_ids'])
            if bundle != transcript[-1]:
                raise ValueError('Final historical revival bundle mismatch')
            player = bundle['frame']['players'][side]
            before_active = [p['ident'] for p in player['own'] if p['active']]
            if player['phase'] != 'revival' or [i for i, v in enumerate(player['mask']) if v] != [10, 11, 12]:
                raise ValueError('Preserved authoritative revival request differs')
            with patch.object(native, 'find_best_move', side_effect=AssertionError('Revival must not search')) as native_calls, \
                 patch.object(random, 'choices', side_effect=AssertionError('Revival must not sample')) as rng_calls:
                choice = teacher.choose(bundle['external'], player['mask'], player['request_id'])
                native_calls.assert_not_called(); rng_calls.assert_not_called()
            append_response(output / 'teacher-responses.jsonl', {'stage': 'revival', 'raw_response': choice})
            selected = choice['action']
            maximum = next(row['observed_own_max_hp'] for row in choice['selection']['audit']['candidates'] if row['action'] == selected)
            target = player['own'][selected - 8]['ident']
            if choice['selection']['kind'] != 'revival-max-own-maxhp' or selected != 10:
                raise ValueError('Preserved target ranking mismatch')
            actions = {s: next(i for i, v in enumerate(bundle['frame']['players'][s]['mask']) if v)
                       for s in ('p1', 'p2') if any(bundle['frame']['players'][s]['mask'])}
            actions[side] = selected
            ids = {s: bundle['frame']['players'][s]['request_id'] for s in actions}
            bundle = rpc('step', actions=actions, request_ids=ids)
            submissions = bundle['frame']['submitted']
            submitted = next(row for row in submissions if row['side'] == side)
            feedback = teacher.feedback(choice['request_id'], submitted['accepted'])
            if feedback.get('accepted') is not True or submitted['action'] != selected or submitted['request_id'] != choice['request_id']:
                raise ValueError('New revival action did not receive authoritative acceptance')
            after_player = bundle['frame']['players'][side]
            revived = next(p for p in after_player['own'] if p['ident'] == target)
            active = [p['ident'] for p in after_player['own'] if p['active']]
            expected_condition = str(maximum // 2) + '/' + str(maximum)
            if revived['condition'] != expected_condition or active != before_active:
                raise ValueError('Revival failed half-HP or same-active semantics')
            write(output / 'revival-accepted.json', {'choice': choice, 'submitted': submitted, 'feedback': feedback,
                'external_input_sha256': json_hash(transcript[-1]['external']), 'target': target, 'condition': revived['condition'],
                'active_before': before_active, 'active_after': active, 'frame': bundle['frame']})
            # Continue through the next actual teacher action without replacing its choice.
            next_player = bundle['frame']['players'][side]
            next_choice = teacher.choose(bundle['external'], next_player['mask'], next_player['request_id'])
            append_response(output / 'teacher-responses.jsonl', {'stage': 'next-continuation', 'raw_response': next_choice})
            if next_choice.get('selection', {}).get('kind') not in ('forced-request', 'native-legal-root'):
                raise ValueError('Expected a normal teacher decision immediately after revival')
            actions = {s: next(i for i, v in enumerate(bundle['frame']['players'][s]['mask']) if v)
                       for s in ('p1', 'p2') if any(bundle['frame']['players'][s]['mask'])}
            actions[side] = next_choice['action']
            ids = {s: bundle['frame']['players'][s]['request_id'] for s in actions}
            bundle = rpc('step', actions=actions, request_ids=ids)
            next_sub = next(row for row in bundle['frame']['submitted'] if row['side'] == side)
            next_feedback = teacher.feedback(next_choice['request_id'], next_sub['accepted'])
            if next_feedback.get('accepted') is not True:
                raise ValueError('Post-revival ordinary teacher action rejected')
            write(output / 'continuation-accepted.json', {'choice': next_choice, 'submitted': next_sub,
                                                        'feedback': next_feedback, 'frame': bundle['frame']})
        report.update(status='passed', historical_bundles=20, historical_step_groups=19,
            historical_native_search_calls=0, revival_native_search_calls=0, revival_selection_rng_draws=0,
            revival_action=selected, revived_ident=target, revived_condition=revived['condition'],
            active_preserved=active == before_active, authoritative_revival_accepted=True,
            next_ordinary_selection_kind=next_choice['selection']['kind'], next_ordinary_action_accepted=True,
            accepted_engineering_labels=0, scientific_labels=0,
            known_own_max_hp=adapter.known_own_max_hp,
            scope='Discarded engineering continuation of a historical failure prefix; no original labels or games enter the scientific corpus.')
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        report['seconds'] = time.perf_counter() - started
        write(output / 'report.json', report)
    return report
