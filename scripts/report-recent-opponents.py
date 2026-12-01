"""Verify the local F48 recent-opponent comparison and report matched strength changes."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7103, 8209, 9311)
ARMS = ('control', 'challenger')
SEATS = ('p1', 'p2')
PANELS = {'foul-play': 32, 'baseline-v1': 256}
TRAINING = ROOT / 'artifacts/runs/f48-recent-opponents-training-v1'
RECEIPT = ROOT / 'artifacts/reports/f41-teacher-revival.json'
RECEIPT_SHA = '42efa4f93626e68bed12bea796ea9e3a28b703565ac9cb685b8f35eb05d22918'
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 48_711


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


@lru_cache(maxsize=16)
def read_chunk(path):
    return read(path)


@lru_cache(maxsize=512)
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checkpoint(path):
    """Hash the actual NPZ arrays independently of the result summaries."""
    pointer = read(path / 'latest.json')
    require(Path(pointer['file']).name == pointer['file'], f'Unexpected checkpoint name at {path}')
    archive = path / pointer['file']
    require(sha(archive) == pointer['sha256'], f'Pointer checksum mismatch at {path}')
    parameter_digest = hashlib.sha256()
    state_digest = hashlib.sha256()
    with np.load(archive, allow_pickle=False) as archive_data:
        metadata = json.loads(archive_data['metadata'].tobytes())
        names = sorted(k[3:] for k in archive_data.files if k.startswith('p__'))
        require(names and set(archive_data.files) ==
                {'metadata'} | {f'{g}__{k}' for g in ('p','m','v') for k in names},
                f'Checkpoint array inventory at {path}')
        for group in ('p', 'm', 'v'):
            for key in names:
                arr = archive_data[f'{group}__{key}']
                require(np.isfinite(arr).all(), f'Nonfinite {path} {key}')
                state_digest.update(f'{group}/{key}/{arr.shape}/{arr.dtype}'.encode())
                state_digest.update(arr.tobytes())
                if group == 'p':
                    parameter_digest.update(f'{key}{arr.shape}'.encode())
                    parameter_digest.update(arr.tobytes())
        state_digest.update(np.int32(metadata['optimizer_step']).tobytes())
    return {'pointer_sha': sha(path / 'latest.json'), 'archive': archive, 'parameter_hash': parameter_digest.hexdigest(),
            'state_hash': state_digest.hexdigest(), 'metadata': metadata}


def outcome_score(outcome, side):
    if outcome['kind'] == 'administrative_cutoff':
        return 'cutoff', None
    require(outcome['kind'] == 'terminal', f'Unexpected outcome {outcome}')
    score = outcome['rewards'][side]
    other = 'p2' if side == 'p1' else 'p1'
    require(outcome['rewards'][other] == 1 - score and score in (0, .5, 1), 'Invalid terminal rewards')
    return {0: 'loss', .5: 'tie', 1: 'win'}[score], score


def evaluate_rows(rows, pairs):
    """Bounds by arm and matched differences with shared team-family bootstrap."""
    outcomes = list(product(SEEDS, ARMS, range(pairs), SEATS))
    by_coord = {(r['seed'], r['arm'], r['family'], r['learner_side']): r for r in rows}
    require(len(outcomes) == len(rows) and set(outcomes) == set(by_coord), 'Evaluation coordinate mismatch')
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, pairs, (BOOTSTRAPS, pairs), dtype=np.int32)
    score = np.empty((len(SEEDS), len(ARMS), pairs, len(SEATS)))
    for i, (seed, arm, family, side) in enumerate(outcomes):
        row = by_coord[seed, arm, family, side]
        label = row['outcome']
        require(label in ('win', 'loss', 'tie', 'cutoff', 'failed') and
                row['score'] == {'win': 1, 'loss': 0, 'tie': .5}.get(label), 'Ledger score inconsistency')
        score.flat[i] = np.nan if row['score'] is None else row['score']
    low = np.nan_to_num(score, nan=0).mean(axis=-1)
    high = np.nan_to_num(score, nan=1).mean(axis=-1)
    groups = {}
    for label, indices in [*((str(s), [i]) for i, s in enumerate(SEEDS)), ('pooled', list(range(len(SEEDS))))]:
        lo, hi = low[indices].mean(axis=0), high[indices].mean(axis=0)
        arms = {}
        for ai, arm in enumerate(ARMS):
            counts = Counter(r['outcome'] for r in rows if r['arm'] == arm and SEEDS.index(r['seed']) in indices)
            arms[arm] = dict(games=sum(counts.values()), outcomes=dict(counts),
                             score_bounds=[float(lo[ai].mean()), float(hi[ai].mean())])
        delta_low = lo[1] - hi[0]
        delta_high = hi[1] - lo[0]
        # Endpoints and every draw keep the same family index for each seed, arm, and seat.
        groups[label] = dict(arms=arms,
            difference_bounds=[float(delta_low.mean()), float(delta_high.mean())],
            paired_bootstrap_95=[float(np.quantile(delta_low[draws].mean(axis=1), .025)),
                                 float(np.quantile(delta_high[draws].mean(axis=1), .975))])
    return groups


def screen(panels):
    fp = panels['foul-play']['scores']
    base = panels['baseline-v1']['scores']
    fp_d = fp['pooled']['difference_bounds']
    base_d = base['pooled']['difference_bounds']
    certain = [s for s in SEEDS if fp[str(s)]['difference_bounds'][0] > 0]
    possible = [s for s in SEEDS if fp[str(s)]['difference_bounds'][1] > 0]
    if fp_d[0] >= .05 and len(certain) >= 2 and base_d[0] >= -.05:
        decision = 'passed'
    elif fp_d[1] < .05 or len(possible) < 2 or base_d[1] < -.05:
        decision = 'missed'
    else:
        decision = 'inconclusive_due_to_unresolved_games'
    return {'decision': decision, 'foul_play_positive_seeds': certain,
            'criteria': {'pooled_foul_play_gain_min': .05, 'strictly_positive_seed_count_min': 2,
                         'pooled_baseline_change_min': -.05},
            'uncertainty': 'Decision uses conservative scheduled-game point bounds. Bootstrap intervals describe team-pair sampling uncertainty; three training seeds are fixed.'}


def historical_keys():
    keys = set(read(ROOT / 'contracts/policy-reset-v1/external.json')['quarantined_team_keys'])
    for rel in ('f41-teacher-revival/fixed-schedules-v1', 'f42-sampling-diagnostic-preparation/schedules'):
        for row in read_lines(ROOT / 'artifacts/reviews' / rel / 'team-identities.jsonl'):
            keys.update(t['team_key'] for t in row['teams'])
    incumbent = read(ROOT / 'artifacts/runs/f41-control-foul-play-local-v1/plan.json')
    for family in incumbent['families']:
        keys.update(t['team_key'] for t in family['teams'])
    for seed in SEEDS:
        old = read(ROOT / 'artifacts/runs/f34-external-final-v1' / str(seed) / 'result.json')
        keys.update(t['team_key'] for g in old['games'] for t in g['provenance']['teams'])
    return keys


def verify_raw(folder, opponent, plan, row):
    side, family = row['learner_side'], row['family']
    expected = plan['families'][family]
    require(expected['episode'] == family, 'Wrong family coordinate')
    path = (folder / row['result_path']).resolve()
    require(path.is_relative_to(folder.resolve()) and sha(path) == row['result_sha256'], f'Panel record hash {path}')
    raw = read_chunk(path)
    if opponent == 'foul-play':
        other = 'p2' if side == 'p1' else 'p1'
        require(row['game_index'] is None and raw['external_side'] == other and raw['episode_index'] == family
                and raw['run_seed'] == expected['seed'] and raw['search_time_ms'] == 100 and
                raw['parallelism'] == raw['search_threads'] == 1 and raw['max_turns'] == 240 and
                path.parent.parent.name == row['arm'] and path.parent.parent.parent.name == str(row['seed']),
                f'Foul Play conditions {path}')
        failed = raw['status'] == 'failed'
        require(failed or raw['status'] == 'completed', f'Raw Foul Play game status {path}')
        require(row['decisions'] == sum(len(s['actions']) for s in raw['steps']) and
                row['learner_decisions'] == sum(side in s['actions'] for s in raw['steps']) and
                row['rejected_attempts'] == sum(raw['rejected_actions'].values()), f'Foul Play decisions {path}')
        game = raw
    else:
        index = row['game_index']
        require(type(index) is int and 0 <= index < len(raw['specs']), f'Chunk coordinates {path}')
        spec = raw['specs'][index]
        require(spec['learner_side'] == side and spec['opponent'] == 'baseline-v1' and
                spec['episode'] == family and spec['seed'] == expected['seed'] and spec['swap'] is False and
                spec['split'] == 'development' and spec['max_turns'] == 240, f'Baseline-v1 conditions {path}')
        game = raw['games'][index]
        require(game['opponent'] == 'baseline-v1' and game['learner_side'] == side and
                game['episode'] == family and game['split'] == 'development' and
                path.parent.name == row['arm'] and path.parent.parent.name == str(row['seed']),
                f'Baseline-v1 opponent/learner identity {path}')
        require(row['decisions'] == game['decisions'] and row['learner_decisions'] == len(game['actor_trace'])
                and row['rejected_attempts'] == len(game['rejected_attempts']), f'Baseline decisions {path}')
        failed = False
    proof = game.get('provenance')
    if proof is not None:
        require(proof['split'] == 'development' and proof['swap'] is False and proof['teams'] == expected['teams']
                and proof['seed'] == expected['mechanics_seed'] and proof['reference_commit'] == plan['showdown_commit'],
                f'Observed family or simulator mismatch {path}')
    else:
        require(failed, f'Missing schedule provenance {path}')
    if failed:
        require(raw.get('error') and row['outcome'] == 'failed' and row['score'] is None, f'Failure record {path}')
        return
    label, score = outcome_score(game['outcome'], side)
    require((label, score, game['outcome']['turns']) == (row['outcome'], row['score'], row['turns']),
            f'Terminal/cutoff outcome differs between raw game and ledger {path}')


def read_panel(folder, opponent, checkpoints, forbidden):
    plan = read(folder / 'plan.json')
    report = read(folder / 'report.json')
    require(plan['showdown_commit'] == read(ROOT / 'showdown.pin.json')['commit'], 'Showdown version')
    require(plan['expected_games'] == 2 * PANELS[opponent] * len(SEEDS) * len(ARMS)
            and plan['opponent'] == opponent and plan['seeds'] == list(SEEDS) and plan['arms'] == list(ARMS)
            and plan['turn_cap'] == 240 and plan['policy'] == 'F42 greedy', f'Evaluation plan identity {opponent}')
    require([f['episode'] for f in plan['families']] == list(range(PANELS[opponent])), 'Family list')
    keys = [t['team_key'] for f in plan['families'] for t in f['teams'] if t['partition'] == 'development']
    require(len(keys) == len(set(keys)) == 2 * PANELS[opponent] and not set(keys).intersection(forbidden),
            f'Missing or overlapping evaluation teams for {opponent}')
    forbidden.update(keys)
    rows = list(read_lines(folder / 'games.jsonl'))
    scores = evaluate_rows(rows, PANELS[opponent])
    raw_coordinates = set()
    telemetry = Counter()
    for row in rows:
        location = (row['result_path'], row['game_index'])
        require(location not in raw_coordinates, f'Duplicate raw game {location}')
        raw_coordinates.add(location)
        verify_raw(folder, opponent, plan, row)
        for label in ('decisions', 'learner_decisions', 'rejected_attempts'):
            if row.get(label) is not None:
                telemetry[label] += row[label]
    for seed, arm in product(SEEDS, ARMS):
        identity = plan['checkpoints'][f'{seed}/{arm}']
        require(identity == checkpoints[(seed, arm)], f'Evaluated parameters differ for {seed}/{arm}')
    for field, filename in [('plan_sha256', 'plan.json'), ('games_sha256', 'games.jsonl')]:
        require(report[field] == sha(folder / filename), f'Evaluation report linkage {opponent}/{field}')
    require(report['games'] == len(rows) and report['status'] ==
            ('panel_with_failed_games' if any(r['outcome']=='failed' for r in rows) else 'complete'),
            f'Incorrect evaluation status {opponent}')
    for arm in ARMS:
        declared = report['arms'][arm]
        require(set(declared['seeds']) == {str(s) for s in SEEDS}, f'Seed inventory for {opponent}/{arm}')
        for group, arm_summary in {'pooled':declared['pooled'], **declared['seeds']}.items():
            recomputed = scores[group]['arms'][arm]
            require(arm_summary['outcomes'] == recomputed['outcomes'] and arm_summary['games'] == recomputed['games'] and
                    np.allclose(arm_summary['score_bounds'], recomputed['score_bounds'], rtol=0, atol=1e-12),
                    f'Evaluation summary mismatch for {opponent}/{arm}/{group}')
    return {'games': len(rows), 'team_pairs': PANELS[opponent], 'scores': scores,
            'telemetry': dict(telemetry), 'execution_seconds': report['elapsed_seconds_this_invocation'],
            'plan_sha256': sha(folder / 'plan.json'), 'report_sha256': sha(folder / 'report.json'),
            'games_sha256': sha(folder / 'games.jsonl')}


def signed_bounds(bounds, suffix=''):
    if np.isclose(bounds[0], bounds[1], rtol=0, atol=1e-12):
        return f'{100 * bounds[0]:+.2f}{suffix}'
    return f'[{100 * bounds[0]:+.2f}, {100 * bounds[1]:+.2f}]{suffix}'


def record(cell):
    counts = cell['outcomes']
    return '/'.join(str(counts.get(label, 0)) for label in ('win', 'loss', 'tie', 'cutoff', 'failed'))


def render(analysis, training, evaluation, output):
    gate = analysis['screen']
    verdict = {'passed': 'The challenger passed the screen.',
               'missed': 'The challenger missed the screen.',
               'inconclusive_due_to_unresolved_games': 'Unresolved games leave the screening decision inconclusive.'}
    lines = ['# Recent-opponent self-play comparison', '',
             f'**{verdict[gate["decision"]]}** '
             f'The challenger’s pooled Foul Play score changed by '
             f'{signed_bounds(analysis["panels"]["foul-play"]["scores"]["pooled"]["difference_bounds"], " percentage points")}, '
             f'with positive gains on {len(gate["foul_play_positive_seeds"])} of 3 fixed seeds. '
             f'The pooled baseline-v1 change was '
             f'{signed_bounds(analysis["panels"]["baseline-v1"]["scores"]["pooled"]["difference_bounds"], " percentage points")}. '
             f'The rule required at least +5 percentage points against Foul Play overall, a gain on at least two seeds, '
             f'and a pooled baseline-v1 change of at least −5 points.', '',
             'Both arms continued each same-seed unassisted F41 checkpoint with equal PPO budgets and unchanged learner architecture. '
             'The challenger allocated 512 tactical-opponent rows per cohort to a rotating set of its own frozen snapshots. '
             'Both arms retained 256 current self-play rows and 256 frozen F32 opponent rows.', '']
    for opponent, panel in analysis['panels'].items():
        lines.extend([f'## {opponent}', '',
                      '| Seed | Control W/L/T/C/F | Challenger W/L/T/C/F | Change (pp) | Approximate paired 95% interval (pp) |',
                      '| --- | ---: | ---: | ---: | ---: |'])
        for seed, cell in panel['scores'].items():
            interval = cell['paired_bootstrap_95']
            lines.append(f'| {seed} | {record(cell["arms"]["control"])} | {record(cell["arms"]["challenger"])} | '
                         f'{signed_bounds(cell["difference_bounds"])} | [{100*interval[0]:+.2f}, {100*interval[1]:+.2f}] |')
        lines.extend(['', f'{panel["games"]:,} scheduled games, {panel["team_pairs"]} shared team pairs. '
                      'Columns count wins, losses, ties, administrative cutoffs and failed games, respectively. '
                      'A true tie scores half a point. Each unresolved game contributes a 0–1 bound.', ''])
    summary = analysis['training']
    lines += ['## Training and timing', '',
              f'All six continuations completed {summary["cohorts"]:,} new cohorts, {summary["optimizer_steps"]:,} new optimizer steps, '
              f'{summary["selected_rows"]:,} selected rows and {summary["presentations"]:,} row presentations. '
              'Each seed-arm began at Adam step 2,048 and finished at step 4,096. '
              'All 48 saved opponent actions reproduced from their assigned snapshot, player view, history and random counter.',
              '', '| Stream | Games | Terminal | Cutoff | Decisions | Collected | Selected | Excluded |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for stream, totals in summary['streams'].items():
        values = [totals[k] for k in ('games','terminal','cutoff','decisions','collected_rows','selected_rows','excluded_rows')]
        lines.append('| ' + ' | '.join([stream, *(f'{n:,}' for n in values)]) + ' |')
    lines.extend(['', f'The six training cells used {summary["execution_seconds"]/60:.2f} minutes of measured wall time, '
                  f'including {summary["collection_seconds"]/60:.2f} minutes of collection and '
                  f'{summary["update_seconds"]/60:.2f} minutes of updates. The final evaluation invocation recorded '
                  + ', '.join(f'{p["execution_seconds"]/60:.2f} minutes for {name}' for name,p in analysis['panels'].items())
                  + '. Paid compute spend was $0.', '',
                  'The 20,000 bootstrap draws resampled entire team pairs, preserving both seats, both arms and all three same-seed comparisons. '
                  'The pooled result gives equal weight to the three fixed training seeds. The intervals describe schedule uncertainty for these checkpoints. '
                  'The screening rule uses point estimates (or conservative point bounds with unresolved games). '
                  'A promising result warrants a fresh confirmation. Playing strength on other opponents and the public ladder remains unmeasured.', '',
                  f'[Training report]({os.path.relpath(training/"report.json", output)}) · '
                  f'[Foul Play evidence]({os.path.relpath(evaluation/"foul-play"/"report.json", output)}) · '
                  f'[Baseline-v1 evidence]({os.path.relpath(evaluation/"baseline-v1"/"report.json", output)}) · '
                  '[Machine-readable verification and statistics](summary.json)', ''])
    return '\n'.join(lines)


def replay_opponent_examples(start_dir, cell, seed, ledger):
    """Verify the saved challenger-opponent choices without simulating any new games."""
    from pokemon_full_train.learning import derived_seed
    from pokemon_sampling_diagnostic.preparation import catalog
    from pokemon_structured_policy.actor import batched_actor
    from pokemon_structured_policy.checkpoint import load

    observations = cell / 'opponent-examples'
    coords = [block + offset for block in (0, 64, 128, 192) for offset in range(4)]
    require({p.name for p in observations.glob('*.json')} == {f'{i:03d}.json' for i in coords},
            f'Opponent sample inventory at {cell}')
    base_seed = derived_seed('f48-recent-opponents-v1-actor', seed, 'tactical')
    params = {}
    public_catalog = catalog()
    for cohort in coords:
        example = read(observations / f'{cohort:03d}.json')
        info = ledger[cohort]['streams']['recent']
        snap = info['snapshot_cohort']
        require(example['parameter_hash'] == info['opponent_parameter_hash'] and example['snapshot_cohort'] == snap and
                info['first_episode'] <= example['episode'] < info['next_episode'], f'Unbound opponent sample {cell}/{cohort}')
        other_side = 'p1' if example['episode'] % 2 else 'p2'
        require(example['player']['side'] == example['history']['side'] == other_side and
                example['seed'] == derived_seed('actor', base_seed, example['episode'], False, other_side),
                f'Opponent-side view/seed mismatch {cell}/{cohort}')
        if snap not in params:
            folder = start_dir if snap == 0 else cell / 'checkpoints' / str(256 + snap)
            params[snap] = load(folder)[0]
        action = batched_actor(params[snap], [example['player']], [example['history']], [example['seed']],
                               [example['counter']], 8, public_catalog)[0][2]
        require(action == example['action'], f'Opponent action differs at {cell}/{cohort}')
    return len(coords)


def check_training(training):
    plan_file, report_file = training / 'plan.json', training / 'report.json'
    plan, report = read(plan_file), read(report_file)
    plan_hash = sha(plan_file)
    require(sha(RECEIPT) == RECEIPT_SHA == plan['original_control_receipt_sha256'], 'F41 receipt linkage')
    require(report['status'] == 'complete' and report['plan_sha256'] == plan_hash and
            plan['seeds'] == list(SEEDS) and plan['arms'] == list(ARMS) and
            plan['runtime']['backend'] == 'cpu' and plan['external_spend_usd'] == 0, 'Training report/plan')
    require(plan['script_sha256'] == sha(ROOT / 'scripts/train-recent-opponents.py'), 'Training source digest')
    receipt_files = read(RECEIPT)['evidence_files']
    checkpoints = {}
    stream_totals = defaultdict(Counter)
    overall = Counter()
    telemetry_keys = ('games', 'terminal', 'cutoff', 'wins', 'losses', 'ties', 'decisions', 'accepted_decisions',
                      'rejected_attempts', 'rejected_selected_rows', 'selected_rows', 'collected_rows', 'excluded_rows')
    snapshot_order = [64 * ((i % 64) % (1 + i // 64)) for i in range(256)]
    require(snapshot_order == plan['recent_snapshot_order'], 'Incorrect recent-opponent rotation')
    cell_reports = {}
    for seed in SEEDS:
        start_dir = ROOT / 'artifacts/runs/f41-teacher-revival-v1' / str(seed) / 'control/checkpoints/256'
        start = checkpoint(start_dir)
        require(all(receipt_files[str(path.relative_to(ROOT))] == sha(path)
                    for path in (start_dir / 'latest.json', start['archive'])), f'F41 frozen files differ {seed}')
        admission = plan['inputs'][str(seed)]
        require(all(start[key] == admission['f41'][key] for key in ('state_hash', 'parameter_hash', 'metadata')),
                f'F41 start identity {seed}')
        for arm in ARMS:
            cell = training / str(seed) / arm
            result = read(cell / 'result.json')
            check_cell = f'{seed}/{arm}'
            require(result == report['seeds'][str(seed)][arm] and result['seed'] == seed and result['arm'] == arm,
                    f'Training cell report {check_cell}')
            require(result['initial_state_hash'] == start['state_hash'] and result['initial_parameter_hash'] == start['parameter_hash']
                    and result['initial_stream_cursors'] == start['metadata']['stream_cursors'], f'Original state or cursor {check_cell}')
            ledger_path = cell / 'cohorts.jsonl'
            rows = list(read_lines(ledger_path))
            require(len(rows) == 256 and sha(ledger_path) == result['cohort_records_sha256'], f'Training ledger {check_cell}')
            snapshots = {0: start['parameter_hash']}
            cursors = dict(result['initial_stream_cursors'])
            streams = defaultdict(Counter)
            current_steps = start['metadata']['optimizer_step']
            require(current_steps == 2048, f'Wrong Adam start {check_cell}')
            for rel, row in enumerate(rows):
                abs_cohort = 256 + rel
                increment = row['optimizer_step'] - current_steps
                require(row['cohort'] == rel and row['absolute_cohort'] == abs_cohort and increment == 8 and
                        len(row['metrics']) == increment, f'Optimizer budget at {check_cell}/{rel}')
                current_steps = row['optimizer_step']
                label = 'tactical' if arm == 'control' else 'recent'
                require(set(row['streams']) == {'self_play', 'frozen_f32', label}, f'Streams at {check_cell}/{rel}')
                for stream, stats in row['streams'].items():
                    ckey = 'tactical' if stream == 'recent' else stream
                    quota = 512 if ckey == 'tactical' else 256
                    require(stats['selected_rows'] == quota and stats['excluded_rows'] + quota == stats['collected_rows'] and
                            stats['excluded_rows'] >= 0 and stats['games'] == stats['next_episode'] - stats['first_episode'] and
                            stats['first_episode'] == cursors[ckey] and stats['games'] > 0 and
                            stats['games'] == stats['terminal'] + stats['cutoff'] and
                            stats['terminal'] == stats['wins'] + stats['losses'] + stats['ties'] and
                            stats['decisions'] == stats['accepted_decisions'] + stats['rejected_attempts'],
                            f'Invalid stream accounting at {check_cell}/{rel}/{stream}')
                    cursors[ckey] = stats['next_episode']
                    streams[stream].update({k:stats[k] for k in telemetry_keys})
                    if stream == 'recent':
                        expected_snapshot = snapshot_order[rel]
                        require(stats['snapshot_cohort'] == expected_snapshot and
                                stats['opponent_parameter_hash'] == snapshots[expected_snapshot],
                                f'Wrong historical opponent at {check_cell}/{rel}')
                    if stream == 'frozen_f32':
                        require(stats['opponent_parameter_hash'] == admission['frozen_f32']['parameter_hash'],
                                f'Wrong F32 opponent at {check_cell}/{rel}')
                overall['cohorts'] += 1
                overall['optimizer_steps'] += increment
                if (rel + 1) % 64 == 0:
                    folder = cell / 'checkpoints' / str(abs_cohort + 1)
                    ck = checkpoint(folder)
                    meta = ck['metadata']
                    require(ck['parameter_hash'] == row['parameter_hash_after'] and
                            meta['input_hash'] == plan_hash and meta['arm'] == arm and meta['seed'] == seed and
                            meta['cohorts'] == abs_cohort + 1 and meta['optimizer_step'] == current_steps and
                            meta['selected_rows'] == (abs_cohort + 1) * 1024 and meta['stream_cursors'] == cursors and
                            meta['next_episode'] == sum(cursors.values()) and
                            meta['starting_parameter_hash'] == start['parameter_hash'] and
                            meta['starting_state_hash'] == start['state_hash'], f'Wrong saved state at {folder}')
                    snapshots[rel + 1] = ck['parameter_hash']
            require(current_steps == result['optimizer_step'] == 4096 and result['final_stream_cursors'] == cursors and
                    result['final_state_hash'] == ck['state_hash'] and result['final_parameter_hash'] == ck['parameter_hash'] and
                    result['checkpoint_pointer_sha256'] == ck['pointer_sha'], f'Final state identity {check_cell}')
            for stream, totals in streams.items():
                require(all(v == result['stream_counts'][stream][k] for k,v in totals.items()),
                        f'Training stream total {check_cell}/{stream}')
                stream_totals[stream].update(totals)
            if arm == 'challenger':
                overall['sampled_opponent_actions_verified'] += replay_opponent_examples(start_dir, cell, seed, rows)
            checkpoints[(seed, arm)] = {'parameter_hash': ck['parameter_hash'], 'state_hash': ck['state_hash'],
                'checkpoint_pointer_sha256': ck['pointer_sha'], 'checkpoint_sha256': sha(ck['archive']),
                'result_sha256': sha(cell / 'result.json')}
            cell_reports[check_cell] = {k:result[k] for k in ('stream_counts','collection_seconds','update_seconds','seconds')}
            for key in ('collection_seconds','update_seconds','seconds'):
                overall[key] += result[key]
    overall['selected_rows'] = sum(st['selected_rows'] for st in stream_totals.values())
    overall['presentations'] = overall['selected_rows'] * plan['ppo']['epochs']
    require((overall['cohorts'], overall['optimizer_steps'], overall['selected_rows'], overall['presentations']) ==
            (1536, 12288, 1572864, 3145728), 'Overall training budget')
    require(overall['sampled_opponent_actions_verified'] == 48, 'Opponent action replay count')
    require(all(overall[k] == report[rk] for k, rk in [('cohorts', 'new_cohorts'), ('optimizer_steps','optimizer_steps'),
                ('selected_rows','selected_rows'), ('presentations','presentations')]) and
            np.isclose(overall['seconds'], report['measured_cell_seconds']), 'Overall report differs')
    return {**overall, 'execution_seconds': overall['seconds'], 'streams':dict(stream_totals), 'cells':cell_reports,
            'plan_sha256':plan_hash, 'report_sha256':sha(report_file)}, checkpoints


def save_report(path, content):
    if path.exists():
        require(path.read_text() == content, f'Conflicting existing report {path}')
        return
    with path.open('x') as f:
        f.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=TRAINING)
    parser.add_argument('--evaluation', type=Path, default=ROOT / 'artifacts/runs/f48-recent-opponents-evaluation-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/reviews/f48-recent-opponents')
    args = parser.parse_args()
    training, evaluation, output = (p.resolve() for p in (args.training, args.evaluation, args.output))
    train, checkpoints = check_training(training)
    forbidden = historical_keys()
    panels = {}
    for opponent in PANELS:
        folder = evaluation / opponent
        plan = read(folder / 'plan.json')
        require(plan['training_plan_sha256'] == train['plan_sha256'] and
                plan['training_report_sha256'] == train['report_sha256'] and
                plan['schedules_sha256'] == sha(evaluation / 'schedules.json'), f'Evaluation linkage {opponent}')
        panels[opponent] = read_panel(folder, opponent, checkpoints, forbidden)
    analysis = {'training':train, 'panels':panels, 'screen':screen(panels), 'bootstrap_draws':BOOTSTRAPS,
                'bootstrap_seed':BOOTSTRAP_SEED, 'paid_compute_usd':0}
    output.mkdir(parents=True, exist_ok=True)
    save_report(output / 'summary.json', json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + '\n')
    save_report(output / 'RESULTS.md', render(analysis, training, evaluation, output))
    print(json.dumps(analysis['screen']))
    print(output / 'RESULTS.md')


if __name__ == '__main__':
    main()
