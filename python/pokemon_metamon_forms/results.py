"""Offline, cutoff-aware analysis of the one fixed F45 development screen."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .screen import SHOWDOWN_PIN, canonical, derived_seed, exclusive

CONTROL_SEEDS = (7103, 8209, 9311)
CANDIDATE_LABELS = ('Kakuna34-f45-cpu-forms-v1',)
RESAMPLES = 20000
BOOTSTRAP_SEED = 45261111
FAMILY_ALPHA = .05
EXPECTED = tuple((episode, swap) for episode in range(32) for swap in (False, True))


def fixed_spec(episode, swap):
    return dict(seed=45261109, episode=episode, max_turns=240, split='development',
                swap=swap, opponent='baseline-v1', learner_side='p2' if swap else 'p1')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, *, integer=False):
    require(type(value) in ((int,) if integer else (int, float)) and
            math.isfinite(value) and value >= 0, 'Invalid ' + label)
    return value


def game_bounds(record):
    """Winner-derived score: win=1, loss=0, terminal draw=.5; cutoff=[0,1].

    These are authoritative engine outcomes, not Metamon's shaped recurrent
    reward. The current worker chain emits terminal rewards on this same scale.
    Administrative cutoff reward placeholders are never treated as observations.
    """
    game = record.get('game', record)
    outcome = game['outcome']
    terminal = outcome.get('kind') == 'terminal'
    cutoff = outcome.get('kind') == 'administrative_cutoff'
    require(terminal != cutoff, 'Unknown outcome kind')
    require(record.get('terminal') is terminal and record.get('cutoff') is cutoff,
            'Terminal/cutoff accounting mismatch')
    winner = outcome.get('winner')
    require(record.get('winner') == winner, 'Winner summary mismatch')
    if cutoff:
        require(winner is None and record.get('learner_score') is None,
                'Cutoff must retain an unresolved score')
        return 0., 1., 'cutoff'
    require(winner in (None, 'Full p1', 'Full p2'), 'Unknown terminal winner')
    expected = {side: .5 if winner is None else float(winner == 'Full ' + side)
                for side in ('p1', 'p2')}
    require(outcome.get('rewards') == expected, 'Terminal reward/winner mismatch')
    score = expected[record['spec']['learner_side']]
    require(record.get('learner_score') == score, 'Learner score/winner mismatch')
    return score, score, 'draw' if winner is None else ('win' if score == 1 else 'loss')


def index_records(records, control_seed=None):
    require(len(records) == 64, 'Expected exactly 64 games for each policy')
    indexed = {}
    for record in records:
        spec = record['spec']
        key = (spec.get('episode'), spec.get('swap'))
        require(type(key[0]) is int and type(key[1]) is bool and key in EXPECTED,
                'Unknown fixed schedule identity')
        expected = fixed_spec(*key)
        if control_seed is not None:
            expected['actor_seed'] = derived_seed('f45-control-actor-v1', control_seed, 45261109)
        require(spec == expected, 'Fixed schedule metadata mismatch')
        require(key not in indexed, 'Duplicate fixed schedule identity')
        game = record.get('game', record)
        provenance = game['provenance']
        require(provenance.get('reference_commit') == SHOWDOWN_PIN and
                provenance.get('split') == 'development' and provenance.get('swap') is key[1] and
                provenance.get('scenario', {}).get('episode_index') == key[0] and
                len(provenance.get('teams', [])) == 2 and
                all(t.get('partition') == 'development' for t in provenance['teams']),
                'Simulator provenance mismatch')
        require(provenance.get('episode_id') and provenance.get('seed') is not None and
                all(t.get('team_key') and t.get('seed') is not None for t in provenance['teams']),
                'Incomplete simulator provenance')
        number(game.get('decisions'), 'decisions', integer=True)
        require(game.get('accepted_decisions') == game['decisions'], 'Unaccepted game decisions')
        controlled = game.get('candidate_decisions') if control_seed is None else game.get('accepted_controlled_decisions')
        number(controlled, 'controlled decisions', integer=True)
        require(controlled <= game['decisions'], 'Controlled decisions exceed total')
        number(record.get('elapsed_seconds'), 'game wall seconds')
        if control_seed is None:
            require(record.get('worker_cleanup_ok') is True and record.get('rejections') == 0 and
                    record.get('native_timesteps') == controlled, 'Candidate lifecycle accounting mismatch')
            require(record.get('actor_seed') == derived_seed('f45-native-actor-v1', 45261109, *key),
                    'Candidate actor seed mismatch')
            number(record.get('inference_seconds'), 'inference seconds')
        else:
            require(record.get('policy') == f'F41-control-{control_seed}-stochastic', 'Control policy mismatch')
            require(not game.get('unavailable_choices') and game.get('rejected_attempts') == [],
                    'Control contains rejected choices')
            require(all(game.get(k) == spec[k] for k in
                        ('episode', 'swap', 'learner_side', 'split', 'opponent')),
                    'Control inner coordinates mismatch')
        game_bounds(record)
        indexed[key] = record
    require(set(indexed) == set(EXPECTED), 'Missing fixed schedule identity')
    return indexed


def summarize(indexed, control_seed=None):
    counts = Counter()
    lower, upper, terminal_scores = [], [], []
    decisions = controlled = 0
    for key in EXPECTED:
        record = indexed[key]
        lo, hi, kind = game_bounds(record)
        counts[kind] += 1
        lower.append(lo)
        upper.append(hi)
        if kind != 'cutoff':
            terminal_scores.append(lo)
        game = record.get('game', record)
        decisions += game['decisions']
        controlled += (record['candidate_decisions'] if control_seed is None
                       else game['accepted_controlled_decisions'])
    return {'games': 64, 'wins': counts['win'], 'losses': counts['loss'], 'draws': counts['draw'],
        'terminals': len(terminal_scores), 'cutoffs': counts['cutoff'],
        'cutoff_rate': counts['cutoff'] / 64,
        'win_equivalent_bounds': [float(np.mean(lower)), float(np.mean(upper))],
        'fully_observed_score': float(np.mean(lower)) if not counts['cutoff'] else None,
        'terminal_only_score': float(np.mean(terminal_scores)) if terminal_scores else None,
        'decisions': decisions, 'controlled_decisions': controlled,
        'opponent_decisions': decisions - controlled,
        'sum_game_wall_seconds': sum(indexed[k]['elapsed_seconds'] for k in EXPECTED)}


def paired_contrast(candidate, control, indices):
    """Bootstrap paired family differences, retaining both unresolved endpoints."""
    lower, upper = [], []
    for episode in range(32):
        lows, highs = [], []
        for swap in (False, True):
            key = (episode, swap)
            c, k = candidate[key], control[key]
            require(canonical(c['provenance']) == canonical(k['game']['provenance']),
                    'Paired simulator metadata differs')
            cl, cu, _ = game_bounds(c)
            kl, ku, _ = game_bounds(k)
            lows.append(cl - ku)
            highs.append(cu - kl)
        lower.append(float(np.mean(lows)))
        upper.append(float(np.mean(highs)))
    lower, upper = np.asarray(lower), np.asarray(upper)
    require(indices.shape == (RESAMPLES, 32) and np.issubdtype(indices.dtype, np.integer) and
            np.all((indices >= 0) & (indices < 32)), 'Invalid fixed bootstrap indices')
    q = FAMILY_ALPHA / (2 * len(CONTROL_SEEDS))
    sampled_lower, sampled_upper = lower[indices].mean(1), upper[indices].mean(1)
    return {'gain_bounds': [float(lower.mean()), float(upper.mean())],
        'bonferroni_percentile_interval': [float(np.quantile(sampled_lower, q)),
                                         float(np.quantile(sampled_upper, 1 - q))],
        'family_gains': [{'episode': episode, 'lower': float(lower[episode]),
                          'upper': float(upper[episode])} for episode in range(32)],
        'paired_families': 32, 'games_per_family': 2,
        'interval_method': 'paired family percentile bootstrap of lower/upper gain endpoints',
        'per_contrast_two_sided_alpha': FAMILY_ALPHA / len(CONTROL_SEEDS)}


def selection_gate(contrasts, candidate_summary, controls):
    """Predeclared starting-policy screen, never spending/public-play permission."""
    require(len(contrasts) == 3 and [c['control_seed'] for c in contrasts] == list(CONTROL_SEEDS),
            'Selection requires all three fixed contrasts')
    checks = []
    for contrast in contrasts:
        seed = contrast['control_seed']
        checks.append({'control_seed': seed,
            'lower_point_gain_at_least_10pp': contrast['gain_bounds'][0] >= .1,
            'adjusted_lower_bound_positive': contrast['bonferroni_percentile_interval'][0] > 0.,
            'both_cutoff_rates_at_most_5pct': candidate_summary['cutoff_rate'] <= .05 and
                controls[str(seed)]['cutoff_rate'] <= .05})
    for row in checks:
        row['passed'] = all(row[k] for k in ('lower_point_gain_at_least_10pp',
            'adjusted_lower_bound_positive', 'both_cutoff_rates_at_most_5pct'))
    return {'passed': all(row['passed'] for row in checks), 'per_control': checks,
        'complete_valid_comparison_required': True,
        'minimum_lower_point_gain': .1, 'maximum_cutoff_rate': .05,
        'interpretation': 'All three must pass to prefer this starting policy for a separately authorized pilot; failure/inconclusiveness is not proof of no benefit.',
        'spending_or_public_play_authorized': False}


def read_json(path, inventory):
    path = Path(path)
    contents = path.read_bytes()
    inventory.append({'path': str(path.resolve()), 'sha256': hashlib.sha256(contents).hexdigest()})
    return json.loads(contents)


def checked_report(report, *, games, state_key):
    require(report.get('status') == 'passed' and report.get('games') == games and
            report.get('optimizer_steps') == 0 and report.get(state_key) is True,
            'Missing successful frozen screen report')


def analyze(candidate_path, controls_path):
    candidate_path, controls_path = Path(candidate_path), Path(controls_path)
    inventory = []
    read = lambda path: read_json(path, inventory)
    candidate_report, control_report = read(candidate_path/'report.json'), read(controls_path/'report.json')
    checked_report(candidate_report, games=64, state_key='state_unchanged')
    checked_report(control_report, games=192, state_key='all_states_unchanged')
    for report in (candidate_report, control_report):
        require(report.get('engineering') is False and report.get('all_workers_cleaned') is True,
                'Engineering or unclean screen is not a scientific result')
        number(report.get('wall_seconds'), 'stage wall seconds')
        number(report.get('parent_peak_rss_mib'), 'parent peak memory')
    require(control_report.get('completed_seeds') == list(CONTROL_SEEDS), 'Control seed inventory mismatch')
    candidate_launch, control_launch = read(candidate_path/'launch.json'), read(controls_path/'launch.json')
    jobs = [fixed_spec(*key) for key in EXPECTED]
    require(candidate_launch.get('engineering') is False and control_launch.get('engineering') is False and
            candidate_launch.get('specs') == jobs and control_launch.get('shared_specs') == jobs and
            control_launch.get('control_seeds') == list(CONTROL_SEEDS), 'Launch schedule inventory mismatch')
    plan_hash = candidate_launch.get('plan_sha256')
    require(isinstance(plan_hash, str) and len(plan_hash) == 64 and
            plan_hash == control_launch.get('plan_sha256'), 'Screen plan hash mismatch')
    files = sorted(candidate_path.glob('game-*/game.json'))
    require(files == [candidate_path/f'game-{i:03d}'/'game.json' for i in range(64)],
            'Candidate game file inventory mismatch')
    candidate = index_records([read(path) for path in files])
    model = candidate_report.get('model')
    require(model in CANDIDATE_LABELS and all(g.get('policy') == model for g in candidate.values()),
            'Candidate policy/report label mismatch')
    candidate_summary = summarize(candidate)
    for key in ('terminals', 'cutoffs', 'decisions'):
        require(candidate_report.get(key) == candidate_summary[key], 'Candidate report count mismatch: ' + key)
    require(candidate_report.get('candidate_decisions') == candidate_summary['controlled_decisions'],
            'Candidate controlled decision count mismatch')
    inference = sum(g['inference_seconds'] for g in candidate.values())
    require(math.isclose(candidate_report.get('inference_seconds', -1), inference, rel_tol=1e-10, abs_tol=1e-8),
            'Candidate inference cost mismatch')
    candidate_summary['costs'] = {'wall_seconds': candidate_report['wall_seconds'],
        'model_inference_seconds': inference, 'parent_peak_rss_mib': candidate_report['parent_peak_rss_mib'],
        'memory_scope': candidate_report.get('memory_scope'),
        'collection_seconds': None, 'collection_scope': 'Not separately measured by candidate runner'}
    controls, all_profiles, profiles_by_seed = {}, [], {}
    for seed in CONTROL_SEEDS:
        folder = controls_path/str(seed)
        report = read(folder/'report.json')
        checked_report(report, games=64, state_key='state_unchanged')
        require(len(report.get('cleanup', [])) == 8 and all(c.get('ok') is True for c in report['cleanup']),
                'Control cleanup inventory mismatch')
        chunk_files = sorted(folder.glob('games-*.json'))
        require(chunk_files == [folder/f'games-{i:03d}.json' for i in range(0, 64, 8)],
                'Control game chunk inventory mismatch')
        records, profiles = [], []
        for first, path in zip(range(0, 64, 8), chunk_files):
            chunk = read(path)
            expected_specs = [job | {'actor_seed': derived_seed('f45-control-actor-v1', seed, 45261109)}
                              for job in jobs[first:first + 8]]
            require(chunk.get('specs') == expected_specs and len(chunk.get('games', [])) == 8,
                    'Control chunk schedule mismatch')
            require([g['spec'] for g in chunk['games']] == expected_specs, 'Control chunk game order mismatch')
            records.extend(chunk['games'])
            profiles.append(chunk['profile'])
        controls[seed] = index_records(records, seed)
        profiles_by_seed[seed] = profiles
        all_profiles.extend(profiles)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, 32, size=(RESAMPLES, 32))
    control_summaries, contrasts = {}, []
    for seed in CONTROL_SEEDS:
        summary = summarize(controls[seed], seed)
        summary['costs'] = {field: sum(number(p.get(field), field) for p in profiles_by_seed[seed])
                            for field in ('collection_seconds', 'encode_infer_sync_seconds')}
        control_summaries[str(seed)] = summary
        contrasts.append({'control_seed': seed, 'candidate': model,
            'control': f'F41-control-{seed}-stochastic', **paired_contrast(candidate, controls[seed], indices)})
    for source, dest in (('terminal', 'terminals'), ('cutoff', 'cutoffs'),
                         ('decisions', 'decisions'), ('controlled_decisions', 'controlled_decisions')):
        require(control_report.get('counts', {}).get(source) == sum(s[dest] for s in control_summaries.values()),
                'Control aggregate count mismatch: ' + source)
    for field in ('collection_seconds', 'encode_infer_sync_seconds'):
        total = sum(number(p.get(field), field) for p in all_profiles)
        require(math.isclose(control_report.get(field, -1), total, rel_tol=1e-10, abs_tol=1e-8),
                'Control timing mismatch: ' + field)
    return {'schema_version': 'f45-screen-results-v1', 'status': 'passed', 'plan_sha256': plan_hash,
        'candidate': {'policy': model, **candidate_summary}, 'controls': control_summaries,
        'control_stage_costs': {key: control_report.get(key) for key in
            ('wall_seconds', 'collection_seconds', 'encode_infer_sync_seconds', 'parent_peak_rss_mib', 'memory_scope')},
        'contrasts': contrasts, 'evaluation_games': 256, 'optimizer_steps': 0,
        'training_games': 0, 'self_play_games': 0,
        'total_decisions': candidate_summary['decisions'] + sum(s['decisions'] for s in control_summaries.values()),
        'bootstrap': {'resamples': RESAMPLES, 'seed': BOOTSTRAP_SEED, 'family_alpha': FAMILY_ALPHA,
            'family_size': 3, 'shared_resampling_indices': True, 'quantile_method': 'linear',
            'scope': '32 paired schedule families, both seats averaged; all three contrasts dependent'},
        'score_convention': 'Authoritative terminal winner: win=1, loss=0, draw=.5; cutoff score unknown in [0,1]. Native shaped recurrent rewards are not scored.',
        'limitations': ['Cutoff endpoints are identification bounds, not zero-imputed outcomes; terminal-only means are conditional descriptions.',
            'Percentile bootstrap and Bonferroni adjustment are approximate small-panel uncertainty, not a finite-sample coverage guarantee.',
            'Shared candidate and schedules make all three contrasts dependent; differing actions consume mechanics randomness differently.',
            'Model inference and control encode/infer/sync costs measure different scopes; game wall times overlap for parallel controls.',
            'Parent peak RSS excludes workers; peaks must not be summed into total memory.',
            'Familiar development opponent and recurring generation do not establish held-out-team, independent replication, training benefit or public strength.'],
        'selection_gate': selection_gate(contrasts, candidate_summary, control_summaries),
        'selection_or_promotion_gate': 'Starting-policy selection only; no promotion',
        'input_inventory': inventory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.candidate, args.controls)
    exclusive(args.output, result)
    print(json.dumps({'status': result['status'], 'evaluation_games': result['evaluation_games'],
                      'contrasts': len(result['contrasts'])}))


if __name__ == '__main__':
    main()
