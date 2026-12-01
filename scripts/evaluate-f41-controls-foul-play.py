"""Local, frozen-checkpoint Gen 9 Random Battles evaluation against the original F34 Foul Play opponent."""
import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon_external_benchmark.engineering import run_game
from pokemon_full_train.learning import derived_seed
from pokemon_full_train.storage import ROOT, atomic_json, digest
from pokemon_sampling_diagnostic.actor import batched_actor
from pokemon_sampling_diagnostic.common import F41_RECEIPT, RECEIPT_SHA, SEEDS, load_cell, read
from pokemon_sampling_diagnostic.preparation import catalog

PAIRS = 32
NAMESPACE = 'f41-control-foul-play-local-2026-11-19-v1'
PIN = ROOT / 'packages/external-benchmark/pin.json'


def schedules():
    team_seed = derived_seed(NAMESPACE, 'teams')
    jobs = [dict(seed=team_seed, episode=i, split='development', swap=False) for i in range(PAIRS)]
    result = subprocess.run(['node', 'packages/teacher-assisted/schedules.mjs'], cwd=ROOT,
                            input=json.dumps(jobs), text=True, capture_output=True, check=True)
    families = [json.loads(line) for line in result.stdout.splitlines()]
    if len(families) != PAIRS or any(any(row[k] != v for k, v in job.items()) for job, row in zip(jobs, families)):
        raise ValueError('Unexpected schedule coordinates')
    keys = [t['team_key'] for row in families for t in row['teams'] if t['partition'] == 'development']
    if len(set(keys)) != 2 * PAIRS or len(keys) != 2 * PAIRS:
        raise ValueError('Invalid development team inventory')
    forbidden = set(read(ROOT / 'contracts/policy-reset-v1/external.json')['quarantined_team_keys'])
    for rel in ('f41-teacher-revival/fixed-schedules-v1', 'f42-sampling-diagnostic-preparation/schedules'):
        with (ROOT / 'artifacts/reviews' / rel / 'team-identities.jsonl').open() as f:
            for line in f:
                forbidden.update(t['team_key'] for t in json.loads(line)['teams'])
    for seed in SEEDS:
        old = read(ROOT / 'artifacts/runs/f34-external-final-v1' / str(seed) / 'result.json')
        forbidden.update(t['team_key'] for g in old['games'] for t in g['provenance']['teams'])
    if forbidden.intersection(keys):
        raise ValueError('Selected schedules overlap historical teams')
    return families


def summarize(rows):
    counts = Counter(r['outcome'] for r in rows)
    low = np.array([r['score'] if r['score'] is not None else 0. for r in rows])
    high = np.array([r['score'] if r['score'] is not None else 1. for r in rows])
    groups = np.array([r['family'] for r in rows])
    # The three checkpoints share schedules and each family contributes two seats.
    families = np.unique(groups)
    low_means = np.array([low[groups == i].mean() for i in families])
    high_means = np.array([high[groups == i].mean() for i in families])
    draws = np.random.default_rng(20261119).integers(0, len(families), size=(20000, len(families)))
    return dict(outcomes=dict(counts), scheduled_games=len(rows), team_pairs=len(families),
                score_bounds=[float(low.mean()), float(high.mean())],
                paired_bootstrap_95=[float(np.quantile(low_means[draws].mean(1), .025)),
                                     float(np.quantile(high_means[draws].mean(1), .975))])


def play(out):
    started = time.monotonic()
    if digest(F41_RECEIPT) != RECEIPT_SHA:
        raise ValueError('F41 receipt changed')
    cat = catalog()
    families = schedules()
    loaded = {seed: load_cell(seed, 'control_greedy') for seed in SEEDS}
    reference = read(ROOT / 'showdown.pin.json')['commit']
    pin = read(PIN)
    plan = dict(namespace=NAMESPACE, seeds=SEEDS, pairs=PAIRS, expected_games=len(SEEDS)*PAIRS*2,
                policy='F42 greedy', external_policy='original F34 offline Foul Play',
                opponent_commit=pin['foul_play']['commit'], poke_engine=pin['poke_engine']['version'],
                pin_sha256=digest(PIN), source_sha256=digest(Path(__file__)), showdown_commit=reference,
                battle_turn_cap=240, search_time_ms=100, threads=1, concurrent_games=1,
                pairing='same ordered teams and mechanics seed; exchange agents between p1 and p2',
                uncertainty='20,000 percentile bootstrap draws over team pairs; common families across seeds',
                failures='unresolved and bounded 0..1; never replace a scheduled game',
                checkpoints={str(seed): loaded[seed][2] for seed in SEEDS}, families=families)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'plan.json', plan)
    rows = []
    for family, schedule in enumerate(families):
        # Rotate checkpoint order to spread temporal variation in wall-time search.
        order = SEEDS[family % 3:] + SEEDS[:family % 3]
        for seed in order:
            params = loaded[seed][0]
            for side in ('p1', 'p2'):
                fp_side = 'p2' if side == 'p1' else 'p1'
                fp_seed = derived_seed(NAMESPACE, 'opponent', family, side)
                folder = out / str(seed) / f'{family:02d}-{side}'

                def choose(player, index, history):
                    return batched_actor(params, [player], [history], [0], [index], 2, cat, 'greedy')[0][2]

                row = dict(seed=seed, family=family, learner_side=side)
                try:
                    game = run_game(folder, run_seed=schedule['seed'], episode_index=family, swap=False,
                                    external_side=fp_side, search_time_ms=100, fp_seed=fp_seed, max_turns=240,
                                    learner=choose, learner_uses_history=True, purpose=NAMESPACE)
                except Exception as exc:
                    if not (folder / 'result.json').is_file():
                        raise
                    game = read(folder / 'result.json')
                    if game.get('status') != 'failed':
                        raise
                    row.update(outcome='failed', score=None, error=str(exc))
                else:
                    result = game['outcome']
                    if result['kind'] == 'terminal':
                        score = result['rewards'][side]
                        row.update(outcome={0:'loss', .5:'tie', 1:'win'}[score], score=score)
                    elif result['kind'] == 'administrative_cutoff':
                        row.update(outcome='cutoff', score=None)
                    else:
                        raise ValueError('Unexpected game outcome')
                    row['turns'] = result.get('turns')
                prov = game.get('provenance')
                if prov is not None and (prov['teams'] != schedule['teams'] or prov['seed'] != schedule['mechanics_seed']
                        or prov['reference_commit'] != reference or prov['split'] != 'development'):
                    raise ValueError('Observed game differs from scheduled matchup')
                if row['outcome'] != 'failed' and not prov:
                    raise ValueError('Missing game provenance')
                row.update(result_sha256=digest(folder / 'result.json'), seconds=game['seconds'])
                rows.append(row)
                with (out / 'games.jsonl').open('a') as f:
                    f.write(json.dumps(row, allow_nan=False) + '\n')
                if row['outcome'] == 'failed':
                    print('Unresolved scheduled game:', seed, family, side, row['error'], flush=True)
                if len(rows) % 6 == 0:
                    print(f'{len(rows)}/{plan["expected_games"]} games, family {family+1}/{PAIRS}, '
                          f'{time.monotonic()-started:.0f}s', flush=True)
    report = dict(status='complete' if all(r['outcome'] != 'failed' for r in rows) else 'panel_with_failed_games',
                  plan_sha256=digest(out / 'plan.json'), games_sha256=digest(out / 'games.jsonl'),
                  seconds=time.monotonic()-started, pooled=summarize(rows),
                  seeds={str(s):summarize([r for r in rows if r['seed']==s]) for s in SEEDS})
    atomic_json(out / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    play(parser.parse_args().output.resolve())
