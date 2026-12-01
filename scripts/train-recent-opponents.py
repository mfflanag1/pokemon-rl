"""Local matched PPO continuation from each F41 control. No external services."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from pokemon_full.learner import parameter_hash
from pokemon_full_train.learning import SIDES, derived_seed
from pokemon_full_train.storage import ROOT, atomic_json, digest, runtime
from pokemon_sampling_diagnostic.common import F41_RECEIPT, RECEIPT_SHA, SEEDS, load_cell, read
from pokemon_structured_policy.actor import batched_actor
from pokemon_structured_policy.checkpoint import load, load_f32, save
from pokemon_structured_policy.common import admit_games, state_hash
from pokemon_structured_policy.learning import optimize_batch
from pokemon_teacher_assisted.collector import Pool
from pokemon_teacher_revival.campaign import annotate_selection
from pokemon_transfer.common import select

NS = 'f48-recent-opponents-v1'
ARMS = ('control', 'challenger')
CHUNK = 8
COHORTS = 256
BLOCK = 64
STREAMS = ('self_play', 'frozen_f32', 'tactical')
DEFAULT_OUTPUT = ROOT / 'artifacts/runs/f48-recent-opponents-training-v1'


def snapshot_for(cohort):
    """Balance opponent uses across the released snapshots in each 64-cohort block."""
    return BLOCK * ((cohort % BLOCK) % (1 + cohort // BLOCK))


def seed_for(role, *coords):
    return derived_seed(NS + '-' + role, *coords)


class RecentPool(Pool):
    """Reuse the external-opponent slot, including one-sided GAE and row selection."""
    recent_parameters = None
    want_example = False
    example = None

    def _requests(self, commands, slots, episodes, profile):
        if self.recent_parameters is None or not commands:
            return super()._requests(commands, slots, episodes, profile)
        # The Episode uses its external action slot. The simulator supplies no
        # tactical advice. Each frozen opponent sees only its own view and history.
        commands = [(slot, op, {**payload, 'tactical_side': None} if op == 'start' else payload)
                    for slot, op, payload in commands]
        super()._requests(commands, slots, episodes, profile)
        active = []
        for slot, _, _ in commands:
            ep = episodes[slots[slot]]
            foe = 1 - SIDES.index(ep.learner_side)
            side = SIDES[foe]
            if ep.frame['outcome'] is None and any(ep.frame['players'][side]['mask']):
                active.append((ep, foe))
        if not active:
            return
        players = [ep.frame['players'][SIDES[i]] for ep, i in active]
        histories = [ep.frame['observable_history'][SIDES[i]] for ep, i in active]
        seeds = [ep.seeds[i] for ep, i in active]
        counters = [ep.counts[i] for ep, i in active]
        outs = batched_actor(self.recent_parameters, players, histories, seeds, counters,
                             len(self.workers), self.catalog)
        for (ep, i), out in zip(active, outs):
            ep.frame = {**ep.frame, 'tactical_actions': {SIDES[i]: out[2]}}
        if self.want_example and self.example is None:
            self.example = dict(player=players[0], history=histories[0], seed=seeds[0],
                                counter=counters[0], action=outs[0][2], episode=active[0][0].episode)


def collect_stream(pool, params, seed, absolute, first, label, snapshot, snapshot_hash, quarantine):
    opponent = None if label == 'self_play' else 'tactical' if label == 'recent' else label
    stream_key = 'tactical' if label == 'recent' else label
    quota = 512 if stream_key == 'tactical' else 256
    cursor, eligible = first, 0
    collected = []
    pool.recent_parameters = snapshot
    pool.example = None
    pool.want_example = label == 'recent' and absolute % BLOCK in (0, 1, 2, 3)
    begun = time.perf_counter()
    while eligible < quota:
        if cursor + CHUNK - first > 64:
            raise ValueError('Complete-game collection exceeded inherited 64-game stream cap')
        specs = [dict(seed=seed_for('teams', seed, stream_key), episode=i, max_turns=240,
                      split='train', swap=False, opponent=opponent,
                      learner_side='p2' if i % 2 else 'p1',
                      actor_seed=seed_for('actor', seed, stream_key)) for i in range(cursor, cursor + CHUNK)]
        chunk, _ = pool.collect(params, specs)
        if len(chunk) != CHUNK:
            raise ValueError('Incomplete rollout chunk')
        admit_games([g for _, g in chunk], 'train', quarantine)
        for spec, (rows, game) in zip(specs, chunk):
            if any(game[k] != spec[k] for k in ('episode', 'learner_side', 'opponent', 'swap')):
                raise ValueError('Rollout identity mismatch')
            if len(rows) != game['eligible_learner_rows'] or len(rows) != len(game['actor_trace']):
                raise ValueError('Learner row count mismatch')
            if opponent is not None and any(row['trajectory'] != SIDES.index(spec['learner_side']) for row in rows):
                raise ValueError('Opponent decision entered PPO')
            if label == 'recent':
                game['opponent'] = 'recent'
        collected.extend(chunk)
        eligible += sum(len(rows) for rows, _ in chunk)
        cursor += CHUNK
    batch, selection = select(collected, seed_for('selection', seed, stream_key), absolute, quota)
    rejections = annotate_selection(collected, selection)
    stats = Counter(games=len(collected), selected_rows=quota, collected_rows=eligible, excluded_rows=eligible-quota,
                    decisions=0, terminal=0, cutoff=0, wins=0, losses=0, ties=0,
                    accepted_decisions=0, rejected_attempts=0, rejected_selected_rows=0)
    stats.update(rejections)
    for _, game in collected:
        outcome = game['outcome']
        stats['decisions'] += game['decisions']
        stats['accepted_decisions'] += game['accepted_decisions']
        if outcome['kind'] == 'terminal':
            stats['terminal'] += 1
            stats[{0: 'losses', .5: 'ties', 1: 'wins'}[outcome['rewards'][game['learner_side']]]] += 1
        else:
            stats['cutoff'] += 1
    if stats['terminal'] + stats['cutoff'] != stats['games'] or stats['accepted_decisions'] + stats['rejected_attempts'] != stats['decisions']:
        raise ValueError('Game or acceptance accounting mismatch')
    info = {**stats, 'first_episode':first, 'next_episode':cursor,
            'selected_batch_sha256':selection['selected_batch_sha256'],
            'collection_seconds':time.perf_counter() - begun}
    if label == 'recent':
        info.update(snapshot_cohort=snapshot_for(absolute-COHORTS), opponent_parameter_hash=snapshot_hash)
    return batch, info, stats, pool.example


def make_plan(inputs):
    return dict(schema_version=NS, seeds=list(SEEDS), arms=list(ARMS), runtime=runtime(),
                workers=8, chunk_games=CHUNK, target_new_cohorts=COHORTS, max_turns=240,
                stream_rows=dict(self_play=256, frozen_f32=256, tactical_or_recent=512),
                chunking='both arms inherit episode cursors; same fresh schedule/selection keys per stream',
                recent_snapshot_order=[snapshot_for(i) for i in range(COHORTS)],
                ppo=dict(optimizer='inherited Adam', epochs=2, minibatch_rows=256,
                         total_steps_per_cell=2048, initial_step=2048, final_step=4096),
                namespace=NS, script_sha256=digest(Path(__file__)), inputs=inputs,
                original_control_receipt_sha256=RECEIPT_SHA,
                external_spend_usd=0, external_network_used=False)


def run_cell(root, plan_sha, seed, arm, start, frozen, cat, quarantine):
    params, optimizer, identity = start
    starting_hash = identity['parameter_hash']
    cursors = dict(identity['metadata']['stream_cursors'])
    initial_cursors = cursors.copy()
    if int(optimizer[2]) != 2048 or set(cursors) != set(STREAMS):
        raise ValueError('Unexpected F41 checkpoint optimizer or cursors')
    folder = root / str(seed) / arm
    if (folder / 'result.json').exists():
        result = read(folder / 'result.json')
        saved, opt, _ = load(folder/'checkpoints/512', {'input_hash':plan_sha, 'seed':seed, 'arm':arm, 'cohorts':512})
        if (result['final_state_hash'] != state_hash(saved, opt)
                or result['initial_state_hash'] != identity['state_hash']
                or result['cohort_records_sha256'] != digest(folder/'cohorts.jsonl')
                or result['checkpoint_pointer_sha256'] != digest(folder/'checkpoints/512/latest.json')):
            raise ValueError('Completed cell identity changed')
        return result
    # Do not silently rerun interrupted cells. Completed cell results are reusable.
    folder.mkdir(parents=True, exist_ok=False)
    snapshots = {0:(params, starting_hash)}
    streams = {}
    update_seconds = collection_seconds = 0.
    started = time.perf_counter()
    with RecentPool(folder/'workers', 8, cat, frozen) as pool, (folder/'cohorts.jsonl').open('x', buffering=1) as ledger:
        pool.f32_hash = parameter_hash(frozen)
        for cohort in range(COHORTS):
            absolute = COHORTS + cohort
            labels = ['self_play', 'frozen_f32', 'recent' if arm == 'challenger' else 'tactical']
            batches, strata = [], {}
            for label in labels:
                key = 'tactical' if label == 'recent' else label
                snapshot, shash = snapshots[snapshot_for(cohort)] if label == 'recent' else (None,None)
                batch, info, stats, example = collect_stream(pool, params, seed, absolute, cursors[key],
                                                            label, snapshot, shash, quarantine)
                if example is not None:
                    atomic_json(folder/'opponent-examples'/f'{cohort:03d}.json',
                                {**example,'snapshot_cohort':snapshot_for(cohort),'parameter_hash':shash})
                if label == 'frozen_f32':
                    info['opponent_parameter_hash'] = pool.f32_hash
                batches.append(batch)
                strata[label] = info
                cursors[key] = info['next_episode']
                streams.setdefault(label, Counter()).update(stats)
                collection_seconds += info['collection_seconds']
            batch = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
            if len(batch['actions']) != 1024:
                raise ValueError('PPO batch quota mismatch')
            update_start = time.perf_counter()
            optimizer_seed = seed_for('optimizer', seed, absolute)
            params, optimizer, metrics = optimize_batch(params, optimizer, batch, optimizer_seed)
            elapsed = time.perf_counter() - update_start
            update_seconds += elapsed
            if int(optimizer[2]) != 8*(absolute+1) or len(metrics) != 8:
                raise ValueError('PPO optimizer budget mismatch')
            phash = parameter_hash(params)
            entry = dict(cohort=cohort, absolute_cohort=absolute, streams=strata, optimizer_step=int(optimizer[2]),
                         parameter_hash_after=phash, optimizer_seed=optimizer_seed, metrics=metrics,
                         update_seconds=elapsed)
            ledger.write(json.dumps(entry, sort_keys=True, allow_nan=False) + '\n')
            if (cohort+1) % BLOCK == 0:
                meta = dict(input_hash=plan_sha, arm=arm, seed=seed, cohorts=absolute+1,
                            next_episode=sum(cursors.values()), stream_cursors=cursors.copy(),
                            selected_rows=(absolute+1)*1024, starting_parameter_hash=starting_hash,
                            starting_state_hash=identity['state_hash'])
                path = folder / 'checkpoints' / str(absolute+1)
                save(path, params, optimizer, meta)
                saved, so, _ = load(path, meta)
                if state_hash(saved, so) != state_hash(params, optimizer):
                    raise ValueError('Checkpoint round-trip mismatch')
                if arm == 'challenger':
                    snapshots[cohort+1] = (saved, phash)
            if cohort % 8 == 7:
                progress = dict(seed=seed, arm=arm, completed_cohorts=cohort+1, optimizer_step=int(optimizer[2]),
                                elapsed_cell_seconds=time.perf_counter()-started)
                atomic_json(root/'progress.json', progress)
                if (cohort+1) % 32 == 0:
                    print(progress, flush=True)
    result = dict(seed=seed, arm=arm, initial_parameter_hash=starting_hash, initial_state_hash=identity['state_hash'],
                  final_parameter_hash=phash, final_state_hash=state_hash(params, optimizer), optimizer_step=int(optimizer[2]),
                  checkpoint_pointer_sha256=digest(folder/'checkpoints/512/latest.json'),
                  cohort_records_sha256=digest(folder/'cohorts.jsonl'), initial_stream_cursors=initial_cursors,
                  final_stream_cursors=cursors, stream_counts={label:dict(stats) for label,stats in streams.items()},
                  collection_seconds=collection_seconds, update_seconds=update_seconds, seconds=time.perf_counter()-started)
    atomic_json(folder/'result.json',result)
    return result


def setup():
    if digest(F41_RECEIPT) != RECEIPT_SHA:
        raise ValueError('F41 receipt digest changed')
    loaded, inputs = {}, {}
    for seed in SEEDS:
        start = load_cell(seed,'control_greedy')
        frozen, cat, frozen_id = load_f32(seed)
        loaded[seed] = (start, frozen, cat)
        inputs[str(seed)] = dict(f41=start[2], frozen_f32=frozen_id)
    return loaded, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--check', action='store_true', help='check archived observations and snapshot rotation; zero games')
    args = parser.parse_args()
    loaded, inputs = setup()
    if args.check:
        check_fixture(loaded)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = make_plan(inputs)
        if plan['runtime']['backend'] != 'cpu' or plan['runtime']['x64']:
            raise ValueError('This pilot requires local FP32 CPU')
        if (root/'plan.json').exists():
            if plan != read(root/'plan.json'):
                raise ValueError('Cannot reuse an output with different inputs')
        else:
            atomic_json(root/'plan.json',plan)
        ph = digest(root/'plan.json')
        quarantine = set(read(ROOT/'contracts/teacher-revival-v1/plan.json')['quarantined_team_keys'])
        results = {}
        for seed in SEEDS:
            start, frozen, cat = loaded[seed]
            results[str(seed)] = {}
            # Alternate arm order across seeds to distribute wall-time conditions.
            for arm in ARMS if seed != SEEDS[1] else reversed(ARMS):
                result = run_cell(root, ph, seed, arm, start, frozen, cat, quarantine)
                results[str(seed)][arm] = result
        atomic_json(root/'report.json', dict(status='complete', plan_sha256=ph, seeds=results,
                    new_cohorts=6*COHORTS, optimizer_steps=6*COHORTS*8,
                    selected_rows=6*COHORTS*1024, presentations=6*COHORTS*2048,
                    measured_cell_seconds=sum(r['seconds'] for arms in results.values() for r in arms.values())))


def check_fixture(loaded):
    """Exercise the single-sided rollout seam with archived real observations."""
    from unittest.mock import patch
    from pokemon_teacher_assisted.collector import Episode
    start, _, cat = loaded[7103]
    source = ROOT/'artifacts/runs/f41-control-foul-play-local-v1/7103/00-p1/transcript.jsonl'
    source_params = start[0]
    old_params, _, _ = load(ROOT/'artifacts/runs/f41-teacher-revival-v1/7103/control/checkpoints/0')
    if parameter_hash(source_params) == parameter_hash(old_params):
        raise ValueError('Fixture snapshots should differ')
    for cohort in (0, 63, 64, 65, 127, 128, 129, 130, 192, 193, 194, 195, 255):
        expected = list(range(0, (cohort//BLOCK + 1)*BLOCK, BLOCK))
        if snapshot_for(cohort) != expected[(cohort%BLOCK) % len(expected)]:
            raise ValueError('Incorrect snapshot rotation')
    with source.open() as stream:
        frame = json.loads(next(stream))['frame']
    pool = RecentPool.__new__(RecentPool)
    pool.workers, pool.catalog, pool.want_example = [None]*8, cat, True
    for learner in SIDES:
        foe = SIDES[1-SIDES.index(learner)]
        ep = Episode(seed=1, episode=0, max_turns=240, split='train', learner_side=learner, opponent='tactical')
        ep.frame = frame
        pool.recent_parameters, pool.example = old_params, None
        # Node already generated the archived test projection; check the exact
        # request routing and action-injection code without launching workers.
        with patch.object(Pool, '_requests', autospec=True) as parent:
            pool._requests([(0,'start',ep.start)],{0:0},[ep],Counter())
            if parent.call_args.args[1][0][2]['tactical_side'] is not None:
                raise ValueError('Requested tactical advice for learned opponent')
        players = [frame['players'][s] for s in SIDES]
        histories = [frame['observable_history'][s] for s in SIDES]
        outs = batched_actor(source_params,players,histories,ep.seeds,ep.counts,16,cat)
        command = ep.advance(outs)
        example = pool.example
        alternate = batched_actor(old_params,[frame['players'][foe]],[frame['observable_history'][foe]],
                                  [ep.seeds[SIDES.index(foe)]],[0],8,cat)[0][2]
        if (not example or example['player']['side'] != foe or command[1]['actions'][foe] != alternate
                or len(ep.rows) != 1 or ep.rows[0]['trajectory'] != SIDES.index(learner)):
            raise ValueError('Frozen-opponent side/history/row isolation failed')
    print('Both seats passed snapshot-action recomputation and learner-only PPO row checks; zero games.', flush=True)


if __name__ == '__main__':
    main()
