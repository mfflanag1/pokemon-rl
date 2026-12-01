"""F50 seat-swapped match, frozen F41 neural tie-break versus identical unaided search."""
import json
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor
import jax
import numpy as np
from pokemon_full.policy import distribution
from pokemon_sampling_diagnostic.common import load_cell
from pokemon_sampling_diagnostic.preparation import catalog
from pokemon_structured_policy.features import encode_packed, FEATURES
from pokemon_structured_policy.network import forward


@jax.jit
def probabilities(parameters, x, mask):
    logits, _ = forward(parameters, x)
    return distribution(logits, mask)[0]

from pokemon_full_train.learning import derived_seed
from pokemon_full_train.storage import ROOT, atomic_json, digest
from pokemon_teacher_runtime.transport import JsonWorker

OUT = ROOT / 'artifacts/runs/f50-neural-search-tiebreak-v1'
NODE = 'packages/search-match/hybrid-worker.mjs'
MODULES = {'hybrid': 'pokemon_hybrid_search', 'search': 'pokemon_teacher_revival.teacher'}
SIDES = ('p1', 'p2')
NS = 'f50-neural-search-tiebreak-v1'


def plan(checkpoint):
    seed = derived_seed(NS, 'teams')
    jobs = [dict(seed=seed, episode=i, split='development', swap=False) for i in range(64)]
    lines = subprocess.run(['node', 'packages/teacher-assisted/schedules.mjs'], cwd=ROOT, check=True,
                           input=json.dumps(jobs), text=True, capture_output=True).stdout.splitlines()
    families = [json.loads(line) for line in lines]
    forbidden = set(json.loads((ROOT / 'contracts/policy-reset-v1/external.json').read_text())['quarantined_team_keys'])
    for group in json.loads((ROOT / 'artifacts/runs/f48-recent-opponents-evaluation-v1/schedules.json').read_text())['panels'].values():
        forbidden.update(t['team_key'] for f in group for t in f['teams'])
    prior = json.loads((ROOT / 'artifacts/runs/f41-control-foul-play-local-v1/plan.json').read_text())
    forbidden.update(t['team_key'] for f in prior['families'] for t in f['teams'])
    previous = json.loads((ROOT/'artifacts/runs/f49-search-match-v1/plan.json').read_text())
    forbidden.update(t['team_key'] for f in previous['families'] for t in f['teams'])
    assert len(families) == 64
    for job, f in zip(jobs, families):
        assert all(job[k] == f[k] for k in job) and len(f['teams']) == 2
        for t in f['teams']:
            assert t['partition'] == 'development' and t['team_key'] not in forbidden
            forbidden.add(t['team_key'])
    return dict(families=families, modules=MODULES, turns=240, search_time_ms=100, search_threads=1,
                parallel_games=4, search_parallelism_per_game=1, simultaneous_choices=True, checkpoint=checkpoint,
                rule='Highest frozen policy probability within native retained set. Exact ties retain native draw when possible, then native mass order.',
                showdown=json.loads((ROOT/'showdown.pin.json').read_text())['commit'],
                pin_sha256=digest(ROOT/'packages/external-benchmark/pin.json'),
                source_sha256={str(q.relative_to(ROOT)):digest(q) for q in [ROOT/NODE, ROOT/'python/pokemon_hybrid_search.py', ROOT/'python/pokemon_teacher_revival/teacher.py',
                        ROOT/'python/pokemon_teacher_legality/teacher.py', ROOT/'python/pokemon_teacher_legality/selection.py',
                        Path(__file__).resolve()]},
                scoring='Win=1, tie=0.5. Failures and turn cutoffs unresolved on [0,1]. Bootstrap over team pairs.')


def game(f, candidate, folder, reference, parameters, cat):
    folder.mkdir(parents=True, exist_ok=False)
    policies = {s:'hybrid' if s==candidate else 'search' for s in SIDES}
    counts, latency, budgets = Counter(), Counter(), Counter()
    status, score, error, turns = 'failed', None, None, None
    phase = 'start'
    started = time.monotonic()
    with ExitStack() as stack:
        def worker(argv, name):
            return stack.enter_context(JsonWorker(argv, folder/(name+'.stderr')))
        engine = worker(['node', NODE], 'showdown')
        bots = {}
        for side, name in policies.items():
            bots[side] = worker([str(ROOT/'.venv-f34-external/bin/python'), '-m', MODULES[name]], name)
            bots[side].request('start', side=side, seed=derived_seed(NS,'search',f['episode'],side),search_time_ms=100)
        bundle = engine.request('start', seed=f['seed'],episode=f['episode'],hybrid_side=candidate)
        proof = bundle['provenance']
        assert proof['teams']==f['teams'] and proof['seed']==f['mechanics_seed'] and proof['reference_commit']==reference
        with (folder/'events.jsonl').open('x', buffering=1) as events:
            for step in range(2000):
                seats = bundle['seats']
                if not bundle['outcome'] and all(v['phase']=='move' and v['turn']>=240 for v in seats.values()):
                    bundle=engine.request('cutoff')
                events.write(json.dumps({'frame':bundle})+'\n')
                if bundle['outcome']:
                    outcome=bundle['outcome']
                    turns=outcome['turns']
                    if outcome['kind']=='terminal':
                        score=outcome['rewards'][candidate]
                        status={0:'loss',1:'win',.5:'tie'}[score]
                    else:
                        assert outcome['kind']=='administrative_cutoff'
                        status='cutoff'
                    break
                actions, ids = {}, {}
                for s in SIDES:
                    name=policies[s]
                    v=seats[s]
                    env=v['input']
                    phase=f"{name} {v['phase']} on turn {v['turn']}"
                    assert env['side']==s and bool(any(v['mask']))==env['pending']
                    args={'input':env}
                    args.update(legal_mask=v['mask'],request_id=env['request_id'])
                    before=time.monotonic()
                    if s==candidate:
                        args['scores'] = []
                        if 'observation' in v:
                            obs = v['observation']
                            x, mask = encode_packed(obs['player'], cat, obs['history'])
                            assert list(mask)==v['mask']
                            args['scores'] = np.asarray(probabilities(parameters, x[None], mask[None]))[0].tolist()
                    inference_seconds = time.monotonic()-before if s==candidate and 'observation' in v else 0
                    try:
                        decision=bots[s].request('choose',**args)
                    except (RuntimeError, TimeoutError) as exc:
                        error=f'{phase}: {exc}'
                        break
                    dt=time.monotonic()-before
                    events.write(json.dumps({'step':step,'side':s,'reply':decision,'seconds':dt,'policy_seconds':inference_seconds,
                                             'scores':args.get('scores')})+'\n')
                    if not env['pending']:
                        assert decision=={'waiting':True}
                        continue
                    assert decision['request_id']==env['request_id']
                    a=decision['action']
                    counts[name]+=1
                    latency[name]+=dt
                    budgets[name]+=decision['configured_search_total_ms']
                    if type(a) is not int or not 0<=a<14 or not v['mask'][a]:
                        error=f'{phase}: illegal action {a}'
                        break
                    actions[s]=a
                    ids[s]=env['request_id']
                if error:
                    events.write(json.dumps({'error':error})+'\n')
                    break
                bundle=engine.request('step', actions=actions, request_ids=ids)
                assert {r['side'] for r in bundle['submitted']}==set(actions)
                for r in bundle['submitted']:
                    s=r['side']
                    if not r['accepted']:
                        counts[policies[s]+'_rejected']+=1
                    bots[s].request('feedback',request_id=ids[s],accepted=r['accepted'])
            else:
                error='2000 decision-group limit'
    row=dict(family=f['episode'], candidate=candidate,status=status,score=score,error=error,turns=turns,
             seconds=time.monotonic()-started,counts=dict(counts),decision_seconds=dict(latency),
             configured_ms=dict(budgets),events_sha256=digest(folder/'events.jsonl'))
    atomic_json(folder/'result.json',row)
    return row


def main():
    parameters, _, checkpoint = load_cell(7103, 'control_greedy')
    cat = catalog()
    probabilities(parameters, np.zeros((1,FEATURES),np.float32),np.ones((1,14),bool)).block_until_ready()
    config=plan(checkpoint)
    OUT.mkdir(exist_ok=False)
    atomic_json(OUT/'plan.json',config)
    rows=[]
    started=time.monotonic()
    def play(job):
        f, side = job
        return game(f,side,OUT/f"{f['episode']:02d}-{side}",config['showdown'],parameters,cat)
    jobs = [(f,side) for f in config['families'] for side in SIDES]
    with ThreadPoolExecutor(max_workers=config['parallel_games']) as pool:
        for row in pool.map(play,jobs):
            rows.append(row)
            if row['error'] or len(rows)%8==0:
                print(len(rows),dict(Counter(r['status'] for r in rows)),row['error'],flush=True)
    scores=np.array([float('nan') if r['score'] is None else r['score'] for r in rows]).reshape(64,2)
    draws=np.random.default_rng(49001).integers(0,64,(20000,64))
    lo=np.nan_to_num(scores,nan=0).mean(1)
    hi=np.nan_to_num(scores,nan=1).mean(1)
    timings={}
    for name in MODULES:
        n=sum(r['counts'].get(name,0) for r in rows)
        timings[name]=dict(decisions=n,mean_ms=1000*sum(r['decision_seconds'].get(name,0) for r in rows)/n,
                           mean_configured_search_ms=sum(r['configured_ms'].get(name,0) for r in rows)/n)
    report=dict(outcomes=dict(Counter(r['status'] for r in rows)),score_bounds=[lo.mean(),hi.mean()],
                paired_95=[np.quantile(lo[draws].mean(1),.025),np.quantile(hi[draws].mean(1),.975)],
                timings=timings,seconds=time.monotonic()-started,plan_sha256=digest(OUT/'plan.json'),games=rows)
    atomic_json(OUT/'report.json',report)
    print({k:v for k,v in report.items() if k!='games'},flush=True)


if __name__=='__main__':
    main()
