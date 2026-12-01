"""Fresh paired F57 match. Reconstruct the F56 training-only fit and verify historical parity."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
import subprocess
import time

import numpy as np
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker
from pokemon_reverse_ridge import ROOT, RUN, recommendation, context as player_context

base = importlib.import_module('run-free-turn')
fork = importlib.import_module('run-switch-forks')
read,save,SIDES = base.read,base.save,base.SIDES
NS = RUN.name
F55 = ROOT/'artifacts/runs/f55-close-attack-v1'
F56 = ROOT/'artifacts/runs/f56-close-attack-forks-v1'


def frozen_model():
    plan, analysis = read(F56/'plan.json'), read(F56/'analysis.json')
    cases = plan['cases']
    rows = analysis['recorded_positions']
    assert [c['id'] for c in cases] == [r['id'] for r in rows]
    train = np.array([c['family'] in plan['train_families'] for c in cases])
    assert int(train.sum()) == 98 and len(plan['train_families']) == 48
    names = plan['features']
    x = np.array([[c['inputs'][k] for k in names] for c in cases])[train]
    y = np.array([np.mean([a-b for a,b in row['scores']]) for row,t in zip(rows,train) if t])
    mean, sd = x.mean(0), x.std(0)
    sd[sd<1e-8] = 1.
    z = (x-mean)/sd
    w = np.linalg.solve(z.T@z + np.eye(len(names))*.25*len(y), z.T@(y-y.mean()))
    model = dict(features=names,base=float(y.mean()),mean=mean.tolist(),scale=sd.tolist(),weights=w.tolist())
    fork.SOURCE = F55
    players, roots = [], []
    last_game = None
    for c in cases:
        if last_game != c['game']:
            frames = fork.frames(c['game'])
            last_game = c['game']
        frame, replies = frames[c['step']]
        players.append(frame['seats'][c['side']]['observation']['player'])
        roots.append(replies[c['side']]['selection']['audit']['retained'])
    raw = subprocess.run(['node','packages/search-match/attack-value.mjs'],input=json.dumps(players),
                         cwd=ROOT,text=True,capture_output=True,check=True)
    errors = []
    for c,row,p,root,proxy in zip(cases,rows,players,roots,json.loads(raw.stdout),strict=True):
        pred = recommendation(root,player_context(p,proxy),model)
        assert pred['inputs']==c['inputs'] and (pred['stay'],pred['switch'])==(c['stay'],c['switch'])
        assert (pred['score']>0) == (row['ridge_score']>0)
        errors.append(abs(pred['score']-row['ridge_score']))
    assert len(errors)==193 and max(errors)<1e-12
    return model,max(errors)


def play(job):
    family,seat=job
    folder=RUN/f"{family['episode']:02d}-{seat}"
    folder.mkdir(exist_ok=False)
    moves=Counter(); interventions=0
    with ExitStack() as stack:
        def worker(argv,name): return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine=worker(['node','packages/search-match/attack-value-worker.mjs'],'showdown')
        bots={}
        for s in SIDES:
            module='pokemon_reverse_ridge' if s==seat else 'pokemon_search_top_mass'
            bots[s]=worker([str(ROOT/'.venv-f34-external/bin/python'),'-m',module],s)
            bots[s].request('start',side=s,search_time_ms=100,seed=derived_seed(NS,'search',family['episode'],s))
        frame=engine.request('start',seed=family['seed'],episode=family['episode'],hybrid_side=seat)
        assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
        with (folder/'events.jsonl').open('x') as events:
            for step in range(2000):
                if not frame['outcome'] and all(v['phase']=='move' and v['turn']>=240 for v in frame['seats'].values()):
                    frame=engine.request('cutoff')
                events.write(json.dumps({'frame':frame})+'\n')
                if frame['outcome']: break
                actions={}; ids={}
                for s in SIDES:
                    v=frame['seats'][s]
                    assert v['input']['side']==s
                    args=dict(input=v['input'],legal_mask=v['mask'],request_id=v['input']['request_id'])
                    context=None
                    if s==seat:
                        if 'observation' in v and v['phase']=='move':
                            p=v['observation']['player']
                            assert p['side']==seat
                            context=player_context(p,v['observation']['tactical'])
                        args['scores']=context
                    reply=bots[s].request('choose',**args)
                    events.write(json.dumps(dict(step=step,side=s,reply=reply,context=context))+'\n')
                    if v['input']['pending']:
                        a=reply['action']
                        assert v['mask'][a] and reply['request_id']==args['request_id']
                        actions[s]=a; ids[s]=args['request_id']; moves[s]+=1
                        if s==seat and reply['selection']['kind']=='native-legal-root':
                            interventions+=int(a!=reply['selection']['audit']['retained'][0]['action'])
                    else: assert reply=={'waiting':True}
                frame=engine.request('step',actions=actions,request_ids=ids)
                assert {r['side']:r['action'] for r in frame['submitted'] if r['accepted']}==actions
                for r in frame['submitted']:
                    bots[r['side']].request('feedback',request_id=r['request_id'],accepted=r['accepted'])
            else: raise RuntimeError('Decision limit')
    outcome=frame['outcome']
    score=outcome['rewards'][seat] if outcome['kind']=='terminal' else None
    row=dict(family=family['episode'],candidate=seat,score=score,outcome=outcome,moves=moves,overrides=interventions,
             events_sha256=hashlib.sha256((folder/'events.jsonl').read_bytes()).hexdigest())
    save(folder/'result.json',row)
    return row


def main():
    model, max_error = frozen_model()
    base.NS = NS
    base.HISTORICAL = [*base.HISTORICAL,'f53-free-turn-v1','f54-attack-value-v1',F55.name]
    families = base.schedule()
    RUN.mkdir(exist_ok=False)
    save(RUN/'model.json',model)
    files = ['scripts/run-reverse-ridge.py','python/pokemon_reverse_ridge.py','python/pokemon_attack_value.py',
             'python/pokemon_free_turn.py','python/pokemon_hybrid_search.py','python/pokemon_search_top_mass.py',
             'python/pokemon_teacher_legality/selection.py','packages/search-match/attack-value-worker.mjs',
             'packages/search-match/attack-value.mjs','packages/showdown-panel/policy.mjs','scripts/run-free-turn.py']
    evidence = [F56/'plan.json',F56/'analysis.json',RUN/'model.json',
                ROOT/'artifacts/runs/f54-attack-value-v1/model.json', ROOT/'artifacts/runs/f53-free-turn-v1/model.json']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*(ROOT/f for f in files),*evidence]}
    plan = dict(families=families,hashes=hashes,turn_limit=240,parallel_games=6,search_ms=100,
                historical_predictions_checked=193, historical_max_absolute_error=max_error,
                rule='On eligible top-switch roots attack iff the original ridge score is <= 0; elsewhere keep the original search leader.',
                primary='Game score vs 50% over all 256 games; 95% percentile bootstrap of whole team pairs, lower/upper bounds for unresolved games. Test superiority if lower limit exceeds 50%.')
    save(RUN/'plan.json',plan)
    start = time.monotonic()
    jobs = [(f,s) for f in families for s in SIDES]
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row in pool.map(play,jobs):
            rows.append(row)
            if len(rows)%64 == 0: print(len(rows),'completed games',flush=True)
    save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
