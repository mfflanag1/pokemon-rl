"""Fresh seat-swapped local battles against F51 highest-search-mass play."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import subprocess
import time
from pathlib import Path

from pokemon_free_turn import ROOT, RUN, HISTORICAL, attack_slots, features, probability
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker

SIDES=('p1','p2')
N=128
NS='f53-free-turn-v1'


def save(path,data):
    with path.open('x') as f: json.dump(data,f,allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def schedule():
    jobs=[dict(seed=derived_seed(NS,'teams'),episode=i,split='development',swap=False) for i in range(N)]
    lines=subprocess.run(['node','packages/teacher-assisted/schedules.mjs'],cwd=ROOT,input=json.dumps(jobs),
                         capture_output=True,text=True,check=True).stdout.splitlines()
    families=list(map(json.loads,lines))
    forbidden=set(read(ROOT/'contracts/policy-reset-v1/external.json')['quarantined_team_keys'])
    runs=ROOT/'artifacts/runs'
    for old in [*HISTORICAL,'f49-search-match-v1','f41-control-foul-play-local-v1']:
        forbidden.update(t['team_key'] for f in read(runs/old/'plan.json')['families'] for t in f['teams'])
    for panel in read(runs/'f48-recent-opponents-evaluation-v1/schedules.json')['panels'].values():
        forbidden.update(t['team_key'] for f in panel for t in f['teams'])
    assert len(families)==N
    for job,f in zip(jobs,families):
        assert all(f[k]==v for k,v in job.items()) and len(f['teams'])==2
        for t in f['teams']:
            assert t['partition']=='development' and t['team_key'] not in forbidden
            forbidden.add(t['team_key'])
    return families


def play(job,model):
    family,seat=job
    folder=RUN/f"{family['episode']:02d}-{seat}"
    folder.mkdir(exist_ok=False)
    moves=Counter(); interventions=0
    with ExitStack() as stack:
        def worker(argv,name): return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine=worker(['node','packages/search-match/hybrid-worker.mjs'],'showdown')
        bots={}
        for s in SIDES:
            module='pokemon_free_turn_worker' if s==seat else 'pokemon_search_top_mass'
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
                    packet=None
                    if s==seat:
                        if 'observation' in v and v['phase']=='move':
                            p=v['observation']['player']
                            assert p['side']==seat
                            packet=dict(p=probability(model['weights'],features(p)),
                                        threshold=model['threshold'],attack=attack_slots(p))
                        args['scores']=packet
                    reply=bots[s].request('choose',**args)
                    events.write(json.dumps(dict(step=step,side=s,reply=reply,forecast=packet))+'\n')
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
    families=schedule()
    model=read(RUN/'model.json')
    files=['python/pokemon_free_turn.py','python/pokemon_free_turn_worker.py','scripts/run-free-turn.py',
           'scripts/fit-free-turn.py','python/pokemon_search_top_mass.py','packages/search-match/hybrid-worker.mjs']
    plan=dict(families=families,model_sha256=hashlib.sha256((RUN/'model.json').read_bytes()).hexdigest(),
              hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},turn_limit=240,
              parallel_games=6,search_ms=100,intervention=model['rule'],primary_battle='paired win score versus 50%',
              primary_prediction='Brier score for opponent selection on simultaneous move requests with candidate observation')
    save(RUN/'plan.json',plan)
    start=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r in pool.map(lambda j:play(j,model),[(f,s) for f in families for s in SIDES]):
            rows.append(r)
            if len(rows)%32==0: print(len(rows),'games,',sum(x['overrides'] for x in rows),'overrides',flush=True)
    save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__': main()
