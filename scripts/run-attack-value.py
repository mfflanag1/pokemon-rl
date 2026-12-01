"""Prospective F54 policy-versus-search match on fresh paired teams."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
import time
from pokemon_attack_value import ROOT,RUN,F53,packet
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker

base=importlib.import_module('run-free-turn')
read,save,SIDES=base.read,base.save,base.SIDES
NS=RUN.name

def play(job,model):
    family,seat=job
    folder=RUN/f"{family['episode']:02d}-{seat}"
    folder.mkdir(exist_ok=False)
    moves=Counter(); interventions=0
    with ExitStack() as stack:
        def worker(argv,name): return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine=worker(['node','packages/search-match/attack-value-worker.mjs'],'showdown')
        bots={}
        for s in SIDES:
            module='pokemon_attack_value_worker' if s==seat else 'pokemon_search_top_mass'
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
                            context=packet(p,v['observation']['tactical'],model['recovery'])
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
    base.NS=NS
    base.HISTORICAL=[*base.HISTORICAL,F53.name]
    families=base.schedule()
    model=read(RUN/'model.json')
    files=['python/pokemon_attack_value.py','python/pokemon_attack_value_worker.py','scripts/fit-attack-value.py',
           'scripts/run-attack-value.py','packages/search-match/attack-value.mjs','packages/search-match/attack-value-worker.mjs',
           'packages/showdown-panel/policy.mjs','python/pokemon_search_top_mass.py','python/pokemon_free_turn.py',
           str((F53/'model.json').relative_to(ROOT))]
    plan=dict(families=families,model_sha256=hashlib.sha256((RUN/'model.json').read_bytes()).hexdigest(),
              hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},turn_limit=240,
              parallel_games=6,search_ms=100,rule=model['rule'],
              fork_plan='Deterministic hash sample, at most 48 positions each above and below the attack threshold. Two matched mechanics seeds per position, both branches continue under ordinary search.',
              primary_battle='Paired win score versus 50%',primary_decision='Attack-minus-switch terminal score on flagged forks and discrimination versus declined forks')
    save(RUN/'plan.json',plan)
    start=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r in pool.map(lambda j:play(j,model),[(f,s) for f in families for s in SIDES]):
            rows.append(r)
            if len(rows)%32==0: print(len(rows),'games,',sum(x['overrides'] for x in rows),'overrides',flush=True)
    save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__': main()
