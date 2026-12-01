"""F55 fresh local paired match, unconditional close direct attack versus top mass."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
import time
from pokemon_free_turn import ROOT, attack_slots
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker

base = importlib.import_module('run-free-turn')
NS = 'f55-close-attack-v1'
RUN = ROOT/'artifacts/runs'/NS
SIDES, save = base.SIDES, base.save

def play(job):
    family,seat=job
    folder=RUN/f"{family['episode']:02d}-{seat}"
    folder.mkdir(exist_ok=False)
    moves=Counter(); interventions=0
    with ExitStack() as stack:
        def worker(argv,name): return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine=worker(['node','packages/search-match/hybrid-worker.mjs'],'showdown')
        bots={}
        for s in SIDES:
            module='pokemon_close_attack' if s==seat else 'pokemon_search_top_mass'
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
                    if s==seat:
                        direct=[]
                        if 'observation' in v and v['phase']=='move':
                            player=v['observation']['player']
                            assert player['side']==seat
                            direct=attack_slots(player)
                        args['scores']=direct
                    reply=bots[s].request('choose',**args)
                    events.write(json.dumps(dict(step=step,side=s,reply=reply))+'\n')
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
    base.NS = NS
    base.HISTORICAL = [*base.HISTORICAL, 'f53-free-turn-v1', 'f54-attack-value-v1']
    families = base.schedule()
    files = ['python/pokemon_close_attack.py','python/pokemon_free_turn.py','python/pokemon_search_top_mass.py',
             'python/pokemon_teacher_legality/selection.py','python/pokemon_hybrid_search.py',
             'packages/search-match/hybrid-worker.mjs','scripts/run-close-attack.py','scripts/run-free-turn.py']
    plan = dict(families=families, turn_limit=240, parallel_games=6, search_ms=100, search_threads=1,
                primary='Candidate game score relative to 50%, with a 95% bootstrap interval resampling whole team pairs.',
                rule='If the top legal search choice is a switch, take the highest-mass retained non-pivot damaging move, including legal Tera variants. Otherwise play the original top choice. Use native order on exact mass ties.',
                hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    RUN.mkdir(exist_ok=False)
    save(RUN/'plan.json',plan)
    start=time.monotonic()
    rows=[]
    jobs=[(f,s) for f in families for s in SIDES]
    with ThreadPoolExecutor(max_workers=plan['parallel_games']) as pool:
        for row in pool.map(play,jobs):
            rows.append(row)
            if len(rows)%64==0: print(len(rows),'games,',sum(g['overrides'] for g in rows),'changed choices',flush=True)
    save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__': main()
