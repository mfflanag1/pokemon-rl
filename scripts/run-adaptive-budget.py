"""Fixed F61 panel comparing adaptive and fixed 2x against the same ordinary bot."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import importlib
import json
import time

from pokemon_full_train.learning import derived_seed
from pokemon_free_turn import ROOT
from pokemon_teacher_runtime.transport import JsonWorker

pilot=importlib.import_module('run-search-budget')
schedule_lib=pilot.schedule_lib
SIDES,ENGINE,MODULE=pilot.SIDES,pilot.ENGINE,pilot.MODULE
RUN=ROOT/'artifacts/runs/f61-adaptive-budget-v1'


def play(job):
    family, arm, candidate = job
    folder = RUN/arm/f"{family['episode']:02d}-{candidate}"
    folder.mkdir(exist_ok=False)
    with ExitStack() as stack:
        def worker(argv, name):
            return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine = worker(['node',ENGINE],'showdown')
        bots = {}
        for side in SIDES:
            module = 'pokemon_adaptive_budget' if arm=='adaptive' and side==candidate else MODULE
            bots[side] = worker([str(ROOT/'.venv-f34-external/bin/python'),'-m',module],side)
            bots[side].request('start',side=side,search_time_ms=200 if arm=='fixed' and side==candidate else 100,
                               seed=derived_seed(RUN.name,'search',family['episode'],side))
        frame = engine.request('start',seed=family['seed'],episode=family['episode'])
        assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
        with gzip.open(folder/'events.jsonl.gz','xt',compresslevel=2) as log:
            for step in range(2000):
                if not frame['outcome'] and all(v['phase']=='move' and v['turn']>=240 for v in frame['seats'].values()):
                    frame = engine.request('cutoff')
                log.write(json.dumps({'frame':frame})+'\n')
                if frame['outcome']: break
                actions,ids = {},{}
                for side in SIDES:
                    seat = frame['seats'][side]
                    env = seat['input']
                    assert env['side']==side
                    start = time.perf_counter_ns()
                    reply = bots[side].request('choose',input=env,legal_mask=seat['mask'],request_id=env['request_id'])
                    elapsed = time.perf_counter_ns()-start
                    log.write(json.dumps(dict(step=step,side=side,reply=reply,latency_ns=elapsed))+'\n')
                    if not env['pending']:
                        assert reply=={'waiting':True}
                        continue
                    assert reply['request_id']==env['request_id'] and seat['mask'][reply['action']]
                    budget = 200 if arm=='fixed' and side==candidate else 100
                    if 'first_search' in reply:
                        assert arm=='adaptive' and side==candidate and reply['first_search']['search_time_ms']==100
                        budget=400
                    assert reply['search_time_ms']==budget
                    if reply['selection']['kind']=='native-legal-root':
                        assert reply['configured_search_total_ms']==2*budget
                        assert reply['action']==max(reply['selection']['audit']['retained'],key=lambda r:r['mass'])['action']
                    else:
                        assert reply['configured_search_total_ms']==0
                    actions[side],ids[side] = reply['action'],reply['request_id']
                frame = engine.request('step',actions=actions,request_ids=ids)
                assert {r['side']:r['action'] for r in frame['submitted'] if r['accepted']}==actions
                for r in frame['submitted']:
                    bots[r['side']].request('feedback',request_id=r['request_id'],accepted=r['accepted'])
            else:
                raise RuntimeError('Decision limit')
    outcome = frame['outcome']
    result = dict(family=family['episode'],candidate=candidate,arm=arm,outcome=outcome,
                  score=outcome['rewards'][candidate] if outcome['kind']=='terminal' else None,
                  events_sha256=hashlib.sha256((folder/'events.jsonl.gz').read_bytes()).hexdigest())
    schedule_lib.save(folder/'result.json',result)
    return result


def scheduled(job):
    family,arm,side=job
    try:
        return play(job)
    except RuntimeError:
        folder=RUN/arm/f"{family['episode']:02d}-{side}"
        reason='pyo3_runtime.PanicException: Invalid PokemonMoveIndex: 4'
        failed=[s for s in SIDES if reason in (folder/(s+'.stderr')).read_text()]
        if len(failed)!=1: raise
        with gzip.open(folder/'events.jsonl.gz','rt') as log:
            frames=[e['frame'] for e in map(json.loads,log) if 'frame' in e]
        assert not frames[-1]['outcome']
        row=dict(family=family['episode'],candidate=side,arm=arm,outcome=None,score=None,
                 interruption=dict(side=failed[0],error=reason,turn=frames[-1]['seats'][failed[0]]['turn']),
                 events_sha256=hashlib.sha256((folder/'events.jsonl.gz').read_bytes()).hexdigest())
        schedule_lib.save(folder/'result.json',row)
        return row


def main():
    schedule_lib.NS=RUN.name
    schedule_lib.N=256
    schedule_lib.HISTORICAL=[*schedule_lib.HISTORICAL,'f53-free-turn-v1','f54-attack-value-v1','f55-close-attack-v1',
                             'f57-reverse-ridge-v1','f58-search-budget-v1','f59-search-budget-confirmation-v1','f60-search-student-v1']
    families=schedule_lib.schedule()
    files=['python/pokemon_adaptive_budget.py','python/pokemon_search_top_mass.py',ENGINE,'scripts/run-adaptive-budget.py','scripts/run-free-turn.py',
           'python/pokemon_teacher_legality/teacher.py','python/pokemon_teacher_revival/teacher.py','packages/external-benchmark/pin.json']
    plan=dict(families=families,arms=['adaptive','fixed'],threshold=.728013919771467,parallel_games=8,
              hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
              primary='Difference in game score against 1x: adaptive minus fixed 2x, with both seats on each shared pair. Bootstrap 20000 whole team pairs, bounding unresolved outcomes. Also report each arm vs 50%.',
              cost='End-to-end active choose RPC mean and p95; count 1x plus the full new 4x search on triggers. Compare measured costs without tuning budgets.')
    RUN.mkdir(exist_ok=False)
    schedule_lib.save(RUN/'plan.json',plan)
    for arm in plan['arms']: (RUN/arm).mkdir()
    jobs=[(f,a,s) for f in families for s in SIDES for a in plan['arms']]
    start=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(scheduled,jobs):
            rows.append(row)
            if len(rows)%128==0: print(len(rows),'of',len(jobs),'accounted for',flush=True)
    schedule_lib.save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__': main()
