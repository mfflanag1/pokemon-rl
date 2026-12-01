"""Evaluate the frozen student and its 4x teacher against 1x on the same fresh pairs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
import time

from pokemon_full_train.learning import derived_seed
from pokemon_free_turn import ROOT
from pokemon_teacher_runtime.transport import JsonWorker

pilot=importlib.import_module('run-search-budget')
schedule_lib=pilot.schedule_lib
SIDES, ENGINE, MODULE = pilot.SIDES,pilot.ENGINE,pilot.MODULE
RUN=ROOT/'artifacts/runs/f60-search-student-v1'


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
            module = 'pokemon_search_student' if arm=='student' and side==candidate else MODULE
            bots[side] = worker([str(ROOT/'.venv-f34-external/bin/python'),'-m',module],side)
            bots[side].request('start',side=side,search_time_ms=400 if arm=='teacher' and side==candidate else 100,
                               seed=derived_seed(RUN.name,'search',family['episode'],side))
        frame = engine.request('start',seed=family['seed'],episode=family['episode'])
        assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
        with (folder/'events.jsonl').open('x') as log:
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
                    budget = 400 if arm=='teacher' and side==candidate else 100
                    assert reply['search_time_ms']==budget
                    if reply['selection']['kind']=='native-legal-root':
                        assert reply['configured_search_total_ms']==2*budget
                        audit=reply['selection']['audit']
                        if arm=='student' and side==candidate:
                            assert reply['action']==int(max(audit['student_scores'],key=audit['student_scores'].get))
                        else:
                            assert reply['action']==audit['retained'][0]['action']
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
                  events_sha256=hashlib.sha256((folder/'events.jsonl').read_bytes()).hexdigest())
    schedule_lib.save(folder/'result.json',result)
    return result


def main():
    schedule_lib.NS=RUN.name
    schedule_lib.N=256
    schedule_lib.HISTORICAL=[*schedule_lib.HISTORICAL,'f53-free-turn-v1','f54-attack-value-v1','f55-close-attack-v1',
                             'f57-reverse-ridge-v1','f58-search-budget-v1','f59-search-budget-confirmation-v1']
    families=schedule_lib.schedule()
    files=['python/pokemon_search_student.py','scripts/fit-search-student.py','scripts/collect-search-student.py',
           'scripts/run-search-student.py','scripts/run-free-turn.py',ENGINE,'python/pokemon_search_top_mass.py',
           str((RUN/'model.json').relative_to(ROOT)),str((RUN/'training.json').relative_to(ROOT))]
    plan=dict(families=families,hashes={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files},
              primary='Student score against 1x minus 0.5; percentile 95% interval, resampling whole team pairs. Compare with 4x teacher on same schedule. Retention = (student score - .5)/(teacher score - .5); do not interpret a ratio if denominator is unresolved or consistent with zero.',
              runtime='Caller choose RPC on active requests, including student features and inference. Calibration: compare student and opponent in student matches; also report searched-only and teacher latency.',
              arms=['student','teacher'],pairs=256,parallel_games=8)
    schedule_lib.save(RUN/'plan.json',plan)
    for arm in plan['arms']: (RUN/arm).mkdir()
    jobs=[(f,arm,s) for f in families for s in SIDES for arm in plan['arms']]
    start=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(play,jobs):
            rows.append(result)
            if len(rows)%128==0: print(len(rows),'of',len(jobs),'complete',flush=True)
    schedule_lib.save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__': main()
