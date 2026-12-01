"""F58: identical top-mass policies with a 4:1 wall-clock search budget."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
import time

from pokemon_free_turn import ROOT
from pokemon_full_train.learning import derived_seed
from pokemon_teacher_runtime.transport import JsonWorker

schedule_lib = importlib.import_module('run-free-turn')
SIDES = schedule_lib.SIDES
RUN = ROOT/'artifacts/runs/f58-search-budget-v1'
ENGINE = 'packages/search-match/worker.mjs'
MODULE = 'pokemon_search_top_mass'
PARALLEL = 8


def play(job):
    family, longer = job
    folder = RUN/f"{family['episode']:02d}-{longer}"
    folder.mkdir(exist_ok=False)
    with ExitStack() as stack:
        def worker(argv, name):
            return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine = worker(['node',ENGINE],'showdown')
        bots = {}
        for side in SIDES:
            bots[side] = worker([str(ROOT/'.venv-f34-external/bin/python'),'-m',MODULE],side)
            bots[side].request('start',side=side,search_time_ms=400 if side==longer else 100,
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
                    budget = 400 if side==longer else 100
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
    result = dict(family=family['episode'],longer=longer,outcome=outcome,
                  score=outcome['rewards'][longer] if outcome['kind']=='terminal' else None,
                  events_sha256=hashlib.sha256((folder/'events.jsonl').read_bytes()).hexdigest())
    schedule_lib.save(folder/'result.json',result)
    return result


def main():
    schedule_lib.NS = RUN.name
    schedule_lib.HISTORICAL = [*schedule_lib.HISTORICAL,'f53-free-turn-v1','f54-attack-value-v1',
                               'f55-close-attack-v1','f57-reverse-ridge-v1']
    families = schedule_lib.schedule()
    assert len(families)==128
    files = [ENGINE,'scripts/run-search-budget.py','scripts/run-free-turn.py','python/pokemon_search_top_mass.py',
             'python/pokemon_external_benchmark/foul_play.py','python/pokemon_teacher_revival/teacher.py',
             'python/pokemon_teacher_legality/teacher.py','python/pokemon_teacher_legality/selection.py',
             'packages/external-benchmark/pin.json','showdown.pin.json']
    plan = dict(families=families, search_setting_ms=[100,400], configured_total_ms=[200,800], search_threads=1,
                parallel_games=PARALLEL, turn_limit=240, worker=MODULE, hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
                primary='All scheduled game scores vs 50%, resample complete two-seat team pairs; bound unresolved games at 0 and 1. Superiority requires paired 95% lower bound above 50%.',
                latency='Parent monotonic time around choose RPC on each active request including forced moves; also report searched requests only, median and p95. Exclude waits, game startup, simulation and feedback.')
    RUN.mkdir(exist_ok=False)
    schedule_lib.save(RUN/'plan.json',plan)
    start = time.monotonic()
    jobs = [(f,s) for f in families for s in SIDES]
    rows = []
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        for row in pool.map(play,jobs):
            rows.append(row)
            if len(rows)%64==0: print(len(rows),'games complete',flush=True)
    schedule_lib.save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
