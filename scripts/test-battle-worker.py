"""Holdout comparison of the combined F72 engine and battle-scoped worker."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import importlib
import json
import os
import random
import sys

fixtures = importlib.import_module("profile-fixed-search")
OUT = fixtures.ROOT/"artifacts/reviews/f73-battle-worker-v1"
FAMILIES = range(12,24)
PY = fixtures.ROOT/".venv-f34-external/bin/python"

def bench_worker(combined):
    from pokemon_battle_worker import BattlePool, check_engine
    from pokemon_fork_search import ingest_accepted
    from pokemon_search_top_mass import legal, select_top_mass
    from pokemon_teacher_revival.teacher import AcceptedTeacher
    legal.select_legal_from_mcts_results = select_top_mass
    submit = ProcessPoolExecutor.submit
    pool = None
    try:
        for line in sys.stdin:
            cmd = json.loads(line)
            if cmd["op"] == "battle":
                if combined:
                    assert pool is None
                    pool = BattlePool()
                data = {}
            elif cmd["op"] == "load":
                c = cmd["case"]
                teacher = AcceptedTeacher(c["side"],200,c["seed"])
                for entry in c["history"]:
                    ingest_accepted(teacher.adapter,entry)
                seat = c["seat"]
                random.seed(c["seed"])
                data = {}
            elif cmd["op"] == "choose":
                worlds = []
                def record(executor, fn, state, ms, index, threads):
                    assert threads==1 and index==len(worlds)
                    worlds.append(sha256(state.encode()).hexdigest())
                    return submit(executor,fn,state,ms,index,threads)
                args = seat["input"],seat["mask"],seat["input"]["request_id"]
                with patch.object(ProcessPoolExecutor,"submit",record):
                    reply = pool.choose(teacher,*args) if combined else teacher.choose(*args)
                assert reply["configured_search_total_ms"]==400 and seat["mask"][reply["action"]]
                assert len(worlds)==reply["sampled_worlds"]
                data = dict(worlds=worlds,visits=sum(w["total_visits"] for w in reply["selection"]["audit"]["worlds"]))
            elif cmd["op"] == "pid":
                data = pool.executor.submit(check_engine).result()
            elif cmd["op"] == "end":
                if pool is not None:
                    pool.close()
                    pool = None
                data = {}
            else:
                raise ValueError(cmd["op"])
            print(json.dumps(dict(id=cmd["id"],ok=True,data=data)),flush=True)
    finally:
        if pool is not None:
            pool.close()

def run():
    import numpy as np
    from pokemon_teacher_runtime.transport import JsonWorker
    overlay = fixtures.ROOT/"artifacts/reviews/f72-search-profile-v1/candidate"
    OUT.mkdir(exist_ok=False)
    cases = fixtures.fixtures(FAMILIES)
    assert not set(FAMILIES).intersection(range(12))
    fixtures.save(OUT/"plan.json", dict(families=list(FAMILIES), repetitions=2, phases=["opening","middle","late"],
        gate="Lower whole-game paired 95% bootstrap bound on the change in total visits per 400 ms is positive and mean full choose latency is no greater than stock. Confirm identical sampled worlds, PID reuse per battle and cleanup.",
        match="If passed, play pinned Foul Play on 128 fresh development team pairs with both seats and 400 ms search per bot. Report a team-paired 95% interval; panel supports superiority only if its conservative lower bound exceeds 50%."))
    fixtures.save(OUT/"requests.json",cases)
    rows=[]
    pids=[]
    with ExitStack() as stack:
        workers={}
        for name in ("stock","combined"):
            path=str(fixtures.ROOT/"python")
            if name=="combined": path=str(overlay)+":"+path
            workers[name]=stack.enter_context(JsonWorker(["env","PYTHONHASHSEED=0","PYTHONPATH="+path,str(PY),__file__,name],OUT/(name+".stderr")))
        for rep in range(2):
            for family in FAMILIES:
                for w in workers.values(): w.request("battle")
                seen=[]
                for i,c in enumerate(cases):
                    if c["family"]!=family: continue
                    row=dict(rep=rep, family=family, phase=c["phase"],turn=c["turn"])
                    for name in (("stock","combined") if (i+rep)%2==0 else ("combined","stock")):
                        worker=workers[name]
                        worker.request("load",case=c)
                        start=perf_counter()
                        values=worker.request("choose")
                        values["ms"]=(perf_counter()-start)*1000
                        row[name]=values
                    assert row["stock"]["worlds"]==row["combined"]["worlds"]
                    seen.append(workers["combined"].request("pid"))
                    rows.append(row)
                assert len(seen)==3 and len(set(seen))==1
                for w in workers.values(): w.request("end")
                try: os.kill(seen[0],0)
                except ProcessLookupError: pass
                else: raise RuntimeError("Worker still alive after synchronous shutdown")
                pids.append(seen[0])
    fixtures.save(OUT/"measurements.json",dict(rows=rows,pids=pids))
    draws=np.random.default_rng(73001).integers(0,len(FAMILIES),size=(20000,len(FAMILIES)))
    summary={}
    for phase in ("all","opening","middle","late"):
        group=[r for r in rows if phase=="all" or r["phase"]==phase]
        a=np.array([[[sum(r[n][k] for r in group if r["family"]==f) for k in ("visits","ms")] for n in ("stock","combined")] for f in FAMILIES])
        total=a.sum(axis=0)
        sample=a[draws].sum(axis=1)
        summary[phase]=dict(stock_ms=total[0,1]/len(group),combined_ms=total[1,1]/len(group),
            stock_visits_per_search_ms=total[0,0]/(400*len(group)),combined_visits_per_search_ms=total[1,0]/(400*len(group)),
            visits_gain_pct=100*(total[1,0]/total[0,0]-1),
            gain_ci=np.quantile(100*(sample[:,1,0]/sample[:,0,0]-1),[.025,.975]).tolist(),
            latency_delta_ci=np.quantile((sample[:,1,1]-sample[:,0,1])/len(group),[.025,.975]).tolist())
    a=summary["all"]
    summary["advance"]=bool(a["gain_ci"][0]>0 and a["combined_ms"]<=a["stock_ms"])
    fixtures.save(OUT/"summary.json",summary)
    print(json.dumps(summary))

if __name__=="__main__":
    if len(sys.argv)>1: bench_worker(sys.argv[1]=="combined")
    else: run()
