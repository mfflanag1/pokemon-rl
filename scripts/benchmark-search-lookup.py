"""Alternate native builds on fixed sampled worlds and actual player requests."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import importlib
import json
import sys

profile = importlib.import_module("profile-fixed-search")
OUT, ROOT = profile.OUT, profile.ROOT

def benchmark_worker():
    import poke_engine
    from poke_engine import State,monte_carlo_tree_search
    import poke_engine.poke_engine as ext
    for line in sys.stdin:
        msg=json.loads(line)
        if msg["op"]=="start":
            data=dict(path=ext.__file__,sha256=sha256(Path(ext.__file__).read_bytes()).hexdigest())
        elif msg["op"]=="run":
            total=0
            states=[State.from_string(w) for w in msg["worlds"]]
            start=perf_counter()
            for state in states:
                total+=monte_carlo_tree_search(state,msg["ms"],threads=1).total_visits
            data=dict(visits=total,elapsed=perf_counter()-start)
        else: break
        print(json.dumps(dict(id=msg["id"],ok=True,data=data)),flush=True)

def run():
    from pokemon_teacher_runtime.transport import JsonWorker
    cases=json.loads((OUT/"requests.json").read_bytes())
    worlds=json.loads((OUT/"worlds.json").read_bytes())
    rows=[]
    builds={}
    for test in ("native","request"):
        with ExitStack() as stack:
            workers={}
            for name in ("stock","candidate"):
                path=str(ROOT/"python")
                if name=="candidate": path=str(OUT/"candidate")+":"+path
                command=["env","PYTHONHASHSEED=0","PYTHONPATH="+path,sys.executable]
                command += [__file__,"worker"] if test=="native" else [profile.__file__,"worker"]
                workers[name]=stack.enter_context(JsonWorker(command,OUT/f"{test}-{name}.stderr"))
                if test=="native":
                    builds[name]=workers[name].request("start")
                    assert (str(OUT/"candidate") in builds[name]["path"])==(name=="candidate")
            for rep in range(2):
                for i,c in enumerate(cases):
                    w=worlds[i]
                    assert all(w[k]==c[k] for k in ("family","phase","seed","side","turn"))
                    record=dict(index=i,phase=c["phase"],family=c["family"],test=test,rep=rep)
                    for name in (("stock","candidate") if (i+rep)%2==0 else ("candidate","stock")):
                        worker=workers[name]
                        if test=="native":
                            assert len(w["worlds"])*w["ms"]==400
                            data=worker.request("run",worlds=w["worlds"],ms=w["ms"])
                        else:
                            worker.request("load",case=c,capture=False)
                            start=perf_counter()
                            reply=worker.request("choose")
                            elapsed=perf_counter()-start
                            assert reply["configured_search_total_ms"]==400 and c["seat"]["mask"][reply["action"]]
                            data=dict(elapsed=elapsed,action=reply["action"],visits=sum(x["total_visits"] for x in reply["selection"]["audit"]["worlds"]))
                        record[name]=data
                    rows.append(record)
    profile.save(OUT/"benchmark.json",dict(builds=builds,rows=rows))

if __name__=="__main__":
    benchmark_worker() if sys.argv[1:] == ["worker"] else run()
