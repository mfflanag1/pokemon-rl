"""Whole-game paired bootstrap of throughput and full active-request latency."""
import importlib
import json
from statistics import mean
import numpy as np

p=importlib.import_module("profile-fixed-search")
data=json.loads((p.OUT/"benchmark.json").read_bytes())
rows=data["rows"]
expected={(test,i,rep) for test in ("native","request") for i in range(36) for rep in range(2)}
assert len(rows)==len(expected) and {(r["test"],r["index"],r["rep"]) for r in rows}==expected

def totals(rows,name):
    return np.array([sum(r[name][k] for r in rows) for k in ("visits","elapsed")])

def compare(group,bootstrap):
    v=np.array([[totals([r for r in group if r["family"]==i],n) for n in ("stock","candidate")] for i in range(12)])
    def measure(v):
        rate=v[...,0]/v[...,1]
        return 100*(rate[...,1]/rate[...,0]-1)
    pooled=v.sum(axis=0)
    gain=measure(pooled)
    draws=v[bootstrap].sum(axis=1)
    return dict(requests_per_build=len(group),stock_visits_per_ms=pooled[0,0]/pooled[0,1]/1000,
                candidate_visits_per_ms=pooled[1,0]/pooled[1,1]/1000,relative_gain_pct=gain,
                gain_95_pct=np.quantile(measure(draws),[.025,.975]).tolist(),
                stock_ms=pooled[0,1]*1000/len(group),candidate_ms=pooled[1,1]*1000/len(group),
                latency_delta_95_ms=np.quantile((draws[:,1,1]-draws[:,0,1])*1000/len(group),[.025,.975]).tolist(),
                visits_per_configured_ms=(pooled[:,0]/len(group)/400).tolist())
draws=np.random.default_rng(72003).integers(0,12,size=(20000,12))
result={}
for test in ("native","request"):
    group=[r for r in rows if r["test"]==test]
    result[test]={phase:compare([r for r in group if phase=="all" or r["phase"]==phase],draws)
                  for phase in ("all","opening","middle","late")}
result["advance"]=bool(result["native"]["all"]["gain_95_pct"][0]>0 and
                   result["request"]["all"]["candidate_ms"]<=result["request"]["all"]["stock_ms"])
p.save(p.OUT/"summary.json",result)
print(json.dumps(result))
