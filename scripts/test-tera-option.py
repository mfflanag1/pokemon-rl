"""One replay-motivated leaf-value change on fresh, matched, seat-swapped teams."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import importlib
import numpy as np
import time

match=importlib.import_module("match-fixed-2x-foul-play")
schedule=match.schedule
ROOT=match.ROOT
OUT=match.RUN.with_name("f74-tera-option-match-v1")
MODES={"current":"pokemon_battle_worker","challenger":"pokemon_tera_option"}

def run():
    previous=schedule.read(match.RUN.with_name("f73-battle-worker-match-v1")/"plan.json")
    schedule.N,schedule.NS=128,OUT.name
    schedule.HISTORICAL=sorted(set(previous["earlier_named_panels"]+["f73-battle-worker-match-v1"]))
    families=schedule.schedule()
    keys={t["team_key"] for f in families for t in f["teams"]}
    prior_leads=schedule.read(ROOT/"artifacts/reviews/f71-set-coverage-v1/leads.json")
    assert len(keys)==256 and keys.isdisjoint({t["teamKey"] for t in prior_leads})
    plan=dict(families=families,threads=1,search_ms=400,turn_limit=240,historical=schedule.HISTORICAL,
        opponent_commit=previous["opponent_commit"],change="Unused Tera worth 25 extra leaf-evaluation units for either side with four or more surviving Pokemon; otherwise identical to F73.",
        test="Advance only if conservative paired 95% lower bounds exceed 50% score versus Foul Play and 0 gain over F73. Confirm any pass on another fresh panel before claiming consistency.",
        uncertainty="20000 team-pair bootstrap draws; unknown outcomes bounded on [0,1].",bootstrap_seed=74002)
    OUT.mkdir(exist_ok=False)
    schedule.save(OUT/"plan.json",plan)
    policies={k:{"maxcalibur":(module,200),"foul_play":("pokemon_external_benchmark.foul_play",200)} for k,module in MODES.items()}
    for k in MODES:
        (OUT/k).mkdir()
        schedule.save(OUT/k/"plan.json",{**plan,"policies":policies[k]})
    jobs=[(f,s,k) for f in families for s in match.SIDES for k in (list(MODES) if (f["episode"]+(s=="p2"))%2==0 else reversed(MODES))]
    def play(job):
        f,s,k=job
        return k,match.game((f,s),output_dir=OUT/k,policies=policies[k],search_namespace=OUT.name)
    rows={k:[] for k in MODES}
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(k,row) in enumerate(pool.map(play,jobs),1):
            rows[k].append(row)
            if i%64==0:print(i,"/ 512",flush=True)
    indices=np.random.default_rng(74002).integers(128,size=(20000,128))
    def summarize(bounds):
        return dict(point=bounds.mean(axis=1).tolist(),ci=[float(np.quantile(bounds[i][indices].mean(axis=1),q)) for i,q in enumerate((.025,.975))])
    summary={}
    bounds={}
    for k,r in rows.items():
        assert [(g["episode"],g["candidate"]) for g in r]==[(f["episode"],s) for f in families for s in match.SIDES]
        raw=np.array([g["score"] for g in r],dtype=float).reshape(128,2)
        bounds[k]=np.stack([np.nan_to_num(raw,nan=v).mean(axis=1) for v in (0,1)])
        summary[k]=summarize(bounds[k])
        ms={bot:1000*sum(g["decision_seconds"].get(bot,0) for g in r)/sum(g["decision_counts"].get(bot,0) for g in r) for bot in policies[k]}
        summary[k]["mean_ms"]=ms
        schedule.save(OUT/k/"report.json",dict(games=r,score_bounds=summary[k]["point"],paired_95=summary[k]["ci"],mean_ms=ms))
    summary["gain"]=summarize(bounds["challenger"]-bounds["current"][::-1])
    summary["advance"]=summary["challenger"]["ci"][0]>.5 and summary["gain"]["ci"][0]>0
    summary["elapsed_seconds"]=time.monotonic()-start
    schedule.save(OUT/"report.json",summary)

if __name__=="__main__":
    run()
