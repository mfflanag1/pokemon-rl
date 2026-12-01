"""Run the F73 fresh seat-swapped match only after the measured holdout gate passes."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import importlib
import sys
import fcntl
import time
import numpy as np

match = importlib.import_module("match-fixed-2x-foul-play")
schedule = match.schedule
ROOT = match.ROOT
OUT = match.RUN.with_name("f73-battle-worker-match-v1")
REVIEW = ROOT/"artifacts/reviews/f73-battle-worker-v1"

def main():
    gate_path = REVIEW/"summary.json"
    gate = schedule.read(gate_path)
    assert gate["advance"] and gate["all"]["gain_ci"][0]>0 and gate["all"]["combined_ms"]<=gate["all"]["stock_ms"]
    schedule.N, schedule.NS = match.PAIRS, OUT.name
    # Include all earlier named paired schedules, also the separate F71 lead audit.
    earlier = []
    for path in OUT.parent.glob("*/plan.json"):
        if path.parent != OUT and "families" in schedule.read(path):
            families = schedule.read(path)["families"]
            if isinstance(families,list) and families and all(isinstance(f,dict) and "teams" in f and
                all(isinstance(t,dict) and "team_key" in t for t in f["teams"]) for f in families):
                earlier.append(path.parent.name)
    schedule.HISTORICAL = sorted(set(schedule.HISTORICAL).union(earlier))
    families = schedule.schedule()
    old_leads = {r["teamKey"] for r in schedule.read(ROOT/"artifacts/reviews/f71-set-coverage-v1/leads.json")}
    keys = {t["team_key"] for f in families for t in f["teams"]}
    assert len(keys)==2*match.PAIRS and not keys.intersection(old_leads)
    policies={"maxcalibur":("pokemon_battle_worker",200),"foul_play":("pokemon_external_benchmark.foul_play",200)}
    pin=schedule.read(ROOT/"packages/external-benchmark/pin.json")
    OUT.mkdir(exist_ok=False)
    schedule.save(OUT/"plan.json",dict(families=families,policies=policies,search_threads=1,cutoff_turn=240,
        opponent_commit=pin["foul_play"]["commit"],earlier_named_panels=schedule.HISTORICAL,
        holdout_sha256=sha256(gate_path.read_bytes()).hexdigest(),parallel_games=8,
        rule="Lower 95% bound for score exceeds 50%. Bootstrap whole team pairs, count unresolved either way."))
    jobs=[(family,side) for family in families for side in match.SIDES]
    start=time.monotonic()
    rows=play_jobs(jobs,policies)
    write_report(rows,wall_seconds=time.monotonic()-start)


def play_jobs(jobs,policies):
    play=partial(match.game,output_dir=OUT,policies=policies,search_namespace=OUT.name)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=[]
        for row in pool.map(play,jobs):
            rows.append(row)
            if len(rows)%32==0: print(len(rows),"of",len(jobs),flush=True)
    return rows


def write_report(rows,**timings):
    policies=schedule.read(OUT/"plan.json")["policies"]
    scores=np.array([r["score"] for r in rows],dtype=float).reshape(match.PAIRS,2)
    lo=np.nan_to_num(scores,nan=0).mean(axis=1)
    hi=np.nan_to_num(scores,nan=1).mean(axis=1)
    draws=np.random.default_rng(73002).integers(match.PAIRS,size=(20000,match.PAIRS))
    ci=[np.quantile(lo[draws].mean(axis=1),.025),np.quantile(hi[draws].mean(axis=1),.975)]
    latency={p:1000*sum(r["decision_seconds"].get(p,0) for r in rows)/sum(r["decision_counts"].get(p,0) for r in rows) for p in policies}
    schedule.save(OUT/"report.json",dict(games=rows,**timings,
        score_bounds=[lo.mean(),hi.mean()],paired_95=ci,superiority=bool(ci[0]>.5),mean_active_ms=latency))

def resume():
    with (REVIEW/"resume.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        resume_locked()


def resume_locked():
    plan_path=OUT/"plan.json"
    plan=schedule.read(plan_path)
    assert not (OUT/"report.json").exists() and not (OUT/"verification.json").exists()
    assert plan["policies"]=={"maxcalibur":["pokemon_battle_worker",200],"foul_play":["pokemon_external_benchmark.foul_play",200]}
    assert plan["holdout_sha256"]==sha256((REVIEW/"summary.json").read_bytes()).hexdigest()
    assert plan["opponent_commit"]==schedule.read(ROOT/"packages/external-benchmark/pin.json")["foul_play"]["commit"]
    assert (plan["search_threads"],plan["cutoff_turn"],plan["parallel_games"])==(1,240,8)
    families=plan["families"]
    assert [f["episode"] for f in families]==list(range(match.PAIRS))
    jobs={(f"{f['episode']:03}-{seat}"):(f,seat) for f in families for seat in match.SIDES}
    existing={d.name for d in OUT.iterdir() if d.is_dir()}
    assert existing.issubset(jobs)
    kept={}
    unfinished=[]
    pending=[]
    for name,job in jobs.items():
        folder=OUT/name
        if (folder/"result.json").exists():
            row=schedule.read(folder/"result.json")
            assert (row["episode"],row["candidate"])==(job[0]["episode"],job[1])
            assert (folder/"actions.jsonl").is_file()
            kept[name]={f.name:sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file()}
        else:
            pending.append(job)
            if folder.is_dir(): unfinished.append(name)
    assert len(kept)+len(pending)==256
    attempt=REVIEW/f"resume-from-{len(kept)}"
    attempt.mkdir(exist_ok=False)
    schedule.save(attempt/"inventory.json",dict(plan_sha256=sha256(plan_path.read_bytes()).hexdigest(),
        kept=kept,partial=unfinished,pending=[[f["episode"],seat] for f,seat in pending]))
    for name in unfinished:
        (OUT/name).rename(attempt/name)
    start=time.monotonic()
    print(f"Retained {len(kept)}, archived {len(unfinished)} partial attempts, playing {len(pending)}",flush=True)
    play_jobs(pending,plan["policies"])
    for name,hashes in kept.items():
        for filename,digest in hashes.items():
            assert sha256((OUT/name/filename).read_bytes()).hexdigest()==digest
    rows=[schedule.read(OUT/name/"result.json") for name in jobs]
    write_report(rows,resume_wall_seconds=time.monotonic()-start,retained_games=len(kept),resumed_games=len(pending))


if __name__=="__main__":
    if sys.argv[1:]==["--resume"]:
        resume()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Use --resume for an interrupted schedule")
