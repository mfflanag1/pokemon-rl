"""Independently reconcile both arms, replay verification and the paired scorecard."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"artifacts/runs/f74-tera-option-match-v1"
DESK=ROOT/"artifacts/reviews/f74-replay-policy-v1"
def read(path):
    return json.loads(path.read_bytes())

def tera_turn(game):
    turn=0
    for line in game["log"]:
        parts=line.split("|")
        if len(parts)>2 and parts[1]=="turn":
            turn=int(parts[2])
        if len(parts)>2 and parts[1]=="-terastallize" and parts[2].startswith(game["side"]):
            return turn
    return None

def main():
    plan=read(RUN/"plan.json")
    aggregate=read(RUN/"report.json")
    families=plan["families"]
    assert (len(families),plan["threads"],plan["search_ms"],plan["turn_limit"])==(128,1,400,240)
    keys={t["team_key"] for fam in families for t in fam["teams"]}
    assert len(keys)==256
    for old in plan["historical"]:
        old_plan=read(RUN.parent/old/"plan.json")
        assert keys.isdisjoint(t["team_key"] for fam in old_plan["families"] for t in fam["teams"])
    index=np.random.default_rng(plan["bootstrap_seed"]).integers(len(families),size=(20000,len(families)))
    def bounds(x):
        point=[row.mean() for row in x]
        ci=[np.quantile(row[index].mean(axis=1),q) for row,q in zip(x,[.025,.975])]
        return point,ci
    values={}
    plays={}
    records={}
    for name in ("current","challenger"):
        sub=RUN/name
        arm=read(sub/"plan.json")
        assert arm["families"]==families and arm["opponent_commit"]==plan["opponent_commit"]
        result=read(sub/"report.json")
        verified=read(sub/"verification.json")
        games=read(DESK/(name+"-public.json"))
        assert len(result["games"])==len(games)==verified["gamesReplayed"]==256
        count=Counter()
        seats={"p1":Counter(),"p2":Counter()}
        decisions=Counter()
        seconds=Counter()
        early=Counter()
        raw=[]
        interruptions=[]
        for i,(r,g) in enumerate(zip(result["games"],games,strict=True)):
            episode,seat=i//2,("p1","p2")[i%2]
            assert (r["episode"],r["candidate"],r["score"])==(episode,seat,g["score"])
            assert (g["episode"],g["side"])==(episode,seat)
            assert r==read(sub/g["id"]/"result.json")
            val=r["score"]
            outcome={1:"wins",0:"losses",.5:"ties"}.get(val,"cutoff" if r.get("outcome") else "interrupted")
            count[outcome]+=1
            seats[seat][outcome]+=1
            decisions.update(r["decision_counts"])
            seconds.update(r["decision_seconds"])
            if val is None:interruptions.append({"pair":episode+1,"seat":seat,"detail":r.get("interruption") or r["outcome"]})
            raw.append(val)
            t=tera_turn(g)
            if val in [0,1]:
                early["decided"]+=1
                if t is None:early["unused"]+=1
                elif t<=5:early["by_turn_5"]+=1
        for k in set(count)|set(verified["outcomes"]):
            assert count[k]==verified["outcomes"].get(k,0)
        timing={k:1000*seconds[k]/decisions[k] for k in decisions}
        for k,v in timing.items():assert np.isclose(aggregate[name]["mean_ms"][k],v)
        score=np.array(raw,dtype=float).reshape(-1,2)
        plays[name]=games
        values[name]=np.array([[np.where(np.isnan(s),unknown,s).mean() for s in score] for unknown in (0.,1.)])
        point,ci=bounds(values[name])
        assert np.allclose(point,verified["bounds"]) and np.allclose(ci,aggregate[name]["ci"])
        records[name]=dict(outcomes=count,by_seat=seats,team_pair_outcomes=verified["pairs"],score_bounds=point,interval=ci,counts=decisions,mean_decision_ms=timing,early_tera=early,unresolved_games=interruptions)
    delta=values["challenger"]-values["current"][::-1]
    dp,dc=bounds(delta)
    assert np.allclose(dp,aggregate["gain"]["point"]) and np.allclose(dc,aggregate["gain"]["ci"])
    gate=bool(dc[0]>0 and records["challenger"]["interval"][0]>.5)
    assert gate==aggregate["advance"]
    records.update(gain_bounds=dp,gain_95=dc,advance=gate,wall_seconds=aggregate["elapsed_seconds"],
        games_per_hour=512*3600/aggregate["elapsed_seconds"],teams_verified=len(keys),games_verified=512)
    examples={}
    for old,new in zip(plays["current"],plays["challenger"],strict=True):
        if old["score"] is None or new["score"] is None or old["score"]==new["score"]:
            continue
        t0,t1=tera_turn(old),tera_turn(new)
        if t0 is None or t0>5 or (t1 is not None and t1<=t0):
            continue
        direction="improved" if new["score"]>old["score"] else "worsened"
        examples.setdefault(direction,dict(pair=old["episode"]+1,seat=old["side"],current_tera=t0,challenger_tera=t1))
    # Illustrative planning only. Reuse the observed dispersion across complete
    # pairs, a two-sided 95% lower bound and 80% marginal power for a 2 pp gain.
    a,b=values["challenger"],values["current"]
    complete=(a[0]==a[1]) & (b[0]==b[1])
    zsum=1.959964+.841621
    records["two_point_planning_example"]=dict(complete_pairs=int(complete.sum()),
        pairs_vs_foul_play=int(np.ceil((zsum*np.std(a[0,complete],ddof=1)/.02)**2)),
        pairs_vs_current=int(np.ceil((zsum*np.std(delta[0,complete],ddof=1)/.02)**2)))
    records["illustrative_later_tera_games"]=examples
    print(json.dumps(records,indent=2))

if __name__=="__main__":
    main()
