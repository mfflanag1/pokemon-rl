"""Count publicly observed Tera timing and immediate knockouts, by player."""
from collections import Counter
from pathlib import Path
import json
import sys

def describe(game, side):
    turn=0
    used=None
    events=[]
    for line in game["log"]:
        v=line.split("|")
        if len(v)>2 and v[1]=="turn": turn=int(v[2])
        if len(v)>2 and v[1] in ("-terastallize","faint"):
            actor=v[2]
            events.append((turn,v[1],actor))
            if v[1]=="-terastallize" and actor[:2]==side:
                assert used is None
                used=turn,actor
    if used is None: return {"unused":1}
    n,actor=used
    after=events[events.index((n,"-terastallize",actor))+1:]
    return {"used":1,"by_turn_3":n<=3,"by_turn_5":n<=5,
            "fainted_same_turn":(n,"faint",actor) in after,
            "by_turn_5_fainted_same_turn":n<=5 and (n,"faint",actor) in after,
            "no_foe_faint_same_turn":not any(t==n and k=="faint" and a[:2]!=side for t,k,a in after)}

def main():
    games=json.loads(Path(sys.argv[1]).read_bytes())
    groups={}
    for g in games:
        if g["score"] not in (0,1):continue
        for name,side in [("max",g["side"]),("fp","p2" if g["side"]=="p1" else "p1")]:
            won=bool(g["score"])==(name=="max")
            key=name+("-win" if won else "-loss")
            groups.setdefault(key,Counter()).update(describe(g,side))
    print(json.dumps(groups,indent=2))
if __name__=="__main__":main()
