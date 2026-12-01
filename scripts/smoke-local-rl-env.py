"""Exercise the installed Verifiers env with offline policies and the pinned simulator."""
import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from maxcalibur_local import action_id, load_environment

class LocalPolicy:
    def __init__(self,mode="play"):
        self.mode=mode
        self.metrics={}
        self.rewards={}
        self.calls=[]
        self.trace=SimpleNamespace(record_metric=self.metrics.__setitem__,record_reward=self.rewards.__setitem__)

    @asynccontextmanager
    async def interaction(self,task):
        self.side=task.data.side
        yield self

    async def turn(self,message):
        obs=json.loads(message)
        assert set(obs)<=set("done side turn phase request_id own_team legal recent_events error".split())
        assert obs["side"]==self.side and len(obs["own_team"])==6 and obs["legal"]
        assert all(not line.startswith(("|request|","|split|")) for line in obs["recent_events"])
        self.calls.append(message)
        if self.mode=="bad": reply="99"
        elif self.mode=="stop": reply="{}"
        else:
            opts=obs["legal"]
            preferred=[x for x in opts if x["id"]<4]
            choice=(preferred or opts)[len(self.calls)%len(preferred or opts)]["id"]
            reply=json.dumps({"action":choice}) if len(self.calls)%2 else str(choice)
        return SimpleNamespace(last_reply=reply,terminated=self.mode=="stop")

async def main():
    for text in ('1',' {"action": 1} ','```json\n{"action":1}\n```'):
        assert action_id(text,{1})==1
    for text in ('true','1.0','{"action": -1}','99','{"action":1,"score":1}'):
        assert action_id(text,{1}) is None
    env=load_environment(pairs=2)
    tasks=list(env.taskset)
    records=[]
    for task in tasks+[tasks[0],tasks[0],tasks[0]]:
        mode="bad" if len(records)==5 else "stop" if len(records)==6 else "play"
        p=LocalPolicy(mode)
        await env.run(task,SimpleNamespace(agent=p))
        rec=dict(episode=task.data.episode,side=task.data.side,policy=mode,metrics=p.metrics,rewards=p.rewards,
            turns=len(p.calls),transcript_sha256=sha256(json.dumps(p.calls).encode()).hexdigest())
        if mode=="play": assert p.metrics["natural_terminal"]==1 and p.rewards["battle"] in (0,.5,1)
        elif mode=="bad": assert p.metrics["invalid_forfeit"]==1 and p.rewards.get("battle")==0
        else: assert p.metrics["unresolved"]==1 and not p.rewards
        records.append(rec)
    assert records[0]==records[4]
    print(json.dumps(records,indent=2))

if __name__=="__main__": asyncio.run(main())
