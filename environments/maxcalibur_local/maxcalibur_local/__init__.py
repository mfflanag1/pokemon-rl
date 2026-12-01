"""A local Verifiers v1 environment over the pinned Maxcalibur Showdown checkout."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
from typing import Literal

from pydantic import Field
import verifiers.v1 as vf
from verifiers.v1.utils.loaders import load_environment as discover_environment

__all__ = ["BattleTaskset", "BattleEnv"]

class BattleData(vf.TaskData):
    side: Literal["p1","p2"]
    split: Literal["train","development"]
    episode: int
    seed: int

class BattleTask(vf.Task[BattleData, vf.State, vf.TaskConfig]):
    pass

class TasksetConfig(vf.TasksetConfig):
    split: Literal["train","development"] = "development"
    pairs: int = Field(4,ge=1)
    seed: int = Field(74003,ge=0,lt=2**32)

class BattleTaskset(vf.Taskset[BattleTask, TasksetConfig]):
    def load(self):
        for episode in range(self.config.pairs):
            for side in ("p1","p2"):
                data=BattleData(side=side,split=self.config.split,episode=episode,seed=self.config.seed,
                    system_prompt="Play Gen 9 Random Battles. Select one ID from legal. Reply with the integer or a JSON object containing action and its integer ID. Win the battle.")
                yield BattleTask(data,self.config.task)

class BattleConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id":"null"},max_turns=500)

def action_id(text, allowed):
    text=text.strip()
    if text.startswith("```") and text.endswith("```"):
        text=re.sub(r"^```(?:json)?\s*","",text[:-3],count=1).strip()
    try: value=json.loads(text)
    except (ValueError,TypeError): return None
    if isinstance(value,dict):
        if set(value)!={"action"}: return None
        value=value["action"]
    return value if type(value) is int and value in allowed else None

@asynccontextmanager
async def simulator():
    root=Path(os.environ.get("MAXCALIBUR_ROOT",Path(__file__).resolve().parents[3]))
    script=root/"packages/search-match/local-rl.mjs"
    if not script.is_file(): raise FileNotFoundError("Set MAXCALIBUR_ROOT to the prepared Maxcalibur checkout")
    proc=await asyncio.create_subprocess_exec("node",str(script),cwd=root,stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,limit=1024*1024)
    async def request(**cmd):
        proc.stdin.write((json.dumps(cmd)+"\n").encode())
        await proc.stdin.drain()
        line=await asyncio.wait_for(proc.stdout.readline(),30)
        if not line: raise RuntimeError("Local Showdown worker exited before returning a frame")
        return json.loads(line)
    try: yield request
    finally:
        proc.stdin.close()
        try: await asyncio.wait_for(proc.wait(),2)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

class BattleEnv(vf.Env[BattleConfig]):
    async def run(self,task,agents):
        data=task.data
        async with simulator() as sim, agents.agent.interaction(task) as interaction:
            obs=await sim(op="reset",episode=data.episode,side=data.side,split=data.split,seed=data.seed)
            invalid=0
            decisions=0
            for _ in range(500):
                if obs["done"]: break
                turn=await interaction.turn(json.dumps(obs,separators=(",",":")))
                action=action_id(turn.last_reply,{c["id"] for c in obs["legal"]})
                if action is None:
                    invalid+=1
                    if invalid>=2:
                        obs=dict(done=True,kind="invalid_forfeit",score=0)
                        break
                    obs={**obs,"error":"Choose one of the listed legal IDs."}
                else:
                    decisions+=1
                    obs=await sim(op="step",request_id=obs["request_id"],action=action)
                if turn.terminated: break
            trace=interaction.trace
            trace.record_metric("legal_decisions",decisions)
            trace.record_metric("invalid_replies",invalid)
            kind=obs.get("kind","agent_limit")
            trace.record_metric("natural_terminal",float(kind=="terminal"))
            trace.record_metric("invalid_forfeit",float(kind=="invalid_forfeit"))
            trace.record_metric("unresolved",float(kind not in ("terminal","invalid_forfeit")))
            if obs["done"] and obs["score"] is not None:
                trace.record_reward("battle",obs["score"])

def load_environment(split="development",pairs=4,seed=74003):
    config=BattleConfig(taskset=TasksetConfig(id="maxcalibur-local",split=split,pairs=pairs,seed=seed))
    return discover_environment(config)
