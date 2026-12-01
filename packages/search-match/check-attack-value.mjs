import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {setTimeout as sleep} from 'node:timers/promises';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {proxies} from './attack-value.mjs';

const root='artifacts/runs/f54-attack-value-v1';
const read=p=>JSON.parse(fs.readFileSync(root+'/'+p,'utf8'));
const plan=read('plan.json');
const mode=process.argv[2];
assert(['matches','forks'].includes(mode));
async function waitFor(p) {
  const start=Date.now();
  while (!fs.existsSync(root+'/'+p)) {
    if (Date.now()-start>3600000) throw Error('Expected file '+p);
    await sleep(1500);
  }
}
function recorded(game) {
  const states=[];
  for (const line of fs.readFileSync(root+'/'+game+'/events.jsonl','utf8').trimEnd().split('\n')) {
    const e=JSON.parse(line);
    if (e.frame) states.push({frame:e.frame,actions:{}});
    else if (e.reply.action!==undefined) states.at(-1).actions[e.side]=e.reply.action;
  }
  return states;
}
async function simulate(family, side, data, branch=null, c=null, rep=null) {
  const session=new StructuredSession();
  try {
    let frame=await session.start({episodeIndex:family.episode,runSeed:family.seed,split:'development',swap:false,tacticalSide:null});
    assert.deepEqual(frame.provenance.teams,family.teams);
    async function step(actions) {
      const ids={};
      for (const [s,a] of Object.entries(actions)) {
        assert(frame.players[s].mask[a]);ids[s]=session.projection.players[s].request_id;
      }
      frame=await submittedStep(session,{actions,request_ids:ids});
      assert(frame.submitted.every(r=>r.accepted && actions[r.side]===r.action));
    }
    function cutoffIfRequired(outcome) {
      if (!frame.outcome && outcome?.kind==='administrative_cutoff') {
        assert(Object.values(frame.players).every(p=>p.phase==='move' && p.turn>=240));frame=session.cutoff();
      }
    }
    for (const [i,e] of data.entries()) {
      cutoffIfRequired(e.frame.outcome);
      assert.deepEqual(e.frame.outcome,frame.outcome);
      if (frame.outcome) break;
      if (!branch && e.frame.seats[side].observation) {
        const obs=e.frame.seats[side].observation;
        assert.deepEqual(frame.players[side],obs.player);
        assert.deepEqual(proxies(frame.players[side]),obs.tactical);
      }
      if (branch && i===c.step) {
        const rng=session.stream.battle.prng;
        assert.equal(rng.getSeed(),branch.rng.before);
        if (rep) rng.setSeed('sodium,'+createHash('sha256').update(JSON.stringify([c.id,rep,'mechanics'])).digest('hex'));
        assert.equal(rng.getSeed(),branch.rng.after);
        const actions={...e.actions,[side]:c[branch.branch]};
        assert.deepEqual(actions,branch.fork_actions);
        const own=session.projection.players[side],cursor=own.protocol.length;
        await step(actions);
        assert.deepEqual(own.protocol.slice(cursor).filter(x=>!x.startsWith('|request|')&&!x.startsWith('|t:|')),branch.immediate);
        for (const ds of branch.trace) await step(Object.fromEntries(Object.entries(ds).map(([s,d])=>[s,d.action])));
        cutoffIfRequired(branch.outcome);
        assert.deepEqual(frame.outcome,branch.outcome);break;
      }
      await step(e.actions);
    }
    return frame.outcome;
  } finally {session.close();}
}
let checked=0;
if (mode==='matches') {
  for (const f of plan.families) for (const s of ['p1','p2']) {
    const game=String(f.episode).padStart(2,'0')+'-'+s;
    await waitFor(game+'/result.json');
    assert.deepEqual(await simulate(f,s,recorded(game)),read(game+'/result.json').outcome);checked++;
  }
} else {
  await waitFor('forks/plan.json');
  let cachedGame=null,states=null;
  for (const c of read('forks/plan.json').cases) {
    if (cachedGame!==c.game) {states=recorded(c.game);cachedGame=c.game;}
    for (let rep=0;rep<2;rep++) for (const b of ['stay','switch']) {
      const p='forks/'+c.id+'/'+rep+'-'+b+'/result.json';
      await waitFor(p);
      const r=read(p);assert.equal(r.branch,b);assert.equal(r.rep,rep);assert.equal(r.id,c.id);
      assert.deepEqual(await simulate(plan.families[c.family],c.side,states,r,c,rep),r.outcome);checked++;
    }
  }
}
console.log(JSON.stringify({mode,verified:checked}));
