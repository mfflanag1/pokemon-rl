// Verify F57 actions from fresh player projections and replay all terminal results.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {setTimeout as sleep} from 'node:timers/promises';
import {proxies} from './attack-value.mjs';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root='artifacts/runs/f57-reverse-ridge-v1';
const read=p=>JSON.parse(fs.readFileSync(root+'/'+p));
const sha=b=>createHash('sha256').update(b).digest('hex');
const sides=['p1','p2'], pivot=new Set(['uturn','voltswitch','flipturn','partingshot','chillyreception','teleport','batonpass','shedtail']);
async function ready(p) {
  const start=Date.now();
  while (!fs.existsSync(root+'/'+p)) {
    if(Date.now()-start>3600000) throw Error('Missing '+p);
    await sleep(1500);
  }
}
await ready('plan.json');
const plan=read('plan.json');
for(const [file,hash] of Object.entries(plan.hashes)) assert.equal(sha(fs.readFileSync(file)),hash);
const model=read('model.json');
const scores=[], results=[], seatWins={p1:0,p2:0}, decisions={candidate:0,control:0};
let changedGames=0, overrides=0, topSwitches=0, eligible=0, tera=0;
for(const f of plan.families) for(const candidate of sides) {
  const name=String(f.episode).padStart(2,'0')+'-'+candidate;
  await ready(name+'/result.json');
  const r=read(name+'/result.json'), data=fs.readFileSync(root+'/'+name+'/events.jsonl');
  assert.equal(sha(data),r.events_sha256);
  assert.equal(r.candidate,candidate);assert.equal(r.family,f.episode);
  const session=new StructuredSession();
  let n=0;
  try {
    let frame=await session.start({episodeIndex:f.episode,runSeed:f.seed,split:'development',swap:false,tacticalSide:null});
    assert.deepEqual(frame.provenance.teams,f.teams);assert.deepEqual(frame.provenance.seed,f.mechanics_seed);
    let actions={};
    for(const line of data.toString().trimEnd().split('\n')) {
      const e=JSON.parse(line);
      if(e.frame) {
        if(Object.keys(actions).length) {
          const request_ids=Object.fromEntries(Object.keys(actions).map(s=>[s,session.projection.players[s].request_id]));
          frame=await submittedStep(session,{actions,request_ids});
          assert.deepEqual(frame.submitted.filter(x=>x.accepted).map(x=>[x.side,x.action]).sort(),Object.entries(actions).sort());
          actions={};
        }
        if(!frame.outcome && e.frame.outcome?.kind==='administrative_cutoff') {
          assert(Object.values(frame.players).every(p=>p.phase==='move' && p.turn>=240));frame=session.cutoff();
        }
        assert.deepEqual(frame.outcome,e.frame.outcome);
        for(const s of sides) {
          const v=e.frame.seats[s];assert.equal(v.input.side,s);assert.deepEqual(frame.players[s].mask,v.mask);
          if(v.observation) {assert.equal(s,candidate);assert.deepEqual(frame.players[s],v.observation.player);assert.deepEqual(proxies(frame.players[s]),v.observation.tactical);}
        }
        continue;
      }
      const s=e.side, p=frame.players[s], d=e.reply;
      if(d.waiting) {assert(!p.mask.some(Boolean));continue;}
      assert(p.mask[d.action]);assert.equal(d.request_id,session.projection.players[s].request_id);
      actions[s]=d.action;decisions[s===candidate?'candidate':'control']++;
      if(d.selection.kind!=='native-legal-root') {assert.equal(d.configured_search_total_ms,0);continue;}
      assert.equal(d.configured_search_total_ms,200);
      const audit=d.selection.audit;
      const legal=audit.candidates.filter(x=>Number.isInteger(x.action)&&p.mask[x.action]&&x.mass>0)
                     .sort((a,b)=>b.mass-a.mass||a.insertion_index-b.insertion_index);
      const top=legal[0], close=legal.filter(x=>x.mass>=0.75*top.mass);
      assert.deepEqual(close.map(x=>[x.choice,x.action,x.mass]),audit.retained.map(x=>[x.choice,x.action,x.mass]));
      let expected=top;
      if(s===candidate && p.phase==='move' && top.action>=8) {
        topSwitches++;
        const attack=close.find(x=>{
          const m=p.active_moves[x.action%4];
          return x.action<8 && m && m.category!=='Status' && !pivot.has(m.id);
        });
        const forecast=audit.ridge_forecast;
        assert.equal(Boolean(attack),Boolean(forecast));
        if(attack) {
          eligible++;
          assert.equal(forecast.stay,attack.action);assert.equal(forecast.switch,top.action);
          const score=model.features.reduce((sum,k,i)=>sum+model.weights[i]*(forecast.inputs[k]-model.mean[i])/model.scale[i],model.base);
          assert(Math.abs(score-forecast.score)<1e-12);
          if(forecast.score<=0) expected=attack;
        }
      }
      if(expected.action!==top.action) {n++;if(expected.action>=4)tera++;}
      assert.equal(d.action,expected.action);assert.equal(d.decision,expected.choice);
    }
    assert.deepEqual(frame.outcome,r.outcome);
    const score=frame.outcome.kind==='terminal'?frame.outcome.rewards[candidate]:null;
    assert.equal(score,r.score);assert.equal(n,r.overrides);
    scores.push(score);results.push(r);overrides+=n;changedGames+=Number(n>0);seatWins[candidate]+=Number(score===1);
  } finally {session.close();}
}
await ready('report.json');
const report=read('report.json');
assert.deepEqual(report.games,results);assert.equal(scores.length,256);
// Reproducible bootstrap of whole two-seat team matchups.
let state=57001;
function index(max) {
  state^=state<<13;state^=state>>>17;state^=state<<5;
  return Math.floor((state>>>0)/4294967296*max);
}
const k=plan.families.length, low=[],high=[];
let swept=0,split=0,lost=0;
for(let i=0;i<k;i++) {
  const a=scores[2*i],b=scores[2*i+1];
  if(a===1&&b===1)swept++;
  if((a===1&&b===0)||(a===0&&b===1))split++;
  if(a===0&&b===0)lost++;
  low.push(((a??0)+(b??0))/2);high.push(((a??1)+(b??1))/2);
}
const lower=[],upper=[];
for(let i=0;i<20000;i++){
  let l=0,h=0;
  for(let j=0;j<k;j++){const p=index(k);l+=low[p];h+=high[p];}
  lower.push(l/k);upper.push(h/k);
}
lower.sort((a,b)=>a-b);upper.sort((a,b)=>a-b);
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const output={games:scores.length,teams_pairs:k,wins:scores.filter(x=>x===1).length,
  losses:scores.filter(x=>x===0).length,ties:scores.filter(x=>x===0.5).length,
  unresolved:scores.filter(x=>x===null).length,score_bounds:[mean(low),mean(high)],
  paired_95:[lower[499],upper[19499]],seatWins,swept,split,lost,changedGames,overrides,
  eligible, candidate_top_switches_on_searched_move_requests:topSwitches,tera_overrides:tera,decisions,seconds:report.seconds};
fs.writeFileSync(root+'/verification.json',JSON.stringify(output,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(output));
