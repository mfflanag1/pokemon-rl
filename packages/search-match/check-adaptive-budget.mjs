// Verify F61 policies, timing and recorded actions in fresh Showdown replays.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {setTimeout as sleep} from 'node:timers/promises';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root='artifacts/runs/f61-adaptive-budget-v1';
const read=p=>JSON.parse(fs.readFileSync(root+'/'+p));
const sha=b=>createHash('sha256').update(b).digest('hex');
const sides=['p1','p2'];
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
const results=[], armReports={};
const pairBounds={};
for(const arm of plan.arms){
const scores=[],seatWins={p1:0,p2:0}, decisions={candidate:0,control:0};
let triggers=0, budgetSum=0, overrides=0; const changedGames=new Set();
const timings={current:{all:[],search:[]},longer:{all:[],search:[]}};
for(const arm of Object.values(timings)) arm.skipped=0;
for(const f of plan.families) for(const candidate of sides) {
  const name=arm+'/'+String(f.episode).padStart(2,'0')+'-'+candidate;
  await ready(name+'/result.json');
  const r=read(name+'/result.json'), data=fs.readFileSync(root+'/'+name+'/events.jsonl.gz');
  assert.equal(sha(data),r.events_sha256);
  assert.equal(r.candidate,candidate);assert.equal(r.arm,arm);assert.equal(r.family,f.episode);
  const session=new StructuredSession();
  try {
    let frame=await session.start({episodeIndex:f.episode,runSeed:f.seed,split:'development',swap:false,tacticalSide:null});
    assert.deepEqual(frame.provenance.teams,f.teams);assert.deepEqual(frame.provenance.seed,f.mechanics_seed);
    let actions={};
    for(const line of gunzipSync(data).toString().trimEnd().split('\n')) {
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
          assert.equal(v.input.pending,frame.players[s].mask.some(Boolean) && !frame.outcome);
        }
        continue;
      }
      const s=e.side, p=frame.players[s], d=e.reply;
      if(d.waiting) {assert(!p.mask.some(Boolean));continue;}
      assert(p.mask[d.action]);assert.equal(d.request_id,session.projection.players[s].request_id);
      actions[s]=d.action;decisions[s===candidate?'candidate':'control']++;
      const timing=timings[s===candidate?'longer':'current'], budget=d.first_search?400:(arm==='fixed' && s===candidate?200:100);
      assert.equal(d.search_time_ms,budget);assert(Number.isSafeInteger(e.latency_ns) && e.latency_ns>0);
      const ms=e.latency_ns/1e6;timing.all.push(ms);
      assert.equal(d.configured_search_total_ms,d.sampled_worlds*d.per_world_ms);
      if(d.selection.kind!=='native-legal-root') {assert(!d.first_search);assert.equal(d.configured_search_total_ms,0);timing.skipped++;continue;}
      timing.search.push(ms);assert.equal(d.configured_search_total_ms,2*budget);
      const audit=d.selection.audit;
      const legal=audit.candidates.filter(x=>Number.isInteger(x.action)&&p.mask[x.action]&&x.mass>0)
                     .sort((a,b)=>b.mass-a.mass||a.insertion_index-b.insertion_index);
      const top=legal[0], close=legal.filter(x=>x.mass>=0.75*top.mass);
      assert.deepEqual(close.map(x=>[x.choice,x.action,x.mass]),audit.retained.map(x=>[x.choice,x.action,x.mass]));
      assert.equal(d.action,top.action);assert.equal(d.decision,top.choice);
      if(s===candidate) budgetSum+=d.configured_search_total_ms;
      if(arm==='adaptive' && s===candidate) {
        const fast=d.first_search??d;
        assert.equal(fast.request_id,d.request_id);assert.deepEqual(fast.selection.legal_mask,d.selection.legal_mask);
        assert.equal(fast.search_time_ms,100);assert.equal(fast.configured_search_total_ms,200);
        assert.equal(fast.per_world_ms*fast.sampled_worlds,200);
        const c=fast.selection.audit.candidates.filter(x=>Number.isInteger(x.action)&&p.mask[x.action]&&x.mass>0)
                .sort((a,b)=>b.mass-a.mass||a.insertion_index-b.insertion_index);
        const unique=c.filter((x,i)=>c.findIndex(y=>y.action===x.action)===i);
        assert.equal(fast.action,unique[0].action);
        const ratio=(unique[1]?.mass??0)/unique[0].mass;
        assert.equal(Boolean(d.first_search),ratio>=plan.threshold);
        if(d.first_search){triggers++;budgetSum+=200;if(fast.action!==d.action){overrides++;changedGames.add(name);}}
      } else assert(!d.first_search);
    }
    assert.deepEqual(frame.outcome,r.outcome);
    if(r.interruption) {
      assert.equal(frame.outcome,null);
      const failure=r.interruption;
      const stderr=fs.readFileSync(root+'/'+name+'/'+failure.side+'.stderr');
      assert(stderr.toString().includes(failure.error));
      assert.equal(frame.players[failure.side].turn,failure.turn);
    } else assert(frame.outcome);
    const score=frame.outcome?.kind==='terminal'?frame.outcome.rewards[candidate]:null;
    assert.equal(score,r.score);
    scores.push(score);results.push(r);seatWins[candidate]+=Number(score===1);
  } finally {session.close();}
}
assert.equal(scores.length,512);
// Reproducible bootstrap of whole two-seat team matchups.
let state=61001;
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
pairBounds[arm]={low,high};
const lower=[],upper=[];
for(let i=0;i<20000;i++){
  let l=0,h=0;
  for(let j=0;j<k;j++){const p=index(k);l+=low[p];h+=high[p];}
  lower.push(l/k);upper.push(h/k);
}
lower.sort((a,b)=>a-b);upper.sort((a,b)=>a-b);
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
function summary(xs) {
  const sorted=xs.slice().sort((a,b)=>a-b);
  function quantile(p) {
    const rank=(sorted.length-1)*p, lo=Math.floor(rank), hi=Math.ceil(rank);
    return sorted[lo]+(rank-lo)*(sorted[hi]-sorted[lo]);
  }
  return {n:xs.length,mean_ms:mean(xs),median_ms:quantile(.5),p95_ms:quantile(.95)};
}
const latency=Object.fromEntries(Object.entries(timings).map(([arm,t])=>
  [arm,{active:summary(t.all),searched:summary(t.search),skipped:t.skipped}]));
const output={games:scores.length,teams_pairs:k,wins:scores.filter(x=>x===1).length,
  losses:scores.filter(x=>x===0).length,ties:scores.filter(x=>x===0.5).length,
  unresolved:scores.filter(x=>x===null).length,score_bounds:[mean(low),mean(high)],
  paired_95:[lower[499],upper[19499]],seatWins,swept,split,lost,latency,decisions,triggers,budgetSum,overrides,changedGames:changedGames.size};
armReports[arm]=output;
}
await ready('report.json');
const report=read('report.json');
assert.equal(results.length,1024);
const key=r=>r.family+'-'+r.arm+'-'+r.candidate;
const rows=new Map(report.games.map(r=>[key(r),r])); assert.equal(rows.size,1024);
for(const row of results)assert.deepEqual(row,rows.get(key(row)));
const a=pairBounds.adaptive,b=pairBounds.fixed,k=a.low.length;
const lo=a.low.map((x,i)=>x-b.high[i]),hi=a.high.map((x,i)=>x-b.low[i]);
const left=[],right=[];let state=61002;
for(let t=0;t<20000;t++){
  let l=0,h=0;
  for(let j=0;j<k;j++){
    state^=state<<13;state^=state>>>17;state^=state<<5;
    const i=Math.floor((state>>>0)/4294967296*k);l+=lo[i];h+=hi[i];
  }
  left.push(l/k);right.push(h/k);
}
left.sort((a,b)=>a-b);right.sort((a,b)=>a-b);
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const verified={arms:armReports,adaptive_minus_fixed:[mean(lo),mean(hi)],paired_95:[left[499],right[19499]],seconds:report.seconds};
fs.writeFileSync(root+'/verification.json',JSON.stringify(verified,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(verified));
