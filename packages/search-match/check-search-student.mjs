// Verify F60 policies, timing and recorded actions in fresh Showdown replays.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {setTimeout as sleep} from 'node:timers/promises';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root='artifacts/runs/f60-search-student-v1';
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
const model=read('model.json');
for(const arm of plan.arms){
const scores=[],seatWins={p1:0,p2:0}, decisions={candidate:0,control:0};
let overrides=0; const changedGames=new Set();
const timings={current:{all:[],search:[]},longer:{all:[],search:[]}};
for(const arm of Object.values(timings)) arm.skipped=0;
for(const f of plan.families) for(const candidate of sides) {
  const name=arm+'/'+String(f.episode).padStart(2,'0')+'-'+candidate;
  await ready(name+'/result.json');
  const r=read(name+'/result.json'), data=fs.readFileSync(root+'/'+name+'/events.jsonl');
  assert.equal(sha(data),r.events_sha256);
  assert.equal(r.candidate,candidate);assert.equal(r.arm,arm);assert.equal(r.family,f.episode);
  const session=new StructuredSession();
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
          assert.equal(v.input.pending,frame.players[s].mask.some(Boolean) && !frame.outcome);
        }
        continue;
      }
      const s=e.side, p=frame.players[s], d=e.reply;
      if(d.waiting) {assert(!p.mask.some(Boolean));continue;}
      assert(p.mask[d.action]);assert.equal(d.request_id,session.projection.players[s].request_id);
      actions[s]=d.action;decisions[s===candidate?'candidate':'control']++;
      const timing=timings[s===candidate?'longer':'current'], budget=(arm==='teacher' && s===candidate)?400:100;
      assert.equal(d.search_time_ms,budget);assert(Number.isSafeInteger(e.latency_ns) && e.latency_ns>0);
      const ms=e.latency_ns/1e6;timing.all.push(ms);
      assert.equal(d.configured_search_total_ms,d.sampled_worlds*d.per_world_ms);
      if(d.selection.kind!=='native-legal-root') {assert.equal(d.configured_search_total_ms,0);timing.skipped++;continue;}
      timing.search.push(ms);assert.equal(d.configured_search_total_ms,2*budget);
      const audit=d.selection.audit;
      const legal=audit.candidates.filter(x=>Number.isInteger(x.action)&&p.mask[x.action]&&x.mass>0)
                     .sort((a,b)=>b.mass-a.mass||a.insertion_index-b.insertion_index);
      const top=legal[0], close=legal.filter(x=>x.mass>=0.75*top.mass);
      assert.deepEqual(close.map(x=>[x.choice,x.action,x.mass]),audit.retained.map(x=>[x.choice,x.action,x.mass]));
      let expected=top;
      if(arm==='student' && s===candidate) {
        const options=[],used=new Set();
        for(const o of legal) {
          if(used.has(o.action)) continue;used.add(o.action);
          const x=audit.student_inputs[o.action];assert.equal(x.length,model.mean.length);
          assert(Math.abs(x[0]-Math.log(Math.max(1e-8,o.mass)))<1e-10);
          const z=x.map((v,i)=>(v-model.mean[i])/model.scale[i]);
          const h=model.hidden_columns.map((w,j)=>Math.tanh(model.bias[j]+z.reduce((v,x,i)=>v+x*w[i],0)));
          const score=x[0]+h.reduce((v,x,j)=>v+x*model.output[j],0);
          assert(Math.abs(score-audit.student_scores[o.action])<1e-8);
          options.push({o,score});
        }
        expected=options.reduce((a,b)=>b.score>a.score?b:a).o;
        assert.equal(audit.fast_leader,top.action);
        if(expected.action!==top.action){overrides++;changedGames.add(name);}
      }
      assert.equal(d.action,expected.action);assert.equal(d.decision,expected.choice);
    }
    assert.deepEqual(frame.outcome,r.outcome);
    if(r.interruption) {
      assert.equal(frame.outcome,null);
      const failure=r.interruption;
      const stderr=fs.readFileSync(root+'/'+name+'/'+failure.side+'.stderr');
      assert.equal(sha(stderr),failure.stderr_sha256);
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
let state=60001;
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
  paired_95:[lower[499],upper[19499]],seatWins,swept,split,lost,latency,decisions,overrides,changedGames:changedGames.size};
armReports[arm]=output;
}
await ready('report.json');
const report=read('report.json');
assert.equal(results.length,1024);
const key=r=>r.family+'-'+r.arm+'-'+r.candidate;
const rows=new Map(report.games.map(r=>[key(r),r])); assert.equal(rows.size,1024);
for(const row of results)assert.deepEqual(row,rows.get(key(row)));
const verified={arms:armReports,seconds:report.seconds};
fs.writeFileSync(root+'/verification.json',JSON.stringify(verified,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(verified));
