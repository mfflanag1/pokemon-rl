// Independently replay the F53 action records in pinned Showdown.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root='artifacts/runs/f53-free-turn-v1';
const read=p=>JSON.parse(fs.readFileSync(root+'/'+p,'utf8'));
const {families}=read('plan.json');
let verified=0;
for (const g of read('report.json').games) {
  const name=String(g.family).padStart(2,'0')+'-'+g.candidate;
  const path=name+'/events.jsonl';
  const session=new StructuredSession();
  try {
    const family=families[g.family];
    let frame=await session.start({episodeIndex:g.family,runSeed:family.seed,split:'development',swap:false,tacticalSide:null});
    let actions={};
    for (const line of fs.readFileSync(root+'/'+path,'utf8').trimEnd().split('\n')) {
      const event=JSON.parse(line);
      if (event.frame) {
        if (Object.keys(actions).length) {
          const request_ids=Object.fromEntries(Object.keys(actions).map(s=>[s,session.projection.players[s].request_id]));
          frame=await submittedStep(session,{actions,request_ids});
          assert(frame.submitted.every(r=>r.accepted && actions[r.side]===r.action));
          actions={};
        }
        if (!frame.outcome && event.frame.outcome?.kind==='administrative_cutoff') {
          assert(Object.values(frame.players).every(p=>p.phase==='move' && p.turn>=240));
          frame=session.cutoff();
        }
        for (const side of ['p1','p2']) assert.deepEqual(frame.players[side].mask,event.frame.seats[side].mask);
        assert.deepEqual(frame.outcome,event.frame.outcome);
      } else if (event.reply.action!==undefined) {
        assert(frame.players[event.side].mask[event.reply.action]);
        actions[event.side]=event.reply.action;
      }
    }
    assert.deepEqual(frame.outcome,g.outcome);
    verified++;
  } finally { session.close(); }
}
console.log(JSON.stringify({verified_games:verified}));
