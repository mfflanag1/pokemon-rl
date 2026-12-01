// Rebuild the public spectator log from the verified actions and official teams.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {UPSTREAM} from '../reference-node/provenance.mjs';
const {extractChannelMessages} = createRequire(import.meta.url)(UPSTREAM+'/dist/sim/battle.js');
const [root,out] = process.argv.slice(2);
const read = p => JSON.parse(fs.readFileSync(root+'/'+p,'utf8'));
const plan = read('plan.json'), report = read('report.json'), verification=read('verification.json');
assert.equal(verification.gamesReplayed,report.games.length);
const games=[];
for(const row of report.games){
  const {episode,candidate,score}=row, family=plan.families[episode];
  const id=String(episode).padStart(3,'0')+'-'+candidate;
  const session=new StructuredSession();
  try {
    let frame=await session.start({episodeIndex:episode,runSeed:family.seed,split:'development',swap:false,tacticalSide:null});
    assert.deepEqual(frame.provenance.teams,family.teams);
    assert.deepEqual(frame.provenance.seed,family.mechanics_seed);
    const lines=fs.readFileSync(root+'/'+id+'/actions.jsonl','utf8').trim();
    for (const action of lines?lines.split('\n'):[]) frame=await submittedStep(session,JSON.parse(action));
    if(row.outcome?.kind==='administrative_cutoff')frame=session.cutoff();
    assert.deepEqual(frame.outcome,row.outcome);
    assert.equal(frame.outcome?.rewards?.[candidate] ?? null,score);
    const log=extractChannelMessages(session.stream.battle.log.join('\n'),[0])[0];
    assert(!log.some(l=>l.startsWith('|split|')||l.startsWith('|request|')));
    games.push({id,episode,side:candidate,score,reason:row.interruption?.error??row.outcome?.kind,log:log.filter(l=>l.startsWith('|')&&!l.startsWith('|t:|'))});
  } finally {session.close();}
}
fs.writeFileSync(out,JSON.stringify(games),{flag:'wx'});
