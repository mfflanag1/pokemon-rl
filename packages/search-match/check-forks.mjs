import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {setTimeout as sleep} from 'node:timers/promises';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root = 'artifacts/runs/f52-switch-forks-v1', source = 'artifacts/runs/f51-search-ranking-match-v1';
const read = p => JSON.parse(fs.readFileSync(p));
const plan = read(root + '/plan.json'), repeats = plan.repeats;
const follow = process.argv[2] === '--follow';
const single = follow ? undefined : process.argv[2];
const cases = single ? plan.cases.filter(c => c.id === single) : plan.cases;
assert(cases.length > 0);
const deadline = Date.now() + 60 * 60 * 1000;
async function ready(path) {
  while (follow && !fs.existsSync(path)) {
    if (Date.now() >= deadline) throw Error('Timed out waiting for '+path);
    await sleep(1500);
  }
}
const sourcePlan = read(source + '/plan.json');
const cache = new Map();
let checked = 0;

for (const c of cases) {
  if (!cache.has(c.game)) {
    const steps = [];
    for (const line of fs.readFileSync(source + '/' + c.game + '/events.jsonl', 'utf8').trim().split('\n')) {
      const e = JSON.parse(line);
      if (e.frame) steps.push({});
      if (e.reply?.action !== undefined) steps.at(-1)[e.side] = e.reply.action;
    }
    cache.set(c.game, steps);
  }
  const historical = cache.get(c.game), schedule = sourcePlan.families[c.family];
  for (let rep=0; rep<repeats; rep++) {
    for (const branch of ['stay','switch']) {
      const resultPath = root + '/' + c.id + '/' + rep + '-' + branch + '/result.json';
      await ready(resultPath);
      const r = read(resultPath);
      assert.equal(r.id,c.id);
      assert.equal(r.rep,rep);
      assert.equal(r.branch,branch);
      const session = new StructuredSession();
      try {
        let frame = await session.start({episodeIndex:c.family,runSeed:schedule.seed,split:'development',swap:false,tacticalSide:null});
        async function step(actions) {
          assert(!frame.outcome);
          const pending = Object.keys(frame.players).filter(s => frame.players[s].mask.some(Boolean));
          assert.deepEqual(pending.sort(),Object.keys(actions).sort());
          const request_ids = {};
          for (const [s,a] of Object.entries(actions)) {
            assert(frame.players[s].mask[a]);
            request_ids[s] = session.projection.players[s].request_id;
          }
          frame = await submittedStep(session,{actions,request_ids});
          assert(frame.submitted.every(x => x.accepted && actions[x.side] === x.action));
        }
        for (let i=0; i<c.step; i++) await step(historical[i]);
        assert.equal(frame.players[c.side].turn,c.turn);
        const rng = session.stream.battle.prng;
        assert.equal(rng.getSeed(),r.rng.before);
        if (rep) {
          const seed = createHash('sha256').update(JSON.stringify([c.id,rep,'mechanics'])).digest('hex');
          rng.setSeed('sodium,'+seed);
        }
        assert.equal(rng.getSeed(),r.rng.after);
        const actions = {...historical[c.step],[c.side]:c[branch]};
        assert.deepEqual(actions,r.fork_actions);
        const projected = session.projection.players[c.side];
        const cursor = projected.protocol.length;
        await step(actions);
        assert.deepEqual(projected.protocol.slice(cursor).filter(x=>!x.startsWith('|request|') && !x.startsWith('|t:|')),r.immediate);
        for (const choices of r.trace) {
          for (const d of Object.values(choices)) assert(d.kind === 'native-legal-root' ? d.ms === 200 : d.ms === 0);
          await step(Object.fromEntries(Object.entries(choices).map(([s,d])=>[s,d.action])));
        }
        if (!frame.outcome && Object.values(frame.players).every(p=>p.phase==='move' && p.turn>=240)) frame=session.cutoff();
        assert(frame.outcome);
        assert.deepEqual(frame.outcome,r.outcome);
        checked++;
      } finally {
        session.close();
      }
    }
  }
}
if (!single) {
  await ready(root + '/finished.json');
  assert.equal(read(root + '/finished.json').branches, checked);
}
console.log(JSON.stringify({verified_positions:cases.length,verified_branches:checked}));
