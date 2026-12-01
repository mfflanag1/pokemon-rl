// Replay source prefixes and the actions actually taken in each counterfactual.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root = process.argv[2] ?? 'artifacts/runs/f68-recovery-search-v1';
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const commands = bytes => bytes.toString().trim().split('\n').filter(Boolean).map(JSON.parse);
const plan = read(path.join(root, 'plan.json'));
const report = read(path.join(root, 'report.json'));
const index = read('artifacts/reviews/f67-first-knockout-v1/games.json');
assert.deepEqual(plan.cases, index.filter(c => c.state === 'behind'));
assert.equal(plan.repeats, 4);
assert.equal(report.cases.length, plan.cases.length);
const checked = {positions: 0, agreed: 0, changed: 0, unresolvedPositions: 0,
  terminalBranches: 0, unresolvedBranches: 0};

async function advance(session, cmd) {
  const frame = await submittedStep(session, cmd);
  const accepted = Object.fromEntries(frame.submitted.filter(r => r.accepted).map(r => [r.side, r.action]));
  assert.deepEqual(accepted, cmd.actions);
  return frame;
}

for (const [j, row] of report.cases.entries()) {
  const c = plan.cases[j];
  const {panel, candidate, episode} = c;
  assert.equal(row.panel, panel);
  assert.equal(row.candidate, candidate);
  assert.equal(row.episode, episode);
  const source = path.join('artifacts/runs', panel);
  const name = String(episode).padStart(3, '0') + '-' + candidate;
  assert.equal(row.id, panel.slice(0,3) + '-' + name);
  const folder = path.join(root, row.id);
  assert.deepEqual(read(path.join(folder, 'result.json')), row);
  const family = read(path.join(source, 'plan.json')).families[episode];
  const data = fs.readFileSync(path.join(source, name, 'actions.jsonl'));
  assert.equal(hash(data), row.source_sha256);
  const original = commands(data);
  if (row.error) {
    checked.unresolvedPositions++;
    continue;
  }
  const a = row.choices['200'].action, b = row.choices['400'].action;
  const ids = new Set(row.branches.map(x => x.rep + '-' + x.budget));
  assert.equal(ids.size, a === b ? 0 : plan.repeats*2);
  assert.equal(ids.size, row.branches.length);
  checked.positions++;
  checked[a === b ? 'agreed' : 'changed']++;
  for (const branch of row.branches.length ? row.branches : [null]) {
    const session = new StructuredSession();
    try {
      let frame = await session.start({episodeIndex: episode, runSeed: family.seed,
        split:'development', swap:false, tacticalSide:null});
      assert.deepEqual(frame.provenance.teams, family.teams);
      assert.deepEqual(frame.provenance.seed, family.mechanics_seed);
      let cursor = 0, deficit = 0, replacementIndex = null;
      for (let i=0; i<=row.index; i++) {
        const player = session.projection.players[candidate];
        for (const line of player.protocol.slice(cursor)) {
          if (line.startsWith('|faint|')) deficit += line.startsWith('|faint|'+candidate) ? 1 : -1;
        }
        cursor = player.protocol.length;
        if (plan.next_move && replacementIndex === null && deficit > 0 && player.pending) {
          assert.equal(frame.players[candidate].phase, 'replace');
          assert(original[i].actions[candidate] >= 8);
          replacementIndex = i;
        }
        const target = plan.next_move
          ? replacementIndex !== null && i > replacementIndex && player.pending && frame.players[candidate].phase === 'move'
          : deficit > 0 && player.pending;
        assert.equal(Boolean(target), i === row.index);
        if (i < row.index) frame = await advance(session, original[i]);
      }
      const seat = frame.players[candidate];
      assert.equal(seat.turn, row.turn);
      assert.equal(seat.phase, row.phase);
      assert.equal(seat.mask.filter(Boolean).length, row.legal_count);
      assert(seat.mask[a] && seat.mask[b]);
      assert.equal(original[row.index].actions[candidate], row.recorded_action);
      if (!branch) continue;
      assert(['200','400'].includes(branch.budget) && branch.rep >= 0 && branch.rep < plan.repeats);
      const rng = session.stream.battle.prng;
      const namespace = (plan.next_move ? 'next-move-' : '') + row.id;
      rng.setSeed('sodium,' + hash(JSON.stringify([namespace + '-' + branch.rep, 'mechanics'])));
      const log = path.join(folder, branch.rep + '-' + branch.budget, 'actions.jsonl');
      const trace = fs.existsSync(log) ? commands(fs.readFileSync(log)) : [];
      if (trace.length) {
        assert.deepEqual(trace[0], {...original[row.index], actions: {...original[row.index].actions,
          [candidate]: row.choices[branch.budget].action}});
      }
      for (const cmd of trace) {
        assert.equal(frame.outcome, null);
        frame = await advance(session, cmd);
      }
      if (branch.error) {
        assert.equal(branch.score, null);
        checked.unresolvedBranches++;
      } else {
        if (branch.outcome.kind === 'administrative_cutoff') {
          assert(Object.values(frame.players).every(p => p.turn>=240 && p.phase==='move'));
          frame = session.cutoff();
        }
        assert.deepEqual(frame.outcome, branch.outcome);
        assert.equal(branch.score, frame.outcome.kind === 'terminal' ? frame.outcome.rewards[candidate] : null);
        checked[branch.score === null ? 'unresolvedBranches' : 'terminalBranches']++;
      }
    } finally { session.close(); }
  }
}
fs.writeFileSync(path.join(root,'verification.json'), JSON.stringify(checked, null, 2), {flag:'wx'});
console.log(checked);
