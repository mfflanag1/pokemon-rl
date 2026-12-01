// Describe the first turn with a public faint in the two equal-budget panels.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const panels = ['f64-equal-2x-foul-play-v1', 'f66-confirm-equal-2x-foul-play-v1'];
const output = 'artifacts/reviews/f67-first-knockout-v1';
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));

function firstFaints(protocol) {
  let turn = 0;
  let firstTurn = null;
  const faints = [];
  for (const line of protocol) {
    if (line.startsWith('|turn|')) {
      turn = Number(line.slice(6));
      if (firstTurn !== null && turn > firstTurn) break;
    }
    if (!line.startsWith('|faint|')) continue;
    const match = /^\|faint\|(p[12])[a-z]?: (.+)$/.exec(line);
    assert(match, line);
    firstTurn ??= turn;
    faints.push(match[1]);
  }
  return {turn: firstTurn, faints};
}

const rows = [];
for (const panel of panels) {
  const root = path.join('artifacts/runs', panel);
  const {families} = read(path.join(root, 'plan.json'));
  const {games} = read(path.join(root, 'report.json'));
  assert.equal(games.length, families.length * 2);
  const seen = new Set();
  for (const row of games) {
    const {candidate, episode} = row;
    const name = String(episode).padStart(3, '0') + '-' + candidate;
    assert(!seen.has(name) && ['p1','p2'].includes(candidate));
    seen.add(name);
    const family = families[episode];
    const session = new StructuredSession();
    try {
      let frame = await session.start({episodeIndex: episode, runSeed: family.seed,
        split: 'development', swap: false, tacticalSide: null});
      assert.deepEqual(frame.provenance.teams, family.teams);
      assert.deepEqual(frame.provenance.seed, family.mechanics_seed);
      const log = fs.readFileSync(path.join(root, name, 'actions.jsonl'), 'utf8').trim();
      for (const line of log ? log.split('\n') : []) {
        assert.equal(frame.outcome, null);
        frame = await submittedStep(session, JSON.parse(line));
        assert(frame.submitted.every(s => s.accepted));
      }
      assert.deepEqual(frame.outcome, row.outcome);
      assert.equal(frame.outcome?.rewards[candidate] ?? null, row.score);
      const first = firstFaints(session.projection.players[candidate].protocol);
      const other = candidate === 'p1' ? 'p2' : 'p1';
      assert.deepEqual(first, firstFaints(session.projection.players[other].protocol));
      const own = first.faints.filter(side => side === candidate).length;
      const opposing = first.faints.length - own;
      const state = !first.faints.length ? 'no faint'
        : opposing > own ? 'ahead' : opposing < own ? 'behind' : 'even trade';
      const firstLoss = first.faints.length ? first.faints[0] : null;
      rows.push({panel, episode, candidate, score: row.score, turn: first.turn,
        firstLoss, ownFaints: own, opponentFaints: opposing, state});
    } finally { session.close(); }
  }
}
fs.mkdirSync(output, {recursive:true});
fs.writeFileSync(path.join(output, 'games.json'), JSON.stringify(rows), {flag:'wx'});
console.log(rows.length + ' game records verified');
