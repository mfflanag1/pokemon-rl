// Replay the submitted actions on the scheduled teams before reporting a score.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const root = process.argv[2] ?? 'artifacts/runs/f62-fixed-2x-foul-play-v1';
const read = path => JSON.parse(fs.readFileSync(root + '/' + path));
const plan = read('plan.json');
const report = read('report.json');
const sides = ['p1', 'p2'];
const seatWins = {p1: 0, p2: 0};
const pairs = {swept: 0, split: 0, lost: 0, other: 0};
const outcomes = {wins: 0, losses: 0, ties: 0, cutoff: 0, interrupted: 0};
const scores = [];
assert.equal(plan.families.length, 128);
assert.equal(report.games.length, 2 * plan.families.length);
for (const [index, family] of plan.families.entries()) {
  const pair = [];
  for (const candidate of sides) {
    const name = String(family.episode).padStart(3, '0') + '-' + candidate;
    const row = read(name + '/result.json');
    assert.deepEqual(row, report.games[scores.length]);
    assert.equal(row.candidate, candidate);
    assert.equal(row.episode, index);
    const session = new StructuredSession();
    try {
      let frame = await session.start({episodeIndex: index, runSeed: family.seed,
        split: 'development', swap: false, tacticalSide: null});
      assert.deepEqual(frame.provenance.teams, family.teams);
      assert.deepEqual(frame.provenance.seed, family.mechanics_seed);
      const log = fs.readFileSync(root + '/' + name + '/actions.jsonl', 'utf8').trim();
      for (const line of log ? log.split('\n') : []) {
        assert.equal(frame.outcome, null);
        const command = JSON.parse(line);
        frame = await submittedStep(session, command);
        if (frame.submitted.some(r => !r.accepted)) {
          assert.deepEqual(frame.submitted, row.interruption.submitted);
        }
      }
      if (row.outcome?.kind === 'administrative_cutoff') {
        assert(Object.values(frame.players).every(p => p.phase === 'move' && p.turn >= 240));
        frame = session.cutoff();
      }
      assert.deepEqual(frame.outcome, row.outcome);
      const terminal = frame.outcome?.kind === 'terminal';
      const score = terminal ? frame.outcome.rewards[candidate] : null;
      assert.equal(score, row.score);
      if (terminal) {
        assert([0, 0.5, 1].includes(score));
        outcomes[score === 1 ? 'wins' : score === 0 ? 'losses' : 'ties']++;
        if (score === 1) seatWins[candidate]++;
      } else if (frame.outcome) outcomes.cutoff++;
      else {
        assert(row.interruption);
        outcomes.interrupted++;
      }
      scores.push(score);
      pair.push(score);
    } finally { session.close(); }
  }
  if (pair.every(s => s === 1)) pairs.swept++;
  else if (pair.every(s => s === 0)) pairs.lost++;
  else if (pair.includes(1) && pair.includes(0)) pairs.split++;
  else pairs.other++;
}
const bounds = [0, 1].map(fill => scores.reduce((sum, s) => sum + (s ?? fill), 0) / scores.length);
assert.deepEqual(bounds, report.score_bounds);
const verification = {gamesReplayed: scores.length, outcomes, seatWins, pairs, bounds};
fs.writeFileSync(root + '/verification.json', JSON.stringify(verification, null, 2), {flag:'wx'});
console.log(verification);
