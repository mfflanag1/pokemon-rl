// Extract only the candidate's visible state before the F69 focal action.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {fraction} from '../showdown-panel/policy.mjs';
import {proxies} from './attack-value.mjs';

const out = 'artifacts/reviews/f70-comeback-position-v1';
const anchor = 'artifacts/runs/f69-first-move-recovery-search-v1';
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hazardCount = side => ['stealthrock','spikes','toxicspikes','stickyweb']
  .reduce((n, key) => n + Number(side[key] ?? 0), 0);

function features(player, protocol) {
  const revealed = player.opponent.filter(Boolean);
  const foe = revealed.find(p => p.active);
  assert(foe && player.own.length === 6 && player.phase === 'move');
  const pressure = proxies({...player, opponent:revealed}).pressure.slice(0,4).filter(Boolean);
  const teraUsed = side => Number(protocol.some(line => line.startsWith('|-terastallize|' + side)));
  const other = player.side === 'p1' ? 'p2' : 'p1';
  const missingHP = team => team.reduce((n, p) => n + 1 - fraction(p), 0);
  const f = {
    hpDamageBalance: missingHP(revealed) - missingHP(player.own),
    foeActiveHP: fraction(foe),
    foeLargestOffensiveBoost: Math.max(0, ...['atk','spa','spe'].map(stat => foe.boosts[stat] ?? 0)),
    hazardBalance: hazardCount(player.side_conditions.opponent) - hazardCount(player.side_conditions.own),
    teraBalance: teraUsed(other) - teraUsed(player.side),
    bestImmediateDamageShare: Math.max(0, ...pressure.map(m => m.portion)),
  };
  assert(Object.values(f).every(Number.isFinite));
  return f;
}

const rows = [];
assert.equal(read(path.join(anchor,'verification.json')).positions, 244);
for (const r of read(path.join(anchor,'report.json')).cases) {
  const root = path.join('artifacts/runs',r.panel);
  const family = read(path.join(root,'plan.json')).families[r.episode];
  const name = String(r.episode).padStart(3,'0') + '-' + r.candidate;
  const bytes = fs.readFileSync(path.join(root,name,'actions.jsonl'));
  assert.equal(sha(bytes), r.source_sha256);
  const actions = bytes.toString().trim().split('\n').map(JSON.parse);
  const session = new StructuredSession();
  try {
    let frame = await session.start({episodeIndex:r.episode,runSeed:family.seed,
      split:'development',swap:false,tacticalSide:null});
    assert.deepEqual(frame.provenance.teams,family.teams);
    assert.deepEqual(frame.provenance.seed,family.mechanics_seed);
    for (const cmd of actions.slice(0,r.index)) {
      frame = await submittedStep(session,cmd);
      assert(frame.submitted.every(x => x.accepted));
    }
    const player = frame.players[r.candidate];
    assert.equal(frame.outcome,null);
    assert.equal(player.side,r.candidate);
    assert.equal(player.turn,r.turn);
    assert.equal(player.mask.filter(Boolean).length,r.legal_count);
    assert.equal(player.phase,'move');
    rows.push({panel:r.panel,episode:r.episode,side:r.candidate,
      features:features(player,session.projection.players[r.candidate].protocol)});
  } finally { session.close(); }
}
assert.equal(rows.length,244);
fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(path.join(out,'features.json'),JSON.stringify(rows),{flag:'wx'});
console.log(rows.length, 'pre-decision positions');
