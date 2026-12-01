// Separate development sample for checking hidden-set coverage, never passed to a bot.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {officialPlan} from '../full-training/session.mjs';
import {Dex} from '../reference-node/engine.mjs';

const root = 'artifacts/reviews/f71-set-coverage-v1';
const keys = new Set();
for (const panel of ['f64-equal-2x-foul-play-v1','f66-confirm-equal-2x-foul-play-v1']) {
  const p = JSON.parse(fs.readFileSync('artifacts/runs/'+panel+'/plan.json'));
  for (const family of p.families) for (const team of family.teams) keys.add(team.team_key);
}
const leads = [];
for (let episode = 0; episode < 128; episode++) {
  for (const team of officialPlan(episode, 71005211, 'development', false).teams) {
    assert(team.partition === 'development' && !keys.has(team.team_key));
    keys.add(team.team_key);
    const m = team.team[0];
    leads.push({teamKey:team.team_key, species:Dex.species.get(m.species).id, level:m.level,
      item:Dex.items.get(m.item).id, ability:Dex.abilities.get(m.ability).id,
      tera:Dex.types.get(m.teraType).id, moves:m.moves.map(id => Dex.moves.get(id).id).sort()});
  }
}
fs.mkdirSync(root, {recursive:true});
fs.writeFileSync(root+'/leads.json',JSON.stringify(leads),{flag:'wx'});
console.log(leads.length,'lead sets');
