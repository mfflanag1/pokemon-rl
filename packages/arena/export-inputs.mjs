// For the Pikapro parity test: replay recorded games through the pinned Showdown and print, per game,
// Showdown's own input log (the >start seed, >player teams and every choice) and the public log.
//   node packages/arena/export-inputs.mjs ROOT GAME [GAME…]      -> one JSON object per line
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {UPSTREAM} from '../reference-node/provenance.mjs';

const {extractChannelMessages} = createRequire(import.meta.url)(UPSTREAM + '/dist/sim/battle.js');
const [root, ...games] = process.argv.slice(2);
const plan = JSON.parse(fs.readFileSync(path.join(root, 'plan.json'), 'utf8'));
for (const game of games) {
  const episode = Number(game.split('-')[0]);
  const family = plan.families[episode];
  const session = new StructuredSession();
  try {
    let frame = await session.start({episodeIndex: episode, runSeed: family.seed, split: 'development', swap: false,
      tacticalSide: null});
    const text = fs.readFileSync(path.join(root, game, 'actions.jsonl'), 'utf8').trim();
    for (const line of text ? text.split('\n') : []) frame = await submittedStep(session, JSON.parse(line));
    const battle = session.stream.battle;
    const log = extractChannelMessages(battle.log.join('\n'), [0])[0]
      .filter(l => l.startsWith('|') && !l.startsWith('|t:|') && !l.startsWith('|split|') && !l.startsWith('|request|'));
    process.stdout.write(JSON.stringify({game, input: battle.inputLog, log, outcome: frame.outcome}) + '\n');
  } finally { session.close(); }
}
