// Live spectator for the Arena (Rex): rebuild each game's public log from its
// actions.jsonl while the match is still being played, the same way
// export-battle-replays.mjs does after it ends.
//
//   node packages/arena/spectate.mjs        (JSON lines on stdin/stdout)
//   {"id":1,"op":"poll","root":"<arm dir with plan.json>","game":"012-p1","from":0}
//     -> {"id":1,"ok":true,"data":{"lines":[...new public lines...],"steps":N,"outcome":null|{...}}}
//   {"id":2,"op":"drop","root":...,"game":...}       forget a finished game
//
// A game folder may hold fork.json {"at": step, "seed": "sodium,…"}: the
// mechanics seed is replaced before that step, as fork-worker.mjs does.
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import {isDeepStrictEqual} from 'node:util';
import {createRequire} from 'node:module';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {UPSTREAM} from '../reference-node/provenance.mjs';

const {extractChannelMessages} = createRequire(import.meta.url)(UPSTREAM + '/dist/sim/battle.js');
const games = new Map();
const plans = new Map();

function plan(root) {
  if (!plans.has(root)) plans.set(root, JSON.parse(fs.readFileSync(path.join(root, 'plan.json'), 'utf8')));
  return plans.get(root);
}

async function open(root, game) {
  const folder = path.join(root, game);
  const meta = fs.existsSync(path.join(folder, 'game.json')) ?
    JSON.parse(fs.readFileSync(path.join(folder, 'game.json'), 'utf8')) : null;
  const episode = meta?.episode ?? Number(game.split('-')[0]);
  const family = meta?.family ?? plan(root).families[episode];
  const session = new StructuredSession();
  const frame = await session.start({episodeIndex: family.episode ?? episode, runSeed: family.seed,
    split: 'development', swap: false, tacticalSide: null});
  if (!isDeepStrictEqual(frame.provenance.teams, family.teams)) throw Error('Team mismatch');
  const forkFile = path.join(folder, 'fork.json');
  const fork = fs.existsSync(forkFile) ? JSON.parse(fs.readFileSync(forkFile, 'utf8')) : null;
  return {session, frame, applied: 0, sent: 0, fork, folder};
}

function publicLog(g) {
  const log = extractChannelMessages(g.session.stream.battle.log.join('\n'), [0])[0];
  return log.filter(l => l.startsWith('|') && !l.startsWith('|t:|') && !l.startsWith('|split|') && !l.startsWith('|request|'));
}

async function poll(root, game, from) {
  const key = root + '\u0000' + game;
  if (!games.has(key)) games.set(key, await open(root, game));
  const g = games.get(key);
  // actions.jsonl is written when a game ends; live.jsonl (card runs) is flushed after every step.
  const recorded = name => {
    let text = '';
    try { text = fs.readFileSync(path.join(g.folder, name), 'utf8'); } catch { text = ''; }
    return text.slice(0, text.lastIndexOf('\n') + 1).split('\n').filter(Boolean);
  };
  const done = recorded('actions.jsonl'), live = recorded('live.jsonl');
  const complete = live.length > done.length ? live : done;
  for (; g.applied < complete.length; g.applied++) {
    if (g.fork && g.fork.at === g.applied) g.session.stream.battle.prng.setSeed(g.fork.seed);
    g.frame = await submittedStep(g.session, JSON.parse(complete[g.applied]));
  }
  const log = publicLog(g);
  // `from` (lines the caller already holds) keeps several readers of one game independent.
  const lines = log.slice(Number.isInteger(from) ? from : g.sent);
  g.sent = log.length;
  return {lines, total: log.length, steps: g.applied, outcome: g.frame.outcome ?? null};
}

for await (const line of readline.createInterface({input: process.stdin, crlfDelay: Infinity})) {
  let cmd;
  try {
    cmd = JSON.parse(line);
    let data;
    if (cmd.op === 'poll') data = await poll(cmd.root, cmd.game, cmd.from);
    else if (cmd.op === 'drop') {
      const key = cmd.root + '\u0000' + cmd.game;
      games.get(key)?.session.close();
      games.delete(key);
      data = {dropped: true};
    } else throw Error('Unexpected operation');
    process.stdout.write(JSON.stringify({id: cmd.id, ok: true, data}) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({id: cmd?.id, ok: false, error: String(e?.stack ?? e)}) + '\n');
  }
}
for (const g of games.values()) g.session.close();
