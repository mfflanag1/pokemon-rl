import readline from 'node:readline';
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const sides = ['p1', 'p2'];
let session;
const cursors = {p1: 0, p2: 0};

function project(frame) {
  const seats = {};
  for (const side of sides) {
    const player = session.projection.players[side];
    const protocol = player.protocol.slice(cursors[side]);
    cursors[side] = player.protocol.length;
    for (const line of protocol) {
      if (line.startsWith('|split|')) throw Error('Unsplit private protocol');
      if (line.startsWith('|request|')) {
        const own = JSON.parse(line.slice(9))?.side;
        if (own && own.id !== side) throw Error('Wrong private request owner');
      }
    }
    seats[side] = {mask: frame.players[side].mask, phase: frame.players[side].phase,
      turn: frame.players[side].turn, input: {schema_version: 'f34-external-player-v1', side,
        request_id: player.request_id, pending: Boolean(player.pending && !frame.outcome), protocol}};
  }
  return {seats, outcome: frame.outcome, submitted: frame.submitted ?? [], provenance: frame.provenance};
}

for await (const line of readline.createInterface({input: process.stdin, crlfDelay: Infinity})) {
  let cmd;
  try {
    cmd = JSON.parse(line);
    let frame;
    if (cmd.op === 'start' && !session) {
      session = new StructuredSession();
      frame = await session.start({episodeIndex: cmd.episode, runSeed: cmd.seed,
        split: 'development', swap: false, tacticalSide: null});
    } else if (cmd.op === 'fork' && session) {
      const rng = session.stream.battle.prng;
      const before = rng.getSeed();
      if (cmd.seed !== null) {
        if (!/^sodium,[a-f0-9]{64}$/.test(cmd.seed)) throw Error('Invalid continuation seed');
        rng.setSeed(cmd.seed);
      }
      process.stdout.write(JSON.stringify({id: cmd.id, ok: true, data: {before, after: rng.getSeed()}}) + '\n');
      continue;
    } else if (cmd.op === 'step' && session) {
      frame = await submittedStep(session, cmd);
    } else if (cmd.op === 'cutoff' && session) {
      frame = session.cutoff();
    } else throw Error('Unexpected operation');
    process.stdout.write(JSON.stringify({id: cmd.id, ok: true, data: project(frame)}) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({id: cmd?.id, ok: false, error: String(e)}) + '\n');
  }
}
session?.close();
