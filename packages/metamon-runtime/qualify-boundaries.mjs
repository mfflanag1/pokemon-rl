// Discarded F44 engine fixtures. No policy inference or scientific schedules.
import fs from 'node:fs';
import readline from 'node:readline';
import {describe, seedFor} from '../reference-node/engine.mjs';
import {FullShowdownSession} from '../full-showdown/session.mjs';
import {ExternalBenchmarkSession} from '../external-benchmark/session.mjs';
import {ACTIONS} from '../full-showdown/actions.mjs';

const kinds = new Set(['revival', 'recharge', 'forced-switch', 'struggle', 'forme-switch']);
const reference = 'artifacts/reviews/f41-teacher-revival-preparation/teacher-boundary-v2/worker-rpc.jsonl';
let session = null, cursor = 0, executions = 0, kind = null;
const mon = (species, ability, moves = ['protect']) => ({name: species, species, ability, moves,
  level: 80, item: '', teraType: 'Water', evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}});
const reserve = () => [mon('Raichu', 'Static'), mon('Snorlax', 'Immunity'),
  mon('Vaporeon', 'Water Absorb'), mon('Umbreon', 'Synchronize'), mon('Espeon', 'Synchronize')];

function pack(frame) {
  const p = session.projection.players.p1;
  const protocol = p.protocol.slice(cursor); cursor = p.protocol.length;
  const proof = session.stream.battle.p1.pokemon.map((p, i) => ({slot: i, species: p.species.name,
    ident: p.name, hp: p.hp, maxhp: p.maxhp, fainted: p.fainted, active: p.isActive}));
  return {frame: {players: frame.players, submitted: frame.submitted ?? [], outcome: frame.outcome},
    external: {schema_version: 'f34-external-player-v1', side: 'p1', request_id: p.request_id,
      pending: Boolean(p.pending && !session.outcome), protocol},
    proof_only_never_actor_input: {kind, p1: proof, public_lines: session.projection.spectator.slice(-100)}};
}

async function both(actions) {
  const ids = Object.fromEntries(Object.keys(actions).map(side => [side, session.projection.players[side].request_id]));
  const frame = await session.step({actions, request_ids: ids});
  if (frame.submitted.some(row => !row.accepted)) throw new Error('Constructed prefix choice rejected');
  return frame;
}

async function startCase(nextKind) {
  if (!kinds.has(nextKind) || ++executions > 12) throw new Error('Unsupported fixture or execution cap');
  session?.close(); kind = nextKind; cursor = 0;
  if (kind === 'revival') {
    // Re-execute the fixed engineering input commands in the actual engine.
    // Recorded response bytes are never used as acceptance evidence.
    const rows = fs.readFileSync(reference, 'utf8').trim().split('\n').map(JSON.parse);
    const p = rows[1].payload;
    session = new ExternalBenchmarkSession('p1');
    let frame = await session.start({episodeIndex: p.episode_index, runSeed: p.run_seed,
      split: p.split, swap: p.swap, tacticalSide: p.tactical_side});
    for (let i = 2; i <= 20; i++) {
      if (rows[i].op !== 'step') throw new Error('Recorded prefix structure changed');
      frame = await session.step(rows[i].payload);
      if (frame.submitted.some(row => !row.accepted)) throw new Error('Recorded engineering prefix no longer accepted');
    }
    return pack(frame);
  }
  session = new FullShowdownSession();
  session.started = true; session.episodeId = `f44-constructed-${kind}`;
  session.provenance = {source: 'discarded-constructed-f44-boundary', kind,
    reference_commit: describe().commit, scientific_reuse: false};
  const lead = kind === 'recharge' ? mon('Machamp', 'No Guard', ['hyperbeam']) :
    kind === 'forme-switch' ? mon('Palafin', 'Zero to Hero', ['watergun', 'tackle', 'protect', 'flipturn']) :
    mon('Pikachu', 'Static', ['thunderbolt', 'quickattack', 'growl', 'protect']);
  const teams = [[lead, ...reserve()], [mon('Chansey', 'Natural Cure', ['defensecurl']), ...reserve()]];
  await session.stream.write(`>start ${JSON.stringify({formatid: 'gen9randombattle', seed: seedFor('f44-fixed-engine-boundary-v1/' + kind)})}\n` +
    teams.map((team, i) => `>player p${i + 1} ${JSON.stringify({name: `Full p${i + 1}`, team})}`).join('\n'));
  let frame = session.snapshot();
  if (kind === 'recharge') frame = await both({p1: 0, p2: 0});
  if (kind === 'forme-switch') frame = await both({p1: 9, p2: 0});
  if (kind === 'forced-switch' || kind === 'struggle') {
    const battle = session.stream.battle;
    if (kind === 'forced-switch') {
      battle.faint(battle.p1.active[0]); battle.faintMessages(); battle.checkFainted();
      battle.makeRequest('switch');
    } else {
      // Named, disclosed intervention: exhaust existing moves' PP. Actual
      // Showdown request generation and subsequent resolution remain unchanged.
      for (const slot of battle.p1.active[0].moveSlots) slot.pp = 0;
      battle.makeRequest('move');
    }
    battle.add('message', `Discarded constructed F44 fixture: ${kind}`); battle.sendUpdates();
    frame = session.snapshot();
  }
  return pack(frame);
}

for await (const line of readline.createInterface({input: process.stdin, crlfDelay: Infinity})) {
  let command;
  try {
    command = JSON.parse(line); let data;
    if (command.op === 'hello') data = {reference_commit: describe().commit, max_executions: 12};
    else if (command.op === 'start_case') data = await startCase(command.kind);
    else if (command.op === 'step' && session) {
      const frame = await session.step({actions: command.actions, request_ids: command.request_ids});
      frame.submitted = frame.submitted.map(row => ({...row, request_id: command.request_ids[row.side],
        command: ACTIONS[command.actions[row.side]]}));
      data = pack(frame);
    } else if (command.op === 'close') { session?.close(); session = null; data = {closed: true, executions}; }
    else throw new Error('Unknown fixture operation');
    process.stdout.write(JSON.stringify({id: command.id, ok: true, data}) + '\n');
  } catch (error) {
    session?.close(); session = null;
    process.stdout.write(JSON.stringify({id: command?.id ?? null, ok: false, error: error.message}) + '\n');
  }
}
session?.close();
