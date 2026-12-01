import readline from 'node:readline';
import {pathToFileURL} from 'node:url';
import {TeacherAssistedSession} from '../teacher-assisted/worker.mjs';
import {ExternalBenchmarkSession} from '../external-benchmark/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';
import {validateEpisodeArgs} from '../full-training/session.mjs';
import {describe} from '../reference-node/engine.mjs';

const fields = Object.freeze({
  hello: ['op', 'id'],
  start: ['op', 'id', 'run_seed', 'episode_index', 'split', 'swap', 'external_side', 'baseline_side'],
  step: ['op', 'id', 'actions', 'request_ids'], cutoff: ['op', 'id'], close: ['op', 'id'],
});

export function validateCommand(command) {
  if (!command || typeof command !== 'object' || Array.isArray(command) || !fields[command.op]) {
    throw new Error('Unknown F43 command');
  }
  if (Object.keys(command).some(key => !fields[command.op].includes(key))) throw new Error('Unsupported F43 command field');
  if (!Number.isSafeInteger(command.id) || command.id < 0) throw new Error('Invalid command ID');
  if (command.op === 'start') {
    validateEpisodeArgs(command.episode_index, command.run_seed, command.split, command.swap);
    if (command.split !== 'development') throw new Error('F43 admits development evaluation only');
    if (!['p1', 'p2'].includes(command.external_side)) throw new Error('External side must be p1 or p2');
    const other = command.external_side === 'p1' ? 'p2' : 'p1';
    if (command.baseline_side !== other) throw new Error('Baseline must occupy the opposing side');
  }
  return command;
}

export class MetamonCompatibilitySession extends TeacherAssistedSession {
  constructor(externalSide) {
    super();
    if (!['p1', 'p2'].includes(externalSide)) throw new Error('External side must be p1 or p2');
    this.externalSide = externalSide;
    this.externalCursor = 0;
  }

  externalInput() {
    // Reuse the existing player-only projection checks and advancing cursor.
    return ExternalBenchmarkSession.prototype.externalInput.call(this);
  }

  bundle(frame) {
    // Keep the observed transport's frame schema at top level. The only payload
    // handed to the external parser is this seat's projected protocol envelope.
    return {...frame, external: this.externalInput()};
  }
}

export async function main() {
  let session = null, lastId = -1;
  for await (const line of readline.createInterface({input: process.stdin, crlfDelay: Infinity})) {
    let command;
    try {
      if (line.length > 1_000_000) throw new Error('Oversized command');
      command = validateCommand(JSON.parse(line));
      if (command.id <= lastId) throw new Error('Command ID must increase');
      lastId = command.id;
      let data;
      if (command.op === 'hello') {
        data = {schema_version: 'opponent-mix-worker-v1', integration: 'f43-metamon-player-v1',
          external_schema: 'f34-external-player-v1', format: 'gen9randombattle',
          reference_commit: describe().commit, splits: ['development']};
      } else if (command.op === 'start') {
        if (session) throw new Error('Close current F43 session before another start');
        session = new MetamonCompatibilitySession(command.external_side);
        data = session.bundle(await session.start({episodeIndex: command.episode_index,
          runSeed: command.run_seed, split: command.split, swap: command.swap,
          tacticalSide: null, baselineSide: command.baseline_side}));
      } else if (command.op === 'step' && session) {
        data = session.bundle(await submittedStep(session, command));
      } else if (command.op === 'cutoff' && session) {
        data = session.bundle(session.cutoff());
      } else if (command.op === 'close') {
        session?.close(); session = null; data = {closed: true};
      } else throw new Error('Missing F43 session');
      process.stdout.write(JSON.stringify({id: command.id, ok: true, data}) + '\n');
    } catch (error) {
      session?.close(); session = null;
      process.stdout.write(JSON.stringify({id: command?.id ?? null, ok: false, error: error.message}) + '\n');
    }
  }
  session?.close();
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
