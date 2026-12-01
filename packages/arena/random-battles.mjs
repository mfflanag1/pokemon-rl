// Baseline for the Pikapro probe: random legal actions on both sides through the project's pinned
// Showdown (StructuredSession, one process), for SECONDS. Prints {"battles_per_s": …, …} as JSON.
import {StructuredSession} from '../structured-policy/session.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

const seconds = Number(process.argv[2] ?? 10);
const sides = ['p1', 'p2'];
let battles = 0, requests = 0, episode = 0;
let seed = 12345;
const rand = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const start = performance.now();
while ((performance.now() - start) / 1000 < seconds) {
  const session = new StructuredSession();
  try {
    let frame = await session.start({episodeIndex: episode++, runSeed: 7, split: 'development', swap: false, tacticalSide: null});
    for (let i = 0; i < 2000 && !frame.outcome; i++) {
      const actions = {}, ids = {};
      for (const side of sides) {
        const p = session.projection.players[side];
        if (!p.pending) continue;
        const legal = frame.players[side].mask.flatMap((ok, a) => ok ? [a] : []);
        actions[side] = legal[Math.floor(rand() * legal.length)];
        ids[side] = p.request_id;
      }
      frame = await submittedStep(session, {actions, request_ids: ids});
      requests++;
    }
    battles++;
  } finally { session.close(); }
}
const elapsed = (performance.now() - start) / 1000;
console.log(JSON.stringify({battles, seconds: +elapsed.toFixed(2), battles_per_s: +(battles / elapsed).toFixed(2),
  requests_per_s: Math.round(requests / elapsed)}));
