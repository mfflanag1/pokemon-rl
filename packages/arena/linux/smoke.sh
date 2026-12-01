#!/usr/bin/env bash
# Smoke test for the Linux image: one Showdown session, both engines load, then a 1-pair card shard.
set -euo pipefail
cd /maxcalibur
echo "== pin"; cat LINUX_PIN.json | head -40
echo "== showdown"
node -e "import('./packages/structured-policy/session.mjs').then(async m => { const s = new m.StructuredSession(); \
  const f = await s.start({episodeIndex: 0, runSeed: 1, split: 'development', swap: false, tacticalSide: null}); \
  console.log('teams', f.provenance.teams.length); s.close(); })" 2>&1 | grep -v worker-watch
echo "== engines"
PYTHONPATH=python .venv-f34-external/bin/python -c "
import sys; sys.path.insert(0, 'artifacts/reviews/f72-search-profile-v1/candidate')
import pokemon_battle_worker as w; print('F72 worker check ok, pid', w.check_engine())"
PYTHONPATH=python .venv-f34-external/bin/python -c "
from pokemon_external_benchmark.foul_play import verify_runtime; verify_runtime(); print('Foul Play pin ok')"
if [[ -n "${CARD_RUN:-}" ]]; then
  echo "== shard ${SHARD:-0/1} of ${CARD_RUN}"
  PYTHONPATH=python .venv/bin/python scripts/arena-card.py --play "${CARD_RUN}" --shard "${SHARD:-0/1}"
fi
