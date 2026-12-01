"""F73 worker with the F74 early Tera value in its private native engine."""
from hashlib import sha256
from pathlib import Path
import os
import sys
from unittest.mock import patch

OVERLAY = Path(__file__).resolve().parents[1] / "artifacts/reviews/f74-replay-policy-v1/candidate"
ENGINE_HASH = "97c31bc7d751a2430d3e7b248a3becca00ccb1638ef7c63925da3a3728cb5778"

def check_candidate():
    import poke_engine.poke_engine as ext
    path = Path(ext.__file__).resolve()
    if OVERLAY not in path.parents or sha256(path.read_bytes()).hexdigest() != ENGINE_HASH:
        raise RuntimeError("Unexpected F74 engine")
    return os.getpid()

if __name__ == "__main__":
    sys.path.insert(0, str(OVERLAY))
    import pokemon_battle_worker as worker
    with patch.object(worker, "check_engine", check_candidate):
        worker.serve()
