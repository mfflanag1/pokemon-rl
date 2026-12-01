"""Gate G2's self-play checkpoint as its own match-runner arm (card G3 compares Stage 1's transformer against
it on the same pairs). Pins MAXCALIBUR_POLICY to G2's checkpoint, then runs python/pokemon_selfplay_policy.py."""
from pathlib import Path
import os
import sys

CHECKPOINT = Path.home() / ".cache/maxcalibur-arena/selfplay/g2-policy-10166.npz"
if __name__ == "__main__":
    os.environ["MAXCALIBUR_POLICY"] = str(CHECKPOINT)
    bridge = Path(__file__).resolve().parent / "pokemon_selfplay_policy.py"
    os.execv(sys.executable, [sys.executable, str(bridge)])
