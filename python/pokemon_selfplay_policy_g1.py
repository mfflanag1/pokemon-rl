"""Gate G1's self-play checkpoint as its own match-runner arm (card G2 compares it with a newer one on the
same pairs). Pins MAXCALIBUR_POLICY to that checkpoint, then runs python/pokemon_selfplay_policy.py."""
from pathlib import Path
import os
import sys

CHECKPOINT = Path.home() / ".cache/maxcalibur-arena/selfplay/g1-policy-iter-10039.npz"
if __name__ == "__main__":
    os.environ["MAXCALIBUR_POLICY"] = str(CHECKPOINT)
    bridge = Path(__file__).resolve().parent / "pokemon_selfplay_policy.py"
    os.execv(sys.executable, [sys.executable, str(bridge)])
