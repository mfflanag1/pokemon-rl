"""Opt-in Maxcalibur with the F72 native engine and a single search process per battle."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "artifacts/reviews/f72-search-profile-v1/candidate"
ENGINE_HASH = "c89819077753b84f0901c2c9bbb7eaacb61b883a65bf492303f4e6ef93abd2e3"

if __name__ == "__main__":
    sys.path.insert(0, str(OVERLAY))

from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_revival.teacher import AcceptedTeacher
from fp.search import main as native


def check_engine():
    import poke_engine.poke_engine as engine
    path = Path(engine.__file__).resolve()
    if OVERLAY not in path.parents or sha256(path.read_bytes()).hexdigest() != ENGINE_HASH:
        raise RuntimeError("Unexpected F72 native engine")
    return os.getpid()


class BattlePool:
    def __init__(self):
        check_engine()
        self.executor = ProcessPoolExecutor(max_workers=1, initializer=check_engine)

    def borrow(self, max_workers):
        if max_workers != 1:
            raise ValueError("This search worker requires a single process")
        return nullcontext(self.executor)

    def choose(self, teacher, envelope, mask, request_id):
        # Upstream waits on every future before returning its decision. Each task
        # reconstructs its own native state from the newly serialized world.
        with patch.object(native, "ProcessPoolExecutor", self.borrow):
            return teacher.choose(envelope, mask, request_id)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def serve():
    pool = None
    teacher = None
    legal.select_legal_from_mcts_results = select_top_mass
    try:
        for line in sys.stdin:
            cmd = json.loads(line)
            op = cmd["op"]
            if op == "start" and pool is None:
                teacher = AcceptedTeacher(cmd["side"], cmd["search_time_ms"], cmd["seed"])
                pool = BattlePool()
                data = {"started": True}
            elif op == "close":
                if pool is not None:
                    pool.close()
                pool = teacher = None
                data = {"closed": True}
            elif op == "choose" and pool is not None:
                data = pool.choose(teacher, cmd["input"], cmd["legal_mask"], cmd["request_id"])
            elif op == "feedback" and teacher is not None:
                data = teacher.feedback(cmd["request_id"], cmd["accepted"])
            else:
                raise ValueError("Unexpected command or inactive battle")
            print(json.dumps(dict(id=cmd["id"], ok=True, data=data), allow_nan=False), flush=True)
    finally:
        if pool is not None:
            pool.close()


if __name__ == "__main__":
    serve()
