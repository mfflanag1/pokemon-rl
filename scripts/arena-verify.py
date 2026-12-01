"""Replay every game of a card run under the pinned Showdown and check it against its result.

    .venv/bin/python scripts/arena-verify.py RUN

For each game folder (any arm): rebuild the battle from actions.jsonl through packages/arena/spectate.mjs
and require the same outcome (winner, kind) as result.json, and a mind.jsonl. This is what makes games
played on other machines (Docker, Prime sandboxes) trustworthy here. Writes RUN/verification.json.
"""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(run):
    run = Path(run) if Path(run).is_absolute() else ROOT / "artifacts/runs" / run
    games = sorted(p.parent for p in run.glob("*/*/result.json"))
    proc = subprocess.Popen(["node", "packages/arena/spectate.mjs"], cwd=ROOT, text=True, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ok, bad, unresolved = 0, [], []
    for i, folder in enumerate(games):
        result = json.loads((folder / "result.json").read_text())
        want = result.get("outcome")
        if want is None and result.get("interruption"):        # stopped during play (e.g. a Foul Play error): no outcome to check
            unresolved.append(dict(game=str(folder.relative_to(run)), interruption=result["interruption"]))
            continue
        proc.stdin.write(json.dumps({"id": i, "op": "poll", "root": str(folder.parent), "game": folder.name, "from": 0}) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        got = (reply.get("data") or {}).get("outcome")
        same = reply.get("ok") and got is not None and want is not None and \
            got.get("kind") == want.get("kind") and got.get("winner") == want.get("winner")
        if reply.get("ok") and got is None and want and want.get("kind") == "administrative_cutoff":
            # The runner's turn cap, not Showdown: the replay must stop unfinished at the recorded turn.
            turns = [l for l in (reply.get("data") or {}).get("lines", []) if l.startswith("|turn|")]
            same = bool(turns) and int(turns[-1][6:]) == want.get("turns")
        if same and (folder / "mind.jsonl").exists():
            ok += 1
            proc.stdin.write(json.dumps({"id": -1, "op": "drop", "root": str(folder.parent), "game": folder.name}) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
        else:
            bad.append(dict(game=str(folder.relative_to(run)), recorded=want, replayed=got,
                            error=None if reply.get("ok") else str(reply.get("error"))[:200],
                            mind=(folder / "mind.jsonl").exists()))
    proc.stdin.close()
    proc.wait(timeout=30)
    out = dict(games=len(games), verified=ok, unresolved=unresolved, failed=bad)
    (run / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in out.items()}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
