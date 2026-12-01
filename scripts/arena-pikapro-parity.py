"""Step (b) parity: do Pikapro's battles match the pinned Showdown's, given the same seed, teams and choices?

    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/arena-pikapro-parity.py ROOT [N]

Replays N recorded games from a match arm (default: F74's current bot). For each game the pinned
Showdown's own input log supplies the sodium seed, both packed teams and every choice; Pikapro plays
the same choices and its spectator log is compared line by line with Showdown's. Reports exact
matches, games whose winner differs, and the first divergent line of each mismatch. Adds the result
to ~/.cache/maxcalibur-arena/pikapro.json (the Arena's Prime ladder reads it).
"""
from pathlib import Path
import json
import subprocess
import sys
import unicodedata

import pikapro

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / ".cache/maxcalibur-arena/pikapro.json"
SKIP = ("|t:|", "|split|", "|request|", "|player|", "|gametype|", "|gen|", "|tier|", "|rule|", "|teamsize|", "|")


def normalize(lines):
    out = []
    for l in lines:
        if not l.startswith("|") or l == "|" or l.startswith(SKIP[:-1]):
            continue
        out.append(l)
    return out


def mechanics(lines):
    """Drop messages known to differ only in wording/order between Showdown commits (No Retreat's start and
    trapped notices, hints), and accents; what remains is every move, damage roll, status and faint."""
    out = []
    for l in lines:
        if "No Retreat" in l or l.endswith("|trapped") or l.startswith("|-hint|"):
            continue
        out.append(unicodedata.normalize("NFKD", l).encode("ascii", "ignore").decode())
    return out


def replay(record):
    seed = None
    teams, names = {}, {}
    choices = []
    for line in record["input"]:
        if line.startswith(">start "):
            seed = json.loads(line[7:])["seed"]
        elif line.startswith(">player "):
            side, _, payload = line[8:].partition(" ")
            info = json.loads(payload)
            teams[side], names[side] = info["team"], info.get("name", side)
        elif line[:4] in (">p1 ", ">p2 "):
            choices.append((line[1:3], line[4:]))
    if not (isinstance(seed, str) and seed.startswith("sodium,")):
        raise ValueError(f"unexpected seed {seed!r}")
    battle = pikapro.Battle("gen9randombattle", [teams["p1"], teams["p2"]], seed=bytes.fromhex(seed.split(",", 1)[1]),
                            players=[names["p1"], names["p2"]])
    for side, choice in choices:
        battle.submit(side, choice)
    return normalize(battle.log("spectator")), getattr(battle, "winner", None)


def main():
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/runs/f74-tera-option-match-v1/current").resolve()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    games = sorted(p.parent.name for p in root.glob("*/result.json"))[:n]
    out = subprocess.run(["node", "packages/arena/export-inputs.mjs", str(root), *games], cwd=ROOT,
                         capture_output=True, text=True, timeout=1800)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    exact, same_mechanics, first_diffs, errors = 0, 0, [], []
    for rec in rows:
        want = normalize(rec["log"])
        try:
            got, _ = replay(rec)
        except Exception as exc:  # noqa: BLE001
            errors.append(dict(game=rec["game"], error=repr(exc)[:300]))
            continue
        if got == want:
            exact += 1
            same_mechanics += 1
            continue
        if mechanics(got) == mechanics(want):
            same_mechanics += 1
        k = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
        first_diffs.append(dict(game=rec["game"], line=k, showdown=want[k] if k < len(want) else None,
                                pikapro=got[k] if k < len(got) else None,
                                showdown_lines=len(want), pikapro_lines=len(got)))
    result = dict(root=str(root.relative_to(ROOT)), games=len(rows), exact=exact, same_mechanics=same_mechanics,
                  mismatched=len(first_diffs), errors=len(errors), examples=first_diffs, error_examples=errors[:4],
                  pikapro_showdown_commit="5b88c47 (Pikapro README)",
                  our_showdown_commit=json.loads((ROOT / "showdown.pin.json").read_text())["commit"][:7])
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["parity"] = result
    if "summary" in data:
        data["summary"] = (data["summary"].split(" · parity")[0] +
                           f" · parity {exact}/{len(rows)} exact, {same_mechanics}/{len(rows)} same mechanics")
    OUT.write_text(json.dumps(data, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
