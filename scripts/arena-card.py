"""Run one experiment card: Maxcalibur arms against pinned Foul Play on fresh, seat-swapped team pairs.

    .venv/bin/python scripts/arena-card.py CARD.json [--force]          prepare, play and report locally
    .venv/bin/python scripts/arena-card.py --prepare CARD.json           fix the panel only; prints the run folder
    .venv/bin/python scripts/arena-card.py --play RUN [--shard I/N]      play every N-th game (a sandbox, or locally)
    .venv/bin/python scripts/arena-card.py --report RUN                  score all game folders (after merging shards)

A card (written by the Arena in Rex, or by hand) fixes the question before any game is played:

    {"id": "A1", "slug": "tera-value-confirm", "title": "...", "change": "...",
     "arms": {"current": "pokemon_battle_worker", "challenger": "pokemon_tera_option"},
     "budget": 200, "opponent_budget": 200, "pairs": 128, "parallel": 8,
     "rule": {"challenger_lower": 0.5, "gain_lower": 0.0}}

The first arm is the baseline. Teams are fresh: none appears in any earlier panel
under artifacts/runs. Arms play the same pairs from both seats, interleaved. Every
decision's search audit is logged to mind.jsonl beside actions.jsonl (the Arena's
"bot's mind"). Output: artifacts/runs/arena-<id>-<slug>/ (plan.json, card.json, one
folder per arm, report.json) and docs/<id>_<SLUG>.md with the verdict. Local CPU only.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np

match = importlib.import_module("match-fixed-2x-foul-play")
schedule = match.schedule
ROOT = match.ROOT
RUNS = ROOT / "artifacts/runs"
FOUL_PLAY = "pokemon_external_benchmark.foul_play"


class MindWorker(match.JsonWorker):
    """JsonWorker that appends every bot decision, with Maxcalibur's root candidates, to the game's mind.jsonl."""

    def __init__(self, command, stderr_path, *args, **kwargs):
        super().__init__(command, stderr_path, *args, **kwargs)
        self.policy = Path(stderr_path).stem
        self.mind = Path(stderr_path).parent / "mind.jsonl"
        self.turn = 0

    def request(self, op, **payload):
        reply = super().request(op, **payload)
        if op == "step" and self.policy == "showdown":
            # The runner's actions.jsonl is buffered until the game ends; this flushed copy lets the
            # Arena follow games live. Same lines, same order (written only for accepted steps).
            if all(r.get("accepted") for r in reply.get("submitted", [])):
                with (self.mind.parent / "live.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(actions=payload["actions"], request_ids=payload["request_ids"])) + "\n")
        if op == "choose" and self.policy in ("maxcalibur", "foul_play") and isinstance(reply, dict) and "action" in reply:
            for line in payload["input"].get("protocol", []):
                if line.startswith("|turn|"):
                    self.turn = int(line[6:])
            row = dict(policy=self.policy, side=payload["input"]["side"], request_id=payload["input"]["request_id"],
                       turn=self.turn, action=reply["action"], decision=reply.get("decision"))
            if "actual_search_total_ms" in reply:            # variable-budget workers (e.g. pokemon_second_look)
                row["actual_ms"] = reply["actual_search_total_ms"]
            audit = (reply.get("selection") or {}).get("audit") or {}
            if "second_look" in audit:
                row["second_look"] = bool(audit["second_look"])
            if audit.get("candidates"):
                total = sum(c.get("mass", 0) for c in audit["candidates"]) or 1.0
                row["candidates"] = [[c.get("choice"), c.get("action"), round(c.get("mass", 0) / total, 5)]
                                     for c in audit["candidates"]]
            with self.mind.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        return reply


def busy() -> list[str]:
    """Other match workers already running: Foul Play's wall-clock search weakens under load."""
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
    return [l.strip() for l in ps if FOUL_PLAY in l or "search-match/worker.mjs" in l]


def earlier_panels(out: Path) -> list[str]:
    names = []
    for path in RUNS.glob("*/plan.json"):
        if path.parent == out:
            continue
        try:
            families = schedule.read(path).get("families")
        except (OSError, ValueError):
            continue
        if isinstance(families, list) and families and all(
                isinstance(f, dict) and all(isinstance(t, dict) and "team_key" in t for t in f.get("teams", []))
                for f in families):
            names.append(path.parent.name)
    return sorted(names)


def bounds(rows, pairs):
    raw = np.array([r["score"] if r["score"] is not None else np.nan for r in rows], dtype=float).reshape(pairs, 2)
    return np.stack([np.nan_to_num(raw, nan=v).mean(axis=1) for v in (0, 1)])


def summarize(b, draws):
    return dict(point=b.mean(axis=1).tolist(),
                ci=[float(np.quantile(b[i][draws].mean(axis=1), q)) for i, q in enumerate((.025, .975))])


def write_doc(card, out, summary, arms):
    names = list(arms)
    rows = []
    for k in names:
        s = summary[k]
        w = sum(1 for g in s["games"] if g == 1)
        l = sum(1 for g in s["games"] if g == 0)
        rows.append(f"| {k} (`{arms[k]}`) | {w}–{l} | {s['point'][0]:.1%} | {s['ci'][0]:.1%}–{s['ci'][1]:.1%} | "
                    f"{s['mean_ms'].get('maxcalibur', 0):.0f} ms |")
    gain = summary.get("gain")
    verdict = "**Advance.**" if summary["advance"] else "**Do not advance.**"
    lines = [f"# {card['id']} · {card['title']}", "",
             f"{verdict} {card.get('change', '')}".strip(), "",
             "| Arm | W–L | Win rate | Paired 95% | Mean decision |", "|---|---:|---:|---:|---:|", *rows, ""]
    if gain:
        lines += [f"Gain of {names[-1]} over {names[0]}: **{gain['point'][0]:+.1%}** (conservative paired 95% "
                  f"{gain['ci'][0]:+.1%} to {gain['ci'][1]:+.1%}).", ""]
    rule = card.get("rule", {})
    lines += ["## Design", "",
              f"- {card['pairs']} fresh development team pairs, each played from both seats by every arm against pinned "
              f"Foul Play (commit `{summary['opponent_commit'][:12]}`); no team appears in an earlier panel.",
              f"- Search: Maxcalibur `budget={card['budget']}` (2×{card['budget']} ms), Foul Play `budget={card['opponent_budget']}`; "
              f"{card.get('parallel', 8)} games at a time.",
              f"- Rule fixed before the games: advance if the last arm's lower bound exceeds {rule.get('challenger_lower', 0.5):.0%}"
              + (f" and its gain's lower bound exceeds {rule.get('gain_lower', 0):+.0%}" if len(names) > 1 else "") + ".",
              "- Intervals: 20,000 bootstrap draws of whole team pairs; unfinished games bounded on [0, 1].",
              f"- Wall time: {summary['elapsed_seconds'] / 60:.0f} min. Mean decision time: Maxcalibur "
              f"{summary[names[0]]['mean_ms'].get('maxcalibur', 0):.0f} ms, Foul Play {summary[names[0]]['mean_ms'].get('foul_play', 0):.0f} ms "
              "(F74, on an idle machine: 444 and 557 ms). Both searches are timed, so a busier machine weakens both bots; "
              "arms are interleaved, so the gain stays a fair comparison" + (f"; load average while playing {summary['load']}" if summary.get('load') else "") + ".", "",
              "## Files", "", f"- Run: `artifacts/runs/{out.name}/` (card.json, plan.json, report.json, one folder per arm).",
              "- Every game folder has actions.jsonl, result.json and mind.jsonl (each decision's root candidates).",
              "- Watch any game in the Arena's Theater (Rex: Cmd+; then p).", ""]
    doc = ROOT / "docs" / f"{card['id']}_{card['slug'].upper().replace('-', '_')}.md"
    doc.write_text("\n".join(lines))
    return doc


def prepare(card_path, force=False) -> Path:
    """Fix the panel before any game: fresh pairs, plan.json, card.json and one folder per arm."""
    card = json.loads(Path(card_path).read_text())
    pairs = int(card["pairs"])
    out = RUNS / f"arena-{card['id'].lower()}-{card['slug']}"
    others = busy()
    if others and not force:
        raise SystemExit("Other match workers are running (they would slow Foul Play's search):\n  " + "\n  ".join(others[:6]))
    schedule.N, schedule.NS = pairs, out.name
    schedule.HISTORICAL = earlier_panels(out)
    families = schedule.schedule()
    pin = schedule.read(ROOT / "packages/external-benchmark/pin.json")
    out.mkdir(exist_ok=False)
    plan = dict(families=families, card=card, historical=schedule.HISTORICAL, opponent_commit=pin["foul_play"]["commit"],
                cutoff_turn=240, parallel_games=card.get("parallel", 8), started=datetime.now(timezone.utc).isoformat(),
                test=card.get("rule_text") or json.dumps(card.get("rule", {})))
    schedule.save(out / "plan.json", plan)
    schedule.save(out / "card.json", card)
    for k, module in card["arms"].items():
        (out / k).mkdir()
        schedule.save(out / k / "plan.json", {**plan, "policies": policies_for(card)[k]})
    return out


def policies_for(card):
    return {k: {"maxcalibur": (module, card["budget"]), "foul_play": (FOUL_PLAY, card["opponent_budget"])}
            for k, module in card["arms"].items()}


def play(out: Path, shard=(0, 1), parallel=None):
    """Play this shard's games (every n-th job), skipping any game that already has a result."""
    out = Path(out)
    plan, card = schedule.read(out / "plan.json"), schedule.read(out / "card.json")
    policies, order = policies_for(card), list(card["arms"])
    match.JsonWorker = MindWorker
    jobs = [(f, s, k) for f in plan["families"] for s in match.SIDES
            for k in (order if (f["episode"] + (s == "p2")) % 2 == 0 else order[::-1])]
    i, n = shard
    # Shard by team pair: each machine plays all four games of its pairs (both arms, both seats), so the
    # arms stay interleaved on the same hardware and machine speed can't masquerade as a difference.
    mine = [j for j in jobs if j[0]["episode"] % n == i]
    todo = []
    for f, s, k in mine:
        folder = out / k / f"{f['episode']:03}-{s}"
        if (folder / "result.json").exists():
            continue
        if folder.exists():                    # an interrupted game: keep it aside, replay from the start
            aside = out / ".interrupted" / k
            aside.mkdir(parents=True, exist_ok=True)
            folder.rename(aside / f"{folder.name}-{int(time.time())}")
        todo.append((f, s, k))

    def one(job):
        f, s, k = job
        return k, match.game((f, s), output_dir=out / k, policies=policies[k], search_namespace=out.name)
    rows = {k: [] for k in order}
    start = time.monotonic()
    print(f"shard {i}/{n}: {len(todo)} of {len(mine)} games to play", flush=True)
    pool = ThreadPoolExecutor(max_workers=parallel or card.get("parallel", 8))
    try:
        for done, (k, row) in enumerate(pool.map(one, todo), 1):
            rows[k].append(row)
            if done % 16 == 0 or done == len(todo):
                with (out / "load.jsonl").open("a") as fh:      # the conditions behind any timed-search result
                    fh.write(json.dumps(dict(t=time.time(), shard=f"{i}/{n}", done=done, load=os.getloadavg())) + "\n")
                tally = "  ".join(f"{a} {sum(r['score'] == 1 for r in v)}–{sum(r['score'] == 0 for r in v)}"
                                  for a, v in rows.items())
                print(f"{done}/{len(todo)} games  {tally}  {(time.monotonic() - start) / 60:.1f} min", flush=True)
    except KeyboardInterrupt:          # Ctrl+C: drop queued games, let the games in flight finish, write no report
        print("Stopping: queued games cancelled; waiting for the games in progress…", flush=True)
        pool.shutdown(wait=True, cancel_futures=True)
        raise SystemExit(f"Stopped after {sum(map(len, rows.values()))} games; no report written.")
    pool.shutdown()
    return time.monotonic() - start


def report(out: Path, elapsed=None):
    """Score every game folder against the card's rule; write report.json and docs/<id>_<SLUG>.md."""
    out = Path(out)
    plan, card = schedule.read(out / "plan.json"), schedule.read(out / "card.json")
    pairs, order, policies = len(plan["families"]), list(card["arms"]), policies_for(card)
    draws = np.random.default_rng(card.get("bootstrap_seed", 75001)).integers(pairs, size=(20000, pairs))
    summary, b = {}, {}
    for k in order:
        r = []
        for f in plan["families"]:
            for s in match.SIDES:
                path = out / k / f"{f['episode']:03}-{s}" / "result.json"
                r.append(schedule.read(path) if path.exists() else
                         dict(episode=f["episode"], candidate=s, score=None, decision_counts={}, decision_seconds={}))
        b[k] = bounds(r, pairs)
        summary[k] = summarize(b[k], draws)
        summary[k]["games"] = [g["score"] for g in r]
        summary[k]["missing"] = sum(g.get("outcome") is None and g["score"] is None for g in r)
        summary[k]["mean_ms"] = {bot: 1000 * sum((g.get("decision_seconds") or {}).get(bot, 0) for g in r) /
                                 max(1, sum((g.get("decision_counts") or {}).get(bot, 0) for g in r)) for bot in policies[k]}
        report_path = out / k / "report.json"
        if report_path.exists():
            report_path.unlink()
        schedule.save(report_path, dict(games=r, score_bounds=summary[k]["point"], paired_95=summary[k]["ci"],
                                        mean_ms=summary[k]["mean_ms"]))
    rule = card.get("rule", {})
    last = order[-1]
    summary["advance"] = summary[last]["ci"][0] > rule.get("challenger_lower", 0.5)
    if len(order) > 1:
        summary["gain"] = summarize(b[last] - b[order[0]][::-1], draws)
        summary["advance"] = summary["advance"] and summary["gain"]["ci"][0] > rule.get("gain_lower", 0.0)
    if elapsed is None:
        stamps = [p.stat().st_mtime for p in out.glob("*/*/result.json")]
        elapsed = (max(stamps) - min(stamps)) if stamps else 0
    summary.update(elapsed_seconds=elapsed, opponent_commit=plan["opponent_commit"])
    try:
        loads = [json.loads(l)["load"][0] for l in (out / "load.jsonl").read_text().splitlines() if l.strip()]
        summary["load"] = f"{min(loads):.0f}–{max(loads):.0f} (1-minute)" if loads else None
    except OSError:
        summary["load"] = None
    doc = write_doc(card, out, summary, card["arms"])
    summary["doc"] = str(doc.relative_to(ROOT))
    if (out / "report.json").exists():
        (out / "report.json").unlink()
    schedule.save(out / "report.json", summary)
    print(("ADVANCE" if summary["advance"] else "DO NOT ADVANCE") + f" · {doc.relative_to(ROOT)}", flush=True)
    return summary


def main(argv):
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    if "--prepare" in flags and len(args) == 1:
        print(prepare(args[0], force="--force" in flags))
    elif "--play" in flags and args:
        shard = (0, 1)
        if "--shard" in flags:
            i, n = map(int, args[1].split("/"))
            shard = (i, n)
        play(args[0], shard)
    elif "--report" in flags and len(args) == 1:
        report(args[0])
    elif len(args) == 1:
        out = prepare(args[0], force="--force" in flags)
        elapsed = play(out)
        report(out, elapsed)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
