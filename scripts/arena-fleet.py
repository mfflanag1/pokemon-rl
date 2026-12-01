"""Play one experiment card in parallel shards on several machines, then score it here.

    .venv/bin/python scripts/arena-fleet.py CARD.json --shards 4 --backend docker            (local containers, free)
    .venv/bin/python scripts/arena-fleet.py CARD.json --shards 8 --backend prime \\
        --image IMAGE_REF --approve-usd 3                                                       (Prime CPU sandboxes)

The panel is fixed locally first (scripts/arena-card.py --prepare), so every machine plays the same
fresh, seat-swapped pairs; shard i plays every n-th game. Finished games are copied back each minute
into the local run folder, so the Arena's Live board fills as they land, and the card is scored here
with --report once every shard is done.

Spending: the prime backend refuses to start without --approve-usd. It prices the fleet from Prime's
published sandbox rates, stops early when the estimate would pass the approved amount, gives every
sandbox a provider-side timeout as a backstop, and deletes every sandbox it created (also on errors and
Ctrl+C). fleet.json in the run folder records sandbox ids, times and the cost estimate.

Machine speed matters: both bots search for a fixed time, so a slower machine weakens both. Arms are
interleaved on every machine, so a card's gain stays a fair comparison; absolute win rates are only
comparable between runs on the same kind of machine.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/runs"
REMOTE = "/maxcalibur"
RATES = {"vcpu": 0.02, "gib": 0.0125, "disk": 0.0002}
# Each machine boots into this waiter. The shard runs as the machine's own start process, not under a
# `sandbox run` call, which waits for every process it started.
START = ["bash", "-c", "until [ -f /tmp/go ]; do sleep 2; done; bash /tmp/shard.sh; sleep infinity"]


def sh(*args, check=True, timeout=600, **kw) -> str:
    reply = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=timeout, **kw)
    if check and reply.returncode != 0:
        raise RuntimeError(f"{args[0]} {args[1] if len(args) > 1 else ''}: {(reply.stderr or reply.stdout).strip()[-600:]}")
    return reply.stdout


class Docker:
    name = "docker"

    def __init__(self, image, cpus, memory):
        self.image, self.cpus, self.memory = image, cpus, memory

    def create(self, label):
        return sh("docker", "run", "-d", "--rm", "--name", label, f"--cpus={self.cpus}", f"--memory={self.memory}g",
                  "--label", "arena-fleet", self.image, *START).strip()

    def run(self, box, command, timeout=300):
        return sh("docker", "exec", box, "bash", "-lc", command, timeout=timeout)

    def put(self, box, local, remote):
        sh("docker", "cp", local, f"{box}:{remote}")

    def get(self, box, remote, local):
        sh("docker", "cp", f"{box}:{remote}", local)

    def delete(self, box):
        sh("docker", "rm", "-f", box, check=False)


class Prime:
    name = "prime"

    def __init__(self, image, cpus, memory, disk, arch, timeout_min):
        self.image, self.cpus, self.memory, self.disk, self.arch, self.timeout = image, cpus, memory, disk, arch, timeout_min
        self.env = {**os.environ, "PRIME_DISABLE_VERSION_CHECK": "1"}

    def prime(self, *args, timeout=600):
        return sh("prime", "--plain", *args, timeout=timeout, env=self.env)

    def create(self, label):
        out = self.prime("sandbox", "create", "--name", label, "--cpu-cores", self.cpus,
                         "--memory-gb", self.memory, "--disk-size-gb", self.disk, "--arch", self.arch,
                         "--timeout-minutes", self.timeout, "-l", "arena-fleet", "-y",
                         "--", self.image, *START)          # -- so the start command's -c isn't read as an option
        found = re.search(r"Successfully created sandbox (\S+)", out)
        if found:
            box = found.group(1)
        else:
            listing = json.loads(self.prime("sandbox", "list", "--output", "json"))
            mine = [b for b in listing.get("sandboxes", []) if b.get("name") == label]
            if not mine:
                raise RuntimeError(f"Created sandbox {label} is not in `prime sandbox list`: {out[-300:]}")
            box = mine[0]["id"]
        for _ in range(60):                       # wait until it accepts commands
            try:
                self.run(box, "true", timeout=60)
                return box
            except RuntimeError:
                time.sleep(5)
        raise RuntimeError(f"Sandbox {box} never became ready")

    def run(self, box, command, timeout=300):
        out = self.prime("sandbox", "run", box, "--timeout", timeout, "--", "bash", "-lc", command, timeout=timeout + 60)
        return self.stdout(out)

    @staticmethod
    def stdout(text: str) -> str:
        """The command's own stdout from `prime --plain sandbox run` (which adds stdout:/stderr:/Execution time)."""
        lines = text.splitlines()
        if "stdout:" not in lines:
            return text
        body = []
        for line in lines[lines.index("stdout:") + 1:]:
            if line == "stderr:" or line.startswith("Execution time:"):
                break
            body.append(line)
        return "\n".join(body).strip("\n")

    def put(self, box, local, remote):
        self.prime("sandbox", "upload", box, local, remote)

    def get(self, box, remote, local):
        self.prime("sandbox", "download", box, remote, local)

    def delete(self, box):
        try:
            self.prime("sandbox", "delete", box, "-y", timeout=120)
        except Exception as exc:  # noqa: BLE001 - reported, never hides the first error
            print(f"WARNING: could not delete sandbox {box}: {exc}. Delete it with `prime sandbox delete {box}`.", flush=True)


def pack(run: Path) -> Path:
    """The fixed panel only: plan.json, card.json and each arm's plan.json (no games)."""
    path = run / ".fleet-run.tgz"
    with tarfile.open(path, "w:gz") as tar:
        for f in [run / "plan.json", run / "card.json", *run.glob("*/plan.json")]:
            tar.add(f, arcname=f"{run.name}/{f.relative_to(run)}")
    return path


def sync(backend, box, run: Path, shard: int) -> int:
    """Copy finished games from a machine into the local run folder; returns how many are new."""
    remote_tar = f"/tmp/done-{shard}.tgz"
    # Two-phase marker: list games finished since the last *confirmed* copy; the mark advances only after the
    # local extraction below succeeds, so a failed download is retried next time instead of losing games.
    backend.run(box, f"cd {REMOTE}/artifacts/runs && ([ -f /tmp/sync-mark ] || touch -d @0 /tmp/sync-mark) && "
                     f"touch /tmp/sync-next && find {run.name} -name result.json -newer /tmp/sync-mark -printf '%h\\n' "
                     f"> /tmp/sync-list && tar -czf {remote_tar} -T /tmp/sync-list", timeout=300)
    local = run / f".fleet-done-{shard}.tgz"
    backend.get(box, remote_tar, str(local))
    new = 0
    with tarfile.open(local) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and len(Path(m.name).parts) >= 4
                   and ".." not in Path(m.name).parts]
        # decide per game, before extracting anything: a game already complete here is left alone
        done_here = {Path(*Path(m.name).parts[:3]) for m in members
                     if (RUNS / Path(*Path(m.name).parts[:3]) / "result.json").exists()}
        for member in members:
            game = Path(*Path(member.name).parts[:3])
            if game in done_here or (RUNS / member.name).exists():
                continue
            tar.extract(member, RUNS, filter="data")
            new += Path(member.name).name == "result.json"
    local.unlink()
    backend.run(box, "mv /tmp/sync-next /tmp/sync-mark", timeout=60)
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--backend", choices=["docker", "prime"], default="docker")
    ap.add_argument("--image", default="maxcalibur-arena:linux")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--memory", type=int, default=32)
    ap.add_argument("--disk", type=int, default=20)
    ap.add_argument("--arch", default="arm64")
    ap.add_argument("--parallel", type=int, default=8, help="games at a time on each machine")
    ap.add_argument("--timeout-minutes", type=int, default=120)
    ap.add_argument("--approve-usd", type=float, default=None)
    a = ap.parse_args()
    hourly = a.shards * (a.cpus * RATES["vcpu"] + a.memory * RATES["gib"] + a.disk * RATES["disk"])
    cap_hours = a.timeout_minutes / 60
    if a.backend == "prime":
        if a.approve_usd is None:
            raise SystemExit(f"Prime sandboxes cost about ${hourly:.2f}/hour for this fleet (at most "
                             f"${hourly * cap_hours:.2f} before the {a.timeout_minutes}-minute timeout). Pass "
                             "--approve-usd with the amount Max approved.")
        cap_hours = min(cap_hours, a.approve_usd / hourly)
        backend = Prime(a.image, a.cpus, a.memory, a.disk, a.arch, a.timeout_minutes)
    else:
        backend = Docker(a.image, a.cpus, a.memory)
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python")]
    import importlib
    card_mod = importlib.import_module("arena-card")
    run = card_mod.prepare(a.card, force=True)
    payload = pack(run)
    card = json.loads(Path(a.card).read_text())
    # Only modules the image doesn't have: its pinned workers (pokemon_battle_worker, pokemon_tera_option) carry
    # Linux engine hashes written at build time and must not be overwritten by this checkout's macOS copies.
    built = Path.home() / ".cache/maxcalibur-arena/linux-context/payload/python"
    modules = sorted({m for m in card["arms"].values()
                      if (ROOT / "python" / f"{m}.py").is_file() and not (built / f"{m}.py").exists()})
    if modules:
        print("uploading arm modules not in the image:", ", ".join(modules), flush=True)
    record = dict(backend=backend.name, image=a.image, shards=a.shards, cpus=a.cpus, memory_gib=a.memory,
                  parallel=a.parallel, hourly_usd=round(hourly, 4), cap_hours=round(cap_hours, 3),
                  approved_usd=a.approve_usd, started=datetime.now(timezone.utc).isoformat(), boxes={})
    fleet_file = run / "fleet.json"
    fleet_file.write_text(json.dumps(record, indent=1))
    started = time.time()
    boxes = {}
    try:
        for i in range(a.shards):
            box = backend.create(f"{run.name[:40]}-s{i}")
            boxes[i] = box
            record["boxes"][str(i)] = dict(id=box, created=time.time())
            fleet_file.write_text(json.dumps(record, indent=1))
            backend.put(box, str(payload), "/tmp/run.tgz")
            script = run / f".fleet-shard-{i}.sh"
            script.write_text(
                f"mkdir -p {REMOTE}/artifacts/runs && tar -xzf /tmp/run.tgz -C {REMOTE}/artifacts/runs\n"
                f"cp /tmp/arena-card.py {REMOTE}/scripts/arena-card.py\n"
                + "".join(f"cp /tmp/{m}.py {REMOTE}/python/{m}.py\n" for m in modules) +
                f"cd {REMOTE}\n"
                f"PYTHONPATH=python .venv/bin/python -c \"import sys; sys.path[:0]=['scripts','python']; import importlib; "
                f"m=importlib.import_module('arena-card'); m.play('artifacts/runs/{run.name}', ({i}, {a.shards}), "
                f"parallel={a.parallel})\" > /tmp/shard.log 2>&1\n"
                "echo $? > /tmp/shard.done\n")
            backend.put(box, str(script), "/tmp/shard.sh")
            backend.put(box, str(ROOT / "scripts/arena-card.py"), "/tmp/arena-card.py")   # this checkout's runner
            for module in modules:                                  # arm modules newer than the image
                backend.put(box, str(ROOT / "python" / f"{module}.py"), f"/tmp/{module}.py")
            backend.run(box, "touch /tmp/go && echo go", timeout=60)       # the waiter (START) picks it up
            print(f"shard {i}: {backend.name} {box} started", flush=True)
        done = set()
        while len(done) < a.shards:
            time.sleep(60)
            elapsed_h = (time.time() - started) / 3600
            for i, box in boxes.items():
                if i in done:
                    continue
                new = sync(backend, box, run, i)
                status = backend.run(box, "cat /tmp/shard.done 2>/dev/null || echo running; tail -n 1 /tmp/shard.log",
                                     timeout=120).strip().splitlines()
                print(f"shard {i}: +{new} games · {status[-1] if status else ''}", flush=True)
                if status and status[0].strip() not in ("running", ""):
                    sync(backend, box, run, i)
                    done.add(i)
                    record["boxes"][str(i)].update(finished=time.time(), exit=status[0].strip())
                    backend.delete(box)
            # Billed while each sandbox runs: sum each box's own lifetime, not the fleet's wall time.
            per_box = hourly / a.shards
            now = time.time()
            spent = sum((b.get("finished", now) - b["created"]) / 3600 * per_box for b in record["boxes"].values())
            record.update(elapsed_hours=round(elapsed_h, 3), estimated_usd=round(spent, 3))
            fleet_file.write_text(json.dumps(record, indent=1))
            if a.backend == "prime" and a.approve_usd is not None and spent >= a.approve_usd * 0.97:
                print(f"Stopping at the approved amount (≈${spent:.2f}); unfinished games stay unscored.", flush=True)
                break
            if elapsed_h * 60 >= a.timeout_minutes:
                print("Stopping at the timeout; unfinished games stay unscored.", flush=True)
                break
    finally:
        for i, box in boxes.items():
            if "finished" not in record["boxes"][str(i)]:
                try:
                    sync(backend, box, run, i)
                except Exception:  # noqa: BLE001
                    pass
                backend.delete(box)
        end = time.time()
        record.update(ended=datetime.now(timezone.utc).isoformat(),
                      estimated_usd=round(sum((b.get("finished", end) - b["created"]) / 3600 * hourly / a.shards
                                              for b in record["boxes"].values()), 3))
        fleet_file.write_text(json.dumps(record, indent=1))
        payload.unlink(missing_ok=True)
    card_mod.report(run, time.time() - started)
    verify = importlib.import_module("arena-verify").main(run)     # every game replayed under the pinned Showdown
    record.update(verified=verify["verified"], verify_failed=len(verify["failed"]))
    fleet_file.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
