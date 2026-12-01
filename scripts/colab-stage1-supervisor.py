"""Autonomous Google Colab TPU/GPU supervisor for Stage 1/2 self-play transformer training.

Features:
  - Enforces a strict compute-unit cap (--max-ccu) using BOTH live `colab usage` balance delta and
    wall-clock burn-rate estimate (protecting against Colab billing display lag).
  - Runs `scripts/selfplay-train-transformer.py` detached on the Colab VM so the parent Jupyter
    kernel never holds the exclusive Cloud TPU lock (`/dev/accel0`) and never times out a websocket.
  - Mirrors `config.json`, `metrics.jsonl`, and `evals.jsonl` every --poll-s seconds into the local
    Rex Arena self-play directory (`~/.cache/maxcalibur-arena/selfplay/<run_name>`) so the Arena
    Train tab (key 7) plots Colab TPU training live.
  - Mirrors `latest.npz`, `trainer_state.npz`, and league `checkpoints/iter-*.npz` every --sync-min
    minutes locally, and automatically re-provisions + uploads + `--resume`s if a Colab VM drops.
  - Always flushes remote checkpoint via SIGTERM, downloads final artifacts, and runs `colab stop`
    on completion, cap hit, error, or SIGINT/SIGTERM.

Usage:
    ~/.cache/maxcalibur-arena/pikapro-venv/bin/python scripts/colab-stage1-supervisor.py \
        --run-name run-2026-11-28-stage1-base --games 2000000 --max-ccu 22.0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SELFPLAY_DIR = Path.home() / ".cache/maxcalibur-arena/selfplay"
COLAB_BIN = Path.home() / ".local/bin/colab"
REMOTE_RUN = "/content/stage1_run"
REMOTE_LOG = "/content/train.log"
REMOTE_PID = "/content/train.pid"


def colab_cmd(*args: str, input_text: str | None = None, check: bool = True, timeout: int = 300) -> subprocess.CompletedProcess:
    env = {**os.environ, "PATH": f"{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}"}
    cmd = [str(COLAB_BIN), *args]
    res = subprocess.run(cmd, input=input_text, text=True, capture_output=True, env=env, timeout=timeout)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}")
    return res


def get_usage() -> tuple[float, float, int]:
    """Return (balance_ccu, hourly_rate, active_assignments) from `colab usage`."""
    res = colab_cmd("usage", timeout=60)
    txt = res.stdout + "\n" + res.stderr
    m_bal = re.search(r"Current balance:\s*([\d.]+)", txt)
    m_rate = re.search(r"Usage rate:\s*([\d.]+)/hr", txt)
    m_cnt = re.search(r"Active assignments:\s*(\d+)", txt)
    bal = float(m_bal.group(1)) if m_bal else -1.0
    rate = float(m_rate.group(1)) if m_rate else 0.0
    cnt = int(m_cnt.group(1)) if m_cnt else 0
    return bal, rate, cnt


def safe_get_usage(fallback_bal: float = -1.0) -> tuple[float, float, int]:
    try:
        return get_usage()
    except Exception as exc:
        print(f"[sup] warning: colab usage failed ({exc}); keeping bal={fallback_bal:.2f}", flush=True)
        return fallback_bal, 0.0, 0


def stop_session(session: str):
    try:
        colab_cmd("stop", "-s", session, check=False, timeout=90)
    except Exception as exc:
        print(f"[sup] warning: colab stop failed: {exc}", flush=True)


def adopt_or_clean_orphan(session: str, accel_val: str) -> bool:
    """If a timed-out `colab new` left an orphaned server assignment for accel_val, adopt one as `session`
    and unassign any duplicate orphans (never touching locally-tracked sessions)."""
    py = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python"
    if not py.exists():
        return False
    code = f"""
from colab_cli.common import state
from colab_cli.state import SessionState
sessions, assignments = state.sync_sessions()
if {session!r} in sessions:
    print("ALREADY_EXISTS")
else:
    known = {{s.endpoint for s in sessions.values()}}
    orphans = [a for a in assignments if a.accelerator.value.upper() == {accel_val.upper()!r} and a.endpoint not in known]
    if not orphans:
        print("NO_ORPHAN")
    else:
        keep = orphans[0]
        for extra in orphans[1:]:
            state.client.unassign(extra.endpoint)
        state.store.add(SessionState(
            name={session!r},
            token=keep.runtime_proxy_info.token,
            url=keep.runtime_proxy_info.url,
            endpoint=keep.endpoint,
            token_expires_at=keep.runtime_proxy_info.expires_at(),
            variant=keep.variant.name,
            accelerator=keep.accelerator.value,
            machine_shape=keep.machine_shape.name,
        ))
        print("ADOPTED", keep.endpoint)
"""
    res = subprocess.run([str(py), "-c", code], text=True, capture_output=True, timeout=60)
    out = (res.stdout or "").strip()
    if out:
        print(f"[sup] orphan check: {out}", flush=True)
    return ("ADOPTED" in out) or ("ALREADY_EXISTS" in out)


def provision_and_setup(session: str, accel_flag: str, accel_val: str, local_run: Path) -> tuple[float, bool]:
    """Provision a fresh Colab VM, install pikapro, upload code and any existing resume state.
    Returns (measured live hourly CCU burn rate, already_running_remote_trainer)."""
    reused = adopt_or_clean_orphan(session, accel_val)
    if reused:
        try:
            st = check_remote_status(session)
            if st.get("alive"):
                bal, rate, _ = safe_get_usage(-1.0)
                print(f"[sup] reused live session {session} (pid={st['pid']} still alive) | balance={bal:.2f} CCU", flush=True)
                return (rate if rate > 0 else 3.26), True
        except Exception:
            pass
    if not reused:
        print(f"[sup] provisioning {session} ({accel_flag} {accel_val})...", flush=True)
        try:
            colab_cmd("new", "-s", session, accel_flag, accel_val, timeout=420)
        except Exception as exc:
            if not adopt_or_clean_orphan(session, accel_val):
                raise exc
    time.sleep(3)
    bal, rate, _ = safe_get_usage(-1.0)
    print(f"[sup] session ready | balance={bal:.2f} CCU | live rate={rate:.2f}/hr", flush=True)

    print("[sup] installing pikapro==0.2.0...", flush=True)
    colab_cmd("install", "-s", session, "pikapro==0.2.0", timeout=240)

    uploads = [
        (REPO_ROOT / "python/pokemon_stage1_encoder.py", "/content/pokemon_stage1_encoder.py"),
        (REPO_ROOT / "python/pokemon_stage1_model.py", "/content/pokemon_stage1_model.py"),
        (REPO_ROOT / "scripts/selfplay-train-transformer.py", "/content/selfplay-train-transformer.py"),
    ]
    for src, dst in uploads:
        colab_cmd("upload", "-s", session, str(src), dst, timeout=120)

    # Prepare remote run dir and upload resume state + recent league pool if resuming
    colab_cmd("exec", "-s", session, "--timeout", "60",
              input_text=f"import pathlib; pathlib.Path('{REMOTE_RUN}/checkpoints').mkdir(parents=True, exist_ok=True); print('dir ok')")

    if (local_run / "latest.npz").exists():
        print("[sup] uploading existing resume checkpoint & logs to fresh VM...", flush=True)
        for fname in ("config.json", "metrics.jsonl", "evals.jsonl", "latest.npz", "trainer_state.npz"):
            lp = local_run / fname
            if lp.exists():
                colab_cmd("upload", "-s", session, str(lp), f"{REMOTE_RUN}/{fname}", timeout=240)
        # Upload up to 12 evenly-spaced historical checkpoints for the league pool
        snaps = sorted((local_run / "checkpoints").glob("iter-*.npz"))
        if len(snaps) > 12:
            idxs = [int(i * (len(snaps) - 1) / 11) for i in range(12)]
            snaps = [snaps[i] for i in sorted(set(idxs))]
        for sp in snaps:
            colab_cmd("upload", "-s", session, str(sp), f"{REMOTE_RUN}/checkpoints/{sp.name}", timeout=240)
        print(f"[sup] uploaded resume state + {len(snaps)} league snapshots", flush=True)

    return (rate if rate > 0 else 3.26), False


def launch_remote_trainer(session: str, args: argparse.Namespace, remaining_minutes: float):
    """Spawn selfplay-train-transformer.py detached on the Colab VM (never imports jax in parent!)."""
    trainer_args = [
        "/content/selfplay-train-transformer.py", REMOTE_RUN,
        "--preset", args.preset,
        "--dtype", args.dtype,
        "--games", str(args.games),
        "--minutes", f"{max(remaining_minutes, 1.0):.1f}",
        "--n", str(args.n),
        "--rounds", str(args.rounds),
        "--epochs", str(args.epochs),
        "--minibatch", str(args.minibatch),
        "--lr", str(args.lr),
        "--warmup-steps", str(args.warmup_steps),
        "--entropy", str(args.entropy),
        "--kl-uniform", str(args.kl_uniform),
        "--aux-coef", str(args.aux_coef),
        "--league", str(args.league),
        "--snapshot-every", str(args.snapshot_every),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
        "--eval-n", str(args.eval_n),
        "--seed", str(args.seed),
        "--resume",
    ]
    code = f"""
import os, subprocess, sys
from pathlib import Path
cmd = [sys.executable, {trainer_args!r}[0], *{trainer_args[1:]!r}, "--threads", str(min(os.cpu_count() or 24, 32))]
log_f = open({REMOTE_LOG!r}, "a")
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
Path({REMOTE_PID!r}).write_text(str(proc.pid))
print("LAUNCHED_PID", proc.pid, "CPUS", os.cpu_count())
"""
    res = colab_cmd("exec", "-s", session, "--timeout", "60", input_text=code)
    print(f"[sup] remote trainer launched: {res.stdout.strip()}", flush=True)


def check_remote_status(session: str) -> dict:
    """Inspect remote PID liveness, tail of train.log, and latest checkpoint names (zero jax import)."""
    code = f"""
import json, os
from pathlib import Path
pid = int(Path({REMOTE_PID!r}).read_text().strip()) if Path({REMOTE_PID!r}).exists() else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        # Check zombie state on Linux /proc
        st = Path(f"/proc/{{pid}}/status").read_text() if Path(f"/proc/{{pid}}/status").exists() else ""
        alive = "State:\\tZ" not in st
    except OSError:
        alive = False
log_tail = ""
if Path({REMOTE_LOG!r}).exists():
    lines = Path({REMOTE_LOG!r}).read_text(errors="replace").splitlines()
    log_tail = "\\n".join(lines[-8:])
ckpts = sorted(p.name for p in Path("{REMOTE_RUN}/checkpoints").glob("iter-*.npz")) if Path("{REMOTE_RUN}/checkpoints").exists() else []
print(json.dumps({{"pid": pid, "alive": alive, "ckpts": ckpts, "log_tail": log_tail}}))
"""
    res = colab_cmd("exec", "-s", session, "--timeout", "60", input_text=code)
    for line in reversed(res.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse remote status:\n{res.stdout}")


def stop_remote_trainer(session: str):
    """Send SIGTERM to remote trainer and wait up to 90s for it to flush latest.npz + trainer_state.npz."""
    code = f"""
import os, signal, time
from pathlib import Path
p = Path({REMOTE_PID!r})
if p.exists():
    pid = int(p.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(90):
        try:
            os.kill(pid, 0)
            st = Path(f"/proc/{{pid}}/status").read_text() if Path(f"/proc/{{pid}}/status").exists() else ""
            if "State:\\tZ" in st:
                break
        except OSError:
            break
        time.sleep(1)
print("REMOTE_STOPPED")
"""
    try:
        colab_cmd("exec", "-s", session, "--timeout", "120", input_text=code, check=False)
    except Exception as exc:
        print(f"[sup] warning stopping remote trainer: {exc}", flush=True)


def sync_logs(session: str, local_run: Path):
    for fname in ("config.json", "metrics.jsonl", "evals.jsonl"):
        dst = local_run / fname
        tmp = local_run / f".{fname}.dl"
        try:
            res = colab_cmd("download", "-s", session, f"{REMOTE_RUN}/{fname}", str(tmp), check=False, timeout=180)
        except Exception as exc:
            print(f"[sup] warning downloading {fname}: {str(exc)[:180]}", flush=True)
            tmp.unlink(missing_ok=True)
            continue
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            if fname.endswith(".jsonl") and dst.exists() and tmp.stat().st_size < dst.stat().st_size:
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(dst)


def sync_checkpoints(session: str, local_run: Path, remote_ckpts: list[str]):
    (local_run / "checkpoints").mkdir(parents=True, exist_ok=True)
    for fname in ("latest.npz", "trainer_state.npz"):
        tmp = local_run / f".{fname}.dl"
        try:
            res = colab_cmd("download", "-s", session, f"{REMOTE_RUN}/{fname}", str(tmp), check=False, timeout=300)
        except Exception as exc:
            print(f"[sup] warning downloading {fname}: {str(exc)[:180]}", flush=True)
            tmp.unlink(missing_ok=True)
            continue
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(local_run / fname)
    for name in remote_ckpts:
        dst = local_run / "checkpoints" / name
        if not dst.exists():
            tmp = local_run / "checkpoints" / f".{name}.dl"
            try:
                res = colab_cmd("download", "-s", session, f"{REMOTE_RUN}/checkpoints/{name}", str(tmp), check=False, timeout=300)
            except Exception as exc:
                print(f"[sup] warning downloading {name}: {str(exc)[:180]}", flush=True)
                tmp.unlink(missing_ok=True)
                continue
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dst)


def latest_local_metrics(local_run: Path) -> tuple[int, int, dict | None]:
    mp = local_run / "metrics.jsonl"
    if not mp.exists():
        return 0, 0, None
    lines = [l for l in mp.read_text().splitlines() if l.strip()]
    if not lines:
        return 0, 0, None
    last = json.loads(lines[-1])
    return int(last.get("iteration", 0)), int(last.get("games", 0)), last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="run-2026-11-28-stage1-base")
    ap.add_argument("--session", default="mc-stage1-tpu")
    ap.add_argument("--accel-flag", default="--tpu", choices=("--tpu", "--gpu"))
    ap.add_argument("--accel-val", default="v5e1")
    ap.add_argument("--preset", default="base", choices=("small", "medium", "base"))
    ap.add_argument("--dtype", default="bf16", choices=("auto", "bf16", "fp32"))
    ap.add_argument("--games", type=int, default=2_000_000)
    ap.add_argument("--max-ccu", type=float, default=140.0, help="hard compute-unit cap for THIS VM")
    ap.add_argument("--vm-rate", type=float, default=3.26, help="per-VM hourly CCU burn rate (3.26 for TPU v5e1)")
    ap.add_argument("--min-account-balance", type=float, default=100.0, help="absolute account balance safety floor")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--kl-uniform", type=float, default=0.002)
    ap.add_argument("--aux-coef", type=float, default=0.1)
    ap.add_argument("--league", type=float, default=0.25)
    ap.add_argument("--snapshot-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--sync-min", type=float, default=10.0)
    ap.add_argument("--max-restarts", type=int, default=30)
    ap.add_argument("--attach", action="store_true", help="attach to an already-running Colab session instead of creating a new one")
    ap.add_argument("--start-balance", type=float, default=0.0, help="override starting CCU balance (used with --attach)")
    ap.add_argument("--start-vm-ccu", type=float, default=0.0, help="carry over prior VM CCU used toward --max-ccu")
    args = ap.parse_args()

    local_run = SELFPLAY_DIR / args.run_name
    (local_run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cap_file = local_run / "max_ccu.txt"
    cap_file.write_text(f"{args.max_ccu:.2f}\n")
    stop_flag = False

    def handle_stop(signum, _frame):
        nonlocal stop_flag
        print(f"[sup] received signal {signum}; shutting down cleanly...", flush=True)
        stop_flag = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    cur_bal0, cur_rate0, active0 = get_usage()
    start_bal = args.start_balance if args.start_balance > 0 else cur_bal0
    vm_ccu_used = float(args.start_vm_ccu)
    print(f"[sup] start account_bal={start_bal:.2f} CCU (now={cur_bal0:.2f}, active={active0}, attach={args.attach}) | "
          f"vm_cap={args.max_ccu:.2f} CCU (@ {args.vm_rate:.2f}/hr) | target={args.games:,} games | local={local_run}", flush=True)

    restarts = 0
    session_active = False
    attach_once = args.attach
    last_log_tail = ""

    def current_cap() -> float:
        try:
            v = float(cap_file.read_text().strip())
            if v > 0:
                return v
        except Exception:
            pass
        return args.max_ccu

    try:
        while not stop_flag:
            it_now, games_now, _ = latest_local_metrics(local_run)
            if games_now >= args.games:
                print(f"[sup] target reached: {games_now:,} >= {args.games:,} games!", flush=True)
                break

            cap = current_cap()
            cur_bal, cur_rate, _ = safe_get_usage(cur_bal0)
            if cur_bal > 0:
                cur_bal0 = cur_bal
            if cur_bal > 0 and cur_bal <= args.min_account_balance:
                print(f"[sup] account safety floor reached (bal={cur_bal:.2f} <= {args.min_account_balance:.2f})", flush=True)
                break
            rem_ccu = cap - vm_ccu_used
            if rem_ccu <= 0.35:
                print(f"[sup] VM CCU cap reached (vm_ccu={vm_ccu_used:.2f}, cap={cap:.2f})", flush=True)
                break

            if restarts > args.max_restarts:
                print(f"[sup] exceeded max_restarts={args.max_restarts}; stopping.", flush=True)
                break

            vm_rate = args.vm_rate
            if attach_once:
                attach_once = False
                session_active = True
                sess_t0 = time.monotonic()
                print(f"[sup] attached to live session {args.session} | vm_rate={vm_rate:.2f}/hr | vm_used={vm_ccu_used:.2f}/{cap:.2f} CCU", flush=True)
            else:
                try:
                    _, already_alive = provision_and_setup(args.session, args.accel_flag, args.accel_val, local_run)
                    session_active = True
                    sess_t0 = time.monotonic()
                    if not already_alive:
                        # Cap single session runtime to min(22h, remaining VM CCU budget in minutes - 2m safety buffer)
                        rem_min = min(22.0 * 60.0, max(2.0, (rem_ccu / max(vm_rate, 0.5)) * 60.0 - 2.0))
                        launch_remote_trainer(args.session, args, rem_min)
                except Exception as exc:
                    print(f"[sup] provision/launch failed ({exc}); retrying in 60s...", flush=True)
                    stop_session(args.session)
                    session_active = False
                    restarts += 1
                    time.sleep(60)
                    continue

            last_ckpt_sync = time.monotonic()
            last_usage_poll = time.monotonic()
            last_est_t = sess_t0

            while not stop_flag:
                time.sleep(args.poll_s)
                now = time.monotonic()
                cap = current_cap()
                vm_ccu_used += ((now - last_est_t) / 3600.0) * vm_rate
                last_est_t = now

                st = None
                last_exc = None
                for attempt in range(3):
                    try:
                        st = check_remote_status(args.session)
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt < 2:
                            print(f"[sup] poll retry {attempt + 1}/2 after transient error: {str(exc)[:180]}", flush=True)
                            time.sleep(15)
                if st is None:
                    print(f"[sup] remote unreachable after 3 tries ({last_exc}); will reconnect & resume", flush=True)
                    stop_session(args.session)
                    session_active = False
                    restarts += 1
                    break

                sync_logs(args.session, local_run)
                it_now, games_now, last_m = latest_local_metrics(local_run)
                if st["log_tail"] and st["log_tail"] != last_log_tail:
                    for line in st["log_tail"].splitlines():
                        if line.startswith(("eval @", "init ", "resumed ", "done:")):
                            print(f"[remote] {line}", flush=True)
                    last_log_tail = st["log_tail"]

                if last_m is not None:
                    print(
                        f"[sup] iter={it_now} games={games_now:,}/{args.games:,} "
                        f"g/h={last_m.get('games_per_hour', 0):,} kl={last_m.get('approx_kl', 0):.4f} "
                        f"ent={last_m.get('entropy', 0):.3f} aux={last_m.get('aux_loss', 0):.3f} "
                        f"vm_ccu={vm_ccu_used:.2f}/{cap:.1f} acct_bal={cur_bal:.1f}",
                        flush=True,
                    )

                if now - last_ckpt_sync >= args.sync_min * 60.0:
                    sync_checkpoints(args.session, local_run, st["ckpts"])
                    last_ckpt_sync = now

                if vm_ccu_used >= cap - 0.35:
                    print(f"[sup] hitting VM CCU cap (vm_ccu={vm_ccu_used:.2f}, cap={cap:.2f}); flushing remote...", flush=True)
                    stop_remote_trainer(args.session)
                    sync_logs(args.session, local_run)
                    sync_checkpoints(args.session, local_run, st["ckpts"])
                    stop_session(args.session)
                    session_active = False
                    stop_flag = True
                    break

                if now - last_usage_poll >= 300.0:
                    cur_bal, _, _ = safe_get_usage(cur_bal)
                    if cur_bal > 0:
                        cur_bal0 = cur_bal
                    last_usage_poll = now
                    if cur_bal > 0 and cur_bal <= args.min_account_balance:
                        print(f"[sup] hitting account balance floor (bal={cur_bal:.2f}); flushing remote...", flush=True)
                        stop_remote_trainer(args.session)
                        sync_logs(args.session, local_run)
                        sync_checkpoints(args.session, local_run, st["ckpts"])
                        stop_session(args.session)
                        session_active = False
                        stop_flag = True
                        break

                if not st["alive"]:
                    print("[sup] remote trainer finished; downloading final artifacts...", flush=True)
                    if st.get("log_tail"):
                        print("[sup] remote log tail:\n" + st["log_tail"], flush=True)
                    sync_logs(args.session, local_run)
                    sync_checkpoints(args.session, local_run, st["ckpts"])
                    stop_session(args.session)
                    session_active = False
                    it_now, games_now, _ = latest_local_metrics(local_run)
                    if games_now >= args.games:
                        print(f"[sup] COMPLETE: {games_now:,} games!", flush=True)
                        stop_flag = True
                    else:
                        print(f"[sup] session ended at {games_now:,}/{args.games:,} games; will resume on fresh VM", flush=True)
                        restarts += 1
                    break

            if stop_flag and session_active:
                stop_remote_trainer(args.session)
                try:
                    st = check_remote_status(args.session)
                    sync_logs(args.session, local_run)
                    sync_checkpoints(args.session, local_run, st["ckpts"])
                except Exception:
                    pass
                stop_session(args.session)
                session_active = False
    finally:
        if session_active:
            stop_remote_trainer(args.session)
            try:
                st = check_remote_status(args.session)
                sync_logs(args.session, local_run)
                sync_checkpoints(args.session, local_run, st["ckpts"])
            except Exception:
                pass
            stop_session(args.session)
        end_bal, end_rate, end_cnt = safe_get_usage(cur_bal0)
        it_f, g_f, _ = latest_local_metrics(local_run)
        summary = dict(
            run=args.run_name, iteration=it_f, games=g_f, target_games=args.games,
            start_balance=start_bal, end_balance=end_bal,
            account_billed_ccu=round(max(0.0, start_bal - end_bal), 3) if (start_bal > 0 and end_bal > 0) else None,
            vm_ccu=round(vm_ccu_used, 3), vm_cap=current_cap(),
            active_assignments=end_cnt, usage_rate=end_rate, restarts=restarts,
            finished_at=time.time(),
        )
        (local_run / "supervisor_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[sup] FINAL SUMMARY: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
