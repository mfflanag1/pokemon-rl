#!/usr/bin/env python3
"""Prepare/own exactly one F47 CPU pod. Live launch requires a later approval.

No provider TTL or total-dollar cap is established. Local supervision, including
DELETE retries, cannot guarantee a billing stop if this host or the API fails.
Recovery only exports/terminates an existing intent; it never creates or resumes.
Prime credentials stay in its installed local client; response dumps and raw API
exceptions are deliberately never journaled. Tests inject fake API/transport.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import time
import uuid


PURPOSE = "f47-cpu-throughput-only"
PLAN_SCHEMA = "f47-prime-cpu-supervisor-plan-v1"
MAX_LIFETIME = 7200
MAX_APPROVAL_USD = 3.0
TERMINAL = {"terminated", "deleted"}


class Refused(ValueError):
    pass


class Interrupted(RuntimeError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def epoch(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise Refused("Timezone required")
    return parsed.timestamp()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value, *, exclusive=False):
    """Persist before side effects, with private mode and fsync of file/directory."""
    path = Path(path)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if exclusive:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        temp = None
    else:
        temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    if temp:
        os.replace(temp, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def finite_positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def public_key_identity(value):
    """Compare public key material only; comments have no authentication meaning."""
    if not isinstance(value, str) or len(value.strip().splitlines()) != 1:
        raise Refused("One OpenSSH public key required")
    fields = value.split()
    if len(fields) < 2 or fields[0] != "ssh-ed25519":
        raise Refused("This preparation supports the selected Ed25519 public key")
    try:
        raw = base64.b64decode(fields[1], validate=True)
    except ValueError:
        raise Refused("Invalid public key encoding") from None
    prefix = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"
    if not raw.startswith(prefix) or len(raw) != len(prefix) + 32:
        raise Refused("Invalid Ed25519 public key structure")
    return fields[0], fields[1]


def verify_registered_key(plan, registered):
    wanted = public_key_identity(Path(plan["ssh_public_key_path"]).read_text())
    matches = []
    for item in registered:
        try:
            same = public_key_identity(item.get("publicKey")) == wanted
        except Refused:
            same = False
        if same and item.get("isPrimary") is True and item.get("isUserKey") is True:
            matches.append(item)
    if len(matches) != 1:
        raise Refused("Selected public key must already be registered as the personal primary key")


def validate_plan(plan, *, check_files=True):
    if plan.get("schema") != PLAN_SCHEMA or plan.get("purpose") != PURPOSE:
        raise Refused("Wrong plan")
    if check_files and plan.get("supervisor_sha256") != sha(__file__):
        raise Refused("Plan does not bind this supervisor source")
    offer = plan["offer"]
    fixed = {"provider": "nebius", "cloud_id": "cpu-d3_16vcpu-64gb",
             "country": "FI", "data_center": "eu-north1", "gpu_type": "CPU_NODE",
             "gpu_count": 1, "vcpus": 16, "memory_gb": 64, "disk_gb": 100,
             "image": "ubuntu_22_cuda_12"}
    if any(offer.get(k) != v for k, v in fixed.items()):
        raise Refused("Only the fixed reviewed CPU configuration is supported")
    if not finite_positive(offer.get("max_hourly_usd")) or offer["max_hourly_usd"] > 0.538000001:
        raise Refused("Hourly ceiling exceeds prepared quote")
    limits = plan["limits"]
    if limits.get("lifetime_seconds") != MAX_LIFETIME or limits.get("workload_seconds") != 600:
        raise Refused("Fixed lifetime/workload budget changed")
    if limits.get("export_reserve_seconds") != 180 or limits.get("cleanup_grace_seconds") != 300:
        raise Refused("Fixed cleanup reserves changed")
    if not finite_positive(limits.get("max_total_usd")) or limits["max_total_usd"] > MAX_APPROVAL_USD:
        raise Refused("Maximum requested approval exceeds $3")
    if offer["max_hourly_usd"] * MAX_LIFETIME / 3600 > limits["max_total_usd"]:
        raise Refused("Quoted estimate exceeds approval budget")
    for label in ("payload", "runner_plan"):
        item = plan[label]
        path = Path(item["path"])
        if not path.is_absolute() or (check_files and (not path.is_file() or sha(path) != item["sha256"])):
            raise Refused("Missing/changed " + label)
    for key in ("bootstrap", "output"):
        path = Path(plan["remote"][key])
        if path.is_absolute() or ".." in path.parts or not re.fullmatch(r"[A-Za-z0-9_./-]+", str(path)):
            raise Refused("Unsafe remote relative path")
    key = Path(plan["ssh_key_path"])
    if not key.is_absolute():
        raise Refused("Explicit local SSH key path required")
    public = Path(plan["ssh_public_key_path"])
    if public != Path(str(key) + ".pub"):
        raise Refused("Public key must be the selected private key's .pub companion")
    if check_files:
        if not public.exists() or not stat.S_ISREG(public.lstat().st_mode) or sha(public) != plan["ssh_public_key_sha256"]:
            raise Refused("Public key companion missing, nonregular or changed")
        public_key_identity(public.read_text())
    state_dir = Path(plan["state_directory"])
    if not state_dir.is_absolute() or state_dir != state_dir.resolve():
        raise Refused("Canonical absolute single-use state directory required")
    if plan.get("persistent_disks") != [] or plan.get("team_id") is not None or plan.get("auto_restart") is not False:
        raise Refused("Disks/team/auto restart forbidden")


def validate_approval(plan, plan_hash, approval, now, *, recovering=False):
    if approval.get("user_approved") is not True or approval.get("private_payload_upload_approved") is not True:
        raise Refused("Explicit user spending and private payload upload approval required")
    if approval.get("acknowledge_no_provider_hard_cap") is not True:
        raise Refused("Approval must acknowledge unverified provider hard cap")
    if approval.get("purpose") != PURPOSE or approval.get("plan_sha256") != plan_hash:
        raise Refused("Approval does not bind this exact plan")
    approved_max = approval.get("max_total_usd")
    if not finite_positive(approved_max) or not plan["limits"]["max_total_usd"] <= approved_max <= MAX_APPROVAL_USD:
        raise Refused("Approval amount invalid")
    if not approval.get("user_instruction_reference"):
        raise Refused("Approval must name the actual user instruction")
    granted = epoch(approval["approved_at_utc"])
    launch_before = epoch(approval["launch_before_utc"])
    hard_stop = epoch(approval["hard_deadline_utc"])
    if not granted <= launch_before < hard_stop or granted > now:
        raise Refused("Approval timestamps invalid")
    if not recovering and (now > launch_before or hard_stop - now < 300):
        raise Refused("Launch authorization expired or insufficient cleanup time")


def verify_offer(plan, offers):
    wanted = plan["offer"]
    matches = [x for x in offers if all(x.get(api) == wanted[key] for key, api in (
        ("provider", "provider"), ("cloud_id", "cloudId"), ("country", "country"),
        ("data_center", "dataCenter"), ("gpu_type", "gpuType"), ("gpu_count", "gpuCount")))]
    if len(matches) != 1:
        raise Refused("Exact live offer missing or ambiguous")
    offer = matches[0]
    prices = offer["prices"]
    if (offer.get("stockStatus") != "Available" or offer.get("isSpot") is True
            or prices.get("currency") != "USD" or prices.get("isVariable") is True
            or wanted["image"] not in offer.get("images", [])):
        raise Refused("Offer unavailable/variable/image mismatch")
    if prices.get("communityPrice") is not None or not finite_positive(prices.get("onDemand")):
        raise Refused("Unsupported price basis")
    total = float(prices["onDemand"])
    for key, count in (("disk", wanted["disk_gb"]), ("vcpu", wanted["vcpus"]), ("memory", wanted["memory_gb"])):
        resource = offer[key]
        if not resource["minCount"] <= count <= resource["maxCount"] or count != resource["defaultCount"]:
            raise Refused("Resource dimensions changed")
        unit = resource.get("pricePerUnit")
        if unit is None or unit < 0 or not math.isfinite(unit):
            raise Refused("Unknown resource price")
        if resource.get("defaultIncludedInPrice") is not True:
            total += count * unit
    if total > wanted["max_hourly_usd"] + 1e-9:
        raise Refused("Live hourly quote exceeds approved ceiling")
    return total


def create_body(plan, name):
    offer = plan["offer"]
    return {"pod": {"name": name, "cloudId": offer["cloud_id"], "gpuType": "CPU_NODE",
                    "gpuCount": 1, "socket": "PCIe", "diskSize": 100, "vcpus": 16,
                    "memory": 64, "image": offer["image"], "dataCenterId": offer["data_center"],
                    "country": offer["country"], "security": "secure_cloud", "maxPrice": None,
                    "jupyterPassword": None, "autoRestart": False, "customTemplateId": None,
                    "envVars": []},
            "provider": {"type": "nebius"}, "disks": [], "team": None,
            "shared_with_team": False, "team_member_ids": []}


def validation_locations(error):
    """Retain bounded known field locations/types, never response text or input."""
    details = getattr(error, "errors", None)
    if not isinstance(details, list):
        return []
    fields = {"body", "pod", "provider", "disks", "team", "team_member_ids", "shared_with_team",
              "name", "cloudId", "gpuType", "gpuCount", "socket", "diskSize", "vcpus", "memory",
              "image", "dataCenterId", "country", "security", "maxPrice", "jupyterPassword",
              "autoRestart", "customTemplateId", "envVars", "type", "key", "value", "id"}
    types = {"list_type", "dict_type", "string_type", "int_type", "float_type", "bool_type",
             "missing", "extra_forbidden", "literal_error", "enum", "value_error", "none_required",
             "greater_than", "greater_than_equal", "less_than", "less_than_equal"}
    result = []
    for detail in details[:16]:
        if not isinstance(detail, dict) or not isinstance(detail.get("loc"), (list, tuple)):
            continue
        location = []
        for token in detail["loc"][:16]:
            if isinstance(token, str) and token in fields:
                location.append(token)
            elif type(token) is int and 0 <= token < 10000:
                location.append(token)
            else:
                location.append("[redacted]")
        kind = detail.get("type")
        result.append({"loc": location, "type": kind if isinstance(kind, str) and kind in types
                       else "unrecognized_validation_type"})
    return result


class PrimeAPI:
    """No imports or authentication until explicitly instantiated after approval."""
    def __init__(self, clock=None):
        from prime_cli.core import APIClient
        if importlib.metadata.version("prime") != "0.20.1":
            raise Refused("Requalify a changed Prime client before live launch")
        self.client = APIClient()
        self.clock = clock or Clock()
        # Refuse inherited team context and unexpected credential destination.
        if self.client.config.team_id:
            raise Refused("Switch Prime to personal context before approved launch")
        if self.client.base_url.rstrip("/") != "https://api.primeintellect.ai":
            raise Refused("Unexpected Prime API origin")
        self.deadline = None

    def set_deadline(self, deadline):
        self.deadline = deadline

    def request(self, method, path, **kwargs):
        # Direct request avoids PodsClient.create's implicit team selection.
        remaining = min(20.0, self.deadline - self.clock.now()) if self.deadline else 20.0
        if remaining <= 0:
            raise TimeoutError("API phase deadline exhausted")
        # HTTP inactivity timeouts alone do not cap a slowly streaming response.
        # The CLI owner is a single-threaded POSIX process, so a process timer also
        # bounds the whole request. No parallel API threads or alarm users exist.
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise Refused("Competing process timer")
        old = signal.getsignal(signal.SIGALRM)
        def timed_out(_signum, _frame):
            raise TimeoutError("API request wall deadline")
        signal.signal(signal.SIGALRM, timed_out)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            return self.client.request(method, path, timeout=remaining, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)

    def offers(self):
        rows = []
        for path in ("/availability/gpus", "/availability/multi-node"):
            for page in range(1, 101):
                result = self.request("GET", path, params={"gpu_type": "CPU_NODE", "gpu_count": "1", "page": page, "page_size": 100})
                batch = result["items"]
                rows.extend(batch)
                if page * 100 >= result["totalCount"]:
                    break
            else:
                raise Refused("Offer pagination limit")
        return rows

    def listing(self, history=False):
        rows = []
        for offset in range(0, 10000, 100):
            result = self.request("GET", "/pods/history" if history else "/pods", params={"offset": offset, "limit": 100})
            rows.extend(result["data"])
            if len(rows) >= result["total_count"]:
                return rows
        raise Refused("Pod pagination limit")

    def create(self, body):
        return self.request("POST", "/pods", json=body)

    def ssh_keys(self):
        # Official GET schema: /api/v1/ssh_keys/, data + total_count pagination.
        # Deliberately no upload/delete/set-primary operation in this supervisor.
        rows = []
        for offset in range(0, 10000, 100):
            result = self.request("GET", "/ssh_keys/", params={"offset": offset, "limit": 100})
            rows.extend(result["data"])
            if len(rows) >= result["total_count"]:
                return rows
        raise Refused("SSH key pagination limit")

    def get(self, pod_id):
        return self.request("GET", "/pods/" + pod_id)

    def terminate(self, pod_id):
        self.request("DELETE", "/pods/" + pod_id)


class Clock:
    def __init__(self):
        self.started_wall = time.time()
        self.started_monotonic = time.monotonic()

    def now(self):
        # Wall-clock rollback cannot extend an in-process lifetime envelope.
        return max(time.time(), self.started_wall + time.monotonic() - self.started_monotonic)

    def sleep(self, seconds):
        time.sleep(seconds)


def connection(value):
    if isinstance(value, list):
        if len(value) != 1:
            raise Refused("Exactly one SSH endpoint required")
        value = value[0]
    if not isinstance(value, str):
        raise Refused("Missing SSH endpoint")
    match = re.fullmatch(r"([a-z_][a-z0-9_-]*)@([A-Za-z0-9.-]+)(?: -p ([0-9]+))?", value)
    if not match or not 1 <= int(match[3] or 22) <= 65535:
        raise Refused("Unsupported SSH endpoint; do not execute provider shell text")
    return match[1] + "@" + match[2], str(int(match[3] or 22))


class SSHTransport:
    def __init__(self, plan, directory, clock):
        self.plan, self.directory, self.clock = plan, Path(directory), clock

    def command(self, argv, deadline, logfile):
        remaining = deadline - self.clock.now()
        if remaining <= 0:
            raise TimeoutError("No remaining transfer/workload time")
        # Whitelist environment; Prime/token-bearing environment is never passed.
        env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "TMPDIR") if key in os.environ}
        with (self.directory / logfile).open("ab") as log:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
            try:
                code = proc.wait(timeout=remaining)
            except BaseException:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                raise
        if code:
            raise RuntimeError("Transport command failed")

    def args(self, pod, scp=False):
        host, port = connection(pod["sshConnection"])
        opts = ["-F", "/dev/null", "-i", self.plan["ssh_key_path"], "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                "-o", "IdentityAgent=none", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
                "-o", "StrictHostKeyChecking=" + ("yes" if (self.directory / "known_hosts").exists() else "accept-new"),
                "-o", "UserKnownHostsFile=" + str(self.directory / "known_hosts"),
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2"]
        return (["scp", "-P", port] if scp else ["ssh", "-p", port]) + opts, host

    def run(self, pod, state, auth_path, deadline):
        ssh, host = self.args(pod)
        root = state["remote_root"]
        q = shlex.quote
        self.command(ssh + [host, "mkdir -m 700 " + q(root)], deadline, "transport.log")
        # The first connection records its TOFU host key. Every subsequent
        # connection must match that exact key; no global known_hosts mutation.
        scp, _ = self.args(pod, scp=True)
        ssh, _ = self.args(pod)
        self.command(scp + [self.plan["payload"]["path"], host + ":" + root + "/payload.tar"], deadline, "transport.log")
        self.command(scp + [str(auth_path), host + ":" + root + "/runtime-authorization.json"], deadline, "transport.log")
        bootstrap = self.plan["remote"]["bootstrap"]
        output = self.plan["remote"]["output"]
        command = ("cd " + q(root) + " && tar -xf payload.tar && bash " + q(bootstrap) + " " + q(root)
                   + " " + q(root + "/runtime-authorization.json") + " " + q(root + "/" + output))
        self.command(ssh + [host, command], deadline, "workload.log")

    def export(self, pod, state, deadline):
        scp, host = self.args(pod, scp=True)
        target = self.directory / "exported"
        target.mkdir(exist_ok=True, mode=0o700)
        self.command(scp + ["-r", host + ":" + state["remote_root"] + "/" + self.plan["remote"]["output"], str(target)], deadline, "export.log")


@contextmanager
def ownership(directory, fresh):
    directory = Path(directory)
    if fresh:
        directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    if not directory.is_dir() or directory.is_symlink():
        raise Refused("Invalid ownership directory")
    fd = os.open(directory / "owner.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("A supervisor already owns this directory") from None
        yield
    finally:
        os.close(fd)


class Supervisor:
    def __init__(self, plan, plan_hash, approval, approval_hash, directory, api, transport, clock=None):
        self.plan, self.plan_hash = plan, plan_hash
        self.approval, self.approval_hash = approval, approval_hash
        self.directory = Path(directory)
        self.api, self.transport = api, transport
        self.clock = clock or Clock()
        self.state = {}

    def persist(self):
        save(self.directory / "state.json", self.state)

    def api_deadline(self, deadline):
        if hasattr(self.api, "set_deadline"):
            self.api.set_deadline(deadline)

    def event(self, kind, **fields):
        data = {"at_utc": utc(self.clock.now()), "event": kind, **fields}
        with (self.directory / "journal.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def error(self, phase, error):
        # Never persist raw server errors, response bodies or credential values.
        locations = validation_locations(error)
        fields = {"validation_errors": locations} if locations else {}
        self.event("error", phase=phase, error_type=type(error).__name__, **fields)

    def bind(self, pod):
        pod_id = pod.get("id")
        if not isinstance(pod_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pod_id):
            raise Refused("Invalid pod identity")
        if pod.get("name") != self.state["pod_name"]:
            raise Refused("Pod name does not match create intent")
        if self.state.get("pod_id") not in (None, pod_id):
            raise Refused("Second pod identity refused")
        self.state["pod_id"] = pod_id
        self.persist()
        self.event("pod_bound", pod_id=pod_id)

    def safe_pod(self, pod):
        if pod.get("id") != self.state["pod_id"] or pod.get("name") != self.state["pod_name"]:
            raise Refused("Pod identity mismatch")
        if pod.get("teamId") or pod.get("autoRestart") is not False or pod.get("attachedResources"):
            raise Refused("Pod team/auto-restart/attached-resource state unsafe or unverified")
        rate = pod.get("priceHr")
        if not finite_positive(rate) or rate > self.plan["offer"]["max_hourly_usd"] + 1e-9:
            raise Refused("Actual pod rate unavailable or exceeds approval")
        return pod

    def reconcile(self):
        # Do not discard a positively identified active pod merely because a
        # subsequent history endpoint is unavailable. One POST and a random
        # exclusive name are the ownership basis; never infer ownership by age.
        for historical in (False, True):
            rows = self.api.listing(history=historical)
            matches = {x["id"]: x for x in rows if x.get("name") == self.state["pod_name"]}
            if len(matches) > 1:
                raise Refused("Ambiguous create matched multiple identities; manual cleanup required")
            if matches:
                self.bind(next(iter(matches.values())))
                return True
        return False

    def terminal(self, pod_id):
        # A GET 404 or disappearance from active list is NOT proof of termination.
        try:
            pod = self.api.get(pod_id)
            if pod.get("id") == pod_id and pod.get("status", "").lower() in TERMINAL:
                return True
        except Exception as error:
            self.error("termination_status", error)
        for item in self.api.listing(history=True):
            if item.get("id") == pod_id and item.get("name") == self.state["pod_name"] and item.get("terminatedAt"):
                self.state["billing_history"] = {k: item.get(k) for k in ("id", "createdAt", "terminatedAt", "priceHr", "totalBilledPrice")}
                self.persist()
                return True
        return False

    def cleanup(self):
        if not self.state.get("create_intent"):
            self.state["termination_confirmed"] = True
            self.persist()
            return
        # Retry cleanup is bounded per invocation; recovery can repeat cleanup only.
        end = self.clock.now() + self.plan["limits"]["cleanup_grace_seconds"]
        self.api_deadline(end)
        self.state["cleanup_deadline_utc"] = utc(end)
        self.persist()
        export_attempted = self.state.get("export_attempted", False)
        while self.clock.now() < end:
            try:
                if not self.state.get("pod_id"):
                    self.api_deadline(min(self.clock.now() + 20, end - 20))
                    try:
                        found = self.reconcile()
                    finally:
                        self.api_deadline(end)
                    if not found:
                        self.event("ambiguous_create_not_yet_found")
                        self.clock.sleep(min(5, end - self.clock.now()))
                        continue
                pod_id = self.state["pod_id"]
                confirmed = False
                try:
                    # History pagination must not consume the DELETE reserve.
                    self.api_deadline(min(self.clock.now() + 20, end - 20))
                    confirmed = self.terminal(pod_id)
                except Exception as error:
                    # A failed status/history read must not suppress DELETE.
                    self.error("termination_confirmation", error)
                finally:
                    self.api_deadline(end)
                if confirmed:
                    self.state["termination_confirmed"] = True
                    self.state["manual_cleanup_required"] = False
                    self.persist()
                    self.event("termination_confirmed", pod_id=pod_id)
                    return
                if not export_attempted:
                    export_attempted = True
                    self.state["export_attempted"] = True
                    self.persist()
                    export_end = min(end - 60, epoch(self.state["hard_deadline_utc"]))
                    try:
                        if self.clock.now() >= export_end:
                            raise TimeoutError("Export reserve exhausted")
                        self.api_deadline(export_end)
                        pod = self.api.get(pod_id)
                        self.transport.export(pod, self.state, export_end)
                        self.state["export_succeeded"] = True
                        self.persist()
                        self.event("evidence_exported")
                    except Exception as error:
                        self.error("export_before_termination", error)
                    finally:
                        self.api_deadline(end)
                self.event("termination_requested", pod_id=pod_id)
                self.api.terminate(pod_id)
            except Exception as error:
                self.error("cleanup", error)
            self.clock.sleep(max(0, min(5, end - self.clock.now())))
        self.state["manual_cleanup_required"] = True
        self.persist()
        self.event("termination_unconfirmed", pod_id=self.state.get("pod_id"), pod_name=self.state["pod_name"])

    def run(self, recovering=False):
        validate_plan(self.plan, check_files=not recovering)
        if self.directory.resolve() != Path(self.plan["state_directory"]):
            raise Refused("This approval is bound to exactly one state directory")
        validate_approval(self.plan, self.plan_hash, self.approval, self.clock.now(), recovering=recovering)
        with ownership(self.directory, fresh=not recovering):
            if recovering:
                self.state = read(self.directory / "state.json")
                if self.state.get("plan_sha256") != self.plan_hash or self.state.get("approval_sha256") != self.approval_hash:
                    raise Refused("Recovery cannot change plan or original authorization")
                if self.state.get("termination_confirmed"):
                    return self.state
                self.event("cleanup_only_recovery")
            else:
                self.state = {"schema": "f47-prime-cpu-supervisor-state-v1", "plan_sha256": self.plan_hash,
                              "approval_sha256": self.approval_hash, "pod_name": "f47-cpu-" + uuid.uuid4().hex,
                              "create_intent": False, "workload_passed": False,
                              "termination_confirmed": False, "export_succeeded": False}
                self.state["initial_owner_pid"] = os.getpid()
                self.state["remote_root"] = "/tmp/" + self.state["pod_name"]
                self.persist()
                (self.directory / "journal.jsonl").touch(mode=0o600, exist_ok=False)
                try:
                    self.api_deadline(self.clock.now() + 120)
                    price = verify_offer(self.plan, self.api.offers())
                    if self.api.listing():
                        raise Refused("Expected zero existing pods before this single-pod pilot")
                    verify_registered_key(self.plan, self.api.ssh_keys())
                    # Revalidate after potentially slow read-only calls.
                    validate_approval(self.plan, self.plan_hash, self.approval, self.clock.now())
                    now = self.clock.now()
                    hard_stop = min(now + MAX_LIFETIME, epoch(self.approval["hard_deadline_utc"]))
                    self.state.update(create_intent=True, creation_request_utc=utc(now), hard_deadline_utc=utc(hard_stop), quoted_hourly_usd=price)
                    self.persist()  # Durable intent BEFORE the one and only POST.
                    self.event("creation_request", pod_name=self.state["pod_name"], quoted_hourly_usd=price)
                    self.api_deadline(hard_stop - self.plan["limits"]["export_reserve_seconds"])
                    pod = self.api.create(create_body(self.plan, self.state["pod_name"]))
                    self.bind(pod)
                    work_deadline = hard_stop - self.plan["limits"]["export_reserve_seconds"]
                    while self.clock.now() < work_deadline:
                        pod = self.safe_pod(self.api.get(self.state["pod_id"]))
                        if pod.get("status", "").lower() in TERMINAL or pod.get("installationFailure"):
                            raise RuntimeError("Provisioning failed/terminated")
                        if pod.get("status", "").lower() in {"running", "active"} and pod.get("sshConnection"):
                            break
                        self.clock.sleep(min(5, work_deadline - self.clock.now()))
                    else:
                        raise TimeoutError("Pod readiness deadline")
                    auth = {"user_approved": True, "purpose": PURPOSE,
                            "plan_sha256": self.plan["runner_plan"]["sha256"], "deadline_utc": utc(work_deadline),
                            "supervisor_approval_sha256": self.approval_hash, "pod_id": self.state["pod_id"]}
                    auth_path = self.directory / "runtime-authorization.json"
                    save(auth_path, auth, exclusive=True)
                    self.event("workload_started")
                    self.transport.run(pod, self.state, auth_path, work_deadline)
                    self.state["workload_passed"] = True
                    self.persist()
                    self.event("workload_returned_zero")
                except (Exception, KeyboardInterrupt) as error:
                    self.error("launch_or_workload", error)
                    self.state["failure_type"] = type(error).__name__
                    self.persist()
                finally:
                    self.cleanup()
            if recovering:
                self.cleanup()
            self.state["status"] = ("finished_pending_evidence_verification" if self.state.get("workload_passed")
                                    and self.state.get("export_succeeded") and self.state.get("termination_confirmed")
                                    else "failed_or_inconclusive")
            self.state["finished_at_utc"] = utc(self.clock.now())
            self.persist()
            return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "launch", "recover"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args(argv)
    plan = read(args.plan)
    validate_plan(plan, check_files=args.mode != "recover")
    if args.mode == "check":
        print(json.dumps({"status": "prepared_not_authorized", "plan_sha256": sha(args.plan), "api_calls": 0,
                          "provider_hard_cap_verified": False, "spend_usd": 0}))
        return 0
    if args.approval is None or args.state_dir is None:
        raise Refused("Live modes require explicit approval and exclusive state directory")
    approval = read(args.approval)
    validate_approval(plan, sha(args.plan), approval, time.time(), recovering=args.mode == "recover")
    if args.mode == "launch" and not Path(plan["ssh_key_path"]).is_file():
        raise Refused("Local SSH key missing")
    clock = Clock()
    # All validation preceding this point is offline. Never call this during prep.
    api = PrimeAPI(clock)
    transport = SSHTransport(plan, args.state_dir, clock)
    supervisor = Supervisor(plan, sha(args.plan), approval, sha(args.approval), args.state_dir, api, transport, clock)
    def interrupt(_signum, _frame):
        raise Interrupted("Signal received")
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    state = supervisor.run(recovering=args.mode == "recover")
    print(json.dumps({key: state.get(key) for key in ("status", "pod_id", "termination_confirmed", "export_succeeded", "manual_cleanup_required")}))
    return 0 if state.get("status") == "finished_pending_evidence_verification" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(json.dumps({"status": "refused_or_failed", "error_type": type(error).__name__}), file=sys.stderr)
        sys.exit(2)
