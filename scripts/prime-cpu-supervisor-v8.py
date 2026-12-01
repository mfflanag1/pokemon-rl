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
API_REQUEST_SECONDS = 20
CREATE_RESPONSE_SECONDS = 120
CREATE_RECONCILE_SECONDS = 120
AUTO_RESTART_READBACK_POLICY = "explicit-uncertainty-approval"
SSH_AGENT_PROOF_SECONDS = 5


class Refused(ValueError):
    pass


class Interrupted(RuntimeError):
    pass


# Exact source-owned diagnostic strings only; provider text is never admitted.
SAFE_REFUSAL_REASONS = frozenset({
    'A supervisor already owns this directory',
    'Actual pod rate unavailable or exceeds approval',
    'Ambiguous create matched multiple identities; manual cleanup required',
    'Approval amount invalid',
    'Approval does not bind this exact plan',
    'Approval must acknowledge unverified provider hard cap',
    'Approval must name the actual user instruction',
    'Approval timestamps invalid',
    'Canonical absolute single-use state directory required',
    'Competing process timer',
    'Disks/team/auto restart forbidden',
    'Durable create request binding missing or changed',
    'Exact live offer missing or ambiguous',
    'Exact offer remained unavailable within read-only admission budget',
    'Exactly one SSH endpoint required',
    'Exactly one instance boot disk required',
    'Expected zero existing pods before this single-pod pilot',
    'Explicit local SSH key path required',
    'Explicit policy for unverified provider restart readback required',
    'Explicit user spending and private payload upload approval required',
    'Fixed cleanup reserves changed',
    'Fixed lifetime/workload budget changed',
    'Fresh approval must acknowledge unknown provider restart readback',
    'History does not provide a valid termination timestamp',
    'History row must be an object',
    'Hourly ceiling exceeds prepared quote',
    'Instance boot disk identity changed',
    'Insufficient time for creation plus export and cleanup reserves',
    'Invalid Ed25519 public key structure',
    'Invalid ownership directory',
    'Invalid pod identity',
    'Invalid public key encoding',
    'Invalid reconciled pod identity',
    'Invalid resource metadata',
    'Launch authorization expired or insufficient cleanup time',
    'Live hourly quote exceeds approved ceiling',
    'Live modes require explicit approval and exclusive state directory',
    'Local SSH key missing',
    'Matched creation history is terminated or conflicts with active state',
    'Maximum requested approval exceeds $3',
    'Missing SSH endpoint',
    'Observed offer metadata and on-demand pricing are not bound to create intent',
    'Offer pagination limit',
    'Offer unavailable/variable/image mismatch',
    'One OpenSSH public key required',
    'Only the two exact reviewed CPU configurations are supported',
    'Plan does not bind this supervisor source',
    'Pod attachments missing or invalid',
    'Pod disk size disagrees with approved boot disk',
    'Pod identity mismatch',
    'Pod is not verified personal',
    'Pod machine contract mismatch for environmentType',
    'Pod machine contract mismatch for gpuCount',
    'Pod machine contract mismatch for gpuName',
    'Pod machine contract mismatch for providerType',
    'Pod machine contract mismatch for socket',
    'Pod name does not match create intent',
    'Pod pagination limit',
    'Pod resource dimension mismatch for disk',
    'Pod resource dimension mismatch for memory',
    'Pod resource dimension mismatch for vcpus',
    'Pod resource dimensions unavailable',
    'Pod restart metadata missing',
    'Pod restart policy unsafe or uncertainty not explicitly approved',
    'Public key companion missing, nonregular or changed',
    "Public key must be the selected private key's .pub companion",
    'Quoted estimate exceeds approval budget',
    'Read-only admission deadline exhausted',
    'Ready pod must report its exact boot disk',
    'Recovery cannot change plan or original authorization',
    'Requalify a changed Prime client before live launch',
    'Resource dimensions changed',
    'SSH key pagination limit',
    'Second pod identity refused',
    'Selected public key must already be registered as the personal primary key',
    'Shared disk resource is nonzero or invalid',
    'Spot pod or invalid spot metadata refused',
    'Switch Prime to personal context before approved launch',
    'This approval is bound to exactly one state directory',
    'This preparation supports the selected Ed25519 public key',
    'Timezone required',
    'Unexpected Prime API origin',
    'Unexpected boot disk fields',
    'Unexpected boot disk resource path',
    'Unexpected or independently persistent boot disk',
    'Unexpected pod cluster or custom template',
    'Unknown resource price',
    'Unsafe remote relative path',
    'Unsupported SSH endpoint; do not execute provider shell text',
    'Unsupported price basis',
    'Wrong plan',
    'Explicit canonical local SSH agent socket path required',
    'SSH agent socket missing, non-socket or not locally owned',
    'Local SSH agent readiness proof timed out',
    'Local SSH agent cannot sign with the selected public key',
    'SSH authentication inputs changed during readiness proof',
})


def local_refusal_reason(error):
    if type(error) is not Refused:
        return None
    reason = error.args[0] if len(error.args) == 1 else None
    return reason if type(reason) is str and reason in SAFE_REFUSAL_REASONS else "redacted_local_refusal"


def safe_resource_metadata(pod):
    """Bounded metadata from the failing call, excluding identities and raw text."""
    def scalar(value, strings=()):
        if value is None or type(value) is bool:
            return value
        if type(value) in (int, float) and abs(value) <= 1_000_000 and math.isfinite(value):
            return value
        if type(value) is str and value in strings:
            return value
        return "<redacted>"
    if not isinstance(pod, dict):
        return {"pod_type": "invalid"}
    allowed = {"status": {"PENDING", "PROVISIONING", "CREATING", "INITIALIZING", "QUEUED", "ACTIVE", "RUNNING", "DELETING", "TERMINATED", "DELETED"},
               "providerType": {"nebius"}, "environmentType": {"ubuntu_22_cuda_12"},
               "gpuName": {"CPU_NODE"}, "socket": {"PCIe"}, "gpuCount": set(),
               "autoRestart": set(), "isSpot": set(), "priceHr": set()}
    allowed["status"] |= {x.lower() for x in allowed["status"]}
    result = {key: scalar(pod[key], strings) for key, strings in allowed.items() if key in pod}
    if "resources" in pod:
        resources = pod["resources"]
        result["resources"] = ({key: scalar(resources[key]) for key in ("vcpus", "memory", "disk", "shared_disk") if key in resources}
                               if isinstance(resources, dict) else "<redacted>")
    if "attachedResources" in pod:
        attachments = pod["attachedResources"]
        if isinstance(attachments, list):
            result["attached_resource_count"] = min(len(attachments), 1_000_000)
            result["attached_resources"] = []
            required = {"id", "resourceType", "size", "status", "mountPath", "isDetachable", "isShared"}
            fields = {"resourceType": {"DISK"}, "size": set(), "status": {"MOUNTED", "UNATTACHED"},
                      "mountPath": {"/"}, "resourcePath": {"/dev/vda"}, "isDetachable": set(), "isShared": set()}
            for disk in attachments[:2]:
                if not isinstance(disk, dict):
                    result["attached_resources"].append({"type": "invalid"})
                    continue
                entry = {key: scalar(disk[key], strings) for key, strings in fields.items() if key in disk}
                entry["missing_required_fields"] = sorted(required - set(disk))
                entry["unknown_field_count"] = min(len(set(disk) - required - {"resourcePath"}), 1_000_000)
                result["attached_resources"].append(entry)
        else:
            result["attached_resources"] = "<redacted>"
    return result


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


def ssh_agent_path(plan):
    """No SSH config token expansion or ambient-agent selection is permitted."""
    value = plan.get("ssh_agent_socket_path")
    if (type(value) is not str or not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
            or ".." in Path(value).parts or str(Path(value)) != value):
        raise Refused("Explicit canonical local SSH agent socket path required")
    return Path(value)


def ssh_auth_inputs(plan):
    """Bind the public file and current user-owned socket, never the private key."""
    public = Path(plan["ssh_public_key_path"])
    try:
        if not stat.S_ISREG(public.lstat().st_mode) or sha(public) != plan["ssh_public_key_sha256"]:
            raise Refused("Public key companion missing, nonregular or changed")
        public_key_identity(public.read_text())
    except OSError:
        raise Refused("Public key companion missing, nonregular or changed") from None
    path = ssh_agent_path(plan)
    try:
        info = path.lstat()
        if path.resolve() != path or not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise Refused("SSH agent socket missing, non-socket or not locally owned")
    except OSError:
        raise Refused("SSH agent socket missing, non-socket or not locally owned") from None
    return {"public_key_sha256": plan["ssh_public_key_sha256"],
            "socket_device": info.st_dev, "socket_inode": info.st_ino, "socket_uid": info.st_uid}


def verify_ssh_agent(plan, deadline, clock):
    """Prove an unlocked matching key can sign locally, within the launch budget.

    ssh-add -T signs and verifies against only the public companion. The selected
    agent is explicit; no private key, prompt, askpass, inherited credentials,
    network connection or output from this command is used or recorded.
    """
    before = ssh_auth_inputs(plan)
    remaining = min(SSH_AGENT_PROOF_SECONDS, deadline - clock.now())
    if remaining <= 0:
        raise Refused("Local SSH agent readiness proof timed out")
    try:
        result = subprocess.run(["/usr/bin/ssh-add", "-T", plan["ssh_public_key_path"]],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env={"SSH_AUTH_SOCK": str(ssh_agent_path(plan)), "SSH_ASKPASS_REQUIRE": "never"},
                                start_new_session=True, timeout=remaining, check=False)
    except subprocess.TimeoutExpired:
        raise Refused("Local SSH agent readiness proof timed out") from None
    except OSError:
        raise Refused("Local SSH agent cannot sign with the selected public key") from None
    if clock.now() >= deadline:
        raise Refused("Local SSH agent readiness proof timed out")
    if result.returncode != 0:
        raise Refused("Local SSH agent cannot sign with the selected public key")
    if ssh_auth_inputs(plan) != before:
        raise Refused("SSH authentication inputs changed during readiness proof")
    return {"status": "passed", "method": "local-ssh-add-T", **before}


def validate_plan(plan, *, check_files=True):
    if plan.get("schema") != PLAN_SCHEMA or plan.get("purpose") != PURPOSE:
        raise Refused("Wrong plan")
    if check_files and plan.get("supervisor_sha256") != sha(__file__):
        raise Refused("Plan does not bind this supervisor source")
    offer = plan["offer"]
    fixed = {"provider": "nebius", "gpu_type": "CPU_NODE", "gpu_count": 1,
             "disk_gb": 100, "image": "ubuntu_22_cuda_12"}
    # Two reviewed configurations, selected only by the hash-bound plan. There
    # is no substitution when that plan's exact live offer is unavailable.
    configurations = {
        ("cpu-d3_16vcpu-64gb", "FI", "eu-north1", 16, 64): .538,
        ("cpu-d3_8vcpu-32gb", "FR", "eu-west1", 8, 32): .274,
    }
    identity = tuple(offer.get(k) for k in ("cloud_id", "country", "data_center", "vcpus", "memory_gb"))
    if (any(type(offer.get(k)) is not type(v) or offer[k] != v for k, v in fixed.items())
            or type(offer.get("vcpus")) is not int or type(offer.get("memory_gb")) is not int
            or identity not in configurations):
        raise Refused("Only the two exact reviewed CPU configurations are supported")
    if not finite_positive(offer.get("max_hourly_usd")) or offer["max_hourly_usd"] > configurations[identity] + 1e-9:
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
    ssh_agent_path(plan)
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
    if plan.get("auto_restart_readback_policy") != AUTO_RESTART_READBACK_POLICY:
        raise Refused("Explicit policy for unverified provider restart readback required")


def validate_approval(plan, plan_hash, approval, now, *, recovering=False):
    if approval.get("user_approved") is not True or approval.get("private_payload_upload_approved") is not True:
        raise Refused("Explicit user spending and private payload upload approval required")
    if approval.get("acknowledge_no_provider_hard_cap") is not True:
        raise Refused("Approval must acknowledge unverified provider hard cap")
    if not recovering and approval.get("acknowledge_unverified_auto_restart") is not True:
        raise Refused("Fresh approval must acknowledge unknown provider restart readback")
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


def matching_offer(plan, offers):
    wanted = plan["offer"]
    matches = [x for x in offers if all(x.get(api) == wanted[key] for key, api in (
        ("provider", "provider"), ("cloud_id", "cloudId"), ("country", "country"),
        ("data_center", "dataCenter"), ("gpu_type", "gpuType"), ("gpu_count", "gpuCount")))]
    if len(matches) != 1:
        raise Refused("Exact live offer missing or ambiguous")
    return matches[0]


def verify_offer(plan, offers):
    wanted = plan["offer"]
    offer = matching_offer(plan, offers)
    prices = offer["prices"]
    if (offer.get("stockStatus") != "Available" or "isSpot" not in offer
            or (offer["isSpot"] is not False and offer["isSpot"] is not None)
            or prices.get("currency") != "USD" or "isVariable" not in prices
            or (prices["isVariable"] is not False and prices["isVariable"] is not None)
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
                    "gpuCount": offer["gpu_count"], "socket": "PCIe", "diskSize": offer["disk_gb"],
                    "vcpus": offer["vcpus"], "memory": offer["memory_gb"], "image": offer["image"], "dataCenterId": offer["data_center"],
                    "country": offer["country"], "security": "secure_cloud", "maxPrice": None,
                    "jupyterPassword": None, "autoRestart": False, "customTemplateId": None,
                    "envVars": []},
            "provider": {"type": "nebius"}, "disks": [], "team": None,
            "shared_with_team": False, "team_member_ids": []}


def create_body_hash(plan, name):
    data = json.dumps(create_body(plan, name), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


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


def exception_chain(error):
    """Bound traversal; exception messages, requests and payloads stay private."""
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen and len(seen) < 8:
        seen.add(id(error))
        yield error
        error = error.__cause__ if error.__cause__ is not None else error.__context__


def http_status(error):
    codes = set()
    for item in exception_chain(error):
        for value in (getattr(item, "status_code", None),
                      getattr(getattr(item, "response", None), "status_code", None)):
            if type(value) is int and 100 <= value <= 599:
                codes.add(value)
    # Contradictory exceptions cannot establish a resumable server failure.
    return next(iter(codes)) if len(codes) == 1 else None


def ambiguous_create_error(error):
    """Only network/timeout or 5xx failures can resume the *same* create intent."""
    codes = {getattr(item, "status_code", None) for item in exception_chain(error)
             if type(getattr(item, "status_code", None)) is int}
    codes.update(getattr(getattr(item, "response", None), "status_code", None)
                 for item in exception_chain(error)
                 if type(getattr(getattr(item, "response", None), "status_code", None)) is int)
    if codes:
        return len(codes) == 1 and 500 <= next(iter(codes)) <= 599
    for item in exception_chain(error):
        if isinstance(item, (TimeoutError, ConnectionError)):
            return True
        cls = type(item)
        if cls.__module__ == "prime_cli.core.client" and cls.__name__ == "APITimeoutError":
            return True
        if any(base.__module__ == "httpx" and base.__name__ in {"TimeoutException", "TransportError"}
               for base in cls.__mro__):
            return True
    return False


def normalize_history(row):
    """Accept the observed snake_case and published camelCase history contract."""
    if not isinstance(row, dict):
        raise Refused("History row must be an object")
    result = {}
    fields = {"id": "id", "name": "name", "status": "status", "createdAt": "created_at",
              "terminatedAt": "terminated_at", "priceHr": "price_hr",
              "provisioningPriceHr": "provisioning_price_hr", "totalBilledPrice": "total_billed_price"}
    for canonical, alternate in fields.items():
        if canonical in row and alternate in row:
            left, right = row[canonical], row[alternate]
            if left != right or (isinstance(left, bool) != isinstance(right, bool)):
                raise Refused("Conflicting history aliases for " + canonical)
        if canonical in row or alternate in row:
            result[canonical] = row.get(canonical) if canonical in row else row[alternate]
    return result


def valid_history_timestamp(value):
    # The actual endpoint omits timezone offsets. Preserve the original string
    # without claiming UTC or comparing that naive timestamp with local time.
    if (not isinstance(value, str) or len(value) > 64
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?", value)):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


class PrimeAPI:
    """No imports or authentication until explicitly instantiated after approval."""
    def __init__(self, clock=None, *, offer=None):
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
        self.selected_offer = dict(offer) if offer is not None else None

    def set_deadline(self, deadline):
        self.deadline = deadline

    def request(self, method, path, **kwargs):
        # Direct request avoids PodsClient.create's implicit team selection.
        cap = CREATE_RESPONSE_SECONDS if method == "POST" and path == "/pods" else API_REQUEST_SECONDS
        remaining = min(float(cap), self.deadline - self.clock.now()) if self.deadline is not None else float(cap)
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
                params = {"gpu_type": "CPU_NODE", "page": page, "page_size": 100}
                if self.selected_offer is not None:
                    params.update(cloud_id=self.selected_offer["cloud_id"],
                                  data_center_id=self.selected_offer["data_center"])
                else:
                    params["gpu_count"] = "1"
                result = self.request("GET", path, params=params)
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
            rows.extend(normalize_history(row) if history else row for row in result["data"])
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
        env["SSH_ASKPASS_REQUIRE"] = "never"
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
        opts = ["-F", "/dev/null", "-i", self.plan["ssh_public_key_path"], "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                "-o", "IdentityAgent=" + str(ssh_agent_path(self.plan)), "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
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

    def error(self, phase, error, *, pod=None):
        # Never persist raw server errors, response bodies or credential values.
        locations = validation_locations(error)
        fields = {"validation_errors": locations} if locations else {}
        reason = local_refusal_reason(error)
        if reason is not None:
            fields["local_refusal_reason"] = reason
            if pod is not None:
                fields["resource_metadata"] = safe_resource_metadata(pod)
        status = http_status(error)
        if status is not None:
            fields["http_status"] = status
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
        try:
            return self._safe_pod(pod)
        except Refused as error:
            self.error("resource_contract", error, pod=pod)
            raise

    def _safe_pod(self, pod):
        if pod.get("id") != self.state["pod_id"] or pod.get("name") != self.state["pod_name"]:
            raise Refused("Pod identity mismatch")
        if "teamId" not in pod or pod["teamId"] is not None:
            raise Refused("Pod is not verified personal")
        self.safe_machine(pod)
        if "autoRestart" not in pod:
            raise Refused("Pod restart metadata missing")
        restart = pod["autoRestart"]
        if restart is False:
            readback = "false"
        elif (restart is None and self.plan.get("auto_restart_readback_policy") == AUTO_RESTART_READBACK_POLICY
              and self.approval.get("acknowledge_unverified_auto_restart") is True
              and self.state.get("requested_auto_restart") is False
              and self.state.get("creation_body_sha256") == create_body_hash(self.plan, self.state["pod_name"])):
            readback = "unknown"
        else:
            raise Refused("Pod restart policy unsafe or uncertainty not explicitly approved")
        if self.state.get("auto_restart_readback") != readback:
            self.state["auto_restart_readback"] = readback
            self.persist()
            self.event("auto_restart_readback", value=readback, requested_false=True)
        self.safe_boot_disk(pod)
        rate = pod.get("priceHr")
        if not finite_positive(rate) or rate > self.plan["offer"]["max_hourly_usd"] + 1e-9:
            raise Refused("Actual pod rate unavailable or exceeds approval")
        return pod

    def safe_machine(self, pod):
        ready = str(pod.get("status", "")).lower() in {"active", "running"}
        expected = {"providerType": "nebius", "environmentType": "ubuntu_22_cuda_12",
                    "gpuName": "CPU_NODE", "gpuCount": 0, "socket": "PCIe"}
        for field, wanted in expected.items():
            value = pod.get(field)
            if value is None and not ready:
                continue
            if type(value) is not type(wanted) or value != wanted:
                raise Refused("Pod machine contract mismatch for " + field)
        for field in ("clusterId", "customTemplateId"):
            if pod.get(field) is not None:
                raise Refused("Unexpected pod cluster or custom template")
        resources = pod.get("resources")
        if resources is None and not ready:
            resources = {}
        if not isinstance(resources, dict):
            raise Refused("Pod resource dimensions unavailable")
        offer = self.plan["offer"]
        for field, wanted in {"vcpus": offer["vcpus"], "memory": offer["memory_gb"], "disk": offer["disk_gb"]}.items():
            value = resources.get(field)
            if value is None and not ready:
                continue
            if type(value) is not int or value != wanted:
                raise Refused("Pod resource dimension mismatch for " + field)
        spot = pod.get("isSpot")
        if spot is not None and spot is not False:
            raise Refused("Spot pod or invalid spot metadata refused")
        if ("selected_offer_is_spot" not in self.state
                or (self.state["selected_offer_is_spot"] is not False and self.state["selected_offer_is_spot"] is not None)
                or self.state.get("selected_offer_pricing_basis") != "onDemand"):
            raise Refused("Observed offer metadata and on-demand pricing are not bound to create intent")
        # Runtime and offer nulls remain unknown. The selected numeric on-demand
        # pricing basis does not establish that nullable spot metadata is false.
        readback = "unknown" if spot is None else "false"
        changed = self.state.get("spot_readback") != readback
        self.state["spot_readback"] = readback
        if ready:
            changed = changed or not self.state.get("machine_contract_verified")
            self.state["machine_contract_verified"] = True
        if changed:
            self.persist()

    def safe_boot_disk(self, pod):
        attachments = pod.get("attachedResources")
        if not isinstance(attachments, list):
            raise Refused("Pod attachments missing or invalid")
        if not attachments:
            if str(pod.get("status", "")).lower() in {"pending", "provisioning", "creating", "initializing", "queued"}:
                return None
            raise Refused("Ready pod must report its exact boot disk")
        if len(attachments) != 1 or not isinstance(attachments[0], dict):
            raise Refused("Exactly one instance boot disk required")
        disk = attachments[0]
        keys = {"id", "resourceType", "size", "status", "mountPath", "isDetachable", "isShared"}
        if not keys <= set(disk) or set(disk) - keys - {"resourcePath"}:
            raise Refused("Unexpected boot disk fields")
        # Optional provider metadata is never a command or transfer destination.
        # Its documented optional string/null type does not relax disk identity,
        # root mount, size, attachment status or sharing/detachment requirements.
        if "resourcePath" in disk and disk["resourcePath"] is not None and type(disk["resourcePath"]) is not str:
            raise Refused("Unexpected boot disk resource path")
        if (not isinstance(disk["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", disk["id"])
                or disk["resourceType"] != "DISK" or type(disk["size"]) is not int or disk["size"] != self.plan["offer"]["disk_gb"]
                or disk["status"] != "MOUNTED" or disk["mountPath"] != "/"
                or disk["isDetachable"] is not False or disk["isShared"] is not False):
            raise Refused("Unexpected or independently persistent boot disk")
        if "resources" in pod:
            resources = pod["resources"]
            if resources is None and str(pod.get("status", "")).lower() not in {"active", "running"}:
                resources = {}
            if not isinstance(resources, dict):
                raise Refused("Invalid resource metadata")
            if resources.get("disk") is not None and (type(resources["disk"]) is not int or resources["disk"] != self.plan["offer"]["disk_gb"]):
                raise Refused("Pod disk size disagrees with approved boot disk")
            # The provider reports null here. It is unknown, never evidence of
            # zero independent disks; attachedResources establishes only this
            # pod's nonshared, nondetachable boot disk.
            if "shared_disk" in resources:
                shared = resources["shared_disk"]
                if shared is not None and (type(shared) not in (int, float) or shared != 0):
                    raise Refused("Shared disk resource is nonzero or invalid")
                self.state["shared_disk_readback"] = "unknown" if shared is None else "zero"
        previous = self.state.get("root_boot_disk_id")
        if previous not in (None, disk["id"]):
            raise Refused("Instance boot disk identity changed")
        self.state["root_boot_disk_id"] = disk["id"]
        self.persist()
        return disk

    def reconcile(self, *, require_complete=False):
        # Do not discard a positively identified active pod merely because a
        # subsequent history endpoint is unavailable. One POST and a random
        # exclusive name are the ownership basis; never infer ownership by age.
        matches = {}
        historical_terminal = False
        for historical in (False, True):
            try:
                rows = self.api.listing(history=historical)
                for row in rows:
                    item = normalize_history(row) if historical else row
                    if item.get("name") == self.state["pod_name"]:
                        pod_id = item.get("id")
                        if not isinstance(pod_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pod_id):
                            raise Refused("Invalid reconciled pod identity")
                        matches[pod_id] = item
                        if historical and (str(item.get("status", "")).lower() in TERMINAL
                                           or item.get("terminatedAt") not in (None, "")):
                            # A stale active GET cannot override any history
                            # termination signal. Malformed nonempty timestamps
                            # are conflicting evidence, not permission to run.
                            historical_terminal = True
            except Exception:
                # A unique active identity is still useful for cleanup. Failure
                # to inspect history must never permit the workload to start.
                if len(matches) == 1:
                    self.bind(next(iter(matches.values())))
                raise
            if len(matches) > 1:
                raise Refused("Ambiguous create matched multiple identities; manual cleanup required")
            if matches and not require_complete:
                self.bind(next(iter(matches.values())))
                return True
        if matches:
            self.bind(next(iter(matches.values())))
            if require_complete and historical_terminal:
                raise Refused("Matched creation history is terminated or conflicts with active state")
            return True
        return False

    def create_once(self, work_deadline):
        """One POST; a lost response may resolve to the same uniquely owned pod."""
        if (self.state.get("requested_auto_restart") is not False
                or self.state.get("creation_body_sha256") != create_body_hash(self.plan, self.state["pod_name"])):
            raise Refused("Durable create request binding missing or changed")
        if self.clock.now() >= work_deadline:
            raise TimeoutError("No creation time remains before export and cleanup reserves")
        try:
            proof = verify_ssh_agent(self.plan, min(work_deadline, epoch(self.approval["launch_before_utc"])), self.clock)
            validate_approval(self.plan, self.plan_hash, self.approval, self.clock.now())
            self.event("ssh_agent_precreate_verified", proof=proof)
        except (Exception, KeyboardInterrupt):
            # Definitively no POST: do not classify this as ambiguous creation.
            # The actual API call stays outside this handler.
            self.state["create_intent"] = False
            self.state["precreate_admission_refused"] = True
            self.persist()
            raise
        self.api_deadline(min(self.clock.now() + CREATE_RESPONSE_SECONDS, work_deadline))
        try:
            pod = self.api.create(create_body(self.plan, self.state["pod_name"]))
        except Exception as error:
            self.error("creation_response", error)
            if not ambiguous_create_error(error):
                raise
            self.state["creation_response_ambiguous"] = True
            self.persist()
            end = min(self.clock.now() + CREATE_RECONCILE_SECONDS, work_deadline)
            self.state["creation_reconciliation_deadline_utc"] = utc(end)
            self.persist()
            while self.clock.now() < end:
                self.api_deadline(end)
                try:
                    if self.reconcile(require_complete=True):
                        if self.clock.now() >= work_deadline:
                            raise TimeoutError("Reconciliation exhausted workload deadline")
                        self.state["creation_reconciled_utc"] = utc(self.clock.now())
                        self.persist()
                        self.event("creation_reconciled", pod_id=self.state["pod_id"])
                        return
                except Refused:
                    raise
                except Exception as lookup_error:
                    self.error("creation_reconciliation", lookup_error)
                self.clock.sleep(max(0, min(5, end - self.clock.now())))
            raise TimeoutError("Ambiguous creation could not be uniquely reconciled") from None
        self.bind(pod)

    def terminal(self, pod_id):
        # A GET 404 or disappearance from active list is NOT proof of termination.
        try:
            pod = self.api.get(pod_id)
            if (pod.get("id") == pod_id and pod.get("name") == self.state["pod_name"]
                    and str(pod.get("status", "")).lower() in TERMINAL):
                return True
        except Exception as error:
            self.error("termination_status", error)
        for raw in self.api.listing(history=True):
            item = normalize_history(raw)
            if item.get("id") == pod_id and item.get("name") == self.state["pod_name"]:
                if not valid_history_timestamp(item.get("terminatedAt")):
                    raise Refused("History does not provide a valid termination timestamp")
                self.state["billing_history"] = {k: item.get(k) for k in ("id", "createdAt", "terminatedAt", "priceHr", "totalBilledPrice")}
                self.state["billing_history_timezone_explicit"] = datetime.fromisoformat(item["terminatedAt"].replace("Z", "+00:00")).tzinfo is not None
                self.persist()
                return True
        return False

    def cleanup(self):
        if not self.state.get("create_intent"):
            self.state["termination_confirmed"] = True
            self.persist()
            return
        # Export and termination get distinct reserves. Recovery can repeat only
        # cleanup, including after a dead owner exhausted the original cutoff.
        now = self.clock.now()
        cleanup_grace = self.plan["limits"]["cleanup_grace_seconds"]
        needs_export = self.state.get("workload_started") is True and not self.state.get("export_attempted", False)
        export_reserve = self.plan["limits"]["export_reserve_seconds"] if needs_export else 0
        end = now + cleanup_grace + export_reserve
        hard_stop = epoch(self.state["hard_deadline_utc"])
        if hard_stop > now:
            end = min(end, hard_stop)
        export_end = min(now + export_reserve, end - cleanup_grace, hard_stop)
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
                if not export_attempted and needs_export:
                    export_attempted = True
                    self.state["export_attempted"] = True
                    self.persist()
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
                    reserve = (self.plan["limits"]["export_reserve_seconds"]
                               + self.plan["limits"]["cleanup_grace_seconds"])
                    preflight_deadline = min(self.clock.now() + 120,
                                             epoch(self.approval["launch_before_utc"]),
                                             epoch(self.approval["hard_deadline_utc"]) - reserve)
                    self.api_deadline(preflight_deadline)
                    offer_attempt = 0
                    while self.clock.now() < preflight_deadline:
                        offer_attempt += 1
                        offers = self.api.offers()
                        if self.clock.now() >= preflight_deadline:
                            raise Refused("Read-only admission deadline exhausted")
                        if offers != []:
                            break  # Any nonempty/malformed response is verified once, never retried.
                        self.event("empty_offer_inventory", attempt=offer_attempt, offer_count=0)
                        self.clock.sleep(min(5, preflight_deadline - self.clock.now()))
                    else:
                        raise Refused("Exact offer remained unavailable within read-only admission budget")
                    price = verify_offer(self.plan, offers)
                    selected_offer = matching_offer(self.plan, offers)
                    selected_is_spot = selected_offer["isSpot"]
                    selected_is_variable = selected_offer["prices"]["isVariable"]
                    if self.api.listing():
                        raise Refused("Expected zero existing pods before this single-pod pilot")
                    verify_registered_key(self.plan, self.api.ssh_keys())
                    proof = verify_ssh_agent(self.plan, preflight_deadline, self.clock)
                    self.event("ssh_agent_readiness_verified", proof=proof)
                    # Revalidate after potentially slow read-only calls.
                    validate_approval(self.plan, self.plan_hash, self.approval, self.clock.now())
                    now = self.clock.now()
                    hard_stop = min(now + MAX_LIFETIME, epoch(self.approval["hard_deadline_utc"]))
                    reserve = (self.plan["limits"]["export_reserve_seconds"]
                               + self.plan["limits"]["cleanup_grace_seconds"])
                    work_deadline = hard_stop - reserve
                    if now >= work_deadline:
                        raise Refused("Insufficient time for creation plus export and cleanup reserves")
                    self.state.update(create_intent=True, creation_request_utc=utc(now), hard_deadline_utc=utc(hard_stop), quoted_hourly_usd=price)
                    self.state["work_deadline_utc"] = utc(work_deadline)
                    self.state["requested_auto_restart"] = False
                    self.state["selected_offer_is_spot"] = selected_is_spot
                    self.state["selected_offer_is_variable"] = selected_is_variable
                    self.state["selected_offer_pricing_basis"] = "onDemand"
                    self.state["creation_body_sha256"] = create_body_hash(self.plan, self.state["pod_name"])
                    self.persist()  # Durable intent BEFORE the one and only POST.
                    self.event("creation_request", pod_name=self.state["pod_name"], quoted_hourly_usd=price)
                    self.create_once(work_deadline)
                    self.api_deadline(work_deadline)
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
                    self.state["workload_started"] = True
                    self.persist()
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
        clock = Clock()
        proof = verify_ssh_agent(plan, clock.now() + SSH_AGENT_PROOF_SECONDS, clock)
        print(json.dumps({"status": "prepared_not_authorized", "plan_sha256": sha(args.plan), "api_calls": 0,
                          "provider_hard_cap_verified": False, "spend_usd": 0, "ssh_agent_readiness": proof}))
        return 0
    if args.approval is None or args.state_dir is None:
        raise Refused("Live modes require explicit approval and exclusive state directory")
    approval = read(args.approval)
    validate_approval(plan, sha(args.plan), approval, time.time(), recovering=args.mode == "recover")
    clock = Clock()
    # All validation preceding this point is offline. Never call this during prep.
    api = PrimeAPI(clock, offer=plan["offer"])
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
