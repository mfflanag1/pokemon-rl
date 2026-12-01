"""Offline lifecycle failures. Real Prime and SSH implementations are not used."""
import copy
import base64
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("f47_supervisor", ROOT / "scripts/prime-cpu-supervisor.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
REAL_API_CLASS = M.PrimeAPI
PUBLIC_KEY = "ssh-ed25519 " + base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"x" * 32).decode()


class FakeClock:
    def __init__(self):
        self.value = 1900000000.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


def offer():
    return {"provider": "nebius", "cloudId": "cpu-d3_16vcpu-64gb", "country": "FI",
            "dataCenter": "eu-north1", "gpuType": "CPU_NODE", "gpuCount": 1,
            "stockStatus": "Available", "isSpot": False, "images": ["ubuntu_22_cuda_12"],
            "prices": {"currency": "USD", "onDemand": .528, "isVariable": False},
            "disk": {"minCount": 40, "maxCount": 8192, "defaultCount": 100, "pricePerUnit": .0001, "defaultIncludedInPrice": False},
            "vcpu": {"minCount": 16, "maxCount": 16, "defaultCount": 16, "pricePerUnit": 0},
            "memory": {"minCount": 64, "maxCount": 64, "defaultCount": 64, "pricePerUnit": 0}}


class FakeAPI:
    def __init__(self, clock):
        self.clock = clock
        self.pod = None
        self.create_calls = 0
        self.delete_calls = []
        self.history = []
        self.network_down = False
        self.ambiguous_create = False
        self.never_created = False
        self.delete_failures = 0
        self.readiness = "running"
        self.current_offer = offer()
        self.api_deadlines = []
        self.registered_keys = [{"publicKey": PUBLIC_KEY + " registered-comment", "isPrimary": True, "isUserKey": True}]

    def ssh_keys(self):
        return self.registered_keys

    def set_deadline(self, value):
        self.api_deadlines.append(value)

    def offers(self):
        return [self.current_offer]

    def listing(self, history=False):
        if self.network_down:
            raise TimeoutError("FAKE_SECRET must never appear in journal")
        return self.history if history else ([] if self.pod is None else [self.pod])

    def create(self, body):
        self.create_calls += 1
        self.body = copy.deepcopy(body)
        if not self.never_created:
            self.pod = {"id": "owned-pod", "name": body["pod"]["name"], "status": self.readiness,
                        "teamId": None, "autoRestart": False, "attachedResources": [],
                        "priceHr": .538, "sshConnection": "root@192.0.2.1 -p 22", "createdAt": M.utc(self.clock.now())}
        if self.ambiguous_create:
            raise TimeoutError("FAKE_SECRET must never appear in journal")
        return copy.deepcopy(self.pod)

    def get(self, pod_id):
        if self.network_down:
            raise TimeoutError("FAKE_SECRET must never appear in journal")
        if self.pod is None or pod_id != self.pod["id"]:
            raise LookupError("404 is not proof of termination")
        return copy.deepcopy(self.pod)

    def terminate(self, pod_id):
        self.delete_calls.append(pod_id)
        if self.delete_failures:
            self.delete_failures -= 1
            raise TimeoutError("Transient delete")
        if self.network_down:
            raise TimeoutError("Network down")
        if self.pod:
            self.history.append({**self.pod, "terminatedAt": M.utc(self.clock.now()), "totalBilledPrice": .02})
        self.pod = None


class FakeTransport:
    def __init__(self, api, clock):
        self.api, self.clock = api, clock
        self.runs, self.exports = 0, 0
        self.fail_run = False
        self.fail_export = False
        self.network_down_after_run = False
        self.order = []

    def run(self, pod, state, authorization, deadline):
        self.runs += 1
        self.order.append("run")
        self.auth = M.read(authorization)
        self.clock.value += 10
        if self.network_down_after_run:
            self.api.network_down = True
        if self.fail_run:
            raise RuntimeError("Workload failure")

    def export(self, pod, state, deadline):
        self.exports += 1
        self.order.append("export")
        if self.api.delete_calls:
            raise AssertionError("Evidence must export before first delete")
        if self.fail_export:
            raise RuntimeError("Export failure")


class SupervisorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.clock = FakeClock()
        for name in ("payload.tar", "plan.json", "key"):
            (self.dir / name).write_text(name)
        (self.dir / "key.pub").write_text(PUBLIC_KEY + " local-comment\n")
        self.plan = {"schema": M.PLAN_SCHEMA, "purpose": M.PURPOSE,
                     "supervisor_sha256": M.sha(M.__file__),
                     "offer": {"provider": "nebius", "cloud_id": "cpu-d3_16vcpu-64gb", "country": "FI",
                               "data_center": "eu-north1", "gpu_type": "CPU_NODE", "gpu_count": 1,
                               "vcpus": 16, "memory_gb": 64, "disk_gb": 100, "image": "ubuntu_22_cuda_12",
                               "max_hourly_usd": .538},
                     "limits": {"lifetime_seconds": 7200, "workload_seconds": 600,
                                "export_reserve_seconds": 180, "cleanup_grace_seconds": 300, "max_total_usd": 3},
                     "payload": {"path": str(self.dir / "payload.tar"), "sha256": M.sha(self.dir / "payload.tar")},
                     "runner_plan": {"path": str(self.dir / "plan.json"), "sha256": M.sha(self.dir / "plan.json")},
                     "remote": {"bootstrap": "scripts/bootstrap-prime-cpu-probe.sh", "output": "artifacts/runs/probe"},
                     "ssh_key_path": str(self.dir / "key"), "persistent_disks": [], "team_id": None, "auto_restart": False}
        self.plan["ssh_public_key_path"] = str(self.dir / "key.pub")
        self.plan["ssh_public_key_sha256"] = M.sha(self.dir / "key.pub")
        self.plan["state_directory"] = str((self.dir / "state").resolve())
        self.approval = {"user_approved": True, "private_payload_upload_approved": True,
                         "acknowledge_no_provider_hard_cap": True, "purpose": M.PURPOSE,
                         "plan_sha256": "bound-plan", "max_total_usd": 3,
                         "user_instruction_reference": "Synthetic unit test only; not a real approval",
                         "approved_at_utc": M.utc(self.clock.now() - 1),
                         "launch_before_utc": M.utc(self.clock.now() + 100),
                         "hard_deadline_utc": M.utc(self.clock.now() + 9000)}
        self.api = FakeAPI(self.clock)
        self.transport = FakeTransport(self.api, self.clock)
        self.state = self.dir / "state"
        self.supervisor = M.Supervisor(self.plan, "bound-plan", self.approval, "bound-approval", self.state,
                                       self.api, self.transport, self.clock)
        self.api_guard = patch.object(M, "PrimeAPI", side_effect=AssertionError("Real API forbidden"))
        self.api_guard.start()
        self.addCleanup(self.api_guard.stop)
        self.process_guard = patch.object(M.subprocess, "Popen", side_effect=AssertionError("Real subprocess forbidden"))
        self.process_guard.start()
        self.addCleanup(self.process_guard.stop)

    def test_success_exports_then_confirms_history_and_personal_request(self):
        result = self.supervisor.run()
        self.assertEqual(result["status"], "finished_pending_evidence_verification")
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.api.delete_calls, ["owned-pod"])
        self.assertEqual(self.transport.order, ["run", "export"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(result["billing_history"]["totalBilledPrice"], .02)
        self.assertIsNone(self.api.body["team"])
        self.assertEqual(self.api.body["disks"], [])
        self.assertFalse(self.api.body["sharedWithTeam"])
        self.assertFalse(self.api.body["pod"]["autoRestart"])
        self.assertEqual(M.epoch(result["hard_deadline_utc"]) - M.epoch(result["creation_request_utc"]), 7200)
        self.assertEqual(self.transport.auth["plan_sha256"], self.plan["runner_plan"]["sha256"])

    def test_missing_approval_rejected_without_api(self):
        self.approval["user_approved"] = False
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertFalse(self.state.exists())

    def test_no_registered_public_key_refuses_before_creation(self):
        self.api.registered_keys = []
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)
        self.assertFalse(result["create_intent"])

    def test_registered_public_key_must_be_exact_personal_and_primary(self):
        for change in ({"isPrimary": False}, {"isUserKey": False}, {"publicKey": "ssh-ed25519 invalid"}):
            registered = [{**self.api.registered_keys[0], **change}]
            with self.subTest(change=change), self.assertRaises(M.Refused):
                M.verify_registered_key(self.plan, registered)

    def test_public_key_changed_or_symlink_refused(self):
        public = self.dir / "key.pub"
        public.write_text(PUBLIC_KEY + " changed-comment")
        with self.assertRaises(M.Refused):
            M.validate_plan(self.plan)
        public.unlink()
        other = self.dir / "other.pub"
        other.write_text(PUBLIC_KEY + " local-comment\n")
        public.symlink_to(other)
        with self.assertRaises(M.Refused):
            M.validate_plan(self.plan)

    def test_wrong_plan_or_upload_approval_or_excess_budget_rejected(self):
        for key, value in (("plan_sha256", "other"), ("private_payload_upload_approved", False),
                           ("max_total_usd", 4), ("acknowledge_no_provider_hard_cap", False)):
            approval = {**self.approval, key: value}
            with self.subTest(key=key), self.assertRaises(M.Refused):
                M.validate_approval(self.plan, "bound-plan", approval, self.clock.now())

    def test_expired_approval_rejected(self):
        self.clock.value += 101
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)

    def test_changed_payload_rejected(self):
        (self.dir / "payload.tar").write_text("changed")
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)

    def test_quote_increase_does_not_create(self):
        self.api.current_offer["prices"]["onDemand"] += .01
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertFalse(result["create_intent"])

    def test_existing_pod_prevents_creation_without_terminating_it(self):
        self.api.pod = {"id": "unrelated", "name": "other"}
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.api.delete_calls, [])
        self.assertEqual(result["status"], "failed_or_inconclusive")

    def test_workload_failure_still_exports_and_terminates(self):
        self.transport.fail_run = True
        result = self.supervisor.run()
        self.assertEqual(result["status"], "failed_or_inconclusive")
        self.assertTrue(result["export_succeeded"])
        self.assertTrue(result["termination_confirmed"])

    def test_export_failure_cannot_prevent_termination(self):
        self.transport.fail_export = True
        result = self.supervisor.run()
        self.assertFalse(result["export_succeeded"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(self.api.delete_calls, ["owned-pod"])

    def test_not_ready_reaches_absolute_deadline_and_cleanup(self):
        self.api.readiness = "provisioning"
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])
        self.assertLessEqual(self.clock.now(), M.epoch(result["hard_deadline_utc"]))

    def test_earlier_authorized_cutoff_is_honored(self):
        self.approval["hard_deadline_utc"] = M.utc(self.clock.now() + 600)
        self.api.readiness = "provisioning"
        result = self.supervisor.run()
        self.assertEqual(M.epoch(result["hard_deadline_utc"]) - M.epoch(result["creation_request_utc"]), 600)
        self.assertTrue(result["termination_confirmed"])

    def test_ambiguous_create_reconciles_one_pod_without_post_retry(self):
        self.api.ambiguous_create = True
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])
        self.assertNotIn("FAKE_SECRET", (self.state / "journal.jsonl").read_text())

    def test_ambiguous_create_not_found_is_not_claimed_terminated(self):
        self.api.ambiguous_create = self.api.never_created = True
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertFalse(result["termination_confirmed"])
        self.assertTrue(result["manual_cleanup_required"])

    def test_ambiguous_active_pod_binds_even_when_history_is_unavailable(self):
        self.api.ambiguous_create = True
        original = self.api.listing
        def listing(history=False):
            if history and not self.api.delete_calls:
                raise TimeoutError("History unavailable but active ownership known")
            return original(history=history)
        self.api.listing = listing
        result = self.supervisor.run()
        self.assertEqual(result["pod_id"], "owned-pod")
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.api.delete_calls, ["owned-pod"])
        self.assertTrue(result["termination_confirmed"])

    def test_delete_retry_and_eventual_confirmation(self):
        self.api.delete_failures = 2
        result = self.supervisor.run()
        self.assertEqual(self.api.delete_calls, ["owned-pod"] * 3)
        self.assertTrue(result["termination_confirmed"])

    def test_network_failure_visible_and_recovery_does_not_create_or_run(self):
        self.transport.network_down_after_run = True
        result = self.supervisor.run()
        self.assertFalse(result["termination_confirmed"])
        self.assertTrue(result["manual_cleanup_required"])
        self.api.network_down = False
        (self.dir / "payload.tar").unlink()  # Cleanup does not depend on payload still existing.
        self.clock.value += 10000  # Recovery still allowed after authorization expires.
        recovered = self.supervisor.run(recovering=True)
        self.assertTrue(recovered["termination_confirmed"])
        self.assertFalse(recovered["manual_cleanup_required"])
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 1)

    def test_exclusive_directory_forbids_accidental_second_launch(self):
        self.supervisor.run()
        with self.assertRaises(FileExistsError):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)

    def test_same_approval_cannot_launch_into_another_state_directory(self):
        self.supervisor.run()
        self.supervisor.directory = self.dir / "other-state"
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)

    def test_ownership_lock_prevents_concurrent_recovery(self):
        self.state.mkdir()
        with M.ownership(self.state, fresh=False):
            with self.assertRaises(M.Refused):
                with M.ownership(self.state, fresh=False):
                    self.fail("Second owner acquired lock")

    def test_recovery_requires_original_plan_and_approval(self):
        self.transport.network_down_after_run = True
        self.supervisor.run()
        self.supervisor.approval_hash = "changed"
        with self.assertRaises(M.Refused):
            self.supervisor.run(recovering=True)
        self.assertEqual(self.api.create_calls, 1)

    def test_unverified_auto_restart_or_actual_price_aborts(self):
        original = self.api.create
        def create(body):
            original(body)
            self.api.pod["autoRestart"] = None
            return self.api.pod
        self.api.create = create
        result = self.supervisor.run()
        self.assertFalse(result["workload_passed"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(self.transport.runs, 0)

    def test_offline_check_never_instantiates_api(self):
        path = self.dir / "supervisor-plan.json"
        M.save(path, self.plan)
        self.assertEqual(M.main(["check", "--plan", str(path)]), 0)

    def test_live_cli_without_approval_cannot_instantiate_api(self):
        path = self.dir / "supervisor-plan.json"
        M.save(path, self.plan)
        with self.assertRaises(M.Refused):
            M.main(["launch", "--plan", str(path), "--state-dir", str(self.state)])

    def test_ssh_endpoint_rejects_shell_injection_and_multiple_hosts(self):
        for bad in ("root@host;touch /tmp/x", "root@host -oProxyCommand=evil", "-evil@host", "root@host -p 65536", ["root@a", "root@b"]):
            with self.subTest(bad=bad), self.assertRaises(M.Refused):
                M.connection(bad)
        self.assertEqual(M.connection("root@192.0.2.1 -p 2200"), ("root@192.0.2.1", "2200"))

    def test_ssh_ignores_user_config_and_pins_after_first_connection(self):
        self.state.mkdir()
        transport = M.SSHTransport(self.plan, self.state, self.clock)
        argv, _ = transport.args({"sshConnection": "root@192.0.2.1"})
        self.assertIn("/dev/null", argv)
        self.assertIn("ForwardAgent=no", argv)
        self.assertIn("IdentityAgent=none", argv)
        self.assertIn("ClearAllForwardings=yes", argv)
        self.assertIn("StrictHostKeyChecking=accept-new", argv)
        (self.state / "known_hosts").write_text("fake pin")
        argv, _ = transport.args({"sshConnection": "root@192.0.2.1"}, scp=True)
        self.assertIn("StrictHostKeyChecking=yes", argv)

    def test_api_deadline_exhaustion_makes_no_http_call(self):
        api = object.__new__(REAL_API_CLASS)
        api.clock = self.clock
        api.deadline = 0.1
        class NeverClient:
            def request(self, *_args, **_kwargs):
                raise AssertionError("HTTP call forbidden")
        api.client = NeverClient()
        with self.assertRaises(TimeoutError):
            api.request("DELETE", "/pods/fake")

    def test_http_adapter_has_single_request_no_retry_and_cleans_timer(self):
        api = object.__new__(REAL_API_CLASS)
        api.deadline = None
        class FakeClient:
            def __init__(self):
                self.calls = 0
            def request(self, *_args, **_kwargs):
                self.calls += 1
                raise TimeoutError("Ambiguous POST")
        api.client = FakeClient()
        with self.assertRaises(TimeoutError):
            api.request("POST", "/pods", json={"synthetic_test": True})
        self.assertEqual(api.client.calls, 1)
        self.assertEqual(M.signal.getitimer(M.signal.ITIMER_REAL)[0], 0)

    def test_network_confirmation_failure_still_attempts_delete(self):
        self.transport.network_down_after_run = True
        result = self.supervisor.run()
        self.assertTrue(self.api.delete_calls)
        self.assertFalse(result["termination_confirmed"])
        self.assertEqual(self.api.api_deadlines[-1], M.epoch(result["cleanup_deadline_utc"]))

    def test_history_pagination_cannot_starve_delete_reserve(self):
        original = self.api.listing
        def listing(history=False):
            if history and not self.api.delete_calls:
                self.clock.value = self.api.api_deadlines[-1]
                raise TimeoutError("Consumed confirmation subdeadline")
            return original(history=history)
        self.api.listing = listing
        result = self.supervisor.run()
        self.assertEqual(self.api.delete_calls, ["owned-pod"])
        self.assertTrue(result["termination_confirmed"])
        self.assertLess(self.clock.now(), M.epoch(result["cleanup_deadline_utc"]))


if __name__ == "__main__":
    unittest.main()
