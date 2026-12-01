"""Offline regression of real F47 provider shapes and ambiguous creation.

All lifecycle cases use synthetic API and transport adapters. Captured response
fields are replayed as data; tests cannot create resources or invoke SSH.
"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load("f47_supervisor_v3", ROOT / "scripts/prime-cpu-supervisor-v3.py")
legacy = load("f47_preserved_lifecycle_for_v3", ROOT / "tests/test_f47_supervisor.py")
legacy.M = M
legacy.REAL_API_CLASS = M.PrimeAPI
OBSERVATION = json.loads((ROOT / "artifacts/reviews/f47-prime-cpu-repair-v3/provider-contract-observation.json").read_text())


class LifecycleV3Test(legacy.SupervisorTest):
    def setUp(self):
        super().setUp()
        self.plan["auto_restart_readback_policy"] = "explicit-uncertainty-approval"
        self.approval["acknowledge_unverified_auto_restart"] = True
        original = self.api.create
        def captured_shape_create(body):
            try:
                return original(body)
            finally:
                if self.api.pod:
                    self.api.pod["attachedResources"] = copy.deepcopy(OBSERVATION["pod"]["attachedResources"])
                    self.api.pod["resources"] = copy.deepcopy(OBSERVATION["pod"]["resources"])
                    for field in ("providerType", "environmentType", "gpuName", "gpuCount", "socket", "isSpot", "clusterId", "customTemplateId"):
                        self.api.pod[field] = copy.deepcopy(OBSERVATION["pod"][field])
        self.api.create = captured_shape_create

    def test_success_exports_then_confirms_history_and_personal_request(self):
        result = self.supervisor.run()
        self.assertEqual(result["status"], "finished_pending_evidence_verification")
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.api.delete_calls, ["owned-pod"])
        self.assertEqual(self.transport.order, ["run", "export"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(result["billing_history"]["totalBilledPrice"], .02)
        self.assertFalse(self.api.body["shared_with_team"])
        self.assertEqual(self.api.body["team_member_ids"], [])
        self.assertEqual(self.api.body["pod"]["envVars"], [])
        self.assertFalse(self.api.body["pod"]["autoRestart"])
        self.assertEqual(self.api.body["disks"], [])
        self.assertIsNone(self.api.body["team"])
        self.assertEqual(M.epoch(result["hard_deadline_utc"]) - M.epoch(result["creation_request_utc"]), 7200)

    def test_ambiguous_create_reconciles_one_pod_without_post_retry(self):
        self.api.ambiguous_create = True
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 1)
        self.assertTrue(result["termination_confirmed"])
        self.assertNotIn("FAKE_SECRET", (self.state / "journal.jsonl").read_text())

    def test_unverified_auto_restart_or_actual_price_aborts(self):
        del self.approval["acknowledge_unverified_auto_restart"]
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)

    def change_pod(self, change):
        original = self.api.create
        def create(body):
            original(body)
            change(self.api.pod)
            return copy.deepcopy(self.api.pod)
        self.api.create = create

    def test_captured_null_restart_requires_explicit_approval_and_stays_unknown(self):
        self.change_pod(lambda pod: pod.update(autoRestart=None))
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertEqual(result["auto_restart_readback"], "unknown")
        self.assertFalse(self.api.body["pod"]["autoRestart"])

    def test_actual_enabled_restart_is_never_waived(self):
        self.change_pod(lambda pod: pod.update(autoRestart=True))
        result = self.supervisor.run()
        self.assertFalse(result["workload_passed"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(self.transport.runs, 0)

    def test_missing_restart_is_not_known_nullable_field(self):
        self.change_pod(lambda pod: pod.pop("autoRestart"))
        result = self.supervisor.run()
        self.assertFalse(result["workload_passed"])
        self.assertEqual(self.transport.runs, 0)

    def test_boot_disk_is_accepted_but_extra_or_persistent_disk_refused(self):
        self.change_pod(lambda pod: pod["attachedResources"].append(copy.deepcopy(pod["attachedResources"][0])))
        result = self.supervisor.run()
        self.assertFalse(result["workload_passed"])
        self.assertTrue(result["termination_confirmed"])

    def test_shared_boot_disk_refused(self):
        self.change_pod(lambda pod: pod["attachedResources"][0].update(isShared=True))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_detachable_boot_disk_refused(self):
        self.change_pod(lambda pod: pod["attachedResources"][0].update(isDetachable=True))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_boot_disk_wrong_size_refused(self):
        self.change_pod(lambda pod: pod["attachedResources"][0].update(size=200))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_active_pod_missing_disk_refused(self):
        self.change_pod(lambda pod: pod.update(attachedResources=[]))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_unknown_disk_fields_refused(self):
        self.change_pod(lambda pod: pod["attachedResources"][0].update(unrecognizedMount="/extra"))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_wrong_provider_refused_before_upload(self):
        self.change_pod(lambda pod: pod.update(providerType="different-provider"))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_wrong_cpu_count_refused_before_upload(self):
        self.change_pod(lambda pod: pod["resources"].update(vcpus=8))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_wrong_memory_refused_before_upload(self):
        self.change_pod(lambda pod: pod["resources"].update(memory=32))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_ready_pod_missing_hardware_refused(self):
        self.change_pod(lambda pod: pod.pop("resources"))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_wrong_image_refused_before_upload(self):
        self.change_pod(lambda pod: pod.update(environmentType="different-image"))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_spot_true_refused_despite_nonspot_offer(self):
        self.change_pod(lambda pod: pod.update(isSpot=True))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_ready_cpu_node_reports_zero_physical_gpus(self):
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertEqual(self.api.body["pod"]["gpuCount"], 1)
        self.assertEqual(self.api.history[0]["gpuCount"], 0)

    def test_wrong_resource_disk_dimension_refused(self):
        self.change_pod(lambda pod: pod["resources"].update(disk=200))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)

    def test_delayed_create_timeout_uses_same_instance_with_original_cutoff(self):
        original = self.api.create
        def delayed_create(body):
            original(body)
            self.clock.sleep(45)
            raise TimeoutError("FAKE_SECRET")
        self.api.create = delayed_create
        self.approval["hard_deadline_utc"] = M.utc(self.clock.now() + 900)
        cutoff = M.epoch(self.approval["hard_deadline_utc"])
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 1)
        self.assertEqual(M.epoch(result["hard_deadline_utc"]), cutoff)
        self.assertLessEqual(M.epoch(self.transport.auth["deadline_utc"]), cutoff - 480)

    def test_terminated_history_blocks_stale_running_readback_after_timeout(self):
        original = self.api.create
        def create(body):
            original(body)
            self.api.history = [{"id": self.api.pod["id"], "name": self.api.pod["name"],
                                 "terminated_at": M.utc(self.clock.now()), "total_billed_price": 0.0}]
            raise TimeoutError("FAKE_SECRET")
        self.api.create = create
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_missing_nonspot_offer_flag_refused_before_create(self):
        del self.api.current_offer["isSpot"]
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)

    def test_visibility_delay_reconciles_without_second_post(self):
        self.api.ambiguous_create = True
        original = self.api.listing
        count = 0
        def delayed_listing(history=False):
            nonlocal count
            if self.api.create_calls and not history and not self.api.delete_calls:
                count += 1
                if count < 3:
                    return []
            return original(history=history)
        self.api.listing = delayed_listing
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 1)
        self.assertTrue(result["termination_confirmed"])

    def test_two_matching_instances_never_choose_one_to_run_or_delete(self):
        self.api.ambiguous_create = True
        original = self.api.listing
        def ambiguous_listing(history=False):
            rows = original(history=history)
            if not history and rows:
                return rows + [{**rows[0], "id": "other-id"}]
            return rows
        self.api.listing = ambiguous_listing
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertEqual(self.api.delete_calls, [])
        self.assertTrue(result["manual_cleanup_required"])
        self.assertEqual(self.api.create_calls, 1)

    def test_validation_failure_does_not_continue_even_if_instance_is_visible(self):
        class ValidationFailure(Exception):
            status_code = 422
        original = self.api.create
        def rejected_create(body):
            original(body)
            raise ValidationFailure("FAKE_SECRET")
        self.api.create = rejected_create
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertEqual(self.api.create_calls, 1)
        self.assertTrue(result["termination_confirmed"])

    def test_no_work_after_cutoff_even_if_create_returns_a_pod(self):
        cutoff = self.clock.now() + 600
        self.approval["hard_deadline_utc"] = M.utc(cutoff)
        original = self.api.create
        def too_late(body):
            value = original(body)
            self.clock.value = cutoff
            return value
        self.api.create = too_late
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_insufficient_reserves_refuse_before_creation(self):
        self.approval["hard_deadline_utc"] = M.utc(self.clock.now() + 400)
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertFalse(result["create_intent"])

    def test_history_truthy_garbage_is_not_termination_proof(self):
        original = self.api.terminate
        def terminate(pod_id):
            original(pod_id)
            self.api.history = [{"id": "owned-pod", "name": self.supervisor.state["pod_name"],
                                 "terminated_at": "not-a-timestamp", "total_billed_price": 0.0}]
        self.api.terminate = terminate
        result = self.supervisor.run()
        self.assertFalse(result["termination_confirmed"])
        self.assertTrue(result["manual_cleanup_required"])
        self.assertTrue(self.api.delete_calls)

    def test_disk_identity_cannot_change_between_readiness_polls(self):
        self.api.readiness = "provisioning"
        original = self.api.get
        polls = 0
        def changing_pod(pod_id):
            nonlocal polls
            result = original(pod_id)
            polls += 1
            if polls > 1:
                result["status"] = "running"
                result["attachedResources"][0]["id"] = "replacement-disk"
            return result
        self.api.get = changing_pod
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_snake_case_history_confirms_and_preserves_zero_bill(self):
        original = self.api.terminate
        def terminate(pod_id):
            original(pod_id)
            self.api.history = [{"id": "owned-pod", "name": self.supervisor.state["pod_name"],
                                 "created_at": M.utc(self.clock.now() - 20),
                                 "terminated_at": M.utc(self.clock.now()),
                                 "price_hr": .538, "total_billed_price": 0.0}]
        self.api.terminate = terminate
        result = self.supervisor.run()
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(result["billing_history"]["totalBilledPrice"], 0.0)


class AdapterContractTest(unittest.TestCase):
    def test_history_aliases_conflict_is_rejected(self):
        for record in ({"terminatedAt": "2026-11-10T01:00:00", "terminated_at": "2026-11-10T02:00:00"},
                       {"terminatedAt": None, "terminated_at": "2026-11-10T02:00:00"},
                       {"totalBilledPrice": 1, "total_billed_price": 0}):
            with self.subTest(record=record), self.assertRaises(M.Refused):
                M.normalize_history(record)

    def test_saved_actual_history_normalizes_losslessly_for_billing(self):
        path = ROOT / "artifacts/reviews/f47-prime-cpu-launch-records-v1/independent-termination-and-billing.json"
        record = json.loads(path.read_text())["history_matches"][0]
        normalized = M.normalize_history(record)
        self.assertEqual(normalized["id"], record["id"])
        self.assertEqual(normalized["terminatedAt"], record["terminated_at"])
        self.assertEqual(normalized["totalBilledPrice"], 0.0)

    def test_create_allowance_is_bounded_without_retry_and_get_stays_short(self):
        api = object.__new__(M.PrimeAPI)
        api.clock = legacy.FakeClock()
        class Client:
            def __init__(self): self.calls = []
            def request(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return {}
        api.client = Client()
        api.deadline = api.clock.now() + 500
        api.request("POST", "/pods", json={})
        api.request("GET", "/pods/test")
        api.deadline = api.clock.now() + 7
        api.request("POST", "/pods", json={})
        self.assertEqual([x[1]["timeout"] for x in api.client.calls], [120, 20, 7])
        self.assertEqual(M.signal.getitimer(M.signal.ITIMER_REAL)[0], 0)

    def test_error_diagnostics_keep_status_but_never_message_response_or_input(self):
        class Failure(Exception):
            status_code = 503
            response = "FAKE_SECRET_RESPONSE"
        with tempfile.TemporaryDirectory() as directory:
            supervisor = object.__new__(M.Supervisor)
            supervisor.directory = Path(directory)
            supervisor.clock = legacy.FakeClock()
            supervisor.error("cleanup", Failure("FAKE_SECRET_MESSAGE"))
            raw = (Path(directory) / "journal.jsonl").read_text()
        self.assertNotIn("FAKE_SECRET", raw)
        self.assertEqual(json.loads(raw)["http_status"], 503)


contract = load("f47_saved_request_contract_for_v3", ROOT / "tests/test_f47_api_contract.py")
contract.M = M


class SavedRequestContractV3Test(contract.RequestContractTest):
    pass


if __name__ == "__main__":
    unittest.main()
