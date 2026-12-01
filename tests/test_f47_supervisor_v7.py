"""Offline v7: retain 90 v6 checks; replay disk metadata and redact diagnostics."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

M = load("f47_supervisor_v7", ROOT / "scripts/prime-cpu-supervisor-v7.py")
V6 = load("f47_retained_v6_tests_for_v7", ROOT / "tests/test_f47_supervisor_v6.py")
V6.M = M
V6.V5.M = M
V6.V5.REAL_API_CLASS = M.PrimeAPI
V6.V5.V4.M = M
V6.V5.V4.V3.M = M
V6.V5.V4.V3.legacy.M = M
V6.V5.V4.V3.legacy.REAL_API_CLASS = M.PrimeAPI
V6.V5.V4.V3.contract.M = M
OLD = load("f47_preserved_v6_failure_replay", ROOT / "scripts/prime-cpu-supervisor-v6.py")
DIAGNOSTIC = json.loads((ROOT / "artifacts/reviews/f47-prime-cpu-launch-records-v5/v6-runtime-diagnostic-01.json").read_text())

class LifecycleV7Test(V6.LifecycleV6Test):
    pass
class AdapterContractV7Test(V6.AdapterContractV6Test):
    pass
class SavedRequestContractV7Test(V6.SavedRequestContractV6Test):
    pass
class FranceAlternativeV7Test(V6.FranceAlternativeV6Test):
    pass
class EmptyInventoryBudgetV7Test(V6.EmptyInventoryBudgetTest):
    pass

class ResourceMetadataTest(unittest.TestCase):
    def setUp(self):
        V6.V5.FranceAlternativeTest.setUp(self)
        self.state.mkdir()
        (self.state / "journal.jsonl").touch()
        self.pod = copy.deepcopy(DIAGNOSTIC["pod"])
        self.supervisor.state = {"pod_id": self.pod["id"], "pod_name": self.pod["name"],
                                 "requested_auto_restart": False,
                                 "selected_offer_is_spot": None, "selected_offer_pricing_basis": "onDemand",
                                 "creation_body_sha256": M.create_body_hash(self.plan, self.pod["name"])}

    def records(self):
        return [json.loads(line) for line in (self.state / "journal.jsonl").read_text().splitlines()]

    def test_saved_failure_reproduces_in_v6_and_metadata_is_accepted_in_v7(self):
        old = object.__new__(OLD.Supervisor)
        with self.assertRaisesRegex(OLD.Refused, "Unexpected boot disk fields"):
            old.safe_boot_disk(copy.deepcopy(self.pod))
        self.assertEqual(self.supervisor.safe_pod(self.pod), self.pod)
        self.assertEqual(self.supervisor.state["root_boot_disk_id"], self.pod["attachedResources"][0]["id"])
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)

    def test_optional_resource_path_absent_null_and_alternate_device_strings(self):
        for value in (None, "/dev/vda", "/dev/sda", "/dev/nvme0n1"):
            pod = copy.deepcopy(self.pod)
            pod["attachedResources"][0]["resourcePath"] = value
            with self.subTest(value=value):
                self.assertEqual(self.supervisor.safe_pod(pod), pod)
        pod = copy.deepcopy(self.pod)
        del pod["attachedResources"][0]["resourcePath"]
        self.assertEqual(self.supervisor.safe_pod(pod), pod)

    def test_malformed_optional_path_types_refused(self):
        for value in (False, True, 0, 100, [], {}, ["/dev/vda"]):
            pod = copy.deepcopy(self.pod)
            pod["attachedResources"][0]["resourcePath"] = value
            with self.subTest(value=value), self.assertRaisesRegex(M.Refused, "Unexpected boot disk resource path"):
                self.supervisor.safe_pod(pod)

    def test_extra_unknown_field_remains_refused_without_logging_its_name(self):
        pod = copy.deepcopy(self.pod)
        pod["attachedResources"][0]["FAKE_SECRET_KEY"] = "FAKE_SECRET_VALUE"
        with self.assertRaisesRegex(M.Refused, "Unexpected boot disk fields"):
            self.supervisor.safe_pod(pod)
        error = self.records()[-1]
        self.assertEqual(error["local_refusal_reason"], "Unexpected boot disk fields")
        self.assertEqual(error["resource_metadata"]["attached_resources"][0]["unknown_field_count"], 1)
        self.assertNotIn("FAKE_SECRET", json.dumps(error))

    def test_all_seven_safety_fields_remain_required(self):
        for field in ("id", "resourceType", "size", "status", "mountPath", "isDetachable", "isShared"):
            pod = copy.deepcopy(self.pod)
            del pod["attachedResources"][0][field]
            with self.subTest(field=field), self.assertRaisesRegex(M.Refused, "Unexpected boot disk fields"):
                self.supervisor.safe_pod(pod)
            self.assertEqual(self.records()[-1]["resource_metadata"]["attached_resources"][0]["missing_required_fields"], [field])

    def test_optional_path_does_not_relax_required_field_values(self):
        for field, value in (("size", 200), ("size", "100"), ("mountPath", "/other"),
                             ("status", "UNATTACHED"), ("isDetachable", True), ("isShared", True),
                             ("isShared", None), ("resourceType", "OTHER"), ("id", "/bad-id")):
            pod = copy.deepcopy(self.pod)
            pod["attachedResources"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(M.Refused):
                self.supervisor.safe_pod(pod)

    def test_disk_identity_stays_bound_across_optional_metadata_changes(self):
        self.supervisor.safe_pod(self.pod)
        pod = copy.deepcopy(self.pod)
        pod["attachedResources"][0].update(id="replacement-disk", resourcePath="/dev/sda")
        with self.assertRaisesRegex(M.Refused, "Instance boot disk identity changed"):
            self.supervisor.safe_pod(pod)

    def test_exact_failing_call_preserves_safe_context_and_excludes_sensitive_fields(self):
        pod = copy.deepcopy(self.pod)
        secret = "FAKE_SECRET_IP_SSH_ACCOUNT"
        for field in ("ip", "sshConnection", "userId", "walletId", "credentials", "response", "authorization"):
            pod[field] = secret
        pod["resources"]["secret"] = secret
        pod["attachedResources"][0]["size"] = 200
        with self.assertRaises(M.Refused):
            self.supervisor.safe_pod(pod)
        error = self.records()[-1]
        self.assertEqual(error["phase"], "resource_contract")
        self.assertEqual(error["local_refusal_reason"], "Unexpected or independently persistent boot disk")
        metadata = error["resource_metadata"]
        self.assertEqual(metadata["resources"], {"vcpus": 8, "memory": 32, "disk": 100, "shared_disk": None})
        self.assertEqual(metadata["attached_resources"][0]["size"], 200)
        self.assertEqual(metadata["attached_resources"][0]["resourcePath"], "/dev/vda")
        raw = json.dumps(error)
        self.assertNotIn(secret, raw)
        for field in ("sshConnection", "userId", "walletId", "credentials", "authorization"):
            self.assertNotIn(field, raw)
        self.assertNotIn(pod["id"], raw)
        self.assertNotIn(pod["name"], raw)
        self.assertNotIn(pod["attachedResources"][0]["id"], raw)

    def test_freeform_resource_path_never_executes_or_enters_diagnostics(self):
        pod = copy.deepcopy(self.pod)
        text = "FAKE_SECRET_PATH\n../../$(whoami)" + "x" * 10000
        pod["attachedResources"][0]["resourcePath"] = text
        self.assertEqual(self.supervisor.safe_pod(pod), pod)
        pod["attachedResources"][0]["size"] = 200
        with self.assertRaises(M.Refused):
            self.supervisor.safe_pod(pod)
        error = self.records()[-1]
        self.assertEqual(error["resource_metadata"]["attached_resources"][0]["resourcePath"], "<redacted>")
        self.assertNotIn("FAKE_SECRET", json.dumps(error))
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)

    def test_api_and_unrecognized_local_errors_never_copy_raw_messages(self):
        class ProviderFailure(Exception):
            status_code = 503
            response = {"secret": "FAKE_SECRET_RESPONSE"}
        self.supervisor.error("test", ProviderFailure("FAKE_SECRET_PROVIDER"), pod=self.pod)
        provider = self.records()[-1]
        self.assertEqual(provider["http_status"], 503)
        self.assertNotIn("local_refusal_reason", provider)
        self.assertNotIn("resource_metadata", provider)
        self.supervisor.error("test", M.Refused("FAKE_SECRET_LOCAL"))
        local = self.records()[-1]
        self.assertEqual(local["local_refusal_reason"], "redacted_local_refusal")
        self.assertNotIn("FAKE_SECRET", json.dumps(self.records()))

    def test_huge_numeric_metadata_preserves_original_refusal_in_failure_journal(self):
        pod = copy.deepcopy(self.pod)
        pod["resources"]["vcpus"] = 10 ** 1000
        with self.assertRaisesRegex(M.Refused, "Pod resource dimension mismatch for vcpus"):
            self.supervisor.safe_pod(pod)
        error = self.records()[-1]
        self.assertEqual(error["local_refusal_reason"], "Pod resource dimension mismatch for vcpus")
        self.assertEqual(error["resource_metadata"]["resources"]["vcpus"], "<redacted>")
        self.assertLess(len(json.dumps(error)), 2048)

    def test_resource_diagnostics_bound_collection_size_and_redact_wrong_typed_values(self):
        pod = copy.deepcopy(self.pod)
        pod["providerType"] = "FAKE_SECRET_PROVIDER"
        pod["resources"]["memory"] = "FAKE_SECRET_MEMORY"
        pod["resources"]["disk"] = float("inf")
        pod["resources"]["vcpus"] = 10 ** 1000
        pod["attachedResources"] = [copy.deepcopy(pod["attachedResources"][0]) for _ in range(100)]
        metadata = M.safe_resource_metadata(pod)
        self.assertEqual(metadata["attached_resource_count"], 100)
        self.assertEqual(len(metadata["attached_resources"]), 2)
        self.assertEqual(metadata["providerType"], "<redacted>")
        self.assertEqual(metadata["resources"]["memory"], "<redacted>")
        self.assertEqual(metadata["resources"]["disk"], "<redacted>")
        self.assertEqual(metadata["resources"]["vcpus"], "<redacted>")
        self.assertNotIn("FAKE_SECRET", json.dumps(metadata, allow_nan=False))

if __name__ == "__main__":
    unittest.main()
