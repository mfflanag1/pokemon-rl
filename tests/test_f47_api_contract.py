"""Offline saved-OpenAPI contract checks plus all 32 F47 lifecycle scenarios.

The original test source and v1 supervisor remain unmodified. The one lifecycle
assertion naming the old sharing field is updated here for the corrected schema.
No API client is instantiated; all lifecycle calls use the original fake adapter.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "artifacts/reviews/f47-prime-cpu-launch-records-v1/prime-openapi.json"
SCHEMA_SHA256 = "2eacf947b8c2be5981e5c46e45c95068fc6c21ed6f4f66b1240f37738e9b0a53"
CREATE_SCHEMA = "Body_create_pod_api_v1_pods__post"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load("f47_supervisor_v2", ROOT / "scripts/prime-cpu-supervisor-v2.py")
V1 = load("f47_supervisor_preserved_v1", ROOT / "scripts/prime-cpu-supervisor.py")
legacy = load("f47_preserved_lifecycle_tests_for_v2", ROOT / "tests/test_f47_supervisor.py")
legacy.M = M
legacy.REAL_API_CLASS = M.PrimeAPI


class LifecycleV2Test(legacy.SupervisorTest):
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
        self.assertFalse(self.api.body["shared_with_team"])
        self.assertEqual(self.api.body["team_member_ids"], [])
        self.assertEqual(self.api.body["pod"]["envVars"], [])
        self.assertFalse(self.api.body["pod"]["autoRestart"])
        self.assertEqual(M.epoch(result["hard_deadline_utc"]) - M.epoch(result["creation_request_utc"]), 7200)
        self.assertEqual(self.transport.auth["plan_sha256"], self.plan["runner_plan"]["sha256"])


class RequestContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = SCHEMA_PATH.read_bytes()
        if hashlib.sha256(data).hexdigest() != SCHEMA_SHA256:
            raise AssertionError("Saved official OpenAPI changed")
        cls.document = json.loads(data)
        cls.validator = Draft202012Validator({
            "$ref": "#/components/schemas/" + CREATE_SCHEMA,
            "components": cls.document["components"],
        })
        cls.plan = {"offer": {"cloud_id": "cpu-d3_16vcpu-64gb", "image": "ubuntu_22_cuda_12",
                              "data_center": "eu-north1", "country": "FI"}}

    def test_preserved_v1_has_exactly_envvars_schema_failure(self):
        errors = list(self.validator.iter_errors(V1.create_body(self.plan, "f47-offline-contract")))
        self.assertEqual(len(errors), 1)
        self.assertEqual(list(errors[0].absolute_path), ["pod", "envVars"])
        self.assertEqual(errors[0].validator, "anyOf")

    def test_v2_passes_official_schema_and_emits_only_declared_top_level_fields(self):
        body = M.create_body(self.plan, "f47-offline-contract")
        self.assertEqual(list(self.validator.iter_errors(body)), [])
        declared = set(self.document["components"]["schemas"][CREATE_SCHEMA]["properties"])
        self.assertEqual(set(body), declared)
        self.assertNotIn("sharedWithTeam", body)
        self.assertNotIn("teamMemberIds", body)
        self.assertFalse(body["shared_with_team"])
        self.assertEqual(body["team_member_ids"], [])
        self.assertEqual(body["pod"]["envVars"], [])

    def test_request_repair_changes_only_three_verified_serialization_fields(self):
        expected = copy.deepcopy(V1.create_body(self.plan, "f47-offline-contract"))
        expected["pod"]["envVars"] = []
        expected["shared_with_team"] = expected.pop("sharedWithTeam")
        expected["team_member_ids"] = expected.pop("teamMemberIds")
        self.assertEqual(M.create_body(self.plan, "f47-offline-contract"), expected)

    def test_sanitized_validation_journal_keeps_only_known_loc_and_type(self):
        class SyntheticValidationError(Exception):
            pass
        error = SyntheticValidationError("FAKE_SECRET_RAW_MESSAGE")
        error.errors = [{"loc": ["body", "pod", "envVars"], "type": "list_type",
                         "msg": "FAKE_SECRET_MESSAGE", "input": {"FAKE_SECRET_INPUT": "secret"},
                         "ctx": {"FAKE_SECRET_CONTEXT": "secret"}}]
        with tempfile.TemporaryDirectory() as name:
            supervisor = object.__new__(M.Supervisor)
            supervisor.directory = Path(name)
            supervisor.clock = legacy.FakeClock()
            supervisor.error("launch_or_workload", error)
            raw = (Path(name) / "journal.jsonl").read_text()
            record = json.loads(raw)
        self.assertNotIn("FAKE_SECRET", raw)
        self.assertEqual(set(record), {"at_utc", "event", "phase", "error_type", "validation_errors"})
        self.assertEqual(record["validation_errors"], [{"loc": ["body", "pod", "envVars"], "type": "list_type"}])

    def test_unknown_validation_location_type_and_excess_details_are_bounded(self):
        error = ValueError("FAKE_SECRET")
        error.errors = [{"loc": ["body", "pod", "FAKE_SECRET_FIELD", 2, True, -1, 10000] * 4,
                         "type": "FAKE_SECRET_TYPE"}] * 100
        sanitized = M.validation_locations(error)
        self.assertEqual(len(sanitized), 16)
        self.assertTrue(all(len(item["loc"]) == 16 for item in sanitized))
        self.assertNotIn("FAKE_SECRET", json.dumps(sanitized))
        self.assertEqual(sanitized[0]["loc"][:7], ["body", "pod", "[redacted]", 2, "[redacted]", "[redacted]", "[redacted]"])
        self.assertEqual(sanitized[0]["type"], "unrecognized_validation_type")

    def test_nonvalidation_or_malformed_details_do_not_persist_raw_values(self):
        for details in (None, "FAKE_SECRET", {}, ["FAKE_SECRET", {"loc": "FAKE_SECRET"}, {}]):
            with self.subTest(kind=type(details).__name__):
                error = RuntimeError("FAKE_SECRET")
                error.errors = details
                self.assertEqual(M.validation_locations(error), [])


if __name__ == "__main__":
    unittest.main()
