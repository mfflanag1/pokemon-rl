"""Offline v5 qualification: retain all 73 v4 checks, plus exact FR alternative.

Captured availability is replayed only as data. Runtime responses below are
synthetic; this suite does not claim the FR hardware was provisioned or observed.
"""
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


M = load("f47_supervisor_v5", ROOT / "scripts/prime-cpu-supervisor-v5.py")
V4 = load("f47_retained_v4_tests_for_v5", ROOT / "tests/test_f47_supervisor_v4.py")
V4.M = M
V4.V3.M = M
V4.V3.legacy.M = M
V4.V3.legacy.REAL_API_CLASS = M.PrimeAPI
V4.V3.contract.M = M
REAL_API_CLASS = M.PrimeAPI
CAPTURE = json.loads((ROOT / "artifacts/reviews/f47-prime-cpu-availability-v1/candidate-query.json").read_text())
FR_ROWS = [row for query in CAPTURE["queries"] if query["route"] == "/availability/gpus"
           and query["params"].get("cloud_id") == "cpu-d3_8vcpu-32gb"
           for row in query["items"]]
assert len(FR_ROWS) == 1
FR_OFFER = FR_ROWS[0]


class LifecycleV5Test(V4.LifecycleV4Test):
    pass


class AdapterContractV5Test(V4.AdapterContractV4Test):
    pass


class SavedRequestContractV5Test(V4.SavedRequestContractV4Test):
    def setUp(self):
        super().setUp()
        # Older request-only fixtures omitted values then hardcoded by v4.
        # Supply the same original values; all inherited assertions are intact.
        self.plan["offer"].update(gpu_count=1, disk_gb=100, vcpus=16, memory_gb=64)


class FranceAlternativeTest(unittest.TestCase):
    def setUp(self):
        V4.V3.legacy.SupervisorTest.setUp(self)
        self.plan["auto_restart_readback_policy"] = "explicit-uncertainty-approval"
        self.approval["acknowledge_unverified_auto_restart"] = True
        self.original_plan = copy.deepcopy(self.plan)
        self.plan["offer"].update(cloud_id="cpu-d3_8vcpu-32gb", country="FR", data_center="eu-west1",
                                  vcpus=8, memory_gb=32, max_hourly_usd=.274)
        self.api.current_offer = copy.deepcopy(FR_OFFER)
        original = self.api.create

        def synthetic_fr_create(body):
            try:
                return original(body)
            finally:
                if self.api.pod:
                    observed = V4.V3.OBSERVATION["pod"]
                    self.api.pod["attachedResources"] = copy.deepcopy(observed["attachedResources"])
                    self.api.pod["resources"] = {"vcpus": 8, "memory": 32, "disk": 100, "shared_disk": None}
                    for field in ("providerType", "environmentType", "gpuName", "gpuCount", "socket", "isSpot", "clusterId", "customTemplateId"):
                        self.api.pod[field] = copy.deepcopy(observed[field])
                    self.api.pod["priceHr"] = .274
                    self.api.pod["autoRestart"] = None
        self.api.create = synthetic_fr_create

    def change_runtime(self, change):
        original = self.api.create
        def create(body):
            original(body)
            change(self.api.pod)
            return copy.deepcopy(self.api.pod)
        self.api.create = create

    def test_captured_fr_offer_request_runtime_and_cleanup(self):
        M.validate_plan(self.plan)
        self.assertAlmostEqual(M.verify_offer(self.plan, [FR_OFFER]), .274)
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertTrue(result["machine_contract_verified"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.order, ["run", "export"])
        self.assertEqual(self.api.delete_calls, ["owned-pod"])
        body = self.api.body["pod"]
        self.assertEqual({k: body[k] for k in ("cloudId", "country", "dataCenterId", "vcpus", "memory", "diskSize")},
                         {"cloudId": "cpu-d3_8vcpu-32gb", "country": "FR", "dataCenterId": "eu-west1",
                          "vcpus": 8, "memory": 32, "diskSize": 100})
        self.assertEqual(self.api.body["provider"], {"type": "nebius"})
        self.assertIsNone(result["selected_offer_is_spot"])
        self.assertEqual(result["auto_restart_readback"], "unknown")
        self.assertEqual(result["spot_readback"], "unknown")
        self.assertEqual(result["selected_offer_pricing_basis"], "onDemand")
        self.assertEqual(self.transport.auth["plan_sha256"], self.plan["runner_plan"]["sha256"])
        self.assertEqual(M.epoch(result["hard_deadline_utc"]) - M.epoch(result["creation_request_utc"]), 7200)

    def test_only_exact_two_resource_region_and_price_combinations(self):
        for field, value in (("vcpus", 16), ("memory_gb", 64), ("disk_gb", 200),
                             ("country", "FI"), ("data_center", "eu-north1"),
                             ("cloud_id", "cpu-d3_16vcpu-64gb"), ("provider", "datacrunch"),
                             ("image", "other"), ("gpu_count", True), ("max_hourly_usd", .275)):
            changed = copy.deepcopy(self.plan)
            changed["offer"][field] = value
            with self.subTest(field=field), self.assertRaises(M.Refused):
                M.validate_plan(changed)
        M.validate_plan(self.original_plan)

    def test_old_plan_approval_cannot_authorize_fr_plan(self):
        original_path, new_path = self.dir / "old-plan.json", self.dir / "new-plan.json"
        M.save(original_path, self.original_plan, exclusive=True)
        M.save(new_path, self.plan, exclusive=True)
        self.approval["plan_sha256"] = M.sha(original_path)
        supervisor = M.Supervisor(self.plan, M.sha(new_path), self.approval, "test-approval", self.state,
                                  self.api, self.transport, self.clock)
        with self.assertRaises(M.Refused):
            supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertFalse(self.state.exists())

    def test_alternative_offer_never_falls_back_to_original_configuration(self):
        self.api.current_offer = V4.V3.legacy.offer()
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)
        self.assertFalse(result["create_intent"])

    def test_original_plan_never_falls_forward_to_available_alternative(self):
        self.plan["offer"] = copy.deepcopy(self.original_plan["offer"])
        result = self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.transport.runs, 0)
        self.assertFalse(result["create_intent"])

    def test_wrong_live_dimensions_region_cloud_and_price_refused(self):
        for field, value in (("country", "FI"), ("dataCenter", "eu-north1"), ("cloudId", "cpu-d3_16vcpu-64gb")):
            changed = copy.deepcopy(FR_OFFER)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(M.Refused):
                M.verify_offer(self.plan, [changed])
        for resource, value in (("vcpu", 16), ("memory", 64), ("disk", 200)):
            changed = copy.deepcopy(FR_OFFER)
            changed[resource]["defaultCount"] = value
            with self.subTest(resource=resource), self.assertRaises(M.Refused):
                M.verify_offer(self.plan, [changed])
        changed = copy.deepcopy(FR_OFFER)
        changed["prices"]["onDemand"] = .265
        with self.assertRaises(M.Refused):
            M.verify_offer(self.plan, [changed])

    def test_old_sixteen_cpu_runtime_refused_before_upload(self):
        self.change_runtime(lambda pod: pod["resources"].update(vcpus=16))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_old_sixty_four_gb_runtime_refused_before_upload(self):
        self.change_runtime(lambda pod: pod["resources"].update(memory=64))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_old_rate_refused_before_upload(self):
        self.change_runtime(lambda pod: pod.update(priceHr=.538))
        result = self.supervisor.run()
        self.assertEqual(self.transport.runs, 0)
        self.assertTrue(result["termination_confirmed"])

    def test_live_query_bound_to_exact_plan_without_resource_fallback(self):
        api = object.__new__(REAL_API_CLASS)
        api.selected_offer = copy.deepcopy(self.plan["offer"])
        requests = []
        def request(method, path, **kwargs):
            requests.append((method, path, kwargs))
            return {"items": [], "totalCount": 0}
        api.request = request
        self.assertEqual(api.offers(), [])
        self.assertEqual(len(requests), 2)
        for method, path, kwargs in requests:
            self.assertEqual(method, "GET")
            self.assertIn(path, ("/availability/gpus", "/availability/multi-node"))
            self.assertEqual(kwargs["params"], {"gpu_type": "CPU_NODE", "cloud_id": "cpu-d3_8vcpu-32gb",
                                               "data_center_id": "eu-west1", "page": 1, "page_size": 100})


if __name__ == "__main__":
    unittest.main()
