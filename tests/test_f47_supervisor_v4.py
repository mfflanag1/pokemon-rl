"""Offline v4 coverage: retain v3 regressions and replay the live offer shape."""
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

M = load("f47_supervisor_v4", ROOT / "scripts/prime-cpu-supervisor-v4.py")
V3 = load("f47_retained_v3_tests", ROOT / "tests/test_f47_supervisor_v3.py")
V3.M = M
V3.legacy.M = M
V3.legacy.REAL_API_CLASS = M.PrimeAPI
V3.contract.M = M

class LifecycleV4Test(V3.LifecycleV3Test):
    def test_captured_nullable_offer_uses_on_demand_quote_without_false_readback(self):
        data = json.loads((ROOT / "artifacts/reviews/f47-prime-cpu-launch-records-v3/availability-recheck-1.json").read_text())
        candidates = [row for row in data["matching_provider_offers"]
                      if row["cloudId"] == "cpu-d3_16vcpu-64gb" and row["country"] == "FI"
                      and row["dataCenter"] == "eu-north1"]
        self.assertEqual(len(candidates), 1)
        self.api.current_offer = {"provider": "nebius", "gpuType": "CPU_NODE", **copy.deepcopy(candidates[0])}
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertEqual(self.api.create_calls, 1)
        self.assertIsNone(result["selected_offer_is_spot"])
        self.assertIsNone(result["selected_offer_is_variable"])
        self.assertEqual(result["selected_offer_pricing_basis"], "onDemand")
        self.assertAlmostEqual(result["quoted_hourly_usd"], .538)

class AdapterContractV4Test(V3.AdapterContractTest):
    def test_true_missing_and_malformed_spot_flags_are_refused(self):
        plan = {"offer": {"provider": "nebius", "cloud_id": "cpu-d3_16vcpu-64gb", "country": "FI",
                          "data_center": "eu-north1", "gpu_type": "CPU_NODE", "gpu_count": 1,
                          "disk_gb": 100, "vcpus": 16, "memory_gb": 64,
                          "image": "ubuntu_22_cuda_12", "max_hourly_usd": .538}}
        for value in [True, 0, "false", "unknown", [], {}]:
            offer = V3.legacy.offer()
            offer["isSpot"] = value
            with self.subTest(value=value), self.assertRaises(M.Refused):
                M.verify_offer(plan, [offer])
        offer = V3.legacy.offer()
        del offer["isSpot"]
        with self.assertRaises(M.Refused):
            M.verify_offer(plan, [offer])

    def test_variable_price_metadata_requires_present_false_or_null(self):
        plan = {"offer": {"provider": "nebius", "cloud_id": "cpu-d3_16vcpu-64gb", "country": "FI",
                          "data_center": "eu-north1", "gpu_type": "CPU_NODE", "gpu_count": 1,
                          "disk_gb": 100, "vcpus": 16, "memory_gb": 64,
                          "image": "ubuntu_22_cuda_12", "max_hourly_usd": .538}}
        for value in [True, 0, 1, "false", "unknown", [], {}]:
            offer = V3.legacy.offer()
            offer["prices"]["isVariable"] = value
            with self.subTest(value=value), self.assertRaises(M.Refused):
                M.verify_offer(plan, [offer])
        offer = V3.legacy.offer()
        del offer["prices"]["isVariable"]
        with self.assertRaises(M.Refused):
            M.verify_offer(plan, [offer])
        for value in [False, None]:
            offer = V3.legacy.offer()
            offer["prices"]["isVariable"] = value
            with self.subTest(accepted=value):
                self.assertAlmostEqual(M.verify_offer(plan, [offer]), .538)

class SavedRequestContractV4Test(V3.SavedRequestContractV3Test):
    pass

if __name__ == "__main__":
    unittest.main()
