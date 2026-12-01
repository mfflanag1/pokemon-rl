"""Offline v6: retain 83 v5 checks and bound only empty-inventory GET retries."""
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

M = load("f47_supervisor_v6", ROOT / "scripts/prime-cpu-supervisor-v6.py")
V5 = load("f47_retained_v5_tests_for_v6", ROOT / "tests/test_f47_supervisor_v5.py")
V5.M = M
V5.REAL_API_CLASS = M.PrimeAPI
V5.V4.M = M
V5.V4.V3.M = M
V5.V4.V3.legacy.M = M
V5.V4.V3.legacy.REAL_API_CLASS = M.PrimeAPI
V5.V4.V3.contract.M = M

class LifecycleV6Test(V5.LifecycleV5Test):
    pass
class AdapterContractV6Test(V5.AdapterContractV5Test):
    pass
class SavedRequestContractV6Test(V5.SavedRequestContractV5Test):
    pass
class FranceAlternativeV6Test(V5.FranceAlternativeTest):
    pass

class EmptyInventoryBudgetTest(unittest.TestCase):
    def setUp(self):
        V5.FranceAlternativeTest.setUp(self)
        self.offer_calls = 0
        self.started = self.clock.now()
        self.approval["launch_before_utc"] = M.utc(self.started + 1000)

    def offer_sequence(self, empty_count, response=None):
        response = [copy.deepcopy(V5.FR_OFFER)] if response is None else response
        def offers():
            self.offer_calls += 1
            return [] if self.offer_calls <= empty_count else copy.deepcopy(response)
        self.api.offers = offers

    def test_two_empty_reads_then_exact_offer_make_only_one_post(self):
        self.offer_sequence(2)
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertTrue(result["termination_confirmed"])
        self.assertEqual(self.offer_calls, 3)
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.transport.runs, 1)
        self.assertEqual(M.epoch(result["creation_request_utc"]) - self.started, 10)
        events = [json.loads(line) for line in (self.state / "journal.jsonl").read_text().splitlines()]
        self.assertEqual([(event["attempt"], event["offer_count"]) for event in events if event["event"] == "empty_offer_inventory"], [(1, 0), (2, 0)])

    def test_all_empty_reads_stop_at_existing_120_second_preflight_budget(self):
        self.offer_sequence(1000)
        result = self.supervisor.run()
        self.assertFalse(result["create_intent"])
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.offer_calls, 24)
        self.assertEqual(self.clock.now() - self.started, 120)

    def test_earlier_approval_launch_cutoff_limits_read_retries(self):
        self.approval["launch_before_utc"] = M.utc(self.started + 12)
        self.offer_sequence(1000)
        result = self.supervisor.run()
        self.assertFalse(result["create_intent"])
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.offer_calls, 3)
        self.assertEqual(self.clock.now() - self.started, 12)

    def test_export_and_cleanup_reserves_limit_read_retries(self):
        self.approval["launch_before_utc"] = M.utc(self.started + 100)
        self.approval["hard_deadline_utc"] = M.utc(self.started + 490)
        self.offer_sequence(1000)
        result = self.supervisor.run()
        self.assertFalse(result["create_intent"])
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.offer_calls, 2)
        self.assertEqual(self.clock.now() - self.started, 10)

    def test_nonempty_wrong_offer_is_not_retried_or_substituted(self):
        self.offer_sequence(0, [V5.V4.V3.legacy.offer()])
        result = self.supervisor.run()
        self.assertFalse(result["create_intent"])
        self.assertEqual(self.offer_calls, 1)
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.clock.now(), self.started)

    def test_nonempty_overpriced_offer_is_not_retried(self):
        offer = copy.deepcopy(V5.FR_OFFER)
        offer["prices"]["onDemand"] = 1.0
        self.offer_sequence(0, [offer])
        result = self.supervisor.run()
        self.assertFalse(result["create_intent"])
        self.assertEqual(self.offer_calls, 1)
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.clock.now(), self.started)

    def test_expired_approval_permits_no_inventory_query_or_post(self):
        self.offer_sequence(0)
        self.approval["launch_before_utc"] = M.utc(self.started - .5)
        with self.assertRaises(M.Refused):
            self.supervisor.run()
        self.assertEqual(self.offer_calls, 0)
        self.assertEqual(self.api.create_calls, 0)
        self.assertFalse(self.state.exists())

if __name__ == "__main__":
    unittest.main()
