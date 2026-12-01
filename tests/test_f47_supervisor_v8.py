"""Offline v8: retain 102 v7 checks and qualify explicit local-agent admission.

Inherited lifecycle fixtures use fake agent proofs and synthetic public material;
the one agent-disabled SSH assertion is adapted to the intentional v8 contract.
New admission cases execute the actual gate with a private temporary Unix socket
and mocked ssh-add results. No real agent, private key, API or network is used.
"""
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

M = load("f47_supervisor_v8", ROOT / "scripts/prime-cpu-supervisor-v8.py")
V7 = load("f47_retained_v7_tests_for_v8", ROOT / "tests/test_f47_supervisor_v7.py")
V6, V5 = V7.V6, V7.V6.V5
V4, V3 = V5.V4, V5.V4.V3
for module in (V7, V6, V5, V4, V3, V3.legacy, V3.contract):
    module.M = M
V5.REAL_API_CLASS = V3.legacy.REAL_API_CLASS = M.PrimeAPI

class FakeAgentMixin:
    def setUp(self):
        super().setUp()
        if hasattr(self, "plan"):
            self.plan["ssh_agent_socket_path"] = "/private/tmp/f47-synthetic-agent.sock"
        if hasattr(self, "original_plan"):
            self.original_plan["ssh_agent_socket_path"] = "/private/tmp/f47-synthetic-agent.sock"
        guard = patch.object(M, "verify_ssh_agent", return_value={"status": "passed", "method": "synthetic-offline-fixture"})
        self.agent_guard = guard.start()
        self.addCleanup(guard.stop)

class LifecycleV8Test(FakeAgentMixin, V7.LifecycleV7Test):
    def test_ssh_ignores_user_config_and_pins_after_first_connection(self):
        self.state.mkdir()
        transport = M.SSHTransport(self.plan, self.state, self.clock)
        argv, _ = transport.args({"sshConnection": "root@192.0.2.1"})
        for option in ("/dev/null", "ForwardAgent=no", "IdentitiesOnly=yes", "ClearAllForwardings=yes",
                       "IdentityAgent=" + self.plan["ssh_agent_socket_path"], "StrictHostKeyChecking=accept-new"):
            self.assertIn(option, argv)
        self.assertEqual(argv[argv.index("-i") + 1], self.plan["ssh_public_key_path"])
        self.assertNotIn(self.plan["ssh_key_path"], argv)
        (self.state / "known_hosts").write_text("fake pin")
        argv, _ = transport.args({"sshConnection": "root@192.0.2.1"}, scp=True)
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertIn("ForwardAgent=no", argv)
        self.assertIn("IdentityAgent=" + self.plan["ssh_agent_socket_path"], argv)
        self.assertEqual(argv[argv.index("-i") + 1], self.plan["ssh_public_key_path"])

class AdapterContractV8Test(FakeAgentMixin, V7.AdapterContractV7Test):
    pass
class SavedRequestContractV8Test(FakeAgentMixin, V7.SavedRequestContractV7Test):
    pass
class FranceAlternativeV8Test(FakeAgentMixin, V7.FranceAlternativeV7Test):
    pass
class EmptyInventoryBudgetV8Test(FakeAgentMixin, V7.EmptyInventoryBudgetV7Test):
    pass
class ResourceMetadataV8Test(FakeAgentMixin, V7.ResourceMetadataTest):
    pass

class AgentAdmissionTest(unittest.TestCase):
    def setUp(self):
        V5.FranceAlternativeTest.setUp(self)
        self.agent_path = (self.dir / "agent.sock").resolve()
        self.agent_socket = socket.socket(socket.AF_UNIX)
        self.agent_socket.bind(str(self.agent_path))
        self.addCleanup(self.agent_socket.close)
        self.plan["ssh_agent_socket_path"] = str(self.agent_path)
        self.run_patch = patch.object(M.subprocess, "run", return_value=SimpleNamespace(returncode=0))
        self.run_command = self.run_patch.start()
        self.addCleanup(self.run_patch.stop)

    def proof(self, deadline=None):
        return M.verify_ssh_agent(self.plan, self.clock.now() + 5 if deadline is None else deadline, self.clock)

    def records(self):
        return [json.loads(line) for line in (self.state / "journal.jsonl").read_text().splitlines()]

    def no_paid_effects(self, result):
        self.assertEqual(self.api.create_calls, 0)
        self.assertEqual(self.api.delete_calls, [])
        self.assertEqual(self.transport.runs, 0)
        self.assertFalse(result["create_intent"])
        self.assertTrue(result["termination_confirmed"])
        self.assertFalse(result.get("manual_cleanup_required", False))

    def test_agent_path_required_absolute_literal_and_normalized(self):
        for value in (None, "relative.sock", "~/agent", "/tmp/$SSH_AUTH_SOCK", "/tmp/%d", "/tmp/a/../b",
                      "/tmp//agent", "/tmp/./agent", "/tmp/agent\n", "/tmp/agent ", True):
            changed = copy.deepcopy(self.plan)
            changed["ssh_agent_socket_path"] = value
            with self.subTest(value=value), self.assertRaises(M.Refused):
                M.validate_plan(changed)
        M.validate_plan(self.plan)
        self.run_command.assert_not_called()

    def test_matching_agent_proof_uses_only_public_material_and_exact_minimal_env(self):
        with patch.dict(M.os.environ, {"SSH_AUTH_SOCK": "/wrong-agent", "SSH_ASKPASS": "/secret",
                                     "DISPLAY": "secret", "PRIME_API_KEY": "FAKE_SECRET"}):
            proof = self.proof()
        self.assertEqual(proof["status"], "passed")
        self.assertEqual(proof["public_key_sha256"], self.plan["ssh_public_key_sha256"])
        self.assertEqual(proof["socket_uid"], os.getuid())
        args, kw = self.run_command.call_args
        self.assertEqual(args, (["/usr/bin/ssh-add", "-T", self.plan["ssh_public_key_path"]],))
        self.assertEqual(kw["env"], {"SSH_AUTH_SOCK": str(self.agent_path), "SSH_ASKPASS_REQUIRE": "never"})
        self.assertEqual(kw["timeout"], 5)
        self.assertEqual((kw["stdin"], kw["stdout"], kw["stderr"]), (subprocess.DEVNULL,) * 3)
        self.assertTrue(kw["start_new_session"])
        self.assertFalse(kw["check"])
        self.assertNotIn(self.plan["ssh_key_path"], args[0])

    def test_missing_socket_refuses_before_subprocess_and_post(self):
        self.agent_path.unlink()
        self.no_paid_effects(self.supervisor.run())
        self.run_command.assert_not_called()

    def test_regular_file_or_symlink_socket_refused(self):
        original = str(self.agent_path)
        regular = self.dir / "not-socket"
        regular.write_text("not a socket")
        link = self.dir / "link.sock"
        link.symlink_to(self.agent_path)
        for path in (regular, link):
            self.plan["ssh_agent_socket_path"] = str(path)
            with self.subTest(path=path.name), self.assertRaisesRegex(M.Refused, "socket"):
                self.proof()
        self.plan["ssh_agent_socket_path"] = original
        self.run_command.assert_not_called()

    def test_wrong_socket_owner_refuses_before_subprocess_and_post(self):
        with patch.object(M.os, "getuid", return_value=os.getuid() + 1):
            self.no_paid_effects(self.supervisor.run())
        self.run_command.assert_not_called()

    def test_public_hash_checked_before_any_agent_use_or_post(self):
        self.plan["ssh_public_key_sha256"] = "0" * 64
        with self.assertRaisesRegex(M.Refused, "Public key companion"):
            self.supervisor.run()
        self.assertEqual(self.api.create_calls, 0)
        self.run_command.assert_not_called()

    def test_public_hash_rechecked_inside_gate_after_readonly_api(self):
        original = self.api.ssh_keys
        def tamper_after_registration_fetch():
            records = original()
            Path(self.plan["ssh_public_key_path"]).write_text(V3.legacy.PUBLIC_KEY + " changed-comment\n")
            return records
        self.api.ssh_keys = tamper_after_registration_fetch
        self.no_paid_effects(self.supervisor.run())
        self.run_command.assert_not_called()

    def test_agent_without_selected_key_refuses_before_post(self):
        self.run_command.return_value.returncode = 1
        self.no_paid_effects(self.supervisor.run())
        self.assertEqual(self.run_command.call_count, 1)
        self.assertEqual(self.records()[-1]["local_refusal_reason"], "Local SSH agent cannot sign with the selected public key")

    def test_timeout_refuses_before_post_and_never_persists_raw_stderr(self):
        self.run_command.side_effect = subprocess.TimeoutExpired(["FAKE_SECRET_COMMAND"], 5, stderr=b"FAKE_SECRET_STDERR")
        self.no_paid_effects(self.supervisor.run())
        self.assertNotIn("FAKE_SECRET", (self.state / "journal.jsonl").read_text())
        self.assertEqual(self.records()[-1]["local_refusal_reason"], "Local SSH agent readiness proof timed out")

    def test_process_launch_error_refuses_without_raw_message(self):
        self.run_command.side_effect = OSError("FAKE_SECRET_ERROR")
        self.no_paid_effects(self.supervisor.run())
        self.assertNotIn("FAKE_SECRET", (self.state / "journal.jsonl").read_text())

    def test_proof_timeout_respects_smaller_remaining_budget(self):
        self.proof(self.clock.now() + .5)
        self.assertEqual(self.run_command.call_args.kwargs["timeout"], .5)
        self.run_command.reset_mock()
        with self.assertRaisesRegex(M.Refused, "timed out"):
            self.proof(self.clock.now())
        self.run_command.assert_not_called()

    def test_success_returning_after_deadline_is_rejected(self):
        def late(*args, **kwargs):
            self.clock.value += 6
            return SimpleNamespace(returncode=0)
        self.run_command.side_effect = late
        with self.assertRaisesRegex(M.Refused, "timed out"):
            self.proof()

    def test_public_change_during_proof_rejected(self):
        def change(*args, **kwargs):
            Path(self.plan["ssh_public_key_path"]).write_text("changed")
            return SimpleNamespace(returncode=0)
        self.run_command.side_effect = change
        with self.assertRaisesRegex(M.Refused, "Public key companion"):
            self.proof()

    def test_socket_replaced_during_proof_rejected(self):
        def change(*args, **kwargs):
            self.agent_path.unlink()
            replacement = socket.socket(socket.AF_UNIX)
            replacement.bind(str(self.agent_path))
            self.addCleanup(replacement.close)
            return SimpleNamespace(returncode=0)
        self.run_command.side_effect = change
        with self.assertRaisesRegex(M.Refused, "inputs changed"):
            self.proof()

    def test_offline_check_requires_proof_and_emits_only_bounded_pass_record(self):
        path = self.dir / "check-plan.json"
        M.save(path, self.plan, exclusive=True)
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(M.main(["check", "--plan", str(path)]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["api_calls"], 0)
        self.assertEqual(report["ssh_agent_readiness"]["status"], "passed")
        self.assertEqual(self.run_command.call_count, 1)
        self.run_command.return_value.returncode = 1
        with self.assertRaisesRegex(M.Refused, "cannot sign"):
            M.main(["check", "--plan", str(path)])
        self.assertEqual(self.api.create_calls, 0)

    def test_fresh_launch_proves_twice_then_creates_only_once(self):
        result = self.supervisor.run()
        self.assertTrue(result["workload_passed"])
        self.assertEqual(self.api.create_calls, 1)
        self.assertEqual(self.run_command.call_count, 2)
        events = [r["event"] for r in self.records()]
        self.assertLess(events.index("ssh_agent_readiness_verified"), events.index("creation_request"))
        self.assertLess(events.index("ssh_agent_precreate_verified"), events.index("workload_started"))

    def test_second_proof_failure_is_definitively_no_post_not_ambiguous_creation(self):
        self.run_command.side_effect = [SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)]
        before = self.clock.now()
        result = self.supervisor.run()
        self.no_paid_effects(result)
        self.assertTrue(result["precreate_admission_refused"])
        self.assertEqual(self.clock.now(), before)
        self.assertNotIn("ambiguous_create_not_yet_found", [r["event"] for r in self.records()])

    def test_expiry_during_second_proof_prevents_post(self):
        count = 0
        def expire(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                self.clock.value = M.epoch(self.approval["launch_before_utc"]) + 1
            return SimpleNamespace(returncode=0)
        self.run_command.side_effect = expire
        result = self.supervisor.run()
        self.no_paid_effects(result)
        self.assertTrue(result["precreate_admission_refused"])

    def test_recovery_cleanup_remains_possible_without_socket_public_or_private_key(self):
        self.api.delete_failures = 100
        result = self.supervisor.run()
        self.assertFalse(result["termination_confirmed"])
        self.agent_path.unlink()
        Path(self.plan["ssh_public_key_path"]).unlink()
        Path(self.plan["ssh_key_path"]).unlink()
        self.run_command.reset_mock()
        self.run_command.side_effect = AssertionError("Agent proof forbidden during cleanup recovery")
        self.api.delete_failures = 0
        recovered = self.supervisor.run(recovering=True)
        self.assertTrue(recovered["termination_confirmed"])
        self.assertEqual(self.api.create_calls, 1)
        self.run_command.assert_not_called()

    def test_transport_environment_does_not_inherit_agent_or_askpass_or_tokens(self):
        self.state.mkdir()
        transport = M.SSHTransport(self.plan, self.state, self.clock)
        fake_proc = SimpleNamespace(wait=lambda **kwargs: 0)
        with patch.object(M.subprocess, "Popen", return_value=fake_proc) as popen:
            with patch.dict(M.os.environ, {"SSH_AUTH_SOCK": "/ambient", "SSH_ASKPASS": "/askpass", "DISPLAY": ":1", "PRIME_API_KEY": "FAKE_SECRET"}):
                transport.command(["ssh", "synthetic"], self.clock.now() + 1, "transport.log")
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["SSH_ASKPASS_REQUIRE"], "never")
        self.assertLessEqual(set(env), {"PATH", "HOME", "LANG", "TMPDIR", "SSH_ASKPASS_REQUIRE"})
        self.assertNotIn("FAKE_SECRET", json.dumps(env))

if __name__ == "__main__":
    unittest.main()
