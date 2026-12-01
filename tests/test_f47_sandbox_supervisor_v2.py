"""Free v2 metadata repair checks; all gateway/control operations are synthetic.

The captured metadata came from a later terminated GET, not the original POST.
The unchanged v1 lifecycle tests are adapted to v2 and provider-populated metadata.
"""
import copy
import hashlib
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

M = load('f47_sandbox_v2', ROOT/'scripts/prime-cpu-sandbox-supervisor-v2.py')
legacy = load('f47_sandbox_legacy_fixture', ROOT/'tests/test_f47_sandbox_supervisor.py')
V1 = legacy.M
legacy.M = M
legacy.REAL_API = M.API
FIXTURE_PATH = ROOT/'tests/fixtures/f47_sandbox_provider_metadata_v1.json'
FIXTURE = json.loads(FIXTURE_PATH.read_text())
CAPTURED = FIXTURE['provider_metadata']

class ProviderMetadataAPI(legacy.FakeAPI):
    def create(self, body):
        try:
            super().create(body)
        finally:
            # Ambiguous-create recovery sees the same provider-populated metadata.
            if self.row is not None:
                self.row.update(copy.deepcopy(CAPTURED))
        return copy.deepcopy(self.row)

legacy.FakeAPI = ProviderMetadataAPI

class LifecycleTests(legacy.SupervisorTest):
    """All 39 frozen supervisor checks with v2 and captured provider metadata."""

class ArchiveTests(legacy.ArchiveTest):
    """All five frozen archive/once-only launch checks against v2."""

class MetadataTests(unittest.TestCase):
    setUp = legacy.SupervisorTest.setUp

    def row(self):
        return self.api.create(M.create_body(self.plan, dict(name='synthetic', idempotency_key='synthetic')))

    def run_changed(self, change):
        original = self.api.create
        def create(body):
            original(body)
            change(self.api.row)
            return copy.deepcopy(self.api.row)
        self.api.create = create
        return self.s.run()

    def assert_refused_before_upload(self, change, reason=None):
        result = self.run_changed(change)
        self.assertFalse(result['workload_passed'])
        self.assertEqual(self.api.uploads, [])
        self.assertEqual(self.api.launches, 0)
        self.assertEqual((self.api.creates, self.api.deletes), (1, 1))
        self.assertTrue(result['termination_confirmed'])
        self.assertIn('configuration_metadata', result['resource_observation'])
        if reason:
            records = [json.loads(line) for line in (self.s.directory/'journal.jsonl').read_text().splitlines()]
            self.assertIn(reason, [record.get('reason') for record in records])
        return result

    def test_fixture_provenance_and_captured_advanced_hash(self):
        source = ROOT/FIXTURE['source_path']
        self.assertEqual(M.sha(source), FIXTURE['source_sha256'])
        self.assertEqual(FIXTURE['source_sha256'], '0e6331cfc270d66a7ec03ffa2815de103da7fc15b2ad4c875a9343f259d61fd3')
        actual = json.loads(source.read_text())
        self.assertEqual(CAPTURED, {key:actual['response'][key] for key in CAPTURED})
        self.assertEqual(FIXTURE['observed_status'], 'TERMINATED')
        advanced_hash = hashlib.sha256(json.dumps(CAPTURED['advancedConfigs'], sort_keys=True).encode()).hexdigest()
        self.assertEqual(advanced_hash, FIXTURE['raw_advanced_default_json_sha256'])
        self.assertEqual(advanced_hash, '37d8052430245b5127f8ba7869d23b66e7dae721909aaa6347c38df6a08ade8f')

    def test_exact_later_resource_response_reproduces_v1_refusal_and_v2_acceptance(self):
        row = json.loads((ROOT/FIXTURE['source_path']).read_text())['response']
        with self.assertRaisesRegex(V1.Refused, 'Unexpected sandbox configuration'):
            V1.resources(row, self.plan)
        M.resources(row, self.plan)
        observed = M.resource_observation(row, self.plan)
        self.assertEqual(observed['status'], 'TERMINATED')
        self.assertFalse(observed['configuration_metadata']['policy_application_verified'])

    def test_successful_lifecycle_uses_real_metadata_and_preserves_digest(self):
        result = self.s.run()
        self.assertTrue(result['workload_passed'])
        metadata = result['admitted_resource']['configuration_metadata']
        self.assertEqual(metadata['sha256'], M.digest(CAPTURED))
        self.assertEqual(metadata['advanced']['advancedConfigs']['sha256'], M.digest(CAPTURED['advancedConfigs']))
        self.assertFalse(metadata['policy_application_verified'])
        self.assertEqual(result['schema'], M.STATE_SCHEMA)
        self.assertNotIn('advanced_configs', self.api.body)

    def test_pending_to_running_changes_descriptive_metadata_without_restart(self):
        original_create, original_get = self.api.create, self.api.get
        def create(body):
            original_create(body)
            self.api.row['status'] = 'PENDING'
            self.api.row['advancedConfigs']['vmEgressPolicy'].update(accepted=False, generation=3, appliedGeneration=-1)
            return copy.deepcopy(self.api.row)
        def get(sid):
            if self.api.row['status'] == 'PENDING':
                self.api.row['status'] = 'RUNNING'
                self.api.row['advancedConfigs']['vmEgressPolicy'].update(accepted=False, generation=4, appliedGeneration=5)
            return original_get(sid)
        self.api.create, self.api.get = create, get
        result = self.s.run()
        self.assertTrue(result['workload_passed'])
        self.assertEqual((self.api.creates, self.api.launches, self.api.deletes), (1, 1, 1))
        fields = result['admitted_resource']['configuration_metadata']['advanced']['advancedConfigs']['vmEgressPolicy']['fields']
        self.assertIs(fields['accepted']['value'], False)
        self.assertEqual((fields['generation']['value'], fields['appliedGeneration']['value']), (4, 5))

    def test_known_optional_shapes_are_accepted_without_inventing_phase_requirements(self):
        row = self.row()
        shapes = [None, {}, {'vm_arch':'amd64'}, {'vmEgressPolicy':None}, {'vmEgressPolicy':{}},
                  {'vmEgressPolicy':{'denylist':[], 'rules':{}}},
                  {'vmEgressPolicy':{'accepted':False, 'generation':-5, 'appliedGeneration':20}},
                  {'vmEgressPolicy':{'generation':-(2**63), 'appliedGeneration':2**63-1}}]
        for status in ('PENDING','RUNNING'):
            for advanced in shapes:
                changed = copy.deepcopy(row)
                changed.update(advancedConfigs=advanced, status=status)
                with self.subTest(status=status, advanced=advanced):
                    M.resources(changed, self.plan)
        del row['advancedConfigs']
        M.resources(row, self.plan)

    def test_empty_denylist_and_header_rules_have_no_custom_effect(self):
        def change(row):
            row['advancedConfigs']['vmEgressPolicy'].update(denylist=[], rules={})
            row['network_denylist'] = []
            row['network_rules'] = {}
        result = self.run_changed(change)
        self.assertTrue(result['workload_passed'])

    def test_identical_aliases_pass_but_numeric_boolean_alias_collisions_fail(self):
        row = self.row()
        row['advanced_configs'] = copy.deepcopy(row['advancedConfigs'])
        row['networkAllowlist'] = None
        row['networkDenylist'] = None
        M.resources(row, self.plan)
        row['advanced_configs']['vmEgressPolicy']['generation'] = False
        with self.assertRaisesRegex(M.Refused, 'Conflicting metadata aliases'):
            M.resources(row, self.plan)

    def test_policy_change_while_becoming_ready_refuses_before_upload(self):
        original_create, original_get = self.api.create, self.api.get
        def create(body):
            original_create(body)
            self.api.row['status'] = 'PENDING'
            return copy.deepcopy(self.api.row)
        def get(sid):
            if self.api.row['status'] == 'PENDING':
                self.api.row['status'] = 'RUNNING'
                self.api.row['advancedConfigs']['vmEgressPolicy']['allowlist'] = []
            return original_get(sid)
        self.api.create, self.api.get = create, get
        result = self.s.run()
        self.assertFalse(result['workload_passed'])
        self.assertEqual(self.api.uploads, [])
        self.assertEqual(self.api.deletes, 1)
        self.assertTrue(result['termination_confirmed'])

    def test_sanitized_diagnostics_keep_hash_and_types_without_secret_values(self):
        def change(row):
            row['advancedConfigs']['vm_arch'] = 'FAKE_SECRET_ARCH'
            row['advancedConfigs']['FAKE_SECRET_KEY'] = {'token':'FAKE_SECRET_VALUE'}
            row['advancedConfigs']['vmEgressPolicy'].update(allowlist=['FAKE_SECRET_DESTINATION'], egressProxy='FAKE_SECRET_PROXY')
            row['network_allowlist'] = ['FAKE_SECRET_NETWORK']
        result = self.assert_refused_before_upload(change)
        persisted = (self.s.directory/'state.json').read_text() + (self.s.directory/'journal.jsonl').read_text()
        self.assertNotIn('FAKE_SECRET', persisted)
        observed = result['resource_observation']['configuration_metadata']
        self.assertEqual(observed['advanced']['advancedConfigs']['unknown_key_count'], 1)
        self.assertEqual(observed['advanced']['advancedConfigs']['sha256'], M.digest(self.api.row['advancedConfigs']))
        self.assertFalse(observed['advanced']['advancedConfigs']['vm_arch']['matches_requested'])

    def test_alias_conflict_records_both_safe_digests_before_refusal(self):
        def change(row):
            row['advanced_configs'] = copy.deepcopy(row['advancedConfigs'])
            row['advanced_configs']['vmEgressPolicy']['accepted'] = 'FAKE_SECRET'
        result = self.assert_refused_before_upload(change, 'Conflicting metadata aliases')
        observed = result['resource_observation']['configuration_metadata']['advanced']
        self.assertEqual(set(observed), {'advanced_configs','advancedConfigs'})
        self.assertNotEqual(observed['advanced_configs']['sha256'], observed['advancedConfigs']['sha256'])
        self.assertNotIn('FAKE_SECRET', (self.s.directory/'state.json').read_text())

    def test_malformed_nonfinite_metadata_cannot_break_sanitized_persistence(self):
        def change(row):
            row['advancedConfigs']['vmEgressPolicy']['generation'] = float('nan')
        result = self.assert_refused_before_upload(change, 'Invalid provider metadata telemetry')
        self.assertIsNone(result['resource_observation']['configuration_metadata']['sha256'])
        self.assertNotIn('NaN', (self.s.directory/'state.json').read_text())

    def test_v1_plan_and_state_cannot_authorize_v2(self):
        changed = copy.deepcopy(self.plan)
        changed['schema'] = V1.SCHEMA
        with self.assertRaisesRegex(M.Refused, 'Wrong plan'):
            M.validate_plan(changed)
        self.api.delete_failures = 1000
        self.s.run()
        state = M.read(self.s.directory/'state.json')
        state['schema'] = 'f47-prime-cpu-sandbox-state-v1'
        M.save(self.s.directory/'state.json', state)
        before = self.api.creates
        with self.assertRaisesRegex(M.Refused, 'Recovery binding mismatch'):
            self.s.run(recovering=True)
        self.assertEqual(self.api.creates, before)

    def test_recovery_cleanup_does_not_revalidate_incompatible_metadata(self):
        self.api.delete_failures = 1000
        self.s.run()
        self.api.delete_failures = 0
        self.api.row['advancedConfigs']['vm_arch'] = 'arm64'
        before = (self.api.creates, self.api.launches, len(self.api.uploads))
        result = self.s.run(recovering=True)
        self.assertTrue(result['termination_confirmed'])
        self.assertEqual((self.api.creates, self.api.launches, len(self.api.uploads)), before)

    def test_provider_sdk_accepts_captured_advanced_shape_without_live_client(self):
        from prime_sandboxes.models import AdvancedConfigs, Sandbox
        # The captured record intentionally selects contract fields; it is not a
        # complete Sandbox model (diskMountPath and updatedAt were not retained).
        model = AdvancedConfigs.model_validate(CAPTURED['advancedConfigs'])
        self.assertEqual(model.model_dump(mode='json'), CAPTURED['advancedConfigs'])
        for snake, camel in (('advanced_configs','advancedConfigs'),
                             ('network_allowlist','networkAllowlist'),
                             ('network_denylist','networkDenylist')):
            self.assertEqual(Sandbox.model_fields[snake].alias, camel)


def refused_case(change, reason):
    def test(self):
        self.assert_refused_before_upload(change, reason)
    return test

def advanced(value):
    return lambda row: row.update(advancedConfigs=copy.deepcopy(value))

def policy(key, value):
    return lambda row: row['advancedConfigs']['vmEgressPolicy'].update({key:copy.deepcopy(value)})

CASES = {
    'wrong_architecture': (lambda row: row['advancedConfigs'].update(vm_arch='arm64'), 'Unexpected provider architecture'),
    'null_architecture': (lambda row: row['advancedConfigs'].update(vm_arch=None), 'Unexpected provider architecture'),
    'unknown_advanced_key': (lambda row: row['advancedConfigs'].update(custom=True), 'Unknown provider configuration metadata'),
    'unknown_policy_key': (policy('custom', None), 'Unknown provider configuration metadata'),
    'advanced_array': (advanced([]), 'Invalid provider configuration metadata'),
    'advanced_boolean': (advanced(False), 'Invalid provider configuration metadata'),
    'policy_array': (advanced({'vmEgressPolicy':[]}), 'Invalid provider configuration metadata'),
    'policy_scalar': (advanced({'vmEgressPolicy':'secret'}), 'Invalid provider configuration metadata'),
    'empty_allowlist': (policy('allowlist', []), 'Custom sandbox network policy refused'),
    'custom_allowlist': (policy('allowlist', ['example.test']), 'Custom sandbox network policy refused'),
    'custom_denylist': (policy('denylist', ['example.test']), 'Custom sandbox network policy refused'),
    'malformed_denylist': (policy('denylist', {}), 'Custom sandbox network policy refused'),
    'custom_header_rule': (policy('rules', {'example.test':{'X-Key':'secret'}}), 'Custom sandbox network policy refused'),
    'malformed_header_rule': (policy('rules', []), 'Custom sandbox network policy refused'),
    'proxy': (policy('egressProxy', 'secret'), 'Custom sandbox network policy refused'),
    'empty_proxy_object': (policy('egressProxy', {}), 'Custom sandbox network policy refused'),
    'lan_enabled': (policy('lanEnabled', True), 'Custom sandbox network policy refused'),
    'lan_integer_zero': (policy('lanEnabled', 0), 'Custom sandbox network policy refused'),
    'lan_null': (policy('lanEnabled', None), 'Custom sandbox network policy refused'),
    'accepted_integer_zero': (policy('accepted', 0), 'Invalid provider metadata telemetry'),
    'accepted_null': (policy('accepted', None), 'Invalid provider metadata telemetry'),
    'generation_boolean': (policy('generation', False), 'Invalid provider metadata telemetry'),
    'generation_float': (policy('generation', 0.0), 'Invalid provider metadata telemetry'),
    'generation_string': (policy('generation', '0'), 'Invalid provider metadata telemetry'),
    'generation_oversized': (policy('generation', 2**63), 'Invalid provider metadata telemetry'),
    'applied_generation_boolean': (policy('appliedGeneration', True), 'Invalid provider metadata telemetry'),
    'applied_generation_null': (policy('appliedGeneration', None), 'Invalid provider metadata telemetry'),
    'applied_generation_undersized': (policy('appliedGeneration', -(2**63)-1), 'Invalid provider metadata telemetry'),
    'top_allowlist_empty': (lambda row: row.update(network_allowlist=[]), 'Custom sandbox network policy refused'),
    'top_allowlist_custom': (lambda row: row.update(network_allowlist=['example.test']), 'Custom sandbox network policy refused'),
    'top_denylist_custom': (lambda row: row.update(network_denylist=['example.test']), 'Custom sandbox network policy refused'),
    'top_header_rule_custom': (lambda row: row.update(networkRules={'example.test':{}}), 'Custom sandbox network policy refused'),
    'top_allowlist_alias_conflict': (lambda row: row.update(networkAllowlist=[]), 'Conflicting metadata aliases'),
    'top_denylist_alias_conflict': (lambda row: row.update(networkDenylist=[]), 'Conflicting metadata aliases'),
    'advanced_alias_conflict': (lambda row: row.update(advanced_configs={}), 'Conflicting metadata aliases'),
}
for name, (change, reason) in CASES.items():
    setattr(MetadataTests, 'test_refuses_'+name, refused_case(change, reason))

if __name__ == '__main__':
    unittest.main()
