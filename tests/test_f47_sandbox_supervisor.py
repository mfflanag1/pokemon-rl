"""Offline-only lifecycle, gateway, archive and immutable-input qualification."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('f47_sandbox',ROOT/'scripts/prime-cpu-sandbox-supervisor.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
REAL_API = M.API

class Clock:
    def __init__(self):self.value=M.epoch("2026-11-14T12:00:00Z")
    def now(self):return self.value
    def sleep(self,t):self.value+=t

class FakeAPI:
    def __init__(self,clock,plan):
        self.clock,self.plan=clock,plan
        self.creates=0;self.deletes=0;self.uploads=[];self.execs=[];self.row=None
        self.ambiguous=False;self.bad_resource=False;self.fail_export=False;self.delete_failures=0;self.get_failure=False
        self.launches=0;self.exit_code=0;self.body=None
        self.export_data=self.archive()
    @staticmethod
    def archive():
        out=io.BytesIO()
        with tarfile.open(fileobj=out,mode='w:gz') as tar:
            data=b'{"status":"fake"}\n';info=tarfile.TarInfo('output/report.json');info.size=len(data);info.mode=0o600
            tar.addfile(info,io.BytesIO(data))
        return out.getvalue()
    def whoami(self):return {'data':{'id':self.plan['owner_user_id'],'scope':{'sandbox':{'read':True,'write':True}}}}
    def listing(self):return [copy.deepcopy(self.row)] if self.row else []
    def create(self,body):
        self.creates+=1;self.body=copy.deepcopy(body)
        self.row=dict(body,id='owned-sandbox',user_id=self.plan['owner_user_id'],created_at=M.utc(self.clock.now()),status='RUNNING')
        if self.bad_resource:self.row['cpu_cores']=16
        if self.ambiguous:raise TimeoutError('FAKE_SECRET_CREATE_RESPONSE')
        return copy.deepcopy(self.row)
    def get(self,sid):
        if self.get_failure:raise M.RemoteFailure(503)
        return copy.deepcopy(self.row)
    def delete(self,sid):
        assert sid=='owned-sandbox';self.deletes+=1
        if self.delete_failures:
            self.delete_failures-=1;raise M.RemoteFailure(503)
        self.row['status']='TERMINATED';self.row['terminated_at']=M.utc(self.clock.now())
    def upload(self,sid,local,remote,timeout):self.uploads.append((str(local),remote))
    def execute(self,sid,command,timeout):
        self.execs.append(command)
        if 'platform.system()' in command:
            return dict(exit_code=0,stderr='',stdout=json.dumps(dict(system='Linux',machine='x86_64',cpus=8,memory_bytes=32*1024**3,bits=64,python=[3,11],tools={k:True for k in ('bash','tar','xz','gzip','git','ps','timeout','sha256sum','nohup')},ssl=True,https_ca_count=100,bin_ps=True)))
        if command.startswith('mkdir '+M.CONTROL+'/started'):
            self.launches+=1
        if 'f.exists()' in command:
            return dict(exit_code=0,stderr='',stdout=json.dumps(dict(started=True,exit_code=self.exit_code)))
        if command.startswith('sha256sum '+M.CONTROL):
            return dict(exit_code=0,stderr='',stdout=hashlib.sha256(self.export_data).hexdigest()+'  output.tar.gz')
        return dict(exit_code=0,stderr='',stdout='')
    def download(self,sid,remote,local,timeout):
        if self.fail_export:raise OSError('FAKE_SECRET_DOWNLOAD')
        Path(local).write_bytes(self.export_data)

class SupervisorTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name).resolve();self.clock=Clock()
        original=json.loads((ROOT/'artifacts/reviews/f47-prime-cpu-ssh-repair-v8/supervisor-plan-v8.json').read_text())
        self.plan=dict(schema=M.SCHEMA,purpose=M.PURPOSE,supervisor_sha256=M.sha(M.__file__),owner_user_id='test-user',image=M.IMAGE,
                       resources=copy.deepcopy(M.RESOURCES),limits=copy.deepcopy(M.LIMITS),payload=original['payload'],runner_plan=original['runner_plan'],state_directory=str(self.path/'state'),price_quote_expires_at_utc=M.PRICE_EXPIRES,team_id=None,volumes=[],checkpoints=[])
        self.approval=dict(user_approved=True,private_payload_upload_approved=True,purpose=M.PURPOSE,plan_sha256='plan-hash',max_total_usd=3,
                           acknowledge_unverified_provider_ttl=True,acknowledge_no_provider_hard_cap=True,user_instruction_reference='Synthetic offline test; no spending authorization',
                           approved_at_utc=M.utc(self.clock.now()-1),launch_before_utc=M.utc(self.clock.now()+899),hard_deadline_utc=M.utc(self.clock.now()+7199))
        self.api=FakeAPI(self.clock,self.plan)
        self.s=M.Supervisor(self.plan,'plan-hash',self.approval,'approval-hash',self.api,self.clock)
        self.guard=patch.object(M,'API',side_effect=AssertionError('Live API forbidden'));self.guard.start();self.addCleanup(self.guard.stop)
    def test_success_one_create_fixed_request_output_then_termination(self):
        result=self.s.run()
        self.assertEqual(result['status'],'finished_pending_evidence_verification')
        self.assertEqual((self.api.creates,self.api.launches,self.api.deletes),(1,1,1))
        self.assertTrue(result['export_succeeded']);self.assertTrue(result['termination_confirmed'])
        self.assertEqual(self.api.body['timeout_minutes'],120);self.assertEqual(self.api.body['arch'],'amd64');self.assertIs(self.api.body['vm'],True)
        self.assertIsNone(self.api.body['team_id']);self.assertEqual(self.api.body['volumes'],[])
        self.assertNotIn('start_command',self.api.body);self.assertNotIn('checkpoint_id',self.api.body)
        self.assertEqual(len(self.api.uploads),2)
        self.assertEqual(self.api.uploads[0][1],M.REMOTE+'/payload.tar')
    def test_missing_approval_no_post(self):
        self.approval['user_approved']=False
        with self.assertRaises(M.Refused):self.s.run()
        self.assertEqual(self.api.creates,0)
    def test_upload_consent_required_before_post(self):
        self.approval['private_payload_upload_approved']=False
        with self.assertRaises(M.Refused):self.s.run()
        self.assertEqual(self.api.creates,0)
    def test_exact_plan_binding_before_post(self):
        self.approval['plan_sha256']='other'
        with self.assertRaises(M.Refused):self.s.run()
        self.assertEqual(self.api.creates,0)
    def test_expired_approval_no_post(self):
        self.approval['launch_before_utc']=M.utc(self.clock.now()-1)
        with self.assertRaises(M.Refused):self.s.run()
        self.assertEqual(self.api.creates,0)
    def test_long_launch_window_or_lifetime_refused(self):
        for key,offset in [('launch_before_utc',901),('hard_deadline_utc',7201)]:
            a=copy.deepcopy(self.approval);a[key]=M.utc(self.clock.now()+offset)
            with self.subTest(key=key),self.assertRaises(M.Refused):M.validate_approval(self.plan,'plan-hash',a,self.clock.now())
    def test_bad_resource_terminated_before_upload(self):
        self.api.bad_resource=True;result=self.s.run()
        self.assertEqual(self.api.uploads,[]);self.assertTrue(result['termination_confirmed']);self.assertEqual(self.api.launches,0)
    def test_all_critical_resource_readbacks_fail_closed(self):
        row=self.api.create(M.create_body(self.plan,dict(name='x',idempotency_key='y')))
        for key,value in [('cpu_cores',16),('memory_gb',64),('disk_size_gb',5),('gpu_count',1),('timeout_minutes',240),('vm',False),('docker_image','unbound'),('volumes',[{}]),('team_id','team'),('start_command',{'executable':'sh'}),('idle_timeout_minutes',10)]:
            changed=copy.deepcopy(row);changed[key]=value
            with self.subTest(key=key),self.assertRaises(M.Refused):M.resources(changed,self.plan)
    def test_ambiguous_create_reconciles_exact_same_instance_no_retry(self):
        self.api.ambiguous=True;result=self.s.run()
        self.assertTrue(result['termination_confirmed']);self.assertEqual(self.api.creates,1);self.assertEqual(self.api.launches,1)
        self.assertNotIn('FAKE_SECRET',(self.s.directory/'journal.jsonl').read_text())
    def test_wrong_owner_before_upload_and_never_delete_other_user(self):
        original=self.api.create
        def create(body):original(body);self.api.row['user_id']='other';return self.api.row
        self.api.create=create;result=self.s.run()
        self.assertEqual(self.api.uploads,[]);self.assertEqual(self.api.deletes,0);self.assertTrue(result['manual_cleanup_required'])
    def test_failed_export_does_not_block_delete(self):
        self.api.fail_export=True;result=self.s.run()
        self.assertTrue(result['termination_confirmed']);self.assertFalse(result.get('export_succeeded',False));self.assertEqual(self.api.deletes,1)
        self.assertNotIn('FAKE_SECRET',(self.s.directory/'journal.jsonl').read_text())
    def test_delete_retries_bounded(self):
        self.api.delete_failures=2;result=self.s.run()
        self.assertTrue(result['termination_confirmed']);self.assertEqual(self.api.deletes,3)
    def test_status_read_failure_still_attempts_owned_delete(self):
        self.api.get_failure=True;result=self.s.run()
        self.assertGreater(self.api.deletes,0);self.assertTrue(result['manual_cleanup_required'])
    def test_recovery_exports_deletes_only_never_runs_or_creates(self):
        self.api.delete_failures=1000;result=self.s.run();self.assertTrue(result['manual_cleanup_required'])
        before=(self.api.creates,self.api.launches,len(self.api.uploads));self.api.delete_failures=0
        recovered=self.s.run(recovering=True)
        self.assertTrue(recovered['termination_confirmed']);self.assertFalse(recovered['manual_cleanup_required']);self.assertEqual(before,(self.api.creates,self.api.launches,len(self.api.uploads)))
    def test_duplicate_state_cannot_launch(self):
        self.s.run()
        with self.assertRaises(FileExistsError):self.s.run()
        self.assertEqual(self.api.creates,1)
    def test_command_response_loss_does_not_relaunch(self):
        original=self.api.execute
        def execute(sid,command,timeout):
            result=original(sid,command,timeout)
            if command.startswith('mkdir '+M.CONTROL+'/started'):raise TimeoutError('FAKE_SECRET_COMMAND')
            return result
        self.api.execute=execute;result=self.s.run()
        self.assertTrue(result['workload_passed']);self.assertEqual(self.api.launches,1)
    def test_bootstrap_failure_cleanup_preserves_exit(self):
        self.api.exit_code=2;result=self.s.run()
        self.assertFalse(result['workload_passed']);self.assertEqual(result['workload_exit_code'],2);self.assertTrue(result['termination_confirmed'])
    def test_runtime_capacity_mismatch_no_upload(self):
        original=self.api.execute
        def execute(sid,cmd,timeout):
            result=original(sid,cmd,timeout)
            if 'platform.system()' in cmd:
                value=json.loads(result['stdout']);value['cpus']=4;result['stdout']=json.dumps(value)
            return result
        self.api.execute=execute;result=self.s.run()
        self.assertEqual(self.api.uploads,[]);self.assertTrue(result['termination_confirmed'])
    def test_raw_provider_fields_and_tokens_never_journaled(self):
        original=self.api.create
        def create(body):row=original(body);row['gatewayAuth']={'token':'FAKE_SECRET'};return row
        self.api.create=create;self.s.run()
        self.assertNotIn('FAKE_SECRET',(self.s.directory/'state.json').read_text()+(self.s.directory/'journal.jsonl').read_text())
    def test_exact_payload_and_runner_bindings(self):
        M.validate_plan(self.plan)
        self.assertEqual(M.sha(self.plan['payload']['path']),M.PAYLOAD_SHA)
        self.assertEqual(M.sha(self.plan['runner_plan']['path']),M.RUNNER_SHA)
        for name in ('payload','runner_plan'):
            p=copy.deepcopy(self.plan);p[name]['sha256']='0'*64
            with self.assertRaises(M.Refused):M.validate_plan(p)
    def test_offline_check_never_constructs_client(self):
        plan=self.path/'plan.json';M.save(plan,self.plan,True)
        self.assertEqual(M.main(['check','--plan',str(plan)]),0)
    def test_no_approval_cli_cannot_construct_client(self):
        plan=self.path/'plan.json';M.save(plan,self.plan,True)
        with self.assertRaises(M.Refused):M.main(['launch','--plan',str(plan)])
    def test_camel_and_snake_documented_aliases_conflicts_refused(self):
        self.assertEqual(M.field({'cpuCores':8},'cpu_cores','cpuCores'),8)
        with self.assertRaises(M.Refused):M.field({'cpu_cores':8,'cpuCores':16},'cpu_cores','cpuCores')
    def test_raw_create_has_no_sdk_create_or_retry(self):
        client=object.__new__(REAL_API);calls=[]
        response=SimpleNamespace(status_code=200,json=lambda:{'id':'synthetic'})
        client.client=SimpleNamespace(base_url='https://api.primeintellect.ai',client=SimpleNamespace(request=lambda *a,**kw:(calls.append((a,kw)) or response)))
        self.assertEqual(client.create({'idempotency_key':'bound'}),{'id':'synthetic'})
        self.assertEqual(len(calls),1);self.assertEqual(calls[0][0][0],'POST');self.assertEqual(calls[0][1]['json']['idempotency_key'],'bound')
    def test_whole_call_timeout_clears_timer(self):
        start=time.monotonic()
        with self.assertRaises(TimeoutError):
            with M.bounded(.02):time.sleep(.5)
        self.assertLess(time.monotonic()-start,.3);self.assertEqual(M.signal.getitimer(M.signal.ITIMER_REAL)[0],0)

    def test_sdk_control_routes_and_history_pagination_are_exact(self):
        api=object.__new__(REAL_API);api.owner='test-user';calls=[]
        pages=[{'sandboxes':[{'id':'active'}],'has_next':True,'next_cursor':'next'},
               {'sandboxes':[{'id':'old'}],'hasNext':False,'next_cursor':None}]
        def request(method,path,**kwargs):
            calls.append((method,path,kwargs))
            if path=='/user/whoami':return {'data':{'id':'test-user'}}
            return pages.pop(0)
        api.request=request
        self.assertEqual(api.whoami()['data']['id'],'test-user')
        self.assertEqual([r['id'] for r in api.listing()],['active','old'])
        self.assertEqual(calls[0],('GET','/user/whoami',{}))
        self.assertEqual(calls[1],('GET','/sandbox',{'params':{'user_id':'test-user','per_page':100}}))
        self.assertEqual(calls[2][2]['params']['cursor'],'next')
        self.assertNotIn('is_active',calls[1][2]['params'])
    def test_stale_price_and_changed_plan_expiry_refused(self):
        changed=copy.deepcopy(self.plan);changed['price_quote_expires_at_utc']='2027-01-01T00:00:00Z'
        with self.assertRaises(M.Refused):M.validate_plan(changed)
        now=M.epoch(M.PRICE_EXPIRES);a=copy.deepcopy(self.approval)
        a.update(approved_at_utc=M.utc(now-1),launch_before_utc=M.utc(now+100),hard_deadline_utc=M.utc(now+7000))
        with self.assertRaisesRegex(M.Refused,'price quote expired'):M.validate_approval(self.plan,'plan-hash',a,now)
    def test_recovery_rejects_tampered_create_name_body_or_deadline(self):
        self.api.delete_failures=1000;self.s.run()
        original=M.read(self.s.directory/'state.json');before=self.api.creates
        for key,value in [('name','f47-sandbox-another'),('create_body_sha256','0'*64),('hard_deadline_utc',M.utc(self.clock.now()+100000))]:
            state=copy.deepcopy(original);state[key]=value;M.save(self.s.directory/'state.json',state)
            with self.subTest(key=key),self.assertRaises(M.Refused):self.s.run(recovering=True)
        self.assertEqual(self.api.creates,before)
    def test_runtime_code_compiles_and_admitted_evidence_excludes_raw_fields(self):
        compile(M.RUNTIME_CODE,'runtime-preflight','exec')
        result=self.s.run();evidence=result['admitted_resource']
        self.assertEqual(evidence['cpu_cores'],8);self.assertEqual(evidence['timeout_minutes'],120)
        self.assertEqual(evidence['image'],M.IMAGE)
        self.assertFalse(set(evidence)&{'gatewayAuth','environment_vars','secrets','error_message'})
    def test_clock_cannot_move_backward_on_wall_clock_reset(self):
        with patch.object(M.time,'time',side_effect=[1000,999,998]),patch.object(M.time,'monotonic',side_effect=[10,11,12]):
            clock=M.Clock();self.assertEqual(clock.now(),1001);self.assertEqual(clock.now(),1002)
    def test_payload_archive_inventory_and_executable_modes_are_preserved(self):
        with tarfile.open(self.plan['payload']['path'],'r:gz') as tar:
            manifest=json.load(tar.extractfile('payload-manifest.json'))
            regular={m.name:m for m in tar.getmembers() if m.isfile()}
            self.assertEqual(set(regular),set(manifest['files'])|{'payload-manifest.json'})
            self.assertFalse(any(m.issym() or m.islnk() for m in tar.getmembers()))
            for name,item in manifest['files'].items():
                self.assertEqual(regular[name].size,item['size_bytes'])
                self.assertEqual(regular[name].mode,item['mode'])

    def test_provider_naive_timestamp_compatibility_is_explicit_in_evidence(self):
        original=self.api.create
        def create(body):
            row=original(body);self.api.row['created_at']=row['created_at'].replace('+00:00','');return copy.deepcopy(self.api.row)
        self.api.create=create;result=self.s.run()
        self.assertTrue(result['workload_passed'])
        self.assertFalse(result['admitted_resource']['provider_created_timezone_explicit'])
        self.assertEqual(result['admitted_resource']['naive_provider_timestamp_assumption'],'UTC when timezone omitted')
        stamp,explicit=M.provider_timestamp('2026-11-14T13:00:00+01:00')
        self.assertTrue(explicit);self.assertEqual(stamp,M.epoch('2026-11-14T12:00:00Z'))
    def test_approval_timezone_is_explicit_utc_only(self):
        for stamp in ('2026-11-14T12:00:00','2026-11-14T13:00:00+01:00'):
            with self.subTest(stamp=stamp),self.assertRaises(M.Refused):M.epoch(stamp)
    def test_bad_direct_response_creation_time_refuses_work_but_retains_owned_cleanup(self):
        original=self.api.create
        def create(body):
            row=original(body);self.api.row['created_at']='unparseable';return copy.deepcopy(self.api.row)
        self.api.create=create;result=self.s.run()
        self.assertFalse(result['workload_passed']);self.assertEqual(self.api.uploads,[])
        self.assertTrue(result['termination_confirmed']);self.assertEqual(self.api.deletes,1)

    def test_cleanup_final_call_exhaustion_still_persists_manual_cleanup(self):
        original=self.api.get
        def exhaust(sid):
            row=original(sid);self.clock.value+=500;return row
        self.api.get=exhaust;result=self.s.run()
        self.assertTrue(result['manual_cleanup_required'])
        self.assertEqual(result['status'],'failed_or_inconclusive')
        self.assertTrue((self.s.directory/'state.json').exists())
    def test_failed_runtime_and_resource_keep_safe_diagnostic_observations(self):
        self.api.bad_resource=True;result=self.s.run()
        self.assertEqual(result['resource_observation']['cpu_cores'],16)
        records=[json.loads(x) for x in (self.s.directory/'journal.jsonl').read_text().splitlines()]
        self.assertIn('Sandbox resource contract mismatch',[x.get('reason') for x in records])
        observed=M.runtime_observation(dict(system='FAKE_SECRET',machine='x86_64',cpus=4,memory_bytes=2**35,tools={'git':False,'FAKE_SECRET':True},secret='FAKE_SECRET'))
        self.assertEqual(observed['cpus'],4);self.assertFalse(observed['tools']['git'])
        self.assertNotIn('FAKE_SECRET',json.dumps(observed))
    def test_only_whitelisted_source_owned_reasons_are_journaled(self):
        self.s.directory.mkdir();self.s.error('test',M.Refused('FAKE_SECRET'))
        self.s.error('test',M.RemoteFailure(500))
        self.s.error('test',M.Refused('Sandbox resource contract mismatch'))
        raw=(self.s.directory/'journal.jsonl').read_text()
        self.assertNotIn('FAKE_SECRET',raw)
        self.assertIn('Sandbox resource contract mismatch',raw)

    def test_late_wake_still_attempts_bounded_owned_delete_without_export(self):
        original=self.api.execute
        def late(sid,command,timeout):
            result=original(sid,command,timeout)
            if 'f.exists()' in command:
                self.clock.value=M.epoch(self.approval['hard_deadline_utc'])+10
            return result
        self.api.execute=late;result=self.s.run()
        self.assertEqual(self.api.deletes,1);self.assertTrue(result['termination_confirmed'])
        self.assertFalse(result.get('export_attempted',False));self.assertEqual(self.api.creates,1)
        self.assertEqual(self.api.launches,1)

    def test_approval_expiry_during_intent_persist_never_posts(self):
        original=self.s.persist
        def delay():
            original()
            if self.s.state.get('create_intent'):
                self.clock.value=M.epoch(self.approval['launch_before_utc'])+1
        self.s.persist=delay;result=self.s.run()
        self.assertEqual(self.api.creates,0);self.assertFalse(result['create_intent'])
        self.assertFalse(result['manual_cleanup_required']);self.assertTrue(result['termination_confirmed'])

class ArchiveTest(unittest.TestCase):
    def archive(self,member):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root=Path(tmp.name);arc=root/'a.tar'
        with tarfile.open(arc,'w') as t:t.addfile(member,io.BytesIO(b'x'*member.size) if member.isfile() else None)
        return arc,root/'out'
    def test_regular_export_extracted(self):
        m=tarfile.TarInfo('output/a');m.size=1;m.mode=0o600;a,d=self.archive(m);M.safe_extract(a,d);self.assertEqual((d/'output/a').read_bytes(),b'x')
    def test_parent_absolute_and_backslash_paths_refused(self):
        for name in ('../escape','/escape','output/../../escape','output\\escape'):
            a,d=self.archive(tarfile.TarInfo(name))
            with self.subTest(name=name),self.assertRaises(M.Refused):M.safe_extract(a,d)
            self.assertFalse(d.exists())
    def test_links_devices_and_setuid_refused(self):
        for kind in (tarfile.SYMTYPE,tarfile.LNKTYPE,tarfile.CHRTYPE,tarfile.FIFOTYPE):
            m=tarfile.TarInfo('output/x');m.type=kind;m.linkname='/outside';a,d=self.archive(m)
            with self.subTest(kind=kind),self.assertRaises(M.Refused):M.safe_extract(a,d)
        m=tarfile.TarInfo('x');m.mode=0o4755;a,d=self.archive(m)
        with self.assertRaises(M.Refused):M.safe_extract(a,d)
    def test_size_bound_and_exclusive_destination(self):
        m=tarfile.TarInfo('output/x');m.size=3;a,d=self.archive(m)
        with self.assertRaises(M.Refused):M.safe_extract(a,d,max_bytes=2)
        d.mkdir()
        with self.assertRaises(M.Refused):M.safe_extract(a,d)
    def test_once_only_launch_shell_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);remote=root/'payload';control=root/'control';control.mkdir();(remote/'scripts').mkdir(parents=True)
            script=remote/'scripts/bootstrap-prime-cpu-probe.sh';script.write_text('#!/bin/bash\nprintf "run\\n" >> '+str(control/'runs')+'\n')
            with patch.object(M,'REMOTE',str(remote)),patch.object(M,'CONTROL',str(control)):
                command=M.launch_command()
            first=subprocess.run(['/bin/bash','-c',command],capture_output=True,timeout=2)
            second=subprocess.run(['/bin/bash','-c',command],capture_output=True,timeout=2)
            until=time.monotonic()+2
            while not (control/'exit-code').exists() and time.monotonic()<until:time.sleep(.01)
            self.assertEqual(first.returncode,0);self.assertEqual(second.returncode,75);self.assertEqual((control/'runs').read_text(),'run\n')

if __name__=='__main__':unittest.main()
