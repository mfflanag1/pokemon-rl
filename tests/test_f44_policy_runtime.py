"""Real frozen checkpoint qualification; synthetic sequence, zero battle games."""
import json
from pathlib import Path
import time
import unittest
import numpy as np
import torch
from pokemon_metamon_runtime.runtime import KakunaRuntime, CHECKPOINT, state_digest
from test_f44_metamon_runtime import adapter, packets, through

class FrozenRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=KakunaRuntime(); cls.prepared=[]
        for index in (1,2,4,20):
            a=adapter();cls.prepared.append(a.prepare(through(a,packets(),index)))
        cls.metrics={'load_seconds':cls.r.load_seconds,'tensor_keys':cls.r.tensor_keys,
                     'tensor_elements':cls.r.tensor_elements,'initial_state_hash':cls.r.initial_state_hash}

    def test_full_prefix_agrees_with_rolling_cache_beyond_capacity(self):
        r=self.r;e=r.episode(44261109); inputs=[];rl2=[];cached=[];started=time.perf_counter()
        # Includes both window boundaries and native cache roll at 128 slots.
        for i in range(132):
            p=self.prepared[i%len(self.prepared)]
            inputs.append(p.observation)
            x=np.zeros(14,np.float32);x[0]=p.reward
            if e.previous_action is not None:x[1+e.previous_action]=1
            rl2.append(x);result=e.step(p);cached.append(result['probabilities'])
            self.assertEqual(result['cache_length_after'],min(i+1,127))
            self.assertEqual(result['timestep'],i)
        obs={k:torch.from_numpy(np.stack([x[k] for x in inputs])).unsqueeze(0) for k in inputs[0]}
        with torch.inference_mode():
            r.policy.get_actions(obs=obs,rl2s=torch.from_numpy(np.stack(rl2)).unsqueeze(0),
                time_idxs=torch.arange(132).reshape(1,132,1),hidden_state=None,sample=False)
        reference=r.last_probabilities[0,:,-1].float().numpy()
        delta=np.abs(np.asarray(cached)-reference)
        # Declared numerical tolerance, not sampled-action identity or GPU parity.
        self.assertLessEqual(float(delta.max()),0.002)
        self.assertLessEqual(float(delta.sum(-1).max()/2),0.005)
        self.metrics.update(sequence_tokens=132,cache_capacity=128,attention_positions=97,
            max_probability_abs_error=float(delta.max()),max_total_variation=float(delta.sum(-1).max()/2),
            sequence_seconds=time.perf_counter()-started,verified_state_hash=r.verify_frozen())

    def test_fresh_episode_resets_cache_previous_action_time_and_rng(self):
        r=self.r;p=self.prepared[0]
        a=r.episode(55); first=a.step(p);a.step(self.prepared[1]);a.step(self.prepared[2])
        b=r.episode(55);again=b.step(p)
        for key in ('native_action','probabilities','timestep','reward_input','previous_native_action','cache_length_after'):
            self.assertEqual(first[key],again[key])
        self.assertEqual(again['previous_native_action'],None);self.assertEqual(again['timestep'],0)
        self.assertEqual(r.verify_frozen(),r.initial_state_hash)

    def test_previous_action_reward_input_and_rng_isolation(self):
        e=self.r.episode(71);global_rng=torch.get_rng_state().clone()
        x=e.step(self.prepared[0]);y=e.step(self.prepared[1])
        self.assertTrue(torch.equal(global_rng,torch.get_rng_state()))
        self.assertEqual(y['previous_native_action'],x['native_action'])
        self.assertEqual(y['reward_input'],float(self.prepared[1].reward))
        self.assertEqual(y['timestep'],1)
        self.assertEqual(self.r.verify_frozen(),self.r.initial_state_hash)
        with self.assertRaises(ValueError):e.step(None)

if __name__=='__main__':
    import hashlib,sys,traceback
    started=time.perf_counter();suite=unittest.defaultTestLoader.loadTestsFromTestCase(FrozenRuntime)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    record={'status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'elapsed_seconds':time.perf_counter()-started,
        'metrics':getattr(FrozenRuntime,'metrics',{}),'battle_games':0,'optimizer_steps':0}
    root=Path(__file__).resolve().parents[1]
    record['sources']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),root/'python/pokemon_metamon_runtime/runtime.py',root/'python/pokemon_metamon_runtime/attention.py',root/'tests/test_f44_metamon_runtime.py']}
    with Path(sys.argv[1]).open('x') as f:json.dump(record,f,indent=2)
    sys.exit(not result.wasSuccessful())
