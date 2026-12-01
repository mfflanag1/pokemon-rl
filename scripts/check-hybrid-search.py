"""Recompute two-searcher scores and audit the saved seat-specific protocol."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import jax
from pokemon_full.policy import distribution
from pokemon_sampling_diagnostic.common import load_cell
from pokemon_sampling_diagnostic.preparation import catalog
from pokemon_structured_policy.features import encode_packed
from pokemon_structured_policy.network import forward


@jax.jit
def policy_scores(parameters, packed, mask):
    logits, _ = forward(parameters, packed)
    return distribution(logits, mask)[0]

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/runs/f50-neural-search-tiebreak-v1'


def read(path):
    return json.loads(path.read_bytes())


def main():
    report = read(RUN/'report.json')
    plan = read(RUN/'plan.json')
    assert hashlib.sha256((RUN/'plan.json').read_bytes()).hexdigest() == report['plan_sha256']
    parameters, _, checkpoint = load_cell(7103, 'control_greedy')
    assert checkpoint['parameter_hash'] == plan['checkpoint']['parameter_hash']
    for filename, sha in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==sha
    cat = catalog()
    roots, opportunities, changed, inference_s, applied = 0,0,0,0.,0
    native_leader, neural_leader = 0,0
    keys = [(i,s) for i in range(64) for s in ('p1','p2')]
    assert keys == [(r['family'],r['candidate']) for r in report['games']]
    counts, policies, latencies, budgets, rates = Counter(), Counter(), Counter(), Counter(), Counter()
    byseat = {s:Counter() for s in ('p1','p2')}
    scores=[]
    for row in report['games']:
        i, side = row['family'],row['candidate']
        family=plan['families'][i]
        folder=RUN/f'{i:02d}-{side}'
        assert read(folder/'result.json')==row
        data=(folder/'events.jsonl').read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['events_sha256']
        error=None
        pending={}
        for line in data.splitlines():
            x=json.loads(line)
            if 'frame' in x:
                frame=x['frame']
                assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
                submitted={r['side']:r for r in frame['submitted']}
                assert pending.keys()==submitted.keys()
                for seat, action in pending.items():
                    assert submitted[seat]['accepted']
                    if 'action' in submitted[seat]:
                        assert submitted[seat]['action']==action
                pending={}
                for s,v in frame['seats'].items():
                    expected = s==side and frame['outcome'] is None and sum(v['mask'])>1
                    assert ('observation' in v)==expected
                    if expected:
                        assert v['observation']['history']['side']==s
                    env=v['input']
                    assert env['side']==s and set(env)=={'schema_version','side','protocol','pending','request_id'}
                    for msg in env['protocol']:
                        assert not msg.startswith('|split|')
                        if msg.startswith('|request|'):
                            request=json.loads(msg[9:])
                            if request and request.get('side'):
                                assert request['side']['id']==s
            elif 'reply' in x and 'action' in x['reply']:
                s=x['side']; d=x['reply']
                name='hybrid' if s==side else 'search'
                assert frame['seats'][s]['input']['request_id']==d['request_id']
                assert 'teacher_policy' in d and d['search_time_ms']==100
                seat=frame['seats'][s]
                assert s not in pending
                pending[s]=d['action']
                if s==side and 'observation' in seat:
                    obs=seat['observation']
                    packed, mask=encode_packed(obs['player'],cat,obs['history'])
                    assert list(mask)==seat['mask']
                    prob=np.asarray(policy_scores(parameters,packed[None],mask[None]))[0]
                    np.testing.assert_allclose(x['scores'],prob,rtol=0,atol=0)
                    applied+=1
                    inference_s+=x['policy_seconds']
                elif s!=side:
                    assert x['scores'] is None
                if d['selection']['kind']=='native-legal-root':
                    audit=d['selection']['audit']
                    retained=audit['retained']
                    assert retained and all(seat['mask'][r['action']] and r['mass']>=audit['threshold'] for r in retained)
                    assert d['action']==audit['decision_action']
                    if s==side:
                        roots+=1
                        native=next(r for r in retained if r['choice']==audit['native_choice'])
                        assert native['action']==audit['native_action']
                        best=max(prob[r['action']] for r in retained)
                        tied=[r for r in retained if prob[r['action']]==best]
                        choice=native if native in tied else tied[0]
                        assert (d['decision'],d['action'])==(choice['choice'],choice['action'])
                        opportunities+=int(len(retained)>1)
                        changed+=int(d['action']!=native['action'])
                        if len(retained)>1:
                            highest=max(r['mass'] for r in retained)
                            native_leader+=int(native['mass']==highest)
                            neural_leader+=int(choice['mass']==highest)
                    else:
                        assert 'native_choice' not in audit
                assert d['configured_search_total_ms']==d['sampled_worlds']*d['per_world_ms']
                if not frame['seats'][s]['mask'][d['action']]:
                    assert row['status']=='failed'
                policies[name]+=1
                latencies[name]+=x['seconds']
                budgets[name]+=d['configured_search_total_ms']
                rates[(name,d['configured_search_total_ms'])]+=1
            elif 'error' in x:
                error=x['error']
        result=frame['outcome']
        if result and result['kind']=='terminal':
            score=result['rewards'][side]
            status={1:'win',0:'loss',.5:'tie'}[score]
        else:
            score=None
            status='failed' if error else 'cutoff'
            assert error==row['error'] and (error or result['kind']=='administrative_cutoff')
        assert row['score']==score and row['status']==status
        counts[status]+=1
        byseat[side][status]+=1
        scores.append(np.nan if score is None else score)
    assert dict(counts)==report['outcomes']
    a=np.array(scores).reshape(64,2)
    lo=np.nan_to_num(a,nan=0).mean(1); hi=np.nan_to_num(a,nan=1).mean(1)
    draws=np.random.default_rng(49001).integers(0,64,(20000,64))
    np.testing.assert_allclose(report['paired_95'],[np.percentile(lo[draws].mean(1),2.5),np.percentile(hi[draws].mean(1),97.5)])
    np.testing.assert_allclose(report['score_bounds'],[lo.mean(),hi.mean()])
    for name,n in policies.items():
        t=report['timings'][name]
        assert n==t['decisions']
        np.testing.assert_allclose([1000*latencies[name]/n,budgets[name]/n],[t['mean_ms'],t['mean_configured_search_ms']])
    audit=dict(outcomes=dict(counts),by_seat=byseat,root_searches=roots,
               opportunities=opportunities,changed_actions=changed,
               native_top_mass_on_close_roots=native_leader,
               neural_top_mass_on_close_roots=neural_leader,
               neural_inferences=applied,policy_seconds=inference_s,
               paired_both_won=int(np.sum(lo==1)),paired_split=int(np.sum(lo==.5)),
               paired_both_lost=int(np.sum(hi==0)),sha256=hashlib.sha256((RUN/'report.json').read_bytes()).hexdigest())
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
