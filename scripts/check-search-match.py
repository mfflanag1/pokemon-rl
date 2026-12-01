"""Recompute two-searcher scores and audit the saved seat-specific protocol."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/runs/f49-search-match-v1'


def read(path):
    return json.loads(path.read_bytes())


def main():
    report = read(RUN/'report.json')
    plan = read(RUN/'plan.json')
    assert hashlib.sha256((RUN/'plan.json').read_bytes()).hexdigest() == report['plan_sha256']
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
        for line in data.splitlines():
            x=json.loads(line)
            if 'frame' in x:
                frame=x['frame']
                assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
                for s,v in frame['seats'].items():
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
                name='maxcalibur' if s==side else 'foul_play'
                assert frame['seats'][s]['input']['request_id']==d['request_id']
                assert ('teacher_policy' in d)==(name=='maxcalibur') and d['search_time_ms']==100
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
    print(dict(counts), byseat, rates)


if __name__=='__main__':
    main()
