"""Paired student/teacher comparison and Fieller interval on shared team families."""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

RUN=Path(__file__).resolve().parents[1]/'artifacts/runs/f60-search-student-v1'


def read(name): return json.loads((RUN/name).read_bytes())


def main():
    rows=read('report.json')['games']
    verified=read('verification.json')['arms']
    plan=read('plan.json')
    scores=np.full((plan['pairs'],2,2),np.nan)
    seen=set()
    for row in rows:
        coord=(row['family'],plan['arms'].index(row['arm']),('p1','p2').index(row['candidate']))
        assert coord not in seen
        seen.add(coord); scores[coord]=np.nan if row['score'] is None else row['score']
    assert len(seen)==scores.size
    for i,arm in enumerate(plan['arms']):
        assert int(np.sum(scores[:,i]==1))==verified[arm]['wins']
    lower=np.nan_to_num(scores,nan=0.).mean(2)
    upper=np.nan_to_num(scores,nan=1.).mean(2)
    rng=np.random.default_rng(60005)
    ids=rng.integers(len(scores),size=(20000,len(scores)))
    dlo=lower[:,0]-upper[:,1]; dhi=upper[:,0]-lower[:,1]
    output=dict(student_minus_teacher_bounds=[dlo.mean(),dhi.mean()],
                student_minus_teacher_ci95=[np.quantile(dlo[ids].mean(1),.025),np.quantile(dhi[ids].mean(1),.975)],
                ratio=None,ratio_ci95=None)
    missing=np.argwhere(np.isnan(scores))
    assert len(missing)<=8, 'Too many unresolved branches for endpoint enumeration'
    ratios=[]; intervals=[]
    for endpoints in product((0.,1.),repeat=len(missing)):
        resolved=scores.copy()
        for ijk,v in zip(missing,endpoints): resolved[tuple(ijk)]=v
        paired=resolved.mean(2)-.5
        a,b=paired.mean(0)
        cov=np.cov(paired.T)/len(scores)
        z2=1.96**2
        A=b*b-z2*cov[1,1]; B=-2*(a*b-z2*cov[0,1]); C=a*a-z2*cov[0,0]
        if b>0: ratios.append(a/b)
        if A>0 and B*B>=4*A*C and b>0:
            root=math.sqrt(B*B-4*A*C)
            intervals.append([(-B-root)/(2*A),(-B+root)/(2*A)])
    if len(ratios)==2**len(missing): output['ratio_bounds']=[min(ratios),max(ratios)]
    if len(intervals)==2**len(missing): output['ratio_ci95']=[min(x[0] for x in intervals),max(x[1] for x in intervals)]
    if not len(missing) and ratios: output['ratio']=ratios[0]
    for arm,report in verified.items():
        latency=report['latency']; bot=latency['longer']['active']['mean_ms']; control=latency['current']['active']['mean_ms']
        output[arm+'_speed_ratio']=bot/control
        output[arm+'_added_ms']=bot-control
    with (RUN/'retention.json').open('x') as f: json.dump(output,f,allow_nan=False)
    print(json.dumps(output))


if __name__=='__main__': main()
