"""Freeze the F53 model and override threshold before the fresh match."""
import hashlib
import json
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

from pokemon_free_turn import ROOT, RUN, HISTORICAL, GROUPS, turns, probability


def fit(rows,prior_only=False):
    keys=sorted({k for r in rows for k in r['features']
                 if not prior_only or k in ('bias','prior_boost','prior_field','prior_recovery')})
    columns={k:i for i,k in enumerate(keys)}
    ii=[]; jj=[]; data=[]
    for i,r in enumerate(rows):
        for k,v in r['features'].items():
            if v and k in columns:
                ii.append(i); jj.append(columns[k]); data.append(v)
    x=csr_matrix((data,(ii,jj)),shape=(len(rows),len(keys)))
    y=np.array([r['label'] for r in rows])
    penalty=np.full(len(keys),4.); penalty[columns['bias']]=0.
    def objective(w):
        z=x@w
        return (np.logaddexp(0,z).sum()-y@z+.5*np.sum(penalty*w*w),
                x.T@(expit(z)-y)+penalty*w)
    result=minimize(objective,np.zeros(len(keys)),jac=True,method='L-BFGS-B',options={'maxiter':500})
    if not result.success: raise ValueError(result.message)
    return dict(zip(keys,map(float,result.x)))


def main():
    train=[]; calibration=[]
    for source in HISTORICAL:
        path=ROOT/'artifacts/runs'/source
        report=json.loads((path/'report.json').read_bytes())
        for game in report['games']:
            name=f"{game['family']:02d}-{game['candidate']}"
            assert hashlib.sha256((path/name/'events.jsonl').read_bytes()).hexdigest()==game['events_sha256']
            target=calibration if game['family']%4==0 else train
            target.extend({k:r[k] for k in ['features','label','eligible']} for r in turns(path,name))
    model=fit(train)
    simple=fit(train,True)
    p0=float(np.mean([r['label'] for r in train]))
    eligible=[probability(model,r['features']) for r in calibration if r['eligible']]
    threshold=max(p0,float(np.quantile(eligible,.75)))
    payload=dict(weights=model,prior_baseline=simple,base_rate=p0,threshold=threshold,
                 train_rows=len(train),calibration_rows=len(calibration),calibration_eligible=len(eligible),
                 train_sources=HISTORICAL,label_groups=GROUPS,rule='search recommends switch, attack retained, forecast >= max(train prevalence, calibration eligible 75th percentile)')
    RUN.mkdir(exist_ok=False)
    with (RUN/'model.json').open('x') as out: json.dump(payload,out,allow_nan=False)
    print({k:v for k,v in payload.items() if k not in ('weights','prior_baseline','label_groups')})


if __name__=='__main__': main()
