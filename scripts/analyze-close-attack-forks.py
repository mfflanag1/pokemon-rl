"""Estimate choice value from F56 terminal outcomes, with team-held-out prediction."""
import importlib
import json
from collections import Counter

import numpy as np

run = importlib.import_module('run-close-attack-forks')
out, read, save = run.OUT, run.fork.read, run.fork.save


def outcomes(cases):
    bounds, scores = [], []
    counts = Counter()
    for c in cases:
        diff = []
        paired = []
        for rep in (0, 1):
            a, b = [read(out/c['id']/f'{rep}-{branch}'/'result.json') for branch in ('stay','switch')]
            assert a['rng'] == b['rng']
            other = 'p1' if c['side'] == 'p2' else 'p2'
            assert a['fork_actions'].get(other) == b['fork_actions'].get(other)
            assert a['fork_actions'][c['side']] == c['stay'] and b['fork_actions'][c['side']] == c['switch']
            def score(r):
                o = r['outcome']
                return o['rewards'][c['side']] if o['kind'] == 'terminal' else None
            s, t = score(a), score(b)
            paired.append([s,t])
            counts['unresolved' if None in (s,t) else 'attack_only' if s>t else 'switch_only' if s<t else 'same'] += 1
            diff.append([(0 if s is None else s)-(1 if t is None else t),
                         (1 if s is None else s)-(0 if t is None else t)])
        scores.append(paired)
        bounds.append(np.mean(diff,axis=0))
    return np.array(bounds), scores, dict(counts)


def evaluation(mask, attack, bounds, family):
    """Cluster-bootstrap the entire pre-fixed policy on its evaluation families."""
    y, action = bounds[mask], attack[mask]
    ids, inv = np.unique(family[mask],return_inverse=True)
    draws = np.random.default_rng(56003).multinomial(len(ids),np.full(len(ids),1/len(ids)), size=20000)
    def aggregate(vals):
        return np.bincount(inv,weights=vals,minlength=len(ids))
    def stat(values, include):
        den = aggregate(include)
        num = np.array([aggregate(include*values[:,i]) for i in (0,1)]).T
        if den.sum()==0: return None
        with np.errstate(invalid='ignore',divide='ignore'):
            return num.sum(0)/den.sum(), (draws@num)/(draws@den)[:,None]
    def serialize(pair):
        if pair is None: return None
        point, boot = pair
        return dict(bounds=point.tolist(), ci95=[float(np.nanquantile(boot[:,0],.025)),float(np.nanquantile(boot[:,1],.975))])
    all_pos = np.ones(len(y))
    yes, no = stat(y,action), stat(y,~action)
    lift = None
    if yes is not None and no is not None:
        lift = (yes[0]-no[0][::-1],yes[1]-no[1][:,::-1])
    return dict(n=len(y), families=len(ids),flagged=int(action.sum()),
                all_attack_vs_switch=serialize(stat(y,all_pos)), in_flagged=serialize(yes),
                in_unflagged=serialize(no), selection_lift=serialize(lift),
                policy_vs_switch=serialize(stat(action[:,None]*y,all_pos)),
                policy_vs_attack=serialize(stat((~action)[:,None]*(-y[:,::-1]),all_pos)))


def main():
    plan = read(out/'plan.json')
    cases = plan['cases']
    assert read(out/'finished.json')['branches'] == 4*len(cases) == 772
    assert read(out/'replay.json') == dict(verified_positions=193,verified_branches=772)
    names = plan['features']
    family = np.array([c['family'] for c in cases])
    train = np.isin(family,plan['train_families'])
    test = np.isin(family,plan['test_families'])
    assert np.all(train ^ test)
    X = np.array([[c['inputs'][k] for k in names] for c in cases])
    assert np.isfinite(X).all()
    bounds, scores, counts = outcomes(cases)
    # Unresolved branches receive half a win during fitting only. Report worst/best bounds at evaluation.
    y = bounds[train].mean(axis=1)
    ranked = []
    for j,k in enumerate(names):
        for threshold in np.unique(np.quantile(X[train,j],[.25,.5,.75])):
            for lower in (True,False):
                rule = X[train,j]<=threshold if lower else X[train,j]>threshold
                if min(rule.sum(),len(rule)-rule.sum()) < max(12,.2*train.sum()): continue
                ranked.append(dict(feature=k, threshold=float(threshold), at_most=lower,
                                   train_gain=float(np.mean(rule*y))))
    best = max(ranked,key=lambda r:r['train_gain'])
    col = X[:,names.index(best['feature'])]
    selected = col<=best['threshold'] if best['at_most'] else col>best['threshold']
    t = X[train]
    mean, sd = t.mean(0), t.std(0)
    sd[sd < 1e-8] = 1.
    z = (X-mean)/sd
    zt = z[train]
    w = np.linalg.solve(zt.T@zt+np.eye(len(names))*.25*len(y),zt.T@(y-y.mean()))
    ridge = y.mean()+z@w
    frozen = np.array([c['historical_gain']>=.02 for c in cases])
    all_rows = np.ones(len(cases),dtype=bool)
    summary = dict(counts=counts, branch_wins={b:sum(s[i]==1 for pairs in scores for s in pairs)
                   for i,b in enumerate(('attack','switch'))},branch_ties=sum(v==.5 for pairs in scores for pair in pairs for v in pair),
                   unresolved_branches=sum(v is None for pairs in scores for pair in pairs for v in pair),
                   overall=evaluation(all_rows,all_rows,bounds,family)['all_attack_vs_switch'],
                   train_positions=int(train.sum()),train_families=len(plan['train_families']),rule=best,
                   rules_considered=len(ranked),
                   primary_holdout=evaluation(test,selected,bounds,family),
                   ridge_holdout=evaluation(test,ridge>0,bounds,family),
                   historical_f54=evaluation(all_rows,frozen,bounds,family),
                   recorded_positions=[dict(id=c['id'],family=c['family'],holdout=bool(test[i]),scores=scores[i],
                      simple_flag=bool(selected[i]),ridge_score=float(ridge[i]),f54_gain=c['historical_gain'])
                      for i,c in enumerate(cases)],training_candidates=ranked)
    save(out/'analysis.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('recorded_positions','training_candidates')},indent=2))


if __name__=='__main__':
    main()
