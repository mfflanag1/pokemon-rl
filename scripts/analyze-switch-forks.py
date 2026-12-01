"""Summarize matched continuation outcomes, preserving original-team clustering."""
from collections import Counter
import importlib
import json

import numpy as np

forks = importlib.import_module('run-switch-forks')
OUT = forks.OUT


def score(branch, side):
    result = branch['outcome']
    return result['rewards'][side] if result['kind']=='terminal' else None


def bounds(x):
    return (0.,1.) if x is None else (x,x)


def group(rows):
    families = sorted({r['family'] for r in rows})
    sums = np.zeros((len(families),3))
    outcomes = Counter()
    for r in rows:
        for stay,switch in r['scores']:
            a,b = bounds(stay),bounds(switch)
            sums[families.index(r['family'])] += [a[0]-b[1], a[1]-b[0],1]
            outcomes['unresolved' if stay is None or switch is None else 'stay_better' if stay>switch
                     else 'switch_better' if switch>stay else 'equal']+=1
    draws=np.random.default_rng(52002).integers(0,len(families),(20000,len(families)))
    total=sums.sum(axis=0)
    boot=sums[draws].sum(axis=1)
    return dict(positions=len(rows),families=len(families),paired_outcomes=outcomes,
                delta_bounds=(total[:2]/total[2]).tolist(),
                paired_95=[float(np.quantile(boot[:,0]/boot[:,2],.025)),
                           float(np.quantile(boot[:,1]/boot[:,2],.975))])


def main():
    cases = forks.read(OUT/'plan.json')['cases']
    assert cases==forks.collect()
    finish=forks.read(OUT/'finished.json')
    assert finish['branches']==4*len(cases)
    rows=[]
    for c in cases:
        row={**c,'scores':[],'immediate':[]}
        for rep in range(2):
            stay,switch=(forks.read(OUT/c['id']/f'{rep}-{b}/result.json') for b in ('stay','switch'))
            assert stay['rng']==switch['rng']
            opponent='p1' if c['side']=='p2' else 'p2'
            assert stay['fork_actions'].get(opponent)==switch['fork_actions'].get(opponent)==c['opponent_action']
            row['scores'].append([score(stay,c['side']),score(switch,c['side'])])
            row['immediate'].append(dict(stay=stay['immediate'],switch=switch['immediate']))
        rows.append(row)
    splits={
        'all':rows,
        'hybrid_stay':[r for r in rows if r['hybrid_stay']],
        'hybrid_switch':[r for r in rows if not r['hybrid_stay']],
        **{k:[r for r in rows if r['move_kind']==k] for k in ['damage','status','pivot']},
        **{f'{seat}_hp_{key}':[r for r in rows if (r[seat+'_hp']<=1/3)==low]
           for seat in ['own','foe'] for key,low in [('low',True),('higher',False)]},
        **{f'opponent_{key}':[r for r in rows if r['opponent_action'] is not None and (r['opponent_action']>=8)==sw]
           for key,sw in [('switch',True),('move',False)]},
        **{f'damage_foe_{key}':[r for r in rows if r['move_kind']=='damage' and (r['foe_hp']<=1/3)==low]
           for key,low in [('low',True),('higher',False)]}}
    groups={key:group(s) for key,s in splits.items() if s}
    by_repeat=[group([{**r,'scores':[r['scores'][rep]]} for r in rows]) for rep in range(2)]
    # These are realized consequences visible only after choosing the move.
    observed={}
    for label in ('opponent only','own only','both','neither'):
        subset=[]
        for r in rows:
            if r['move_kind']!='damage':
                continue
            chosen=[]
            for pair,events in zip(r['scores'],r['immediate']):
                side=r['side']
                foe='p1' if side=='p2' else 'p2'
                def fainted(s):
                    return any(line.startswith('|faint|'+s+'a:') for line in events['stay'])
                kind={(True,False):'opponent only',(False,True):'own only',
                      (True,True):'both',(False,False):'neither'}[fainted(foe),fainted(side)]
                if kind==label:
                    chosen.append(pair)
            if chosen:
                subset.append({**r,'scores':chosen})
        if subset:
            observed[label]=group(subset)
    def direction(pair):
        a,b=pair
        return '?' if a is None or b is None else '+' if a>b else '-' if a<b else '='
    consistency=Counter(''.join(sorted(map(direction,r['scores']))) for r in rows)
    totals=Counter()
    for row in rows:
        for pair in row['scores']:
            for name,x in zip(['stay','switch'],pair):
                totals[f'{name}_{x}']+=1
    report=dict(branches=finish['branches'],seconds=finish['seconds'],groups=groups,by_repeat=by_repeat,
                observed_immediate_faints_on_damage=observed,
                position_signs=consistency,arm_scores=totals,cases=rows)
    forks.save(OUT/'analysis.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':
    main()
