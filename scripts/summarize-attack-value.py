"""Measure action value, first-exchange direct damage, and recovery at the fresh forks."""
from collections import Counter
import importlib
import numpy as np
from pokemon_attack_value import RUN,direct_damage,fraction

fork=importlib.import_module('run-switch-forks')
scorelib=importlib.import_module('analyze-switch-forks')
forecast=importlib.import_module('check-free-turn')


def recovery_status(lines,side,move):
    if forecast.resolved(lines,side,move):return 1
    if any(x.startswith(('|turn|','|upkeep','|win|','|tie','|faint|'+side+'a:','|cant|'+side+'a:')) for x in lines):return 0
    if any(x.startswith('|move|'+side+'a:') for x in lines):return 0
    return None


def end_hp(lines,side,h):
    for x in lines:
        t=x.split('|')
        if len(t)<4 or not t[2].startswith(side+'a:'):continue
        if t[1] in ('switch','drag'):return None
        if t[1] in ('-damage','-heal'):h=fraction(t[3])
    return h


def main():
    out=RUN/'forks'; plan=fork.read(out/'plan.json'); model=fork.read(RUN/'model.json')
    rows=[]
    for c in plan['cases']:
        scores=[]; ds=[]; recovery=[]
        side=c['side']; other='p1' if side=='p2' else 'p2'
        for rep in range(2):
            yes,no=(fork.read(out/c['id']/f'{rep}-{b}/result.json') for b in ('stay','switch'))
            assert yes['rng']==no['rng']
            assert yes['fork_actions'][side]==c['stay'] and no['fork_actions'][side]==c['switch']
            assert yes['fork_actions'].get(other)==no['fork_actions'].get(other)==c['opponent_action']
            scores.append([scorelib.score(br,side) for br in (yes,no)])
            ds.append(direct_damage(yes['immediate'],side,c['move'],c['foe_hp']))
            if c['recovery']:
                status=[recovery_status(br['immediate'],other,c['opponent_move']) for br in (yes,no)]
                hs=[end_hp(br['immediate'],other,c['foe_hp']) for br in (yes,no)]
                recovery.append(dict(stay=status[0],switch=status[1],enemy_hp_advantage=None if None in hs else hs[1]-hs[0]))
        rows.append({**c,'scores':scores,'direct_damage':ds,'recovery_effects':recovery})
    assert len(rows)*4==fork.read(out/'finished.json')['branches']
    splits={'flagged':[r for r in rows if r['hybrid_stay']],'declined':[r for r in rows if not r['hybrid_stay']]}
    pop=Counter(c['hybrid_stay'] for c in plan['population'])
    sample=Counter(c['hybrid_stay'] for c in rows)
    weights={k:pop[k]/n for k,n in sample.items()}
    groups={k:scorelib.group(v) for k,v in splits.items() if v}
    damage_bands={}
    for name,subset in [('predicted_at_least_25pct',[r for r in rows if r['damage']>=.25]),
                        ('predicted_below_25pct',[r for r in rows if r['damage']<.25])]:
        if subset:
            damage_bands[name]=dict(positions=len(subset),
                    observed_mean=float(np.mean([r['direct_damage'] for r in subset])),
                    paired_outcomes=scorelib.group(subset)['paired_outcomes'])
    for k,v in splits.items():
        if not v:continue
        groups[k]['mean_predicted_gain']=float(np.mean([r['gain'] for r in v]))
        groups[k]['mean_predicted_damage']=float(np.mean([r['damage'] for r in v]))
        groups[k]['mean_direct_damage']=float(np.mean([r['direct_damage'] for r in v]))
    families=sorted({r['family'] for r in rows})
    # Weight the two fixed-size samples back to the number of live opportunities.
    # Columns = counts/gain bounds by stratum, then damage and forecast errors.
    sums=np.zeros((len(families),13))
    recovered=Counter(); pressure=[]
    for r in rows:
        w=weights[r['hybrid_stay']]; z=sums[families.index(r['family'])]
        offset=0 if r['hybrid_stay'] else 3
        for (a,b),d in zip(r['scores'],r['direct_damage']):
            aa,bb=scorelib.bounds(a),scorelib.bounds(b)
            z[offset:offset+3]+=[w,w*(aa[0]-bb[1]),w*(aa[1]-bb[0])]
            z[6:11]+=w*np.array([d,r['damage'],abs(r['damage']-d),abs(model['damage_baseline']-d),abs(r['proxy']-d)])
            if a is not None and b is not None:
                z[11]+=w*((r['gain']-(a-b))**2-(model['gain_baseline']-(a-b))**2)
                z[12]+=w
        for e in r['recovery_effects']:
            recovered[str((e['stay'],e['switch']))]+=1
            if e['enemy_hp_advantage'] is not None:pressure.append(e['enemy_hp_advantage'])
    totals=sums.sum(0); den=totals[0]+totals[3]
    draws=np.random.default_rng(5402).integers(0,len(sums),(20000,len(sums)))
    boot=sums[draws].sum(1); n=boot[:,0]+boot[:,3]
    stats=dict(population_weighted_damage=dict(zip(['observed','predicted','mae','constant_mae','raw_proxy_mae'],(totals[6:11]/den).tolist())),
        damage_mae_gain_95=np.quantile((boot[:,9]-boot[:,8])/n,[.025,.975]).tolist(),
        value_mse_change_vs_constant=totals[11]/totals[12],
        recovery_status_stay_switch=recovered,recovery_positions=sum(r['recovery'] for r in rows),
        observed_enemy_hp_difference_after_recovery_choice=float(np.mean(pressure)) if pressure else None)
    if sample[True] and sample[False]:
        valid=boot[(boot[:,0]>0)&(boot[:,3]>0)]
        stats['flagged_minus_declined_bounds']=[totals[1]/totals[0]-totals[5]/totals[3],totals[2]/totals[0]-totals[4]/totals[3]]
        stats['flagged_minus_declined_95']=[np.quantile(valid[:,1]/valid[:,0]-valid[:,5]/valid[:,3],.025),
                                           np.quantile(valid[:,2]/valid[:,0]-valid[:,4]/valid[:,3],.975)]
    report=dict(groups=groups,statistics=stats,descriptive_damage_bands=damage_bands,positions=rows)
    fork.save(out/'analysis.json',report)
    print({k:v for k,v in report.items() if k!='positions'},flush=True)


if __name__=='__main__': main()
