"""Learn immediate damage and paired terminal-score advantage on historical forks."""
import importlib
import json
import subprocess
from collections import defaultdict
import numpy as np
from pokemon_attack_value import ROOT, RUN, F53, covariates, direct_damage, estimate, packet
from pokemon_free_turn import HISTORICAL, attack_slots, turns
from pokemon_teacher_runtime.transport import ROOT as PROJECT

fork=importlib.import_module('run-switch-forks')
free=importlib.import_module('fit-free-turn')


def ridge(x,y):
    x=np.asarray(x); y=np.asarray(y)
    mean=x.mean(0); scale=np.maximum(x.std(0),.05); z=(x-mean)/scale
    w=np.linalg.solve(z.T@z+24*np.eye(x.shape[1]),z.T@(y-y.mean()))
    return dict(base=float(y.mean()),mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())


def main():
    datasets=ROOT/'artifacts/runs'
    hist=[]
    for name in [*HISTORICAL,F53.name]:
        for row in fork.read(datasets/name/'report.json')['games']:
            game=f"{row['family']:02d}-{row['candidate']}"
            hist.extend(dict(features=v['features'],label=int(v['group']=='recovery')) for v in turns(datasets/name,game))
    recovery=free.fit(hist)
    cases=[]
    for src,folder in [(datasets/HISTORICAL[1],datasets/'f52-switch-forks-v1'),(F53,F53/'overrides')]:
        fork.SOURCE=src
        bygame=defaultdict(list)
        for c in fork.read(folder/'plan.json')['cases']: bygame[c['game']].append(c)
        for game,positions in bygame.items():
            seq=fork.frames(game)
            for c in positions:
                frame,replies=seq[c['step']]
                p=frame['seats'][c['side']]['observation']['player']
                retained=replies[c['side']]['selection']['audit']['retained']
                a,sw=c['stay'],c['switch']
                if a not in attack_slots(p) or sw!=retained[0]['action']: continue
                ratio=next(r['mass'] for r in retained if r['action']==a)/retained[0]['mass']
                move=p['active_moves'][a%4]['id']
                foe=next(m for m in p['opponent'] if m['active'])
                from pokemon_free_turn import hp
                damages=[]; gains=[]
                for rep in range(2):
                    yes,no=(fork.read(folder/c['id']/f'{rep}-{b}/result.json') for b in ('stay','switch'))
                    assert yes['rng']==no['rng']
                    damages.append(direct_damage(yes['immediate'],c['side'],move,hp(foe)))
                    gains.append(yes['outcome']['rewards'][c['side']]-no['outcome']['rewards'][c['side']])
                cases.append(dict(id=c['id'],source=src.name,family=c['family'],p=p,a=a,sw=sw,
                                  ratio=ratio,d=np.mean(damages),y=np.mean(gains)))
    js=subprocess.run(['node','packages/search-match/attack-value.mjs'],input=json.dumps([r['p'] for r in cases]),
                      text=True,capture_output=True,check=True)
    x=[]; contexts=[]
    for c,proxy in zip(cases,json.loads(js.stdout),strict=True):
        ctx=packet(c['p'],proxy,recovery); contexts.append(ctx)
        x.append(covariates(ctx,c['a'],c['sw'],c['ratio']))
    x=np.asarray(x); damage=np.array([c['d'] for c in cases]); gains=np.array([c['y'] for c in cases])
    folds=np.array([int(fork.sha((c['source']+str(c['family'])).encode())[:8],16)%5 for c in cases])
    oof=np.zeros(len(x))
    for fold in range(5):
        mask=folds==fold
        head=ridge(x[~mask],damage[~mask])
        oof[mask]=[np.clip(estimate(head,v),0,1) for v in x[mask]]
    value_x=[]
    for c,ctx,d in zip(cases,contexts,oof):
        value_x.append([d,ctx['bench'][c['sw']-8],ctx['own_hp'],ctx['free'],
                        min(1.,d/max(.05,ctx['foe_hp'])*ctx['heal']),c['ratio'],float(c['a']>=4)])
    model=dict(damage=ridge(x,damage),value=ridge(value_x,gains),recovery=recovery,threshold=.02,
               damage_baseline=float(damage.mean()),gain_baseline=float(gains.mean()),recovery_rows=len(hist),
               position_sources=[dict(id=c['id'],source=c['source']) for c in cases],
               rule='At a search-preferred switch, take its highest-mass retained direct attack only if predicted terminal score gain is at least 0.02.')
    RUN.mkdir(exist_ok=False)
    fork.save(RUN/'model.json',model)
    print(len(cases),'position labels;',len(hist),'historical recovery labels;',model['gain_baseline'],'mean gain')


if __name__=='__main__': main()
