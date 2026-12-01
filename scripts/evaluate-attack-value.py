"""Audit the F54 action choices, then replay a fixed sample in both decision strata."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import time
import numpy as np
from pokemon_attack_value import RUN,ROOT,assess,packet
from pokemon_free_turn import TAGS,hp

fork=importlib.import_module('run-switch-forks')
read,save=fork.read,fork.save


def collect():
    fork.SOURCE=RUN
    report=read(RUN/'report.json'); plan=read(RUN/'plan.json'); model=read(RUN/'model.json')
    assert fork.sha((RUN/'model.json').read_bytes())==plan['model_sha256']
    for f,h in plan['hashes'].items(): assert fork.sha((ROOT/f).read_bytes())==h
    assert [(g['family'],g['candidate']) for g in report['games']]==[(i,s) for i in range(128) for s in ('p1','p2')]
    cases=[]; results=[]; changed_games=0
    for g in report['games']:
        side=g['candidate']; other='p1' if side=='p2' else 'p2'
        game=f"{g['family']:02d}-{side}"
        path=RUN/game; raw=(path/'events.jsonl').read_bytes()
        assert read(path/'result.json')==g and hashlib.sha256(raw).hexdigest()==g['events_sha256']
        frames=[]
        for line in raw.splitlines():
            e=json.loads(line)
            if 'frame' in e:frames.append((e['frame'],{}))
            else:frames[-1][1][e['side']]=e
        n=0
        for step,(frame,events) in enumerate(frames[:-1]):
            assert frame['provenance']['teams']==plan['families'][g['family']]['teams']
            submitted={x['side']:x for x in frames[step+1][0]['submitted']}
            for s,e in events.items():
                v=frame['seats'][s]; r=e['reply']; assert v['input']['side']==s
                if s!=side: assert 'observation' not in v and e['context'] is None
                if not v['input']['pending']: assert r=={'waiting':True}; continue
                a=r['action']
                assert v['mask'][a] and submitted[s]['accepted'] and submitted[s]['action']==a and r['request_id']==v['input']['request_id']
                retained=r['selection']['audit'].get('retained',[])
                if not retained: continue
                assert r['configured_search_total_ms']==200
                top=retained[0]; assert top['mass']==max(x['mass'] for x in retained)
                if s!=side:
                    assert top['choice']==r['decision']; continue
                ctx=None
                if v['phase']=='move' and 'observation' in v:
                    obs=v['observation']; p=obs['player']; assert p['side']==s
                    ctx=packet(p,obs['tactical'],model['recovery'])
                assert ctx==e['context']
                pred=assess(model,retained,ctx)
                assert pred==r['selection']['audit']['value_forecast']
                flip=bool(pred and pred['gain']>=model['threshold'])
                assert a==(pred['stay'] if flip else top['action'])
                if pred:
                    opp=events[other]['reply']
                    opp_move=opp['decision'].removesuffix('-tera') if opp.get('action',99)<8 else ''
                    foe=next(m for m in p['opponent'] if m['active'])
                    stay=pred['stay']
                    cases.append(dict(id=f'f54-{game}-{step:03d}',step=step,game=game,family=g['family'],side=s,
                        turn=p['turn'],hybrid_stay=flip,opponent_action=opp.get('action'),foe_hp=hp(foe),
                        opponent_move=opp_move,heal_probability=ctx['heal'],recovery=TAGS.get(opp_move)=='recovery',
                        move=p['active_moves'][stay%4]['id'],proxy=ctx['pressure'][stay]['damage'],**pred))
                n+=flip
        assert n==g['overrides']; changed_games+=int(n>0)
        outcome=frames[-1][0]['outcome']; assert outcome==g['outcome']
        assert g['score']==(outcome['rewards'][side] if outcome['kind']=='terminal' else None)
        results.append(g['score'])
    scores=np.array(results,dtype=float).reshape(128,2)
    lo=np.nan_to_num(scores,nan=0).mean(1); hi=np.nan_to_num(scores,nan=1).mean(1)
    draws=np.random.default_rng(5401).integers(0,128,(20000,128))
    save(RUN/'verification.json',dict(outcomes=Counter(str(v) for v in results),bounds=[lo.mean(),hi.mean()],
        paired_95=[np.quantile(lo[draws].mean(1),.025),np.quantile(hi[draws].mean(1),.975)],
        eligible=len(cases),attacks=sum(c['hybrid_stay'] for c in cases),changed_games=changed_games))
    return cases


def main():
    all_cases=collect()
    out=RUN/'forks'; out.mkdir(exist_ok=False)
    chosen=[]
    for flip in (True,False):
        pool=[c for c in all_cases if c['hybrid_stay']==flip]
        chosen.extend(sorted(pool,key=lambda c:fork.seed('f54-strata-v1',c['id']))[:48])
    save(out/'plan.json',dict(population=all_cases,cases=chosen,repeats=2))
    jobs=[(c,rep,b,out/c['id']/f'{rep}-{b}') for c in chosen for rep in range(2) for b in ('stay','switch')]
    print(len(all_cases),'eligible;',sum(c['hybrid_stay'] for c in all_cases),'flagged;',len(jobs),'branches',flush=True)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(fork.play,jobs),1):
            if i%64==0: print(i,'of',len(jobs),'finished',flush=True)
    save(out/'finished.json',dict(branches=len(jobs),seconds=time.monotonic()-start))


if __name__=='__main__': main()
