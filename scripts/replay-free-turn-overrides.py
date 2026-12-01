"""Compare attack and switch on every F53 intervention using the F52 fork protocol."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import time
from pokemon_free_turn import RUN, TAGS

forks=importlib.import_module('run-switch-forks')
summaries=importlib.import_module('analyze-switch-forks')


def main():
    forks.SOURCE=RUN
    out=RUN/'overrides'
    out.mkdir(exist_ok=False)
    cases=[]
    for game in forks.read(RUN/'report.json')['games']:
        if not game['overrides']: continue
        side=game['candidate']; family=game['family']
        name=f'{family:02d}-{side}'; other='p1' if side=='p2' else 'p2'
        for step,(frame,replies) in enumerate(forks.frames(name)):
            action=replies.get(side,{})
            retained=action.get('selection',{}).get('audit',{}).get('retained',[])
            if not retained or retained[0]['action']==action['action']: continue
            assert action['action']<8<=retained[0]['action']
            opp=replies.get(other)
            move=opp['decision'].removesuffix('-tera') if opp and opp['action']<8 else ''
            cases.append(dict(id=f'f53-{name}-{step:03d}',family=family,side=side,turn=frame['seats'][side]['turn'],
                              game=name,step=step,stay=action['action'],switch=retained[0]['action'],hybrid_stay=True,
                              target=TAGS.get(move),opponent_action=opp['action'] if opp else None))
    assert len(cases)==sum(x['overrides'] for x in forks.read(RUN/'report.json')['games'])
    forks.save(out/'plan.json',dict(cases=cases,repeats=2))
    jobs=[(c,rep,b,out/c['id']/f'{rep}-{b}') for c in cases for rep in range(2) for b in ('stay','switch')]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(forks.play,jobs),1):
            if i%32==0: print(i,'of',len(jobs),'branch continuations',flush=True)
    rows=[]
    for c in cases:
        scores=[]
        for rep in range(2):
            stay,switch=(forks.read(out/c['id']/f'{rep}-{b}/result.json') for b in ('stay','switch'))
            assert stay['rng']==switch['rng']
            for s in ('p1','p2'):
                if s!=c['side']: assert stay['fork_actions'].get(s)==switch['fork_actions'].get(s)==c['opponent_action']
            scores.append([summaries.score(stay,c['side']),summaries.score(switch,c['side'])])
        rows.append({**c,'scores':scores})
    forks.save(out/'finished.json',dict(branches=len(jobs),seconds=time.monotonic()-start))
    groups={k:summaries.group(sub) for k,sub in [('all',rows),('target_chosen',[r for r in rows if r['target']]),
            ('other_choice',[r for r in rows if not r['target']])] if sub}
    forks.save(out/'analysis.json',dict(groups=groups,positions=rows))
    print(groups,flush=True)


if __name__=='__main__': main()
