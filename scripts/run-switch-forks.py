"""Paired local counterfactual continuations of all F51 switch/move disagreements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

from pokemon_teacher_runtime.transport import JsonWorker, ROOT

SOURCE = ROOT/'artifacts/runs/f51-search-ranking-match-v1'
OUT = ROOT/'artifacts/runs/f52-switch-forks-v1'
ENGINE = 'packages/search-match/fork-worker.mjs'
SIDES = ('p1','p2')
PIVOTS = {'uturn','voltswitch','flipturn','partingshot','chillyreception','teleport','batonpass','shedtail'}
REPEATS = 2


def read(p):
    return json.loads(p.read_bytes())


def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,allow_nan=False)
        f.write('\n')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seed(*parts):
    return sha(json.dumps(parts,separators=(',',':')).encode())


def bare(v):
    return {k:v[k] for k in ('input','phase','turn','mask')}


def frames(game):
    seq=[]
    for line in (SOURCE/game/'events.jsonl').open():
        event=json.loads(line)
        if 'frame' in event:
            seq.append((event['frame'],{}))
        elif 'reply' in event and 'action' in event['reply']:
            seq[-1][1][event['side']]=event['reply']
    return seq


def hp(mon):
    condition=mon['condition'].split()[0]
    if '/' in condition:
        current, maximum=map(int,condition.split('/'))
        return current/maximum
    return 0 if condition=='0' else None


def collect():
    report=read(SOURCE/'report.json')
    assert sha((SOURCE/'report.json').read_bytes())==read(SOURCE/'verification.json')['sha256']
    cases=[]
    for row in report['games']:
        side=row['candidate']
        other='p2' if side=='p1' else 'p1'
        game=f"{row['family']:02d}-{side}"
        assert sha((SOURCE/game/'events.jsonl').read_bytes())==row['events_sha256']
        for step,(frame,replies) in enumerate(frames(game)):
            reply=replies.get(side,{})
            selection=reply.get('selection',{})
            if selection.get('kind')!='native-legal-root':
                continue
            leader=selection['audit']['retained'][0]
            hybrid=reply['action']
            if (hybrid<8)==(leader['action']<8):
                continue
            player=frame['seats'][side]['observation']['player']
            own=next(m for m in player['own'] if m['active'])
            foe=next(m for m in player['opponent'] if m['active'])
            a=hybrid if hybrid<8 else leader['action']
            sw=leader['action'] if hybrid<8 else hybrid
            move=player['active_moves'][a%4]
            cases.append(dict(id=f'{game}-{step:03d}',game=game,step=step,side=side,turn=player['turn'],
                family=row['family'],hybrid_stay=hybrid<8,stay=a,switch=sw,move=move['id'],
                move_kind='pivot' if move['id'] in PIVOTS else 'status' if move['category']=='Status' else 'damage',
                own=own['species'],foe=foe['species'],own_hp=hp(own),foe_hp=hp(foe),
                opponent_action=replies.get(other,{}).get('action'),opponent_choice=replies.get(other,{}).get('decision')))
    assert len(cases)==134 and sum(c['hybrid_stay'] for c in cases)==102
    return cases


def check_frame(frame,original):
    assert frame['submitted']==original['submitted'] and frame['outcome']==original['outcome']
    for s in SIDES:
        current=bare(frame['seats'][s])
        recorded=bare(original['seats'][s])
        def normalized(seat):
            env=seat['input']
            return {**seat,'input':{**env,'protocol':[line for line in env['protocol'] if not line.startswith('|t:|')]}}
        assert normalized(current)==normalized(recorded), 'Recorded seat prefix differs'


def step_engine(engine,frame,actions):
    ids={s:frame['seats'][s]['input']['request_id'] for s in actions}
    after=engine.request('step',actions=actions,request_ids=ids)
    assert {r['side']:r['action'] for r in after['submitted'] if r['accepted']}==actions
    return after


def play(job):
    case, rep, branch, folder=job
    seq=frames(case['game'])
    fork=case['step']
    side=case['side']
    folder.mkdir(parents=True,exist_ok=False)
    with ExitStack() as stack:
        def worker(argv,name):
            return stack.enter_context(JsonWorker(argv,folder/(name+'.stderr')))
        engine=worker(['node',ENGINE],'engine')
        family=read(SOURCE/'plan.json')['families'][case['family']]
        frame=engine.request('start',seed=family['seed'],episode=case['family'])
        assert frame['provenance']['teams']==family['teams'] and frame['provenance']['seed']==family['mechanics_seed']
        histories={s:[] for s in SIDES}
        for i,(original,replies) in enumerate(seq[:fork+1]):
            check_frame(frame,original)
            actions={}
            for s in SIDES:
                r=replies.get(s)
                choice=None
                if r:
                    a=r['action']
                    decision=r['decision']
                    if i==fork and s==side:
                        a=case[branch]
                        decision=next(x['choice'] for x in r['selection']['audit']['retained'] if x['action']==a)
                    actions[s]=a
                    choice=dict(action=a,decision=decision,kind=r['selection']['kind'])
                histories[s].append(dict(seat=bare(frame['seats'][s]),choice=choice))
            if i==fork:
                rng=engine.request('fork',seed=None if rep==0 else 'sodium,'+seed(case['id'],rep,'mechanics'))
                fork_actions=dict(actions)
            frame=step_engine(engine,frame,actions)
        if rep==0 and (branch=='stay')==case['hybrid_stay']:
            check_frame(frame,seq[fork+1][0])
        initial_protocol=frame['seats'][side]['input']['protocol']
        bots={}
        for s in SIDES:
            bot=worker([str(ROOT/'.venv-f34-external/bin/python'),'-m','pokemon_fork_search'],s)
            ack=bot.request('start',side=s,seed=int(seed(case['id'],rep,s)[:8],16),history=histories[s])
            assert ack['history_length']==fork+1
            bots[s]=bot
        trace=[]
        while not frame['outcome']:
            if all(v['phase']=='move' and v['turn']>=240 for v in frame['seats'].values()):
                frame=engine.request('cutoff')
                break
            assert len(trace)<2000
            choices={}
            for s in SIDES:
                seat=frame['seats'][s]
                decision=bots[s].request('choose',seat=seat,seed=int(seed(case['id'],rep,s,seat['turn'],seat['input']['request_id'])[:8],16))
                if seat['input']['pending']:
                    assert seat['mask'][decision['action']]
                    choices[s]=decision
                else:
                    assert decision=={'waiting':True}
            trace.append(choices)
            frame=step_engine(engine,frame,{s:c['action'] for s,c in choices.items()})
            for r in frame['submitted']:
                bots[r['side']].request('feedback',request_id=r['request_id'],accepted=r['accepted'])
        result=dict(id=case['id'],rep=rep,branch=branch,rng=rng,fork_actions=fork_actions,trace=trace,
                    immediate=[x for x in initial_protocol if not x.startswith('|request|') and not x.startswith('|t:|')],
                    outcome=frame['outcome'])
        save(folder/'result.json',result)
    return case['id']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',type=Path)
    args=parser.parse_args()
    cases=collect()
    out=args.smoke or OUT
    out.mkdir(exist_ok=False)
    save(out/'plan.json',dict(cases=cases,repeats=REPEATS,continuation='both players F51 highest legal search mass, 100 ms setting',
         groups=['hybrid recommendation','nonpivot damage / status / pivot','foe HP <= one third','own HP <= one third','opponent switch / move (retrospective)'],
         source_report_sha256=sha((SOURCE/'report.json').read_bytes())))
    jobs=[(case,rep,branch,out/case['id']/f'{rep}-{branch}') for case in (cases[:1] if args.smoke else cases)
          for rep in range(REPEATS) for branch in ('stay','switch')]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count,_ in enumerate(pool.map(play,jobs),1):
            if count%64==0:
                print(count,'of',len(jobs),'continuations',round(time.monotonic()-start),'seconds',flush=True)
    save(out/'finished.json',dict(branches=len(jobs),seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
