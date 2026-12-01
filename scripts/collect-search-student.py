"""Pair previously recorded 4x teacher targets with new 1x searches on those exact views."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/runs/f60-search-student-v1'
SOURCES = ['f58-search-budget-v1','f59-search-budget-confirmation-v1']


def digest(s): return hashlib.sha256(s.encode()).hexdigest()


def extract(source, game):
    from pokemon_search_student import legal,select
    from pokemon_fork_search import ingest_accepted
    from pokemon_teacher_revival.teacher import AcceptedTeacher
    from fp.battle.state import LastUsedMove
    legal.select_legal_from_mcts_results = select
    side = game[-2:]
    p = ROOT/'artifacts/runs'/source/game
    raw = (p/'events.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((p/'result.json').read_bytes())['events_sha256']
    events = [json.loads(l) for l in raw.splitlines()]
    requests = []
    frame = None
    for e in events:
        if 'frame' in e:
            frame=e['frame']
        elif e['side']==side:
            requests.append((frame['seats'][side],e['reply']))
    search_steps = [i for i,(_,r) in enumerate(requests) if r.get('selection',{}).get('kind')=='native-legal-root']
    key = source+'/'+game
    selected = set(sorted(search_steps,key=lambda i:digest(f'f60-row/{key}/{i}'))[:12])
    teacher = AcceptedTeacher(side,100,int(digest(key)[:8],16))
    adapter=teacher.adapter
    rows=[]
    for i,(seat,r) in enumerate(requests):
        action=r.get('action')
        choice=None if action is None else dict(action=action,decision=r['decision'],kind=r['selection']['kind'])
        if i not in selected:
            ingest_accepted(adapter,dict(seat=seat,choice=choice))
            continue
        assert r['configured_search_total_ms']==800 and seat['input']['side']==side
        adapter.set_request_legality(seat['mask'],seat['input']['request_id'])
        adapter.ingest(seat['input'])
        random.seed(int(digest(f'{key}/{i}/fast')[:8],16))
        fast = adapter.choose()
        assert fast['configured_search_total_ms']==200 and fast['request_id']==r['request_id']
        audit=fast['selection']['audit']
        targets={}
        for o in r['selection']['audit']['candidates']:
            if o['mass']>0 and o['reason'] in (None,'below_threshold'):
                a=o['action']; assert seat['mask'][a]
                targets[a]=targets.get(a,0.)+o['mass']
        rows.append(dict(step=i,inputs=audit['student_inputs'],target=targets,teacher=action,fast=fast['action']))
        # The subsequent visible history follows the original accepted teacher choice.
        move=r['decision'].removesuffix('-tera').removesuffix('-mega')
        adapter.battle.user.last_selected_move=LastUsedMove(adapter.battle.user.active.name,move,adapter.battle.turn)
    assert len(rows)==len(selected)
    with (OUT/'examples'/f'{source}-{game}.json').open('x') as f: json.dump(rows,f,allow_nan=False)


def main():
    OUT.mkdir(exist_ok=False); (OUT/'examples').mkdir()
    jobs=[]
    for source in SOURCES:
        folder=ROOT/'artifacts/runs'/source
        report=json.loads((folder/'report.json').read_bytes())
        check=json.loads((folder/'verification.json').read_bytes())
        assert len(report['games'])==check['games'] and check['unresolved']==0
        jobs.extend((source,f"{r['family']:02d}-{r['longer']}") for r in report['games'])
    assert len(jobs)==1024
    def work(job):
        source,game=job
        with (OUT/'examples'/f'{source}-{game}.stderr').open('x') as err:
            subprocess.run([str(ROOT/'.venv-f34-external/bin/python'),__file__,source,game],
                           stderr=err,cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT/'python')},check=True)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n,_ in enumerate(pool.map(work,jobs),1):
            if n%256==0: print(n,'of',len(jobs),'teacher games paired',flush=True)
    with (OUT/'collection.json').open('x') as f: json.dump(dict(games=len(jobs),seconds=time.monotonic()-start),f)


if __name__=='__main__':
    if len(sys.argv)==3: extract(*sys.argv[1:])
    else: main()
