"""F53 pre-choice setup/recovery forecast from one legal player projection."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ['f50-neural-search-tiebreak-v1','f51-search-ranking-match-v1']
RUN = ROOT/'artifacts/runs/f53-free-turn-v1'
GROUPS = {
    'boost': 'agility bellydrum bulkup calmmind clangoroussoul coil cosmicpower dragondance filletaway irondefense nastyplot noretreat quiverdance rockpolish shellsmash shiftgear swordsdance tailglow takeheart tidyup victorydance workup',
    'field': 'auroraveil lightscreen reflect spikes stealthrock stickyweb toxicspikes tailwind trickroom raindance sunnyday snowscape',
    'recovery': 'milkdrink moonlight morningsun recover rest roost shoreup slackoff softboiled strengthsap synthesis wish',
}
TAGS = {m:g for g,moves in GROUPS.items() for m in moves.split()}
PIVOTS = {'uturn','voltswitch','flipturn','partingshot','chillyreception','teleport','batonpass','shedtail'}
HAZARDS = {'stealthrock','spikes','toxicspikes','stickyweb'}


def identifier(name):
    return re.sub('[^a-z0-9]', '', name.lower())


def hp(mon):
    token = mon['condition'].split()[0]
    if '/' in token:
        a,b=map(float,token.split('/'))
        return a/b
    return 0. if token=='0' else 1.


@lru_cache(maxsize=1)
def set_priors():
    pin=json.loads((ROOT/'packages/external-benchmark/pin.json').read_text())['set_prior']
    raw=(ROOT/pin['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pin['sha256']
    return {sp:[(frozenset(k.split(',')[3:-1]),n) for k,n in sets.items()]
            for sp,sets in json.loads(raw).items()}


@lru_cache(maxsize=12000)
def availability(species,revealed):
    sets=set_priors().get(species,[])
    matches=[(ms,n) for ms,n in sets if set(revealed)<=ms]
    selected=matches or sets
    den=sum(n for _,n in selected)
    result={}
    for group,moves in GROUPS.items():
        targets=set(moves.split())
        result[group]=1. if targets.intersection(revealed) else sum(n for ms,n in selected if ms&targets)/max(den,1)
    return result


def attack_slots(p):
    return [i for i,ok in enumerate(p['mask'][:8]) if ok and i%4<len(p['active_moves'])
            and p['active_moves'][i%4]['category']!='Status' and p['active_moves'][i%4]['id'] not in PIVOTS]


def features(p):
    # All inputs come from the acting seat's observation at the current request.
    me=next(m for m in p['own'] if m['active'])
    foe=next(m for m in p['opponent'] if m['active'])
    revealed=tuple(sorted(set(foe['moves'])))
    a=availability(identifier(foe['species']),revealed)
    h=hp(foe)
    own_h=hp(me)
    f={'bias':1.,'opp:'+identifier(foe['species']):1.,'own:'+identifier(me['species']):1.,
       'opp_hp':h,'own_hp':own_h,'opp_damaged':float(h<.99),'opp_low':float(h<=.35),
       'own_low':float(own_h<=.35),'revealed':min(4,len(revealed))/4,
       'turn':min(p['turn'],60)/60,'own_hazards':float(bool(HAZARDS&set(p['side_conditions']['own']))),
       'foe_boosted':float(any(v>0 for v in foe['boosts'].values())),
       'own_boosted':float(any(v>0 for v in me['boosts'].values()))}
    for group,pr in a.items():
        f['prior_'+group]=pr
        f['prior_hp_'+group]=pr*h
        f['prior_ownhp_'+group]=pr*own_h
        f['known_'+group]=float(any(TAGS.get(m)==group for m in revealed))
    for m in revealed:
        f['shown:'+m]=1.
    for k in ('ability','item'):
        if foe[k]: f[k+':'+foe[k]]=1.
    for k in ('weather','terrain'):
        if p[k]: f[k+':'+str(p[k])]=1.
    if any(m['id'] in ('taunt','encore') and not m['disabled'] for m in p['active_moves']):
        f['can_deny']=1.
    return f


def probability(model, f):
    z=sum(model.get(k,0.)*v for k,v in f.items())
    return 1/(1+math.exp(-max(-50.,min(50.,z))))


def choose(retained, packet):
    top=retained[0]
    assert top['mass']==max(r['mass'] for r in retained)
    if top['action']>=8 and packet and packet['p']>=packet['threshold']:
        return next((r for r in retained if r['action'] in packet['attack']),top)
    return top


def turns(folder, game):
    # Replies supply labels only after a forecast has been defined on the frame.
    side=game[-2:]
    other='p2' if side=='p1' else 'p1'
    frame=None
    replies={}
    def row(next_frame):
        if not frame or frame['outcome']: return
        seat=frame['seats'][side]
        if seat['phase']!='move' or 'observation' not in seat or other not in replies or side not in replies: return
        if frame['seats'][other]['phase']!='move': return
        opp=replies[other]['reply']
        move=opp['decision'].removesuffix('-tera') if opp['action']<8 else ''
        p=seat['observation']['player']
        assert p['side']==side
        actual=next_frame['seats'][side]['input']['protocol']
        used=any(line.startswith('|move|'+other+'a:') and identifier(line.split('|')[3])==move for line in actual)
        audit=replies[side]['reply']['selection']['audit']
        retained=audit.get('retained',[])
        slots=attack_slots(p)
        eligible=bool(retained and retained[0]['action']>=8 and any(r['action'] in slots for r in retained))
        return dict(features=features(p),label=int(move in TAGS),used=int(move in TAGS and used),
                    group=TAGS.get(move),eligible=eligible,game=game,turn=p['turn'],slots=slots,
                    retained=retained,reply=replies[side])
    with (folder/game/'events.jsonl').open() as events:
        for line in events:
            e=json.loads(line)
            if 'frame' in e:
                r=row(e['frame'])
                if r: yield r
                frame=e['frame']
                replies={}
            elif 'reply' in e and 'action' in e['reply']:
                replies[e['side']]=e
