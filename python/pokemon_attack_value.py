"""F54 attack-versus-switch forecast. All live features belong to the acting player."""
import json
import math
from functools import lru_cache
from pokemon_free_turn import ROOT, RUN as F53, attack_slots, features, hp, identifier, probability

RUN=ROOT/'artifacts/runs/f54-attack-value-v1'


@lru_cache(maxsize=1)
def old_forecast():
    return json.loads((F53/'model.json').read_bytes())['weights']


def packet(player,tactical,recovery):
    if tactical is None: return None
    f=features(player)
    me=next(m for m in player['own'] if m['active'])
    foe=next(m for m in player['opponent'] if m['active'])
    return dict(attack=attack_slots(player),own_hp=hp(me),foe_hp=hp(foe),
                free=probability(old_forecast(),f),heal=probability(recovery,f),**tactical)


def covariates(ctx,a,sw,ratio):
    move=ctx['pressure'][a]
    return [move['damage'], move['portion'], ctx['foe_hp'],ctx['own_hp'],move['priority'],
            ctx['bench'][sw-8], float(a>=4),ctx['free'],ctx['heal'],
            move['portion']*ctx['heal'],move['damage']*ctx['free'],ratio]


def estimate(head,x):
    return head['base']+sum(w*(v-m)/s for v,m,s,w in zip(x,head['mean'],head['scale'],head['weights'],strict=True))


def predictions(model,ctx,a,sw,ratio):
    x=covariates(ctx,a,sw,ratio)
    damage=max(0.,min(1.,estimate(model['damage'],x)))
    # A plausible KO before recovery is useful only when recovery was likely.
    denial=damage/max(.05,ctx['foe_hp'])*ctx['heal']
    value=estimate(model['value'],[damage,ctx['bench'][sw-8],ctx['own_hp'],ctx['free'],min(1.,denial),ratio,float(a>=4)])
    assert math.isfinite(value)
    return dict(damage=damage,gain=value)


def assess(model,retained,ctx):
    if not ctx or not retained or retained[0]['action']<8: return None
    attack=next((r for r in retained if r['action'] in ctx['attack']),None)
    if not attack: return None
    top=retained[0]
    pred=predictions(model,ctx,attack['action'],top['action'],attack['mass']/top['mass'])
    return dict(stay=attack['action'],switch=top['action'],**pred)


def fraction(token):
    v=token.split()[0]
    return 0. if v=='0' else int(v.split('/')[0])/int(v.split('/')[1])


def direct_damage(lines,side,move_id,initial_hp):
    """Visible opposing max-HP fraction removed by the selected move's direct hits."""
    foe='p2' if side=='p1' else 'p1'
    h=initial_hp; hitting=False; total=0.
    for line in lines:
        t=line.split('|')
        if len(t)<2: continue
        op=t[1]
        if op in ('switch','drag') and t[2].startswith(foe+'a:'):
            h=fraction(t[4]); hitting=False
        elif op=='move':
            hitting=t[2].startswith(side+'a:') and identifier(t[3])==move_id
        elif op in ('','upkeep','turn','cant'): hitting=False
        elif op in ('-damage','-heal') and t[2].startswith(foe+'a:'):
            new=fraction(t[3])
            if hitting and op=='-damage' and not any(z.startswith('[from]') for z in t[4:]):
                total+=max(0.,h-new)
            h=new
    return min(total,1.)
