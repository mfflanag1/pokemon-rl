"""Recompute F57 model inputs from each candidate's recorded public projection."""
from collections import Counter
import json
import math

from pokemon_attack_value import ROOT, packet, predictions
from pokemon_free_turn import features

RUN = ROOT/'artifacts/runs/f57-reverse-ridge-v1'


def read(p):
    return json.loads(p.read_bytes())


def main():
    report = read(RUN/'report.json')
    verification = read(RUN/'verification.json')
    model = read(RUN/'model.json')
    old = read(ROOT/'artifacts/runs/f54-attack-value-v1/model.json')
    counts = Counter()
    for g in report['games']:
        side = g['candidate']
        folder = RUN/f"{g['family']:02d}-{side}"
        for line in (folder/'events.jsonl').open():
            e = json.loads(line)
            if 'frame' in e:
                frame = e['frame']
                continue
            s, d = e['side'], e['reply']
            if s != side:
                assert e['context'] is None
                continue
            obs = frame['seats'][s].get('observation')
            if not obs or obs['player']['phase'] != 'move':
                assert e['context'] is None
                continue
            p = obs['player']
            ctx = packet(p,obs['tactical'],old['recovery'])
            f = features(p)
            assert e['context'] == {**ctx,**{k:f[k] for k in ('own_hazards','own_boosted','foe_boosted','turn')}}
            if d['selection']['kind'] != 'native-legal-root':
                continue
            audit = d['selection']['audit']
            retained = audit['retained']
            a = next((r for r in retained if r['action'] in ctx['attack']),None)
            top = retained[0]
            if top['action'] < 8 or a is None:
                assert audit['ridge_forecast'] is None and d['action']==top['action']
                continue
            ratio = a['mass']/top['mass']
            damage = predictions(old,ctx,a['action'],top['action'],ratio)['damage']
            values = [ratio,ctx['own_hp'],ctx['foe_hp'],ctx['bench'][top['action']-8],damage,
                      min(2.,damage/max(.05,ctx['foe_hp'])),ctx['pressure'][a['action']]['priority'],
                      ctx['free'],ctx['heal'],f['own_hazards'],f['own_boosted'],f['foe_boosted'],f['turn']]
            assert dict(zip(model['features'],values,strict=True))==audit['ridge_forecast']['inputs']
            score = model['base']+sum(w*(v-m)/sdev for v,w,m,sdev in
                      zip(values,model['weights'],model['mean'],model['scale'],strict=True))
            assert math.isclose(score,audit['ridge_forecast']['score'],abs_tol=1e-12)
            assert d['action']==(a['action'] if score<=0 else top['action'])
            counts['attack' if score<=0 else 'switch']+=1
    assert sum(counts.values())==verification['eligible'] and counts['attack']==verification['overrides']
    with (RUN/'policy-audit.json').open('x') as f:
        json.dump(dict(games=len(report['games']),verified_recommendations=counts),f)
    print(dict(counts))


if __name__=='__main__':
    main()
