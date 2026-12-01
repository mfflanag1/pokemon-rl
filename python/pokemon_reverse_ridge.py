"""Apply the exact complement of the F56 ridge recommendation on eligible roots."""
import json
from functools import lru_cache

from pokemon_attack_value import ROOT, RUN as F54, assess, estimate, packet
from pokemon_free_turn import features

RUN = ROOT/'artifacts/runs/f57-reverse-ridge-v1'


@lru_cache(maxsize=1)
def damage_model():
    return json.loads((F54/'model.json').read_bytes())


def context(player, tactical):
    ctx = packet(player, tactical, damage_model()['recovery'])
    if ctx is not None:
        public = features(player)
        ctx.update({k: public[k] for k in ('own_hazards','own_boosted','foe_boosted','turn')})
    return ctx


def recommendation(retained, ctx, model):
    pred = assess(damage_model(), retained, ctx)
    if pred is None:
        return None
    attack, switch = pred['stay'], pred['switch']
    choice = next(r for r in retained if r['action'] == attack)
    damage = pred['damage']
    inputs = dict(search_ratio=choice['mass']/retained[0]['mass'], own_hp=ctx['own_hp'],
                  foe_hp=ctx['foe_hp'], switch_advantage=ctx['bench'][switch-8], damage=damage,
                  hp_pressure=min(2.,damage/max(.05,ctx['foe_hp'])), priority=ctx['pressure'][attack]['priority'],
                  free_turn=ctx['free'], heal=ctx['heal'],
                  **{k: ctx[k] for k in ('own_hazards','own_boosted','foe_boosted','turn')})
    score = estimate(model, [inputs[k] for k in model['features']])
    return dict(inputs=inputs,score=score,stay=attack,switch=switch)


def main():
    import pokemon_hybrid_search as worker
    model = json.loads((RUN/'model.json').read_bytes())
    def rank(result, ctx):
        audit = result['audit']
        retained = audit['retained']
        pred = recommendation(retained,ctx,model)
        best = retained[0]
        if pred and pred['score'] <= 0:
            best = next(r for r in retained if r['action'] == pred['stay'])
        audit['ridge_forecast'] = pred
        audit['decision'] = result['decision'] = best['choice']
        audit['decision_action'] = best['action']
        return result
    worker.rank_retained = rank
    worker.main()


if __name__ == '__main__':
    main()
