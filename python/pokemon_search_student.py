"""A small teacher-distilled residual policy head over normal-budget root search."""
import hashlib
import json
import math
from pathlib import Path

from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_revival.teacher import main as serve_teacher

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'artifacts/runs/f60-search-student-v1'
WIDTH = 24


def root_features(results, candidates, mask):
    """Only the player's own 1x search output is visible to the student."""
    options = []
    for result,chance,_ in results:
        seen = {}
        for option in result.side_one:
            if option.visits:
                seen[option.move_choice] = (option.visits/result.total_visits,option.total_score/option.visits)
        peak = max(s for s,_ in seen.values())
        best_q = max(q for s,q in seen.values() if s >= .05*peak)
        options.append((chance,seen,peak,best_q))
    eligible = [r for r in candidates if isinstance(r['action'],int) and 0<=r['action']<14
                and mask[r['action']] and r['mass']>0 and r['reason'] in (None,'below_threshold')]
    top = eligible[0]['mass']
    entropy = -sum(r['mass']*math.log(max(1e-8,r['mass'])) for r in eligible)
    rows = {}
    for r in eligible:
        a,choice,mass = r['action'],r['choice'],r['mass']
        if a in rows: continue
        per_world = []
        for chance,seen,peak,best_q in options:
            share,q = seen.get(choice,(0.,best_q-.2))
            per_world.append((chance,share,share/peak,q,max(-2.,min(2.,10*(q-best_q)))))
        def avg(i): return sum(v[0]*v[i] for v in per_world)
        qs = [v[3] for v in per_world]
        shares = [v[1] for v in per_world]
        ratios = [v[2] for v in per_world]
        logmass = math.log(max(1e-8,mass))
        x = [logmass, mass, mass/top, top, entropy, len(eligible)/14, len(options)/4,
             min(shares),max(shares),min(ratios),max(ratios),avg(2),
             sum(v[0] for v in per_world if v[2]>=.99999),avg(3),min(qs),max(qs),avg(4),
             float(a>=8),float(4<=a<8),float(a<4)]
        # Distinct learnable move buckets, shared across action slots and teams.
        bucket = hashlib.blake2s(choice.removesuffix('-tera').encode(),digest_size=2).digest()
        code = int.from_bytes(bucket,'big')%32
        x.extend(float(a<8 and j==code) for j in range(32))
        assert all(math.isfinite(z) for z in x)
        rows[a] = x
    return rows


def score(x, model):
    z = [(v-m)/s for v,m,s in zip(x,model['mean'],model['scale'],strict=True)]
    hidden = [math.tanh(b+sum(v*w for v,w in zip(z,col,strict=True)))
              for col,b in zip(model['hidden_columns'],model['bias'],strict=True)]
    return x[0]+sum(v*w for v,w in zip(hidden,model['output'],strict=True))


def select(results,mask,action_for_choice,rng,model=None):
    result = select_top_mass(results,mask,action_for_choice,rng=rng)
    audit = result['audit']
    rows = root_features(results,audit['candidates'],mask)
    audit['student_inputs'] = rows
    if model is not None:
        scores = {a:score(x,model) for a,x in rows.items()}
        best = max(rows,key=scores.get)
        choice = next(r['choice'] for r in audit['candidates'] if r['action']==best and r['mass']>0 and r['reason'] in (None,'below_threshold'))
        audit['fast_leader'] = audit['decision_action']
        audit['student_scores'] = scores
        audit['decision_action'] = best
        audit['decision'] = result['decision'] = choice
    return result


if __name__=='__main__':
    model = json.loads((RUN/'model.json').read_bytes())
    legal.select_legal_from_mcts_results = lambda *args,**kw: select(*args,**kw,model=model)
    serve_teacher()
