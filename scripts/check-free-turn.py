"""Verify F53 forecasts and choices from each pre-action view and score the fresh panel."""
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np
from scipy.stats import rankdata
from pokemon_free_turn import ROOT, RUN, TAGS, HAZARDS, features, probability, attack_slots, identifier


def load(path):
    return json.loads(path.read_bytes())


def transcript(frames, seat):
    logs=defaultdict(list)
    turn=0
    for frame, _ in frames:
        for line in frame['seats'][seat]['input']['protocol']:
            if line.startswith('|turn|'): turn=int(line.split('|')[2])
            elif not line.startswith('|request|'): logs[turn].append(line)
    return logs


def resolved(lines, other, move):
    if move not in TAGS: return False
    actor=other+'a:'
    other_side='p1' if other=='p2' else 'p2'
    for i,line in enumerate(lines):
        parts=line.split('|')
        if not (line.startswith('|move|'+actor) and identifier(parts[3])==move): continue
        effects=[]
        for v in lines[i+1:]:
            if v=='|' or v.startswith(('|move|','|cant|','|upkeep','|turn|')): break
            effects.append(v)
        def has(prefix): return any(x.startswith(prefix) for x in effects)
        if '[miss]' in parts or any(has(x) for x in ('|-fail|','|-miss|','|-immune|','|-block|')): continue
        if TAGS[move]=='boost' and (has('|-boost|'+actor) or has('|-setboost|'+actor)): return True
        if TAGS[move]=='recovery' and (move=='wish' or has('|-heal|'+actor)): return True
        if TAGS[move]=='field':
            if has('|-sidestart|'+(other_side if move in HAZARDS else other)+':'): return True
            if has('|-fieldstart|') or has('|-weather|'): return True
    return False


def area(y,p):
    pos=sum(y); neg=len(y)-pos
    if not pos or not neg: return None
    return float((rankdata(p)[y.astype(bool)].sum()-pos*(pos+1)/2)/(pos*neg))


def score_rows(rows, threshold):
    if not rows: return {'n':0}
    y=np.array([r['label'] for r in rows],int)
    out={'n':len(y),'positive':int(y.sum()),'resolved':sum(r['resolved'] for r in rows)}
    for field in ('p','prior','constant'):
        p=np.array([r[field] for r in rows])
        out[field]=dict(brier=float(np.mean((p-y)**2)),auroc=area(y,p),mean=float(np.mean(p)))
    alarm=[r for r in rows if r['p']>=threshold]
    out['alerts']=len(alarm)
    out['correct_alerts']=sum(r['label'] for r in alarm)
    out['resolved_alerts']=sum(r['resolved'] for r in alarm)
    out['target_groups']=dict(Counter(r['tag'] for r in rows if r['label']))
    out['alerts_by_group']=dict(Counter(r['tag'] for r in alarm if r['label']))
    if len({r['family'] for r in rows})>=2:
        families=sorted({r['family'] for r in rows})
        sums=np.zeros((len(families),3))
        for r in rows:
            e=(r['p']-r['label'])**2
            sums[families.index(r['family'])]+=[(r['constant']-r['label'])**2-e,(r['prior']-r['label'])**2-e,1]
        draws=np.random.default_rng(5301).integers(0,len(families),(20000,len(families)))
        b=sums[draws].sum(1)
        out['brier_gain_ci']=np.quantile(b[:,:2]/b[:,2,None],[.025,.975],axis=0).T.tolist()
    return out


def main():
    plan=load(RUN/'plan.json'); report=load(RUN/'report.json'); model=load(RUN/'model.json')
    assert hashlib.sha256((RUN/'model.json').read_bytes()).hexdigest()==plan['model_sha256']
    for f,h in plan['hashes'].items(): assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    keys=[(f['episode'],s) for f in plan['families'] for s in ('p1','p2')]
    assert len(keys)==256 and keys==[(g['family'],g['candidate']) for g in report['games']]
    predictions=[]; overrides=Counter(); games_changed=0; results=[]; total_decisions=Counter()
    for g in report['games']:
        family,side=g['family'],g['candidate']
        other='p1' if side=='p2' else 'p2'
        path=RUN/f'{family:02d}-{side}'
        raw=(path/'events.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==g['events_sha256'] and load(path/'result.json')==g
        frames=[]
        for line in raw.splitlines():
            e=json.loads(line)
            if 'frame' in e: frames.append((e['frame'],{}))
            else: frames[-1][1][e['side']]=e
        logs=transcript(frames,side)
        changed=0
        for i,(frame,events) in enumerate(frames[:-1]):
            sub={s['side']:s for s in frames[i+1][0]['submitted']}
            for s,ev in events.items():
                seat=frame['seats'][s]
                env=seat['input']
                assert env['side']==s
                for line in env['protocol']:
                    assert not line.startswith('|split|')
                    if line.startswith('|request|'):
                        req=json.loads(line[9:])
                        assert not req or not req.get('side') or req['side']['id']==s
                reply=ev['reply']
                if 'action' not in reply:
                    assert not env['pending']; continue
                assert reply['request_id']==env['request_id'] and sub[s]['accepted'] and sub[s]['action']==reply['action']
                assert seat['mask'][reply['action']]
                total_decisions['candidate' if s==side else 'control']+=1
                sel=reply['selection']
                retained=sel['audit'].get('retained',[])
                if retained:
                    assert reply['configured_search_total_ms']==200
                    assert retained[0]['mass']==max(r['mass'] for r in retained)
                else: assert reply['configured_search_total_ms']==0
                if s!=side:
                    assert 'observation' not in seat and ev['forecast'] is None
                    if retained: assert (reply['decision'],reply['action'])==(retained[0]['choice'],retained[0]['action'])
                    continue
                if 'observation' not in seat or seat['phase']!='move':
                    assert ev['forecast'] is None
                    if retained: assert reply['decision']==retained[0]['choice']
                    continue
                player=seat['observation']['player']
                assert player['side']==s and player['mask']==seat['mask']
                f=features(player); p=probability(model['weights'],f); slots=attack_slots(player)
                assert ev['forecast']==dict(p=p,threshold=model['threshold'],attack=slots)
                attack=next((r for r in retained if r['action'] in slots),None)
                eligible=bool(retained and retained[0]['action']>=8 and attack)
                use=eligible and p>=model['threshold']
                if retained:
                    choice=attack if use else retained[0]
                    assert (reply['action'],reply['decision'])==(choice['action'],choice['choice'])
                changed+=int(use)
                opp=events[other]['reply']
                if 'action' in opp and frame['seats'][other]['phase']=='move':
                    move=opp['decision'].removesuffix('-tera') if opp['action']<8 else ''
                    tag=TAGS.get(move)
                    did_resolve=resolved(logs[player['turn']],other,move)
                    predictions.append(dict(family=family,eligible=eligible,p=p,prior=probability(model['prior_baseline'],f),
                                            constant=model['base_rate'],tag=tag,label=int(bool(tag)),resolved=int(did_resolve)))
                    if use: overrides[tag or 'other']+=1
        assert changed==g['overrides']
        games_changed+=bool(changed)
        outcome=frames[-1][0]['outcome']
        assert outcome==g['outcome']
        score=outcome['rewards'][side] if outcome['kind']=='terminal' else None
        assert score==g['score']
        results.append(score)
    a=np.array([np.nan if x is None else x for x in results]).reshape(-1,2)
    lo=np.nan_to_num(a,nan=0).mean(1); hi=np.nan_to_num(a,nan=1).mean(1)
    draws=np.random.default_rng(5302).integers(0,len(lo),(20000,len(lo)))
    output=dict(forecasts=score_rows(predictions,model['threshold']),
                eligible=score_rows([r for r in predictions if r['eligible']],model['threshold']),
                outcomes=dict(Counter(str(x) for x in results)),score_bounds=[lo.mean(),hi.mean()],
                team_paired_95=[np.quantile(lo[draws].mean(1),.025),np.quantile(hi[draws].mean(1),.975)],
                changed_games=games_changed,overrides=sum(g['overrides'] for g in report['games']),
                override_labels=overrides,decisions=total_decisions,
                sweeps_splits_losses=[int(np.sum(np.all(a==1,axis=1))),int(np.sum(np.sum(a,axis=1)==1)),int(np.sum(np.all(a==0,axis=1)))],
                game_seconds=report['seconds'])
    with (RUN/'verification.json').open('x') as out: json.dump(output,out,indent=2)
    print(json.dumps(output,indent=2))


if __name__=='__main__': main()
