"""Replay all F55 overrides and freeze player-only inputs before observing outcomes."""
import importlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from pokemon_attack_value import ROOT, RUN as F54, packet, predictions
from pokemon_free_turn import features

fork = importlib.import_module('run-switch-forks')
SOURCE = ROOT / 'artifacts/runs/f55-close-attack-v1'
OUT = ROOT / 'artifacts/runs/f56-close-attack-forks-v1'
FEATURES = ['search_ratio', 'own_hp', 'foe_hp', 'switch_advantage', 'damage', 'hp_pressure',
            'priority', 'free_turn', 'heal', 'own_hazards', 'own_boosted', 'foe_boosted', 'turn']


def collect():
    fork.SOURCE = SOURCE
    games = fork.read(SOURCE / 'report.json')['games']
    verified = fork.read(SOURCE / 'verification.json')
    model = fork.read(F54 / 'model.json')
    cases, players = [], []
    for g in games:
        side = g['candidate']
        game = f"{g['family']:02d}-{side}"
        assert fork.sha((SOURCE/game/'events.jsonl').read_bytes()) == g['events_sha256']
        count = 0
        for step, (frame, replies) in enumerate(fork.frames(game)):
            r = replies.get(side, {})
            retained = r.get('selection', {}).get('audit', {}).get('retained', [])
            if not retained or r['action'] == retained[0]['action']:
                continue
            p = frame['seats'][side]['observation']['player']
            stay, switch = r['action'], retained[0]['action']
            assert p['side'] == side and p['phase'] == 'move' and stay < 8 <= switch
            ratio = next(x['mass'] for x in retained if x['action'] == stay) / retained[0]['mass']
            assert .75 <= ratio <= 1
            cases.append(dict(id=f'f56-{game}-{step:03d}', family=g['family'], game=game, step=step,
                              side=side, turn=p['turn'], stay=stay, switch=switch, hybrid_stay=True,
                              ratio=ratio, move=p['active_moves'][stay % 4]['id']))
            players.append(p)
            count += 1
        assert count == g['overrides']
    assert len(cases) == verified['overrides'] == 193 and len({c['game'] for c in cases}) == 125
    raw = subprocess.run(['node','packages/search-match/attack-value.mjs'], cwd=ROOT,
                         input=json.dumps(players),capture_output=True,text=True,check=True)
    for c, p, proxy in zip(cases, players, json.loads(raw.stdout), strict=True):
        ctx = packet(p, proxy, model['recovery'])
        a, s = c['stay'], c['switch']
        assert a in ctx['attack']
        pred = predictions(model, ctx, a, s, c['ratio'])
        f = features(p)
        c['inputs'] = dict(zip(FEATURES, [c['ratio'], ctx['own_hp'], ctx['foe_hp'], ctx['bench'][s-8],
                        pred['damage'], min(2.,pred['damage']/max(.05,ctx['foe_hp'])), ctx['pressure'][a]['priority'],
                        ctx['free'], ctx['heal'], f['own_hazards'], f['own_boosted'], f['foe_boosted'], f['turn']], strict=True))
        c['historical_gain'] = pred['gain']
    return cases


def main():
    cases = collect()
    families = sorted({c['family'] for c in cases},key=lambda n:fork.seed('f56-holdout-v1',n))
    OUT.mkdir(exist_ok=False)
    fork.save(OUT/'plan.json',dict(cases=cases, repeats=2, train_families=families[::2], test_families=families[1::2],
        features=FEATURES, early_plan='Primary: learn one transparent split on training families; choose the feature, direction and training quartile threshold maximizing mean paired win gain over switching. Require each training subgroup >=20% and >=12 positions. Test selection lift (attack-minus-switch in flagged minus unflagged) on untouched families. Compare chosen policy with always-switch and always-attack. Secondary: fixed ridge with standardized inputs, penalty 0.25 times train n, threshold zero on same holdout; frozen F54 >=0.02 on all positions. Cluster percentile intervals by original team family. Report cutoffs as bounds.',
        source_report_sha256=fork.sha((SOURCE/'report.json').read_bytes()), model_sha256=fork.sha((F54/'model.json').read_bytes())))
    jobs = [(c,rep,b,OUT/c['id']/f'{rep}-{b}') for c in cases for rep in (0,1) for b in ('stay','switch')]
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n,_ in enumerate(pool.map(fork.play,jobs),1):
            if n % 64 == 0: print(n,'of',len(jobs),'branches',flush=True)
    fork.save(OUT/'finished.json',dict(branches=len(jobs),seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
