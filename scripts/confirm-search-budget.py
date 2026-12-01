"""F59 confirmation using the F58 match implementation and a disjoint panel."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib
import time

match = importlib.import_module('run-search-budget')
base = match.schedule_lib
ROOT = match.ROOT
PILOT = match.RUN
RUN = ROOT/'artifacts/runs/f59-search-budget-confirmation-v1'
PAIRS = 384


def main():
    pilot = base.read(PILOT/'plan.json')
    for p,h in pilot['hashes'].items():
        assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    assert pilot['parallel_games']==match.PARALLEL==8 and pilot['search_setting_ms']==[100,400]
    base.HISTORICAL = [*base.HISTORICAL,'f53-free-turn-v1','f54-attack-value-v1',
                       'f55-close-attack-v1','f57-reverse-ridge-v1',PILOT.name]
    match.RUN = RUN
    base.NS = RUN.name
    base.N = PAIRS
    families = base.schedule()
    assert len(families)==PAIRS
    files = ['scripts/confirm-search-budget.py','packages/search-match/check-search-budget.mjs']
    plan = {**pilot,'families':families,'hashes':{**pilot['hashes'],**{p:sha256((ROOT/p).read_bytes()).hexdigest() for p in files}},
            'panel':'768 new games, 384 fresh team pairs. Evaluate on this panel alone. Retain every scheduled seat. No interim stopping or sample extension.'}
    RUN.mkdir(exist_ok=False)
    base.save(RUN/'plan.json',plan)
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=match.PARALLEL) as pool:
        for row in pool.map(match.play,[(f,s) for f in families for s in match.SIDES]):
            rows.append(row)
            if len(rows)%128==0: print(len(rows),'of',2*PAIRS,'complete',flush=True)
    base.save(RUN/'report.json',dict(games=rows,seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
