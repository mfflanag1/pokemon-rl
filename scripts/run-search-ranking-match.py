"""F51 local comparison of the frozen F50 hybrid and a top-search-mass opponent."""
import importlib
import json
from pathlib import Path

# F50's runner is bound by its published plan. Reuse its match, timing and
# scoring code while configuring a new schedule and a separate output root.
match = importlib.import_module('run-hybrid-search')
f50_plan = match.plan
NAMESPACE = 'f51-search-ranking-match-v1'


def plan(checkpoint):
    plan = f50_plan(checkpoint)
    previous = json.loads((match.ROOT/'artifacts/runs/f50-neural-search-tiebreak-v1/plan.json').read_text())
    for filename, expected in previous['source_sha256'].items():
        if match.digest(match.ROOT/filename) != expected:
            raise ValueError('F50 source changed: ' + filename)
    if previous['checkpoint']['parameter_hash'] != checkpoint['parameter_hash']:
        raise ValueError('F50 checkpoint changed')
    def teams(schedule):
        return {team['team_key'] for family in schedule for team in family['teams']}
    if teams(previous['families']) & teams(plan['families']):
        raise ValueError('F50 development teams reused')
    plan['comparator_rule'] = 'First retained choice with greatest aggregated native legal search mass.'
    for path in [Path(__file__).resolve(), match.ROOT/'python/pokemon_search_top_mass.py']:
        plan['source_sha256'][str(path.relative_to(match.ROOT))] = match.digest(path)
    return plan


if __name__ == '__main__':
    match.NS = NAMESPACE
    match.OUT = match.ROOT/'artifacts/runs'/NAMESPACE
    match.MODULES = {**match.MODULES, 'search': 'pokemon_search_top_mass'}
    match.plan = plan
    match.main()
