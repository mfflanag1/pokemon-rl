"""Recheck both ranking rules and the paired F51 score against the saved game logs."""
import importlib
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

baseline = importlib.import_module('check-hybrid-search')
RUN = baseline.ROOT/'artifacts/runs/f51-search-ranking-match-v1'


def action_type(action):
    if action < 4:
        return 'move'
    if action < 8:
        return 'tera'
    return 'switch'


def main():
    plan = baseline.read(RUN/'plan.json')
    assert plan['modules'] == {'hybrid':'pokemon_hybrid_search','search':'pokemon_search_top_mass'}
    # The F50 checker replays policy inference, accepted actions, provenance,
    # terminal rewards, both seats, confidence bounds and hashes.
    baseline.RUN = RUN
    with redirect_stdout(io.StringIO()) as captured:
        baseline.main()
    results = json.loads(captured.getvalue())
    roots, close, differing = Counter(), Counter(), Counter()
    changes = Counter()
    for row in baseline.read(RUN/'report.json')['games']:
        folder = RUN/f"{row['family']:02d}-{row['candidate']}"
        with (folder/'events.jsonl').open() as events:
            for line in events:
                event = json.loads(line)
                reply = event.get('reply', {})
                selection = reply.get('selection', {})
                if selection.get('kind') != 'native-legal-root':
                    continue
                role = 'hybrid' if event['side'] == row['candidate'] else 'search'
                roots[role] += 1
                audit = selection['audit']
                legal = [r for r in audit['candidates'] if type(r['action']) is int
                         and 0 <= r['action'] < 14 and selection['legal_mask'][r['action']]]
                leader = min(legal, key=lambda r: (-r['mass'], r['insertion_index']))
                assert leader['mass'] == audit['highest_legal_mass']
                assert leader['choice'] == audit['retained'][0]['choice']
                close[role] += int(len(audit['retained']) > 1)
                different = leader['action'] != reply['action']
                differing[role] += int(different)
                if role == 'search':
                    assert (reply['decision'], reply['action']) == (leader['choice'], leader['action'])
                elif different:
                    changes[action_type(leader['action'])+' to '+action_type(reply['action'])] += 1
    results.update(root_searches_by_role=roots, close_roots_by_role=close,
                   different_from_top_mass=differing, hybrid_changes_by_action_type=changes)
    return results


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
