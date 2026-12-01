"""Deterministic revival selection using only current legality and observed own HP."""
from __future__ import annotations
import re
from pokemon_teacher_legality.teacher import validate_legality


def update_known_max_hp(request, known):
    """Cache exact own HP denominators; fainted `0 fnt` never erases known maxima."""
    roster = request.get('side', {}).get('pokemon')
    if not isinstance(roster, list) or not 1 <= len(roster) <= 6:
        raise ValueError('Own request roster missing or malformed')
    updated = dict(known)
    seen = set()
    for raw in roster:
        ident = raw.get('ident')
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError('Own request identity missing or duplicated')
        seen.add(ident)
        condition = raw.get('condition')
        if condition == '0 fnt':
            continue
        match = re.fullmatch(r'(\d+)/(\d+)(?: [a-z]+)?', condition or '')
        if not match:
            raise ValueError('Own request HP condition malformed')
        hp, maximum = map(int, match.groups())
        if not 0 <= hp <= maximum or maximum <= 0:
            raise ValueError('Own request HP bounds malformed')
        updated[ident] = maximum
    return updated


def select_revival_action(request, legal_mask, known_max_hp):
    """Return None for ordinary requests; malformed revival requests fail closed."""
    validate_legality(legal_mask, request.get('rqid'))
    roster = request.get('side', {}).get('pokemon', [])
    if not isinstance(roster, list):
        raise ValueError('Own request roster malformed')
    if any(type(raw.get('reviving', False)) is not bool for raw in roster):
        raise ValueError('Revival flag must be boolean')
    reviving = [raw for raw in roster if raw.get('reviving', False)]
    if not reviving:
        return None
    if (len(reviving) != 1 or reviving[0].get('active') is not True
            or request.get('forceSwitch') != [True]
            or sum(raw.get('active') is True for raw in roster) != 1):
        raise ValueError('Malformed recognized revival request')
    if len(roster) > 6 or len({raw.get('ident') for raw in roster}) != len(roster):
        raise ValueError('Revival request identity inventory')
    legal = [action for action, allowed in enumerate(legal_mask) if allowed]
    if not legal or any(action < 8 or action - 8 >= len(roster) for action in legal):
        raise ValueError('Revival mask must contain only existing target slots')
    candidates = []
    for action in legal:
        raw = roster[action - 8]
        maximum = known_max_hp.get(raw.get('ident'))
        if raw.get('active') is not False or raw.get('condition') != '0 fnt':
            raise ValueError('Revival target is not a fainted nonactive teammate')
        if type(maximum) is not int or maximum <= 0:
            raise ValueError('Revival target lacks exact observed own maximum HP')
        candidates.append({'action': action, 'slot': action - 7, 'ident': raw['ident'],
                           'observed_own_max_hp': maximum})
    chosen = min(candidates, key=lambda row: (-row['observed_own_max_hp'], row['slot']))
    return {'action': chosen['action'], 'slot': chosen['slot'], 'ident': chosen['ident'],
            'audit': {'schema_version': 'f41-revival-choice-v1', 'candidates': candidates,
                      'action': chosen['action'], 'ranking': 'maximum observed own max HP; ascending numeric slot tie break',
                      'native_search_invoked': False, 'selection_rng_draws': 0,
                      'information': 'Current own request and exact maximum HP from earlier own requests.'}}
