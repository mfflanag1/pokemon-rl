"""Exact structured features with observation-local reuse of public calculations.

The legacy 928-vector, history validation, category vocabularies and packing are
unchanged. Caches exist only inside one call; callers must not mutate an input
while it is being encoded, as with the reference encoder. No private information
or cross-request state is introduced.
"""
import math

import numpy as np

from pokemon_full.features import hp_fraction, STATS, BOOSTS
from pokemon_switch_audit.semantic import TYPES, to_id
from pokemon_terminal_matchup.features import (
    CHANNELS, EXTRA, base_encode as legacy_encode, _number, _types, _move,
)
from pokemon_structured_policy.features import (
    FEATURES, FIELD_SHAPES, _INTEGER_FIELDS, _STATUS, category, _history, pack,
)


def _extras(player, catalog, mask):
    if catalog['schema_version'] != 'f17-public-metadata-v1' or tuple(catalog['types']) != TYPES:
        raise ValueError('Metadata schema/types changed')
    ordinary_cache, move_cache, lookup_cache, effect_cache = {}, {}, {}, {}
    mon_rows, incoming_cache = {}, {}

    def ordinary(mon):
        key = id(mon)
        if key not in ordinary_cache:
            # Even an explicit dynamic type requires the public species record.
            species = _types(catalog['species'][to_id(mon['species'])]['types'])
            ordinary_cache[key] = _types(mon['types'], dynamic=True) if mon.get('types') is not None else species
        return ordinary_cache[key]

    def tera(mon):
        value = mon.get('tera')
        if value and value not in TYPES:
            raise ValueError('Invalid public Tera type')
        return value

    def defense(mon, prospective=None):
        original = ordinary(mon)
        transformed = prospective or tera(mon)
        return [transformed] if transformed and transformed != 'Stellar' else original

    def effect(typ, defending):
        if typ not in TYPES or not defending:
            return 0.
        key = typ, tuple(defending)
        if key not in effect_cache:
            values = [1. if t == '???' else _number(catalog['effectiveness'][typ][t], 0, 2) for t in defending]
            if any(v not in (0, .5, 1, 2) for v in values):
                raise ValueError('Invalid nominal type chart')
            effect_cache[key] = math.prod(values)
        return effect_cache[key]

    def stab(typ, mon, prospective=None):
        original = ordinary(mon)
        transformed = prospective or tera(mon)
        if transformed and transformed != 'Stellar' and typ == transformed:
            return 2. if typ in original else 1.5
        return 1.5 if typ in original else 1.

    def lookup(move_id):
        key = to_id(move_id)
        if key not in lookup_cache:
            lookup_cache[key] = catalog['moves'][key]
        return lookup_cache[key]

    def move_metadata(move):
        key = id(move)
        if key not in move_cache:
            move_cache[key] = _move(move)
        return move_cache[key]

    # Preserve validation of every observed record, including masked actions.
    for mon in player['own'] + player['opponent']:
        if mon is not None:
            defense(mon)
            for move_id in mon['moves']:
                move_metadata(lookup(move_id))
    for move in player['active_moves']:
        move_metadata(move)
    active = [m for m in player['own'] if m and m['active']]
    foes = [m for m in player['opponent'] if m and m['active']]
    if len(active) > 1 or len(foes) > 1:
        raise ValueError('Expected singles public projection')
    foe = foes[0] if foes else None
    ft = defense(foe) if foe else []
    fh, fk = hp_fraction(foe['condition']) if foe else (0., 0.)
    revealed = [lookup(m) for m in foe['moves']] if foe else []
    damaging = [m for m in revealed if m['category'] != 'Status' and m['base_power'] > 0]

    def outgoing(move, mon, prospective):
        typ, category_, power = move_metadata(move)
        s = stab(typ, mon, prospective) if typ in TYPES else 0.
        e = effect(typ, ft)
        p = (power / 250) * (s / 2) * (e / 4) if category_ != 'Status' else 0.
        return [float(category_ == c) for c in ('Physical', 'Special', 'Status')] + [power / 250, s / 2, float(bool(ft)), e / 4, p]

    out = np.zeros((14, CHANNELS), dtype=np.float32)
    for i in range(14):
        if not mask[i]:
            continue
        mon = active[0] if i < 8 and active else (player['own'][i - 8] if i >= 8 else None)
        if mon is None:
            raise ValueError('Legal action requires own member')
        prospective = mon.get('tera_type') if 4 <= i < 8 else None
        if 4 <= i < 8 and prospective not in TYPES:
            raise ValueError('Legal Tera action requires known own Tera type')
        dt = defense(mon, prospective)
        row = out[i]
        row[:4] = [1, i < 8, i >= 8, 4 <= i < 8]
        if i < 8:
            if i % 4 >= len(player['active_moves']):
                raise ValueError('Legal move slot missing metadata')
            row[4:12] = outgoing(player['active_moves'][i % 4], mon, prospective)
        elif mon['moves']:
            candidates = [outgoing(lookup(m), mon, None) for m in mon['moves']]
            row[4:12] = max(candidates, key=lambda c: c[-1])
        row[9] = bool(ft)
        mon_key = id(mon)
        if mon_key not in mon_rows:
            mon_rows[mon_key] = [*hp_fraction(mon['condition']),
                any(s in (mon['condition'] or '').split()[1:] for s in ('brn', 'par', 'slp', 'psn', 'tox', 'frz'))]
        row[12:15] = mon_rows[mon_key][:3]
        row[15:18] = [fh, fk, min(len(revealed), 4) / 4]
        defense_key = tuple(dt)
        if defense_key not in incoming_cache:
            incoming_cache[defense_key] = max((m['base_power'] / 250 * stab(m['type'], foe) / 2 * effect(m['type'], dt) / 4 for m in damaging), default=0.)
        row[18] = incoming_cache[defense_key]
        row[19] = bool(damaging)
        if len(mon_rows[mon_key]) == 3:
            for stat in ('atk', 'spa', 'def', 'spd', 'spe'):
                if stat not in mon.get('stats', {}):
                    raise ValueError('Legal action requires known own stats')
                value = _number(mon['stats'][stat], 0, 1200)
                stage = _number(mon.get('boosts', {}).get(stat, 0), -6, 6)
                if not stage.is_integer():
                    raise ValueError('Invalid boost stage')
                mon_rows[mon_key].append(value * ((2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)) / 1200)
        row[20:] = mon_rows[mon_key][3:]
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite nominal features')
    return out.reshape(EXTRA)


def base_encode(player, catalog, arm):
    if arm not in ('zero', 'matchup'):
        raise ValueError('Unknown matchup arm')
    base, mask = legacy_encode(player)
    extra = _extras(player, catalog, mask)
    return np.concatenate((base, extra if arm == 'matchup' else np.zeros_like(extra))), mask


def encode(player, catalog, history):
    """Reference structured layout, with only the nominal-prefix work reused."""
    try:
        base, mask = base_encode(player, catalog, 'matchup')
    except KeyError as error:
        raise ValueError(f'Missing required player field or public metadata: {error}') from error
    if player['schema_version'] != 'full-showdown-player-v2':
        raise ValueError('Structured actor requires the v2 player projection')
    result = {key: np.zeros(shape, dtype=np.int32 if key in _INTEGER_FIELDS else np.float32)
              for key, shape in FIELD_SHAPES.items()}
    result['base'] = base
    for i, mon in enumerate(player['own'] + player['opponent']):
        if mon is None:
            continue
        own = i < 6
        result['species'][i] = category('species', mon['species'])
        result['ability'][i] = category('abilities', mon.get('ability'))
        result['item'][i] = category('items', mon.get('item'))
        types = mon.get('types')
        type_known = types is not None
        if types is None:
            types = catalog['species'][to_id(mon['species'])]['types']
        if len(types) > 3:
            raise ValueError('Too many dynamic public types')
        result['types'][i, :3] = 1
        result['types'][i, :len(types)] = [category('types', name) for name in types]
        result['types'][i, 3] = category('types', mon.get('tera'))
        result['types'][i, 4] = category('types', mon.get('tera_type')) if own else 0
        result['moves'][i] = 1 if own else 0
        result['moves'][i, :min(4, len(mon['moves']))] = [category('moves', name) for name in mon['moves'][:4]]
        condition = mon.get('condition')
        status = (condition or '').split(' ')[1:]
        result['status'][i] = _STATUS.get(status[0], 0) if status else (1 if condition else 0)
        stats, boosts = mon.get('stats', {}), mon.get('boosts', {})
        result['mon_numeric'][i] = [
            1, own, bool(mon['active']), *hp_fraction(condition), mon['level'] / 100., bool(stats),
            *[stats.get(stat, 0) / 600. for stat in STATS],
            *[boosts.get(stat, 0) / 6. for stat in BOOSTS],
            bool(mon.get('reviving')), type_known, mon.get('tera') is not None,
            mon.get('ability') is not None, mon.get('item') is not None,
        ]
    for i in range(14):
        if i < 8:
            if i % 4 >= len(player['active_moves']):
                continue
            move = player['active_moves'][i % 4]
            result['action_move'][i] = category('moves', move['id'])
            result['action_type'][i] = category('types', move['type'])
            result['action_numeric'][i] = [1, 1, 0, i >= 4, (move['pp'] or 0) / 64.,
                                            (move['maxpp'] or 0) / 64., move['base_power'] / 250., move['disabled']]
        else:
            result['action_numeric'][i, :4] = [1, 0, 1, 0]
    _history(history, player, result)
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite structured features')
    return result, mask


def encode_packed(player, catalog, history):
    tensors, mask = encode(player, catalog, history)
    return pack(tensors), mask
