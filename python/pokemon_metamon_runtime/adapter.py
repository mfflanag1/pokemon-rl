"""F44 own-request Revival Blessing adaptation of the preserved F43 adapter.

The caller owns the model's recurrent cache, previous action, and time index and
must reset them per battle. This adapter owns only the native parser and native
stateful observation space. Waiting packets never create model timesteps. Any
rejected choice aborts this compatibility attempt; no fallback or resampling is
performed and a partially advanced recurrent cache must not be reused.
"""
import copy
from dataclasses import dataclass
import hashlib
import json
import logging
import re

import numpy as np

FORMAT = 'gen9randombattle'
EXTERNAL_SCHEMA = 'f34-external-player-v1'
EXTERNAL_FIELDS = {'schema_version', 'side', 'request_id', 'pending', 'protocol'}


def _identifier(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def _mask(value):
    result = np.asarray(value)
    if result.shape != (14,) or result.dtype != np.bool_:
        raise ValueError('Authoritative action mask must contain exactly 14 booleans')
    return result


def order_to_local_action(order, request, authoritative_mask, native_index=None):
    """Resolve a native BattleOrder by current own-request identity, never index."""
    mask = _mask(authoritative_mask)
    message = getattr(order, 'message', None)
    if not isinstance(message, str) or not message.startswith('/choose '):
        raise ValueError('Native order lacks an explicit choose command')
    command = message[len('/choose '):]
    if command.startswith('move '):
        move = command[len('move '):]
        tera = move.endswith(' terastallize')
        if tera:
            move = move[:-len(' terastallize')]
        # Move IDs/names are resolved against the request; modifiers must not be
        # silently stripped and an invalid Tera choice must not become ordinary.
        if any(word in move.split() for word in ('mega', 'dynamax', 'zmove', 'terastallize')):
            raise ValueError('Unsupported native move modifier')
        active = request.get('active')
        if not isinstance(active, list) or len(active) != 1 or request.get('forceSwitch', [False])[0]:
            raise ValueError('Native move on a non-move request')
        options = active[0].get('moves', [])
        recharge = (len(options) == 1 and
            _identifier(options[0].get('id', options[0].get('move', ''))) == 'recharge')
        if recharge and move == '1':
            # Native Recharge orders serialize as a slot, including aliases from
            # native switch indices. Preserve that native alias distribution only
            # for the authoritative singleton ordinary Recharge request. Tera-
            # advertised Recharge remains unqualified and fails closed.
            if tera or active[0].get('canTerastallize') or np.flatnonzero(mask).tolist() != [0]:
                raise ValueError('Unsupported Recharge modifier or nonsingleton request')
            matches = [0]
        else:
            matches = [i for i, option in enumerate(options)
                       if _identifier(move) == _identifier(option.get('id', option.get('move', '')))]
        if len(matches) != 1 or not 0 <= matches[0] < 4:
            raise ValueError('Native move identity is missing or ambiguous in own request')
        if native_index is not None and native_index >= 9 and not tera:
            raise ValueError('Native Tera action silently converted to ordinary move')
        action = matches[0] + (4 if tera else 0)
    elif command.startswith('switch '):
        identity = _identifier(command[len('switch '):])
        party = request.get('side', {}).get('pokemon', [])
        matches = []
        for i, pokemon in enumerate(party):
            nickname = pokemon.get('ident', '').split(': ', 1)[-1]
            species = pokemon.get('details', '').split(',', 1)[0]
            if identity and identity in {_identifier(nickname), _identifier(species)}:
                matches.append(i)
        if len(matches) != 1 or not 0 <= matches[0] < 6:
            raise ValueError('Native switch identity is missing or ambiguous in own request')
        action = 8 + matches[0]
    else:
        raise ValueError('Unsupported native order; no fallback action is admitted')
    if not mask[action]:
        raise ValueError('Native order disagrees with authoritative request mask')
    return action


@dataclass(frozen=True)
class PreparedDecision:
    request_id: int
    state: object
    observation: dict
    reward: float
    native_to_local: tuple
    request: dict



from metamon.env.metamon_battle import MetamonBackendBattle
from metamon.backend.replay_parser.replay_state import Pokemon as ReplayPokemon
from poke_env.environment import Status


def resolve_own_request_pokemon(battle, pokemon):
    """Resolve an existing own native object, without creating or guessing one."""
    if not isinstance(pokemon, dict) or not pokemon.get('ident', '').startswith(battle.player_role + ': '):
        raise ValueError('Revival target is not identified as an own Pokemon')
    details = pokemon.get('details')
    if not isinstance(details, str):
        raise ValueError('Revival target lacks authoritative details')
    own_team = [p for p in battle._current_turn.get_pokemon(battle.player_role == 'p1') if p is not None]
    name, _ = ReplayPokemon.identify_from_details(details, gen=battle.gen)
    matches = [p for p in own_team if p.name == name]
    if not matches:
        base_name, _ = ReplayPokemon.identify_from_details(details, gen=battle.gen, get_base_species=True)
        matches = [p for p in own_team if p.had_name == base_name]
    if len(matches) != 1:
        raise ValueError('Revival target identity is missing or ambiguous in known own team')
    return matches[0]


class RevivalRequestBattle(MetamonBackendBattle):
    """Expose all request-legal revival targets; the native policy selects one.

    Upstream skips the side update during revival, and its unreachable target
    branch expects the reviving flag on a fainted target. Showdown instead marks
    the active user of Revival Blessing. The adaptation changes only native
    target availability for that explicit boundary; it does not modify the
    native Pokemon state, observations, target ordering, or policy logits.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.revival_requests = 0
        self.last_revival_targets = ()

    def _update_turn_from_request(self, request):
        super()._update_turn_from_request(request)
        if not self.reviving:
            return
        side = request.get('side')
        party = side.get('pokemon') if isinstance(side, dict) else None
        if (not isinstance(side, dict) or side.get('id') != self.player_role or
                not isinstance(party, list) or not 1 <= len(party) <= 6 or
                request.get('wait', False) or request.get('forceSwitch') != [True] or
                'active' in request):
            raise ValueError('Unsupported revival request boundary')
        active = [p for p in party if p.get('active') is True]
        users = [p for p in party if p.get('reviving') is True]
        if len(active) != 1 or len(users) != 1 or active[0] is not users[0]:
            raise ValueError('Revival request must identify exactly one active reviving user')
        active_native = resolve_own_request_pokemon(self, active[0])
        own_active = [p for p in self._current_turn.get_active_pokemon(self.player_role == 'p1') if p is not None]
        if len(own_active) != 1 or own_active[0].unique_id != active_native.unique_id:
            raise ValueError('Revival active identity disagrees with native player state')
        targets, records, seen = [], [], set()
        for slot, pokemon in enumerate(party):
            if type(pokemon.get('active')) is not bool or not isinstance(pokemon.get('condition'), str):
                raise ValueError('Malformed authoritative revival party member')
            if pokemon['active'] or not pokemon['condition'].endswith(' fnt'):
                continue
            native = resolve_own_request_pokemon(self, pokemon)
            if native.unique_id in seen or native.unique_id == active_native.unique_id or native.status != Status.FNT:
                raise ValueError('Revival target identity/status disagrees with native state')
            seen.add(native.unique_id)
            targets.append(native)
            records.append({'request_slot': slot, 'local_action': 8 + slot,
                'ident': pokemon['ident'], 'native_name': native.name})
        if not targets:
            raise ValueError('Revival request has no fainted inactive own targets')
        self._available_switches = targets
        self.revival_requests += 1
        self.last_revival_targets = tuple(records)


class MetamonAdapter:
    def __init__(self, *, side, battle_tag, observation_space, action_space, reward_function, logger=None):
        if side not in ('p1', 'p2'):
            raise ValueError('External side must be p1 or p2')
        if not isinstance(battle_tag, str) or not battle_tag.startswith(f'battle-{FORMAT}-'):
            raise ValueError('Battle tag must retain the actual gen9randombattle format')
        if action_space.gym_space.n != 13:
            raise ValueError('F44 requires native Kakuna DefaultActionSpace with 13 actions')
        self.side = side
        self.battle = RevivalRequestBattle(battle_tag=battle_tag, username=f'Full {side}',
            logger=logger or logging.getLogger('f44.metamon'), save_replays=False, gen=9)
        self.observation_space = copy.deepcopy(observation_space)
        self.observation_space.reset()
        self.action_space = copy.deepcopy(action_space)
        self.reward_function = copy.deepcopy(reward_function)
        self.request_id = -1
        self.request_count = 0
        self.pending = False
        self.request = None
        self.prepared = None
        self.outstanding = None
        self.previous_state = None
        self.prepared_request_ids = set()
        self.protocol_lines = 0
        self.protocol_sha256 = hashlib.sha256()
        self.failed = False

    def _ensure_live(self):
        if self.failed:
            raise RuntimeError('Metamon adapter failed; no continuation or retry admitted')

    def ingest(self, external):
        self._ensure_live()
        if self.outstanding is not None:
            raise RuntimeError('Acknowledge the outstanding native action before ingesting its next packet')
        if self.prepared is not None:
            raise RuntimeError('Select and acknowledge the prepared native decision before ingesting its next packet')
        if not isinstance(external, dict) or set(external) != EXTERNAL_FIELDS:
            raise ValueError('Expected only the player-visible external envelope')
        if external['schema_version'] != EXTERNAL_SCHEMA or external['side'] != self.side:
            raise ValueError('Foreign or unknown external player envelope')
        request_id = external['request_id']
        if type(request_id) is not int or request_id < 0 or request_id < self.request_id:
            raise ValueError('Stale or invalid coordinator request ID')
        if type(external['pending']) is not bool or not isinstance(external['protocol'], list):
            raise ValueError('Malformed external pending flag/protocol')
        parsed, request_events = [], 0
        for line in external['protocol']:
            if not isinstance(line, str) or '\n' in line or '\r' in line or line.startswith('|split|'):
                raise ValueError('Unsplit or multiline protocol at player-only boundary')
            request = None
            if line.startswith('|request|'):
                request_events += 1
                request = json.loads(line[len('|request|'):])
                if request is not None and not isinstance(request, dict):
                    raise ValueError('Invalid own request object')
                if request is not None:
                    own_side = request.get('side')
                    if not isinstance(own_side, dict) or own_side.get('id') != self.side:
                        raise ValueError('Foreign or missing private side in request')
                    if request.get('teamPreview'):
                        raise ValueError('Unexpected preview in actual random-battle format')
            parsed.append((line, request))
        if self.request_count + request_events != request_id:
            raise ValueError('External protocol cursor/request ID mismatch')
        try:
            for line, request in parsed:
                pieces = line.split('|')
                if len(pieces) > 1 and pieces[0] == '':
                    # Match MetamonPlayer: its replay parser sees request/win/error
                    # messages too, before the separate native request update.
                    self.battle.parse_message(pieces)
                if line.startswith('|request|'):
                    self.request_count += 1
                    if request is not None:
                        self.battle.parse_request(request)
                    self.request = copy.deepcopy(request)
                if len(pieces) > 1 and pieces[1] == 'turn':
                    self.battle._mm_battle.turnlist = self.battle._mm_battle.turnlist[-2:]
                self.protocol_lines += 1
                self.protocol_sha256.update((line + '\n').encode())
            self.request_id, self.pending = request_id, external['pending']
            if self.pending and (self.request is None or self.request.get('wait', False)):
                raise ValueError('Pending external envelope has no actionable own request')
        except BaseException:
            self.failed = True
            raise

    def prepare(self, authoritative_mask):
        from metamon.interface import UniversalState, UniversalAction
        self._ensure_live()
        mask = _mask(authoritative_mask)
        if not self.pending:
            if mask.any():
                raise ValueError('Waiting external envelope has actionable mask')
            return None
        if self.outstanding is not None:
            raise RuntimeError('Previous native decision has not been acknowledged')
        if self.request_id in self.prepared_request_ids:
            raise RuntimeError('Native request already prepared; no repeated recurrent timestep')
        if not mask.any():
            raise ValueError('Pending external envelope lacks legal actions')
        try:
            state = UniversalState.from_Battle(self.battle)
            if state.format != FORMAT or state.agent_format != FORMAT:
                raise ValueError('Native state changed or aliased actual battle format')
            legal = UniversalAction.definitely_valid_actions(state, self.battle)
            if not legal:
                raise ValueError('Native parser produced no legal actions for actionable request')
            mapping = [-1] * 13
            for universal in legal:
                native = self.action_space.action_to_agent_output(state, universal)
                if type(native) is not int or not 0 <= native < 13:
                    raise ValueError('Native action outside Kakuna 13-action space')
                order = universal.to_BattleOrder(self.battle)
                if order is None:
                    raise ValueError('Native legal action has no order')
                mapping[native] = order_to_local_action(order, self.request, mask, native_index=native)
            if set(i for i in mapping if i >= 0) != set(np.flatnonzero(mask).tolist()):
                raise ValueError('Native legal-action coverage differs from authoritative own request')
            obs = self.observation_space.state_to_obs(state)
            obs['illegal_actions'] = np.asarray([value < 0 for value in mapping], bool)
            reward = 0. if self.previous_state is None else float(self.reward_function(self.previous_state, state))
            if not np.isfinite(reward):
                raise ValueError('Nonfinite native reward')
            self.prepared = PreparedDecision(self.request_id, state, obs, reward,
                tuple(mapping), copy.deepcopy(self.request))
            self.previous_state = copy.deepcopy(state)
            self.prepared_request_ids.add(self.request_id)
            return self.prepared
        except BaseException:
            self.failed = True
            raise

    def map_action(self, native_index, request_id):
        self._ensure_live()
        if self.prepared is None or request_id != self.request_id or request_id != self.prepared.request_id:
            raise RuntimeError('No prepared decision for this coordinator request ID')
        if self.outstanding is not None:
            raise RuntimeError('Native decision already selected; no resampling')
        if type(native_index) is not int or not 0 <= native_index < 13:
            raise ValueError('Invalid native model action index')
        local = self.prepared.native_to_local[native_index]
        if local < 0:
            self.failed = True
            raise ValueError('Native model selected a masked action; no fallback')
        self.outstanding = {'side': self.side, 'request_id': request_id,
            'action': local, 'native_action': native_index}
        return local

    def acknowledge(self, submitted):
        self._ensure_live()
        if self.outstanding is None:
            raise RuntimeError('No outstanding native action to acknowledge')
        expected = self.outstanding
        if not isinstance(submitted, dict) or any(submitted.get(key) != expected[key]
                for key in ('side', 'request_id', 'action')) or type(submitted.get('accepted')) is not bool:
            self.failed = True
            raise ValueError('Native action acknowledgment identity mismatch')
        if not submitted['accepted']:
            self.failed = True
            raise RuntimeError('Native choice rejected by Showdown; compatibility attempt stops without retry')
        self.outstanding = None
        self.prepared = None
