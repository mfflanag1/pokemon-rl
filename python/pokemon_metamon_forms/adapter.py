"""Own-roster UUID binding over the preserved F44 parser and lifecycle.

Request identifiers are bound once to native UUIDs, then resolved in the current
turn (native turns are deep-copied). Current-form name/stats/types are reconciled
only on a real form mismatch. The upstream Pokedex updater is deliberately not
called: it also overwrites dynamic ability/item/type/Tera state. Move mapping,
reward, observation encoding, policy sampling, and acknowledgment remain F44.
"""
import copy
import logging

import numpy as np
from poke_env.environment import Status
from metamon.interface import UniversalAction, UniversalState, consistent_pokemon_order

from pokemon_metamon_runtime.adapter import (
    FORMAT, MetamonAdapter as RuntimeAdapter, PreparedDecision,
    ReplayPokemon, RevivalRequestBattle, _mask, order_to_local_action,
)


class OwnRosterBattle(RevivalRequestBattle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.own_ident_to_uuid = {}
        self.own_ident_to_base = {}
        self.form_syncs = []

    def _party_entries(self, side):
        if not isinstance(side, dict) or side.get('id') != self.player_role:
            raise ValueError('Own roster side is foreign or missing')
        party = side.get('pokemon')
        if not isinstance(party, list) or not 1 <= len(party) <= 6:
            raise ValueError('Own roster must contain one to six Pokemon')
        entries, identities, bases = [], set(), set()
        for record in party:
            if not isinstance(record, dict):
                raise ValueError('Malformed own roster entry')
            ident, details = record.get('ident'), record.get('details')
            if (not isinstance(ident, str) or not ident.startswith(self.player_role + ': ')
                    or not ident[len(self.player_role) + 2:] or ident in identities):
                raise ValueError('Own roster identity is foreign, empty, or duplicate')
            if not isinstance(details, str) or type(record.get('active')) is not bool:
                raise ValueError('Own roster lacks authoritative details/active flag')
            name, level = ReplayPokemon.identify_from_details(details, gen=self.gen)
            # Exact dex membership is required; identify_from_details alone can
            # return an unknown spelling, including a guessed base-name fallback.
            entry = ReplayPokemon._lookup_pokedex_info(name, gen=self.gen)
            name, base = entry['name'], entry['baseSpecies']
            if base in bases:
                raise ValueError('Ambiguous duplicate base species in own roster')
            entries.append((record, ident, name, base, level, entry))
            identities.add(ident)
            bases.add(base)
        return entries

    def _current_own(self):
        own = [p for p in self._current_turn.get_pokemon(self.player_role == 'p1') if p is not None]
        uuids = [p.unique_id for p in own]
        if len(uuids) != len(set(uuids)):
            raise ValueError('Duplicate native own UUID')
        return own

    def resolve_roster(self, side, *, initialize=False):
        entries = self._party_entries(side)
        own = self._current_own()
        if not self.own_ident_to_uuid:
            if not initialize:
                raise ValueError('Own roster has not been bound')
            known_bases = [p.had_name for p in own]
            expected_bases = {e[3] for e in entries}
            if len(known_bases) != len(set(known_bases)) or not set(known_bases) <= expected_bases:
                raise ValueError('Initial native own roster is ambiguous or foreign')
            for record, ident, name, base, level, entry in entries:
                matches = [p for p in own if p.had_name == base]
                if len(matches) > 1:
                    raise ValueError('Initial native identity is ambiguous')
                native = matches[0] if matches else self._sim_protocol.get_or_create_pokemon_from_details(
                    record['details'], self._current_turn.get_pokemon(self.player_role == 'p1'))
                if native.had_name != base or native.lvl != level:
                    raise ValueError('Initial native identity disagrees with request')
                self.own_ident_to_uuid[ident] = native.unique_id
                self.own_ident_to_base[ident] = base
                own = self._current_own()
        if {e[1] for e in entries} != set(self.own_ident_to_uuid):
            raise ValueError('Own roster identifiers changed after binding')
        if len(set(self.own_ident_to_uuid.values())) != len(entries):
            raise ValueError('Own roster contains duplicate bound UUIDs')
        if {p.unique_id for p in own} != set(self.own_ident_to_uuid.values()):
            raise ValueError('Native own roster has missing or foreign UUIDs')
        resolved = []
        for record, ident, name, base, level, entry in entries:
            matches = [p for p in own if p.unique_id == self.own_ident_to_uuid[ident]]
            if len(matches) != 1:
                raise ValueError('Own UUID is missing or ambiguous in current turn')
            native = matches[0]
            if self.own_ident_to_base[ident] != base or native.had_name != base or native.lvl != level:
                raise ValueError('Own persistent identity/base species/level changed')
            resolved.append((record, native, name, entry))
        request_active = {p.unique_id for record, p, _, _ in resolved if record['active']}
        native_active = {p.unique_id for p in self._current_turn.get_active_pokemon(self.player_role == 'p1')
                         if p is not None}
        if len(request_active) > 1 or request_active != native_active:
            raise ValueError('Own request active identity disagrees with native UUID')
        return resolved

    def _sync_form(self, record, native, name, entry):
        if native.name == name:
            return
        if native.transformed_into is not None:
            raise ValueError('Unqualified form mismatch on transformed own Pokemon')
        old = ReplayPokemon._lookup_pokedex_info(native.name, gen=self.gen)
        if old['baseSpecies'] != entry['baseSpecies']:
            raise ValueError('Form synchronization cannot change base species')
        # side.details describes the stable species for temporary active forms.
        # In the recorded failure it says Cramorant while public protocol says
        # Gorging at requests 4/5. Preserve that public active form until switch
        # out; do not overwrite it with the stable roster species.
        if record['active'] and name == entry['baseSpecies']:
            return
        tera = record.get('terastallized', '')
        if not isinstance(tera, str):
            raise ValueError('Malformed authoritative terastallized field')
        if tera:
            # A stored teraType is only a potential type. This separate field is
            # authoritative evidence that Terastallization actually happened.
            if record.get('teraType') != tera or native.tera_type != tera:
                raise ValueError('Tera identity disagrees during form synchronization')
            if native.type not in (old['types'], native.had_type, [tera]):
                raise ValueError('Unqualified dynamic type plus Tera/form mismatch')
            current_type = [tera]
        else:
            if native.type != old['types'] and (record['active'] or native.type != native.had_type):
                raise ValueError('Unqualified dynamic type plus form mismatch')
            current_type = entry['types']
        before = native.name
        # Apply only form-derived fields. Retain UUID, original species/types,
        # HP, boosts, moves, effects, ability, item, and potential Tera type.
        native.name = name
        native.base_stats = copy.deepcopy(entry['baseStats'])
        native.type = copy.deepcopy(current_type)
        self.form_syncs.append({'ident': record['ident'], 'from': before, 'to': name})

    def _update_turn_from_request(self, request):
        resolved = self.resolve_roster(request.get('side'), initialize=True)
        for record, native, name, entry in resolved:
            self._sync_form(record, native, name, entry)
        super()._update_turn_from_request(request)

    def _update_turn_from_side_request(self, side_request):
        # Same update and availability rules as upstream, but use the bound UUID
        # instead of a mutable species/name lookup when locating each object.
        active_pokemon = None
        for record, native, _, _ in self.resolve_roster(side_request):
            self._update_pokemon_from_side_request(record, native)
            if record['active']:
                if active_pokemon is not None:
                    raise ValueError('Multiple active own request Pokemon')
                active_pokemon = native
            elif not self.trapped and not self.reviving and native.status != Status.FNT:
                self._available_switches.append(native)
        return active_pokemon

    def local_switch_action(self, native_index, order, request, mask):
        if not 4 <= native_index <= 8:
            raise ValueError('Native switch index is outside switch action range')
        resolved = self.resolve_roster(request.get('side'))
        active_ids = {p.unique_id for p in self._current_turn.get_active_pokemon(self.player_role == 'p1')
                      if p is not None}
        # This is exactly UniversalAction's native target ordering/filter: sort
        # the current own party by current species, excluding active Pokemon.
        targets = consistent_pokemon_order([p for p in self._current_own()
            if p.unique_id not in active_ids and ((p.status == Status.FNT) == self.reviving)])
        offset = native_index - 4
        if offset >= len(targets):
            raise ValueError('Native switch has no sorted own target')
        target = targets[offset]
        if target.unique_id not in {p.unique_id for p in self._available_switches}:
            raise ValueError('Native switch target is not request-available')
        expected = '/choose switch ' + self._convert_pokemon(target).species
        if order.message != expected:
            raise ValueError('Native switch order disagrees with sorted UUID target')
        slots = [i for i, (_, p, _, _) in enumerate(resolved) if p.unique_id == target.unique_id]
        if len(slots) != 1:
            raise ValueError('Native switch UUID has no unique authoritative slot')
        local = 8 + slots[0]
        if not mask[local]:
            raise ValueError('Native switch disagrees with authoritative request mask')
        return local


class MetamonAdapter(RuntimeAdapter):
    def __init__(self, *, side, battle_tag, observation_space, action_space, reward_function, logger=None):
        super().__init__(side=side, battle_tag=battle_tag, observation_space=observation_space,
            action_space=action_space, reward_function=reward_function, logger=logger)
        self.battle = OwnRosterBattle(battle_tag=battle_tag, username=f'Full {side}',
            logger=logger or logging.getLogger('f45.metamon'), save_replays=False, gen=9)

    def prepare(self, authoritative_mask):
        """F44 preparation with only verified-UUID switch resolution changed."""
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
            self.battle.resolve_roster(self.request.get('side'))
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
                if order.message.startswith('/choose switch '):
                    local = self.battle.local_switch_action(native, order, self.request, mask)
                else:
                    # Recharge may alias native indices 4..8 to a numeric move;
                    # dispatch by actual order type, never by index alone.
                    local = order_to_local_action(order, self.request, mask, native_index=native)
                mapping[native] = local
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
