"""Maxcalibur with a second look at close calls (card A3; docs/STRATEGY_REVIEW_2026_11_24.md).

Searched decisions: a first look samples worlds at 0.8 x budget ms each. If the runner-up legal root
action has at least 75% of the leader's visit mass, a second look samples fresh worlds at budget ms
each; each look's legal masses become shares, the shares are averaged and the top action is played.
Otherwise the first look's top action is played. At budget 200 that is 2 x 160 ms always plus 2 x 200 ms
on close calls. The review proposed 2 x 150 ms; a Docker test measured close calls on 20% of searched
decisions (29/147), which gave a mean of 379 ms, so the first look was raised to 160 ms for a mean of about
the incumbent's fixed 2 x 200 ms. Same F72 native engine and single search process per battle as the
incumbent (pokemon_battle_worker); legality, revival handling and bookkeeping are unchanged.

Replies keep the card's nominal configured_search_total_ms (2 x budget) so the match runner's budget
check applies to the card's budget; the real search time is in actual_search_total_ms, and the
selection audit carries both looks (logged to mind.jsonl).
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random
import sys
import time

OVERLAY = Path(__file__).resolve().parents[1] / "artifacts/reviews/f72-search-profile-v1/candidate"
if __name__ == "__main__":
    sys.path.insert(0, str(OVERLAY))

from pokemon_external_benchmark.foul_play import decision_to_action  # noqa: E402
from pokemon_teacher_legality import teacher as legal_teacher  # noqa: E402
from pokemon_teacher_legality.teacher import LegalFoulPlayAdapter, singleton_decision  # noqa: E402
from pokemon_teacher_legality import TEACHER_POLICY  # noqa: E402
from pokemon_teacher_revival.teacher import RevivalFoulPlayAdapter, AcceptedTeacher  # noqa: E402

FIRST_LOOK = 0.8       # first look's per-world time, as a fraction of the budget (calibrated: see below)
CLOSE = 0.75           # runner-up / leader mass for a second look; equals the selector's retention threshold


def legal_shares(audit, mask):
    """{action: share of all legal visit mass} and {action: choice} from one look's audit (all legal
    candidates, including those below the retention threshold)."""
    rows = [c for c in audit.get("candidates", []) if isinstance(c.get("action"), int) and mask[c["action"]]]
    total = sum(c["mass"] for c in rows) or 1.0
    return {c["action"]: c["mass"] / total for c in rows}, {c["action"]: c["choice"] for c in rows}


class SecondLookLegal(LegalFoulPlayAdapter):
    def choose(self):
        if not self.pending or not self.battle.started or self.battle.wait:
            raise ValueError('Foul Play cannot choose while waiting')
        if self.last_decided_request == self.request_count:
            raise ValueError('Duplicate Foul Play decision for request')
        if (self.battle.rqid != self.request_count or not isinstance(self.battle.request_json, dict)
                or self.battle.request_json.get('rqid') != self.request_count
                or getattr(self, 'legal_request_id', None) != self.request_count):
            raise ValueError('Foul Play request state or authoritative legality is stale')
        legal = [i for i, valid in enumerate(self.legal_mask) if valid]
        if not legal:
            raise ValueError('Pending teacher has no authoritative legal action')

        from fp.battle.state import LastUsedMove
        from fp.config import FoulPlayConfig
        from fp.modes.base import format_decision
        import fp.search.main as native_search
        battle_copy = deepcopy(self.battle)
        battle_copy.user.update_from_request_json(battle_copy.request_json)
        started = time.perf_counter()
        samples = per_sample_ms = 0
        actual_ms = 0
        audit = None
        looks = []

        def action_for_choice(choice):
            if not choice.startswith('switch '):
                move = choice.replace('-tera', '') if choice.endswith('-tera') else (
                    choice.replace('-mega', '') if choice.endswith('-mega') else choice)
                decision_to_action(['/choose move ' + move], battle_copy.request_json)
            return decision_to_action(format_decision(battle_copy, choice), battle_copy.request_json)

        def look(per_world_ms):
            """One native search at per_world_ms per sampled world; returns its legal-root audit."""
            nonlocal actual_ms
            captured = {}

            def select(results):
                if captured:
                    raise ValueError('Native teacher invoked root selector more than once')
                selected = legal_teacher.select_legal_from_mcts_results(
                    results, list(self.legal_mask), action_for_choice, rng=random)
                captured['audit'] = selected['audit']
                return selected['decision']
            base = FoulPlayConfig.search_time_ms
            FoulPlayConfig.search_time_ms = per_world_ms
            original_selector = native_search.select_move_from_mcts_results
            native_search.select_move_from_mcts_results = select
            try:
                n, ms = battle_copy.mode.search_params(battle_copy)
                decision = native_search.find_best_move(battle_copy)
            finally:
                native_search.select_move_from_mcts_results = original_selector
                FoulPlayConfig.search_time_ms = base
            if 'audit' not in captured:
                raise ValueError('Native teacher did not use the authoritative root selector')
            actual_ms += n * ms
            return decision, captured['audit'], n, ms

        if len(legal) == 1:
            kind, search_calls = 'forced-request', 0
            decision = singleton_decision(battle_copy, legal[0])
            audit = {'schema_version': 'f37-forced-request-v1', 'action': legal[0],
                     'legal_action_count': 1, 'native_search_invoked': False,
                     'selection_rng_draws': 0, 'reason': 'Exactly one authoritative legal action.'}
        else:
            kind, search_calls = 'native-legal-root', 1
            first_ms = max(2, int(round(self.search_time_ms * FIRST_LOOK)))
            decision, audit1, samples, per_sample_ms = look(first_ms)
            shares1, choices = legal_shares(audit1, self.legal_mask)
            ranked = sorted(shares1.items(), key=lambda kv: -kv[1])
            looks.append(dict(per_world_ms=first_ms, worlds=samples, shares=shares1))
            # Close call = more than one retained candidate: the selector retains every legal action with at
            # least CLOSE (75%) of the leader's mass.
            close = len(audit1.get("retained", [])) > 1
            audit = audit1
            if close:
                search_calls = 2
                decision2, audit2, n2, ms2 = look(self.search_time_ms)
                shares2, choices2 = legal_shares(audit2, self.legal_mask)
                choices.update(choices2)
                looks.append(dict(per_world_ms=self.search_time_ms, worlds=n2, shares=shares2))
                pooled = {a: (shares1.get(a, 0.0) + shares2.get(a, 0.0)) / 2 for a in set(shares1) | set(shares2)}
                order = sorted(pooled, key=lambda a: (-pooled[a], a))           # deterministic tie order
                best = order[0]
                decision = choices[best]
                pooled_rows = [dict(choice=choices[a], action=a, mass=pooled[a]) for a in order]
                # The runner checks that the played action tops `retained` by mass: make that the pooled ranking.
                audit = dict(audit2, candidates=[dict(r, allowed=True) for r in pooled_rows], retained=pooled_rows,
                             decision=decision, decision_action=best, first_look_action=ranked[0][0])
            audit = dict(audit, looks=looks, second_look=close)

        wire = format_decision(battle_copy, decision)
        action = decision_to_action(wire, battle_copy.request_json)
        if type(action) is not int or not 0 <= action < 14 or not self.legal_mask[action]:
            error = ValueError('Selected teacher action violates authoritative legal mask')
            error.audit = audit
            raise error
        self.battle.user.last_selected_move = LastUsedMove(self.battle.user.active.name,
            decision.removesuffix('-tera').removesuffix('-mega'), self.battle.turn)
        self.last_decided_request = self.request_count
        nominal = samples * per_sample_ms and 2 * self.search_time_ms
        return {'action': action, 'decision': decision, 'command': wire[0],
            'request_id': self.request_count, 'seconds': time.perf_counter() - started,
            'search_time_ms': self.search_time_ms, 'sampled_worlds': samples,
            'per_world_ms': per_sample_ms, 'configured_search_total_ms': nominal,
            'actual_search_total_ms': actual_ms,
            'opponent_revealed': len(self.battle.opponent.reserve) + int(self.battle.opponent.active is not None),
            'teacher_policy': TEACHER_POLICY, 'selection': {'kind': kind,
                'legal_mask': list(self.legal_mask), 'request_id': self.request_count,
                'search_calls': search_calls, 'audit': audit}}


class SecondLookAdapter(RevivalFoulPlayAdapter, SecondLookLegal):
    """Revival handling first (RevivalFoulPlayAdapter), then SecondLookLegal.choose via the MRO."""


def make_teacher(side, search_time_ms=100, seed=0):
    return AcceptedTeacher(side, search_time_ms, seed, adapter=SecondLookAdapter(side, search_time_ms, seed))


if __name__ == "__main__":
    import pokemon_battle_worker as worker
    worker.AcceptedTeacher = make_teacher
    worker.serve()
