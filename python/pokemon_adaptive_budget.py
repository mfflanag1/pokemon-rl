"""Run a fresh 4x search on the same request when the 1x root leaders are close."""
from copy import deepcopy

from pokemon_search_top_mass import legal, select_top_mass
from pokemon_teacher_revival import teacher
from fp.config import FoulPlayConfig

THRESHOLD = 0.728013919771467


class AdaptiveAdapter(teacher.RevivalFoulPlayAdapter):
    def choose(self):
        previous_move = deepcopy(self.battle.user.last_selected_move)
        previous_request = self.last_decided_request
        fast = super().choose()
        if fast['selection']['kind'] != 'native-legal-root':
            return fast
        audit = fast['selection']['audit']
        weights = {}
        for row in audit['candidates']:
            if row['mass'] > 0 and row['reason'] in (None,'below_threshold'):
                weights.setdefault(row['action'],row['mass'])
        ranked = sorted(weights.values(),reverse=True)
        ratio = ranked[1]/ranked[0] if len(ranked)>1 else 0.
        if ratio < THRESHOLD:
            return fast
        # The first search proposed an action, but no action has been submitted.
        self.battle.user.last_selected_move = previous_move
        self.last_decided_request = previous_request
        assert self.search_time_ms == FoulPlayConfig.search_time_ms == 100
        assert fast['configured_search_total_ms']==200
        try:
            self.search_time_ms = FoulPlayConfig.search_time_ms = 400
            deep = super().choose()
        finally:
            self.search_time_ms = FoulPlayConfig.search_time_ms = 100
        assert deep['request_id']==fast['request_id'] and deep['configured_search_total_ms']==800
        deep['first_search'] = fast
        return deep


if __name__=='__main__':
    legal.select_legal_from_mcts_results=select_top_mass
    teacher.RevivalFoulPlayAdapter=AdaptiveAdapter
    teacher.main()
