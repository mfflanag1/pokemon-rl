"""Use the F51 top-mass action with the frozen F53 situational override."""
from pokemon_free_turn import choose
import pokemon_hybrid_search as worker


def rank(result,packet):
    audit=result['audit']
    selected=choose(audit['retained'],packet)
    audit['decision']=result['decision']=selected['choice']
    audit['decision_action']=selected['action']
    return result


if __name__=='__main__':
    worker.rank_retained=rank
    worker.main()
