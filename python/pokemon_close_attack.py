"""Take the best retained direct attack when top-mass search would switch."""
import pokemon_hybrid_search as worker


def rank(result, attack_slots):
    audit = result['audit']
    retained = audit['retained']
    best = retained[0]
    if best['action'] >= 8:
        best = next((r for r in retained if r['action'] in attack_slots), best)
    result['decision'] = audit['decision'] = best['choice']
    audit['decision_action'] = best['action']
    return result


if __name__ == '__main__':
    worker.rank_retained = rank
    worker.main()
