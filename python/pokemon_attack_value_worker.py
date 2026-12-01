"""F54 root choice, using the frozen paired-outcome model."""
import json
import pokemon_hybrid_search as worker
from pokemon_attack_value import RUN, assess

def main():
    model=json.loads((RUN/'model.json').read_bytes())
    def rank(result,ctx):
        audit=result['audit']; retained=audit['retained']
        pred=assess(model,retained,ctx)
        best=retained[0]
        if pred and pred['gain']>=model['threshold']:
            best=next(r for r in retained if r['action']==pred['stay'])
        audit['value_forecast']=pred
        audit['decision']=result['decision']=best['choice']
        audit['decision_action']=best['action']
        return result
    worker.rank_retained=rank
    worker.main()

if __name__=='__main__': main()
