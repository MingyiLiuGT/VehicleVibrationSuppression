"""Apply the predeclared synthetic-validation/development acceptance rule."""
from study_env import *
from pilot import run_road
from load_adaptation import metrics
import ablation


def main():
    out=RESULTS/'wheelhop';new=np.load(out/'dataset.npz');old=np.load(ablation.OLD);extra=np.load(ablation.EXTRA)
    z=np.load(DEFAULT_POLICY);w=[z[f'w{i}'] for i in range(3)];b=[z[f'b{i}'] for i in range(3)]
    base={}
    for key,x,y in [('original_validation',old['validation_x'][:,0,:-1],old['validation_y']),
                    ('expanded_validation',extra['validation_x'],extra['validation_y']),
                    ('wheelhop_validation',new['validation_x'],new['validation_y'])]:
        base[key]=ablation.score((x-z['mean'])/z['scale'],y,w,b)
    candidate=json.loads((out/'report_final.json').read_text());rows=[]
    for j,family in enumerate(['sine','multisine','bump','low','flat']):
        for mass in [200,300,420]:
            for i in range(3):
                identity=36000+i+10*j
                _,r=core.road_profile('multisine' if family=='low' else family,identity,6,amplitude=.0001 if family=='low' else None)
                for name,path in [('previous',DEFAULT_POLICY),('candidate',out/'policy_final.npz')]:
                    _,traces=run_road(r,600,mass,identity,['oracle'],policy_path=path,equilibrium_correct=True)
                    rows.append(dict(family=family,mass=mass,road_id=identity,model=name,**metrics(traces['oracle'],mass)))
            print('selection',family,mass,flush=True)
    csvwrite(out/'development_per_road.csv',rows)
    cost={n:float(np.mean([r['stage_cost'] for r in rows if r['model']==n])) for n in ['previous','candidate']}
    ratios={k:candidate[k]['action_rmse_N']/base[k]['action_rmse_N'] for k in base}
    accepted=ratios['wheelhop_validation']<=.9 and max(ratios[k] for k in ['original_validation','expanded_validation'])<=1.05 and cost['candidate']<=1.01*cost['previous']
    path=out/'policy_final.npz' if accepted else DEFAULT_POLICY
    dump(RESULTS/'deployment_decision.json',dict(accepted=bool(accepted),policy_path=str(path.relative_to(ROOT)),sha256=sha(path),baseline_validation=base,candidate_validation=candidate,action_rmse_ratios=ratios,development_cost=cost,criterion=json.loads((out/'protocol.json').read_text())['selection'],final_test_used=False))
    print('accepted',accepted,'ratios',ratios,'cost',cost,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
