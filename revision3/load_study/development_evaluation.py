"""Freeze network selection before the final parked-load road experiments."""
from study_env import *
from pilot import run_road
from load_adaptation import metrics


def main():
    paths = {'final': DEFAULT_POLICY, 'lambda1': RESULTS/'loss_study/policy_lambda1.npz',
             'lambda0': PREVIOUS/'results/ablation/policy_lambda0.npz',
             'lambda25': PREVIOUS/'results/ablation/policy_lambda25.npz'}
    rows=[]
    for family in ['sine','multisine','bump','low','flat']:
        for mass in [200,300,420]:
            for i in range(3):
                seed=36000+i+10*['sine','multisine','bump','low','flat'].index(family)
                _,road=core.road_profile('multisine' if family=='low' else family,seed,6.,amplitude=.0001 if family=='low' else None)
                for label,path in paths.items():
                    methods=['oracle','mpc_oracle'] if label=='final' else ['oracle']
                    _,traces=run_road(road,600,mass,seed,methods,policy_path=path)
                    for mode,trace in traces.items():
                        rows.append(dict(family=family,mass=mass,road_id=seed,model='MPC' if mode=='mpc_oracle' else label,**metrics(trace,mass)))
            print('development',family,mass,flush=True)
    csvwrite(RESULTS/'loss_study/development_per_road.csv',rows)
    means={name:float(np.mean([r['stage_cost'] for r in rows if r['model']==name])) for name in [*paths,'MPC']}
    val={r['model']:r for r in json.loads((RESULTS/'loss_study/validation_scores.json').read_text())}
    reduction=100*(1-means['lambda1']/means['final'])
    qualifies=(reduction>=1 and all(val['lambda1'][s]['action_rmse_N']<=val['final'][s]['action_rmse_N'] for s in ['original_validation','expanded_validation']))
    chosen='lambda1' if qualifies else 'final'
    dump(RESULTS/'model_decision.json',dict(selected=chosen,policy_path=str(paths[chosen].relative_to(ROOT)),
         sha256=sha(paths[chosen]),development_mean_cost=means,relative_to_mpc={k:v/means['MPC'] for k,v in means.items()},
         candidate_cost_reduction_pct=reduction,criterion='At least 1% reduction in mean development cost (one common MPC normalization); no worse action RMSE on either synthetic validation split.',
         explanation='The final network is retained for continuity unless the specified development improvement is achieved. Test scores do not enter this decision.'))
    print('Selected',chosen,'candidate cost reduction',reduction,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
