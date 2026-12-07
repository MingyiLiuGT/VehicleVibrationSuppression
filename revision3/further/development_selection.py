from environment import *
from controlled_tests import run,policy
from fair_networks import score
import ablation

def main():
    paths={'final':FINAL_PATH,'input25':RESULTS/'fair_networks/input_lambda25.npz'}
    rows=[]
    for family,j in [('sine',0),('multisine',1),('bump',2),('low',3)]:
        for mass in [250,280,320,350]:
            for i in range(3):
                identity=54000+3*j+i
                _,r=core.road_profile('multisine' if family=='low' else family,identity,6,amplitude=.0001 if family=='low' else None)
                for name,path in paths.items():
                    tr=run(r,600,mass,identity,path=path,mode='true')
                    rows.append(dict(family=family,mass=mass,road_id=identity,model=name,**metrics(tr,mass)))
        print('development',family,flush=True)
    csvwrite(RESULTS/'development_per_road.csv',rows)
    means={name:float(np.mean([r['stage_cost'] for r in rows if r['model']==name])) for name in paths}
    families={f:np.mean([r['stage_cost'] for r in rows if r['family']==f and r['model']=='input25'])/np.mean([r['stage_cost'] for r in rows if r['family']==f and r['model']=='final']) for f in ['sine','multisine','bump','low']}
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);high=np.load(BASE/'results/wheelhop/dataset.npz')
    scores={}
    for key,x,y in [('paired_validation',old['validation_x'][:,0,:-1],old['validation_y']),('low_validation',low['validation_x'],low['validation_y']),('high_validation',high['validation_x'],high['validation_y'])]:
        p=EquilibriumPolicy(FINAL_PATH);v=np.clip(p.heads(x)/500,-1,1);scores[key]=float(500*np.sqrt(np.mean((v-y)**2)))
    report=json.loads((RESULTS/'fair_networks/input_lambda25_report.json').read_text())
    ratios={k:report[k]['action_rmse_N']/v for k,v in scores.items()}
    accepted=means['input25']<=.99*means['final'] and max(families.values())<=1.03 and max(ratios.values())<=1.02
    chosen='input25' if accepted else 'final'
    dump(RESULTS/'selection.json',dict(selected=chosen,policy_path=str(paths[chosen].relative_to(ROOT)),sha256=sha(paths[chosen]),development_mean_cost=means,family_cost_ratios=families,validation_action_ratios=ratios,criterion=json.loads((RESULTS/'study_protocol.json').read_text())['selection']['requirement'],final_tests_used=False))
    print('selection',chosen,means,families,ratios,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
