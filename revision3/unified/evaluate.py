"""Independent development comparison followed by frozen final confirmation."""
from study import *
from controlled_tests import run
from residual_study import evaluate
from parked_experiments import roads, FAMILIES
from wheelhop_coverage import profile
import argparse

PATHS={'retained':FINAL_PATH,
       'input25':RESULTS/'fair_networks/input_lambda25.npz',
       **{key:OUT/(key+'.npz') for key in ['residual2_initial','residual2','residual7']}}

def development():
    rows=[]
    for fi,family in enumerate(['sine','multisine','bump','wideband','low']):
        for mass in [250,280,320,350]:
            for rep in range(3):
                identity=61000+fi*100+rep
                if family=='wideband':r,_=profile(identity)
                else:_,r=core.road_profile('multisine' if family=='low' else family,identity,6,amplitude=.0001 if family=='low' else None)
                for name,path in PATHS.items():
                    tr=run(r,600,mass,identity,path=path,mode='true')
                    rows.append(dict(family=family,mass=mass,road_id=identity,model=name,**metrics(tr,mass)))
        print('development',family,flush=True)
    csvwrite(OUT/'development_per_road.csv',rows)
    scores={name:evaluate(path) for name,path in PATHS.items() if name!='input25'}
    inp=json.loads((RESULTS/'fair_networks/input_lambda25_report.json').read_text())
    scores['input25']={key:inp[old] for key,old in zip(['paired','low','high'],['paired_validation','low_validation','high_validation'])}
    def av(model,family=None):
        return np.mean([r['stage_cost'] for r in rows if r['model']==model and (family is None or r['family']==family)])
    report={}
    for name in PATHS:
        ratio=float(av(name)/av('retained'))
        fr={f:float(av(name,f)/av('retained',f)) for f in ['sine','multisine','bump','wideband','low']}
        vr={k:sc['action_rmse_N']/scores['retained'][k]['action_rmse_N'] for k,sc in scores[name].items()}
        safe=all(r['min_contact_ratio']>0 and r['saturation_pct']<=100 for r in rows if r['model']==name)
        threshold=1.005 if name.startswith('residual2') else .99
        accepted=ratio<=threshold and max(fr.values())<=1.02 and max(vr.values())<=1.05 and safe
        report[name]=dict(development_cost_ratio=ratio,family_cost_ratios=fr,validation_action_ratios=vr,accepted=accepted,validation=scores[name],sha256=sha(PATHS[name]))
    # The untrained compression is diagnostic; prefer the trained candidate.
    chosen=next((name for name in ['residual2','residual7','input25'] if report[name]['accepted']),'retained')
    dump(OUT/'screening.json',dict(selected=chosen,path=str(PATHS[chosen].relative_to(ROOT)),candidates=report,
        tests_used=False,protocol_sha256=sha(OUT/'protocol.json')))
    print('selection',chosen,json.dumps(report,indent=2),flush=True)

def confirmation():
    decision=json.loads((OUT/'screening.json').read_text());names=['retained','input25','residual2','residual7']
    rows=[];stored={};methods=names+['MPC']
    # Same held-out true-mass benchmark as the fair architecture study;
    # all 68 roads per mass, including low and flat cases, are retained.
    for family in FAMILIES:
        rr,ids,steps=roads(family)
        for mass in [255,345]:
            traces=[]
            for road,identity in zip(rr,ids):
                batch={}
                for name in methods:
                    path=FINAL_PATH if name=='MPC' else PATHS[name]
                    tr=run(road,steps,mass,int(identity),path=path,mode='mpc_true' if name=='MPC' else 'true')
                    row=dict(family=family,mass=mass,road_id=int(identity),model=name,
                             **metrics(tr,mass,start=200 if family=='measured' else 0))
                    rows.append(row);batch[name]=tr
                traces.append(batch)
            folder=OUT/'confirmation_traces';folder.mkdir(exist_ok=True)
            data={k:np.stack([[tr[m][k] for m in methods] for tr in traces]) for k in traces[0][methods[0]]}
            np.savez_compressed(folder/f'{family}_{mass}.npz',method=np.array(methods),road_id=ids,mass=np.array(mass),**data)
            csvwrite(OUT/'confirmation_per_road.csv',rows)
        print('confirmation',family,flush=True)
    summary={}
    for name in methods:
        summary[name]={}
        for family in FAMILIES:
            a=[r for r in rows if r['model']==name and r['family']==family]
            mpc=np.mean([r['stage_cost'] for r in rows if r['model']=='MPC' and r['family']==family])
            summary[name][family]={k:float(np.mean([r[k] for r in a])) for k in ['stage_cost','acc_rms','dynamic_travel_rms_mm','tire_rms_N','force_rms_N']}
            summary[name][family]['cost_ratio']=float(summary[name][family]['stage_cost']/max(mpc,1e-25)) if family!='flat' else None
    dump(OUT/'confirmation_summary.json',dict(screening_sha256=sha(OUT/'screening.json'),screening_frozen=True,trajectories=len(rows),models=summary))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['development','confirmation']);args=parser.parse_args()
    with threadpool_limits(limits=1):globals()[args.stage]()
