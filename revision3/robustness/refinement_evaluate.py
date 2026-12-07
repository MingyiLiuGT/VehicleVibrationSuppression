"""Complete test evaluation of the predeclared six final-stage training arms."""
from study import *
from refinement_ablation import DEST,test_score
from learning import score
from parked_experiments import roads,FAMILIES
from controlled_tests import run

def main():
    paths={'frozen':FINAL_PATH,**{f'{t}{w}':DEST/f'{t}{w}.npz' for t in ['raw','deployed'] for w in [0,1,25]}}
    d=np.load(RESULTS/'offgrid_data.npz');rows=[];offline=[]
    for name,path in paths.items():
        p=EquilibriumPolicy(path);hh=p.heads(d['test_x']);row=dict(model=name,test=test_score(path),offgrid=[],sha256=sha(path))
        for j,m in enumerate(d['masses']):
            hi=np.clip(np.searchsorted(GRID,m,side='right'),1,7);lo=hi-1;a=(m-GRID[lo])/(GRID[hi]-GRID[lo])
            pred=np.clip((1-a)*hh[:,lo]+a*hh[:,hi],-500,500);nom=np.clip(hh[:,3],-500,500)
            row['offgrid'].append(dict(mass=float(m),action_rmse_N=float(np.sqrt(np.mean((pred-d['test_y'][:,j])**2))),
                difference_rmse_N=float(np.sqrt(np.mean(((pred-nom)-(d['test_y'][:,j]-d['test_nominal_y']))**2)))))
        offline.append(row)
    dump(DEST/'offline.json',offline)
    folder=DEST/'traces';folder.mkdir(exist_ok=True)
    for family in FAMILIES:
        rr,ids,n=roads(family)
        for m in [255,345]:
            traces=[]
            for road,identity in zip(rr,ids):
                per=[]
                for name,path in paths.items():
                    tr=run(road,n,m,int(identity),path=path,mode='true')
                    rows.append(dict(family=family,mass=m,road_id=int(identity),model=name,
                        **metrics(tr,m,start=200 if family=='measured' else 0)))
                    per.append(tr)
                traces.append(per)
            keys=['x','u','raw','acc','road','road_full','reference','mass_used','final_x']
            np.savez_compressed(folder/f'{family}_{m}.npz',**{k:np.stack([[t[k] for t in ts] for ts in traces]) for k in keys},
                model=np.array(list(paths)),road_id=ids,mass=m)
        csvwrite(DEST/'closed_loop.csv',rows);print('refinement ablation',family,flush=True)
    summary=[]
    for family in FAMILIES:
        baseline=np.mean([r['stage_cost'] for r in rows if r['family']==family and r['model']=='frozen'])
        for name in paths:
            rr=[r for r in rows if r['family']==family and r['model']==name]
            mean=lambda k:float(np.mean([r[k] for r in rr]))
            summary.append(dict(family=family,model=name,acc_rms=mean('acc_rms'),stage_cost=mean('stage_cost'),
                cost_ratio=mean('stage_cost')/baseline if baseline>1e-16 else None,force_rms_N=mean('force_rms_N'),
                travel_rms_mm=mean('dynamic_travel_rms_mm'),tire_rms_N=mean('tire_rms_N'),
                contact_min=min(r['min_contact_ratio'] for r in rr)))
    dump(DEST/'closed_summary.json',summary)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
