"""Prespecified third-round final tests. No final outcome selects a model."""
from environment import *
from controlled_tests import run,policy
from parked_experiments import roads,FAMILIES
from fair_networks import InputPolicy,features
import argparse,ablation

def selected():
    return ROOT/json.loads((RESULTS/'selection.json').read_text())['policy_path']

def save_traces(folder,name,traces,ids,methods,**meta):
    folder=RESULTS/folder;folder.mkdir(exist_ok=True)
    data={k:np.stack([[tr[m][k] for m in methods] for tr in traces]) for k in traces[0][methods[0]]}
    np.savez_compressed(folder/f'{name}.npz',method=np.array(methods),road_id=ids,**data,**{k:np.array(v) for k,v in meta.items()})

def parked():
    prot=json.loads((RESULTS/'study_protocol.json').read_text());masses=prot['primary_masses'];rows=[]
    methods=['fixed','calibrated','continuous','true','mpc_calibrated']
    legacy={'fixed':'parked_nominal','calibrated':'parked','continuous':'continuous','true':'oracle','mpc_calibrated':'mpc_parked'}
    old=list(csv.DictReader((BASE/'results/final/parked_per_road.csv').open()))
    reused=[]
    for family in FAMILIES:
        rr,ids,steps=roads(family)
        for mass in masses:
            if mass in [270,300,330] and sha(selected())==sha(FINAL_PATH):
                for r in old:
                    if r['family']==family and int(r['mass'])==mass and r['method'] in legacy.values():
                        z={k:(v if k in ['family','method'] else float(v)) for k,v in r.items()};z['method']=next(k for k,v in legacy.items() if v==r['method']);rows.append(z)
                reused.append(str(BASE/'results/final/parked_traces'/f'{family}_{mass}.npz'))
                continue
            store=[]
            for r,identity in zip(rr,ids):
                tr={m:run(r,steps,mass,int(identity),selected(),m) for m in methods};store.append(tr)
                for mode,trace in tr.items():
                    cal=float(trace['calibration_mass']);rows.append(dict(family=family,mass=mass,road_id=int(identity),method=mode,calibration_mass=cal,calibration_abs_error_kg=abs(cal-mass),**metrics(trace,mass,start=200 if family=='measured' else 0)))
            save_traces('parked_traces',f'{family}_{mass}',store,ids,methods,family=family,mass=mass)
            print('main',family,mass,flush=True)
            csvwrite(RESULTS/'parked_per_road.csv',rows)
    csvwrite(RESULTS/'parked_per_road.csv',rows)
    dump(RESULTS/'reused_traces.json',{'policy_sha256':sha(selected()),'paths':[str(Path(p).relative_to(ROOT)) for p in reused],
        'reason':'Same frozen policy, road, measurement stream, mass, physical plant, reference and metrics; reuse avoids duplicate simulation.'})

def uniform():
    p=policy(selected());rows=[];actions=[]
    cases=[('in_domain','sine',300.,0),('unseen_sine','unseen_sine',300.,0),('unseen_mass','multisine',330.,0),('bump','bump',300.,0),('preview_delay','multisine',300.,-2)]
    folder=RESULTS/'uniform_traces';folder.mkdir(exist_ok=True)
    for group,kind,mass,shift in cases:
        ci={'in_domain':0,'unseen_sine':1,'unseen_mass':2,'bump':3,'preview_delay':5}[group]
        target=[];pred=[]
        for rep in range(8):
            identity=4000+ci*100+rep;extra=dict(frequency=3.4+.1*rep,amplitude=.018) if kind=='unseen_sine' else {}
            tr=core.rollout(kind,identity,'NN',mass=mass,policy=p,preview_shift=shift,**extra)
            rows.append(dict(group=group,seed=identity,method='NN',**core.metrics(tr)))
            np.savez_compressed(folder/f'{group}_{identity}_NN.npz',**tr)
            _,road=core.road_profile(kind,identity,**extra);qp=AdaptiveMPC(mass)
            for k,x in enumerate(tr['x']):
                idx=np.clip(k+np.arange(30)+shift,0,len(road)-1);target.append(qp.solve(x,road[idx]));pred.append(tr['raw'][k])
        target=np.array(target);pred=np.array(pred);applied=np.clip(pred,-500,500);sat=abs(target)>=450;exc=np.maximum(abs(pred)-500,0)
        actions.append(dict(group=group,rmse_N=float(np.sqrt(np.mean((target-applied)**2))),sat_mae_N=float(np.mean(abs(target[sat]-applied[sat]))),raw_over_pct=float(100*np.mean(exc>0)),mean_excess_N=float(exc[exc>0].mean()) if np.any(exc>0) else 0.,max_excess_N=float(exc.max()),applied_over_pct=float(100*np.mean(abs(applied)>500))))
        print('unified NN',group,flush=True)
    old=list(csv.DictReader((ROOT/'results/closed_loop.csv').open()))
    for r in old:
        if r['group'] in [a[0] for a in cases] and r['method']!='NN':rows.append({k:v if k in ['group','method'] else float(v) for k,v in r.items()})
    csvwrite(RESULTS/'uniform_per_road.csv',rows);dump(RESULTS/'uniform_action_errors.json',actions)

def models():
    return {'input0':RESULTS/'fair_networks/input_lambda0.npz','input25':RESULTS/'fair_networks/input_lambda25.npz',
            'heads0':BASE/'results/wheelhop/policy_lambda0.npz','heads25':BASE/'results/wheelhop/policy_lambda25.npz','final':selected()}

def offline():
    d=np.load(RESULTS/'offgrid_data.npz');old=np.load(ablation.OLD);x=old['test_x'][:,0,:-1];y=500*old['test_y'];scores=[]
    for name,path in models().items():
        p=policy(path)
        def predict(xx,mass):
            if isinstance(p,InputPolicy):return np.clip(p.predict(np.c_[xx,np.full(len(xx),mass)])-p.predict(np.r_[np.zeros(34),mass]),-500,500)
            hi=np.clip(np.searchsorted(GRID,mass,side='right'),1,7);lo=hi-1;a=(mass-GRID[lo])/(GRID[hi]-GRID[lo]);h=p.heads(xx);return np.clip((1-a)*h[:,lo]+a*h[:,hi],-500,500)
        grid=np.array([predict(x,m) for m in GRID]).T
        delta=(grid-grid[:,3,None])-(y-y[:,3,None])
        row=dict(model=name,sha256=sha(path),action_rmse_N=float(np.sqrt(np.mean((grid-y)**2))),difference_rmse_N=float(np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))),offgrid=[])
        xx=d['test_x'];nom=predict(xx,300)
        for j,m in enumerate(d['masses']):
            pred=predict(xx,m);diff=(pred-nom)-(d['test_y'][:,j]-d['test_nominal_y'])
            row['offgrid'].append(dict(mass=float(m),action_rmse_N=float(np.sqrt(np.mean((pred-d['test_y'][:,j])**2))),difference_rmse_N=float(np.sqrt(np.mean(diff**2)))))
        scores.append(row)
    dump(RESULTS/'offline_scores.json',dict(models=scores,teacher_interpolation_rmse_N=float(np.sqrt(np.mean((d['test_teacher_interpolated']-d['test_y'])**2))),test_samples=1000,offgrid_masses=d['masses'].tolist()))
    print('offline scores complete',flush=True)

def fairloop():
    rows=[];paths=models()
    for family in FAMILIES:
        rr,ids,steps=roads(family)
        for mass in [255,345]:
            methods=list(paths)+['MPC'];store=[]
            for r,identity in zip(rr,ids):
                traces={name:run(r,steps,mass,int(identity),path,mode='true') for name,path in paths.items()}
                traces['MPC']=run(r,steps,mass,int(identity),selected(),mode='mpc_true');store.append(traces)
                for name,tr in traces.items():rows.append(dict(model=name,family=family,mass=mass,road_id=int(identity),**metrics(tr,mass,start=200 if family=='measured' else 0)))
            save_traces('fair_traces',f'{family}_{mass}',store,ids,methods,family=family,mass=mass)
            csvwrite(RESULTS/'fair_per_road.csv',rows);print('fair loop',family,mass,flush=True)

def reference():
    conditions=[('nominal',0.,0.),('reference_minus005',-.05,0.),('reference_plus005',.05,0.),('reference_minus02',-.2,0.),('reference_plus02',.2,0.),('mass_minus2',0.,-2.),('mass_plus2',0.,2.)]
    dump(RESULTS/'reference_protocol.json',dict(conditions=conditions,masses=[255,345],families=['measured','low','flat'],
        distinction='Independent body-reference errors are added after stationary origin measurement, without changing mass. Mass errors are added without moving the origin. Same errors supplied to NN and MPC.',
        rationale='0.05 mm is the body-position standard error from 100 independent 0.5 mm samples; 0.2 mm is a larger residual offset. These errors do not cancel against shared driving-sensor offsets.'))
    rows=[]
    for family in ['measured','low','flat']:
        rr,ids,steps=roads(family)
        for mass in [255,345]:
            for label,ref,dm in conditions:
                store=[];methods=['true','mpc_true']
                for r,identity in zip(rr,ids):
                    tr={m:run(r,steps,mass,int(identity),selected(),m,reference_error_mm=ref,mass_error_kg=dm) for m in methods};store.append(tr)
                    for mode,trace in tr.items():rows.append(dict(condition=label,reference_error_mm=ref,mass_error_kg=dm,family=family,mass=mass,road_id=int(identity),method=mode,**metrics(trace,mass,start=200 if family=='measured' else 0)))
                save_traces('reference_traces',f'{label}_{family}_{mass}',store,ids,methods,family=family,mass=mass)
                csvwrite(RESULTS/'reference_per_road.csv',rows)
            print('reference tests',family,mass,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['parked','uniform','offline','fairloop','reference']);a=p.parse_args()
    with threadpool_limits(limits=1):globals()[a.stage]()
