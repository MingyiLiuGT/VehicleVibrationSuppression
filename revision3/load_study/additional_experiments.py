"""Final loss tests, calibration perturbations, and retained dynamic-load tests."""
from study_env import *
from load_adaptation import *
from pilot import run_road
from parked_experiments import roads, FAMILIES
import argparse


def loss_tests():
    out=RESULTS/'loss_study'
    paths={w:HERE/f'results/wheelhop/policy_lambda{w}.npz' for w in [0,1,25]}
    paired=np.load(ROOT/'results/mass_optimization/paired_dense/paired_dataset.npz')
    offline=[];rows=[]
    for weight,path in paths.items():
        pol=EquilibriumPolicy(path);y=paired['test_y']*500
        pred=np.clip(pol.heads(paired['test_x'][:,0,:-1]),-500,500)
        delta=(pred-pred[:,3,None])-(y-y[:,3,None])
        offline.append(dict(weight=weight,policy_sha256=sha(path),
                            action_rmse_N=float(np.sqrt(np.mean((pred-y)**2))),
                            difference_rmse_N=float(np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))),
                            zero_equilibrium_residual_N=float(np.max(abs(pol.heads(np.zeros(34)))))))
        for family in FAMILIES:
            rr,ids,steps=roads(family)
            for mass in [200,420]:
                stored=[]
                methods=['oracle','mpc_oracle'] if weight==0 else ['oracle']
                for road,identity in zip(rr,ids):
                    _,tr=run_road(road,steps,mass,int(identity),methods,policy_path=path,equilibrium_correct=True)
                    stored.append(tr)
                    for method,trace in tr.items():
                        rows.append(dict(weight=weight,model='MPC' if method=='mpc_oracle' else f'lambda{weight}',
                                         family=family,mass=mass,road_id=int(identity),**metrics(trace,mass,start=200 if family=='measured' else 0)))
                data={k:np.stack([[tr[m][k] for m in methods] for tr in stored]) for k in stored[0][methods[0]]}
                data.update(method=np.array(methods),road_id=ids,mass=np.array(mass),family=np.array(family),weight=np.array(weight))
                folder=RESULTS/'loss_traces';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/f'lambda{weight}_{family}_{mass}.npz',**data)
                print('loss',weight,family,mass,flush=True)
    csvwrite(out/'parked_per_road.csv',rows);dump(out/'test_scores.json',offline)
    summary=[]
    for family in FAMILIES:
        for mass in [200,420]:
            for model in ['MPC','lambda0','lambda1','lambda25']:
                group=[r for r in rows if r['family']==family and r['mass']==mass and r['model']==model]
                summary.append(dict(family=family,mass=mass,model=model,n=len(group),**{k:float(np.mean([r[k] for r in group])) for k in ['acc_rms','stage_cost','dynamic_travel_rms_mm','tire_rms_N','force_rms_N','saturation_pct']}))
    dump(out/'parked_summary.json',summary)


def robustness():
    conditions=[('nominal',{}),('ks_minus10',{'ks':18000.}),('ks_plus10',{'ks':22000.}),
                ('preload_minus20',{'preload_error':-20.}),('preload_plus20',{'preload_error':20.}),
                ('position_bias_minus1',{'state_bias_mm':-1.}),('position_bias_plus1',{'state_bias_mm':1.}),
                ('force_bias_minus10',{'force_sensor_bias':-10.}),('force_bias_plus10',{'force_sensor_bias':10.})]
    methods=['parked','mpc_parked','static_theory','continuous']
    dump(RESULTS/'robustness_protocol.json',dict(conditions=conditions,methods=methods,masses=[200,420],
        roads='All 12 multisines and all 24 measured profiles; no outcome selection.',
        position_bias='Persistent body-displacement zero offset shared by the parked origin and driving observations; it also biases the static suspension-deflection mass channel.',
        preload='Unmodeled spring preload force on body, equal and opposite on wheel; true static position and subsequent plant use this force.',
        force_bias='Measurement offset only; actuator physics and force limits are unchanged.',
        uncertainty='One physical factor at a time, in addition to the same static calibration noise as the main test.'))
    rows=[]
    for label,kw in conditions:
        for family in ['multisine','measured']:
            rr,ids,steps=roads(family)
            for mass in [200,420]:
                stored=[]
                for road,identity in zip(rr,ids):
                    cal,tr=run_road(road,steps,mass,int(identity),methods,**kw,policy_path=deployment_policy(),equilibrium_correct=True)
                    stored.append(tr)
                    for method,trace in tr.items():
                        rows.append(dict(condition=label,family=family,mass=mass,road_id=int(identity),method=method,
                            calibration_mass=cal.mass,**metrics(trace,mass,kw.get('ks',core.KS),kw.get('preload_error',0),start=200 if family=='measured' else 0)))
                data={k:np.stack([[tr[m][k] for m in methods] for tr in stored]) for k in stored[0][methods[0]]}
                data.update(method=np.array(methods),road_id=ids,mass=np.array(mass),family=np.array(family),
                            ks=np.array(kw.get('ks',core.KS)),preload_error=np.array(kw.get('preload_error',0)),
                            force_sensor_bias=np.array(kw.get('force_sensor_bias',0)))
                folder=RESULTS/'robustness_traces';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/f'{label}_{family}_{mass}.npz',**data)
                print('robustness',label,family,mass,flush=True)
        csvwrite(RESULTS/'robustness_per_road.csv',rows)
    summary=[]
    for label,_ in conditions:
        for family in ['multisine','measured']:
            for mass in [200,420]:
                for method in methods:
                    group=[r for r in rows if r['condition']==label and r['family']==family and r['mass']==mass and r['method']==method]
                    summary.append(dict(condition=label,family=family,mass=mass,method=method,n=len(group),
                        **{k:float(np.mean([r[k] for r in group])) for k in ['calibration_mass','acc_rms','stage_cost','force_rms_N','tire_rms_N','dynamic_travel_rms_mm']},
                        min_contact_ratio=min(r['min_contact_ratio'] for r in group),physical_travel_peak_mm=max(r['physical_travel_peak_mm'] for r in group)))
    dump(RESULTS/'robustness_summary.json',summary)


def dynamic():
    import experiments as previous
    previous.MassConditionedPolicy=lambda *args,**kwargs:EquilibriumPolicy(deployment_policy())
    previous.RESULTS=RESULTS/'dynamic';previous.RESULTS.mkdir(exist_ok=True)
    rows=[]
    dump(previous.RESULTS/'protocol.json',dict(source='The preceding complete switched-load protocol, with the same final NN and the common equilibrium output correction.',
        policy_sha256=sha(deployment_policy()),mass_switches=[200,420],modes=['fixed','adaptive','oracle','reference_only','adaptive_reference_only'],
        plant='Nominal-coordinate physical gravity and inertial-only cases kept separate.',
        initialization='No stationary calibration available; RLS starts at 300 kg and covariance 100 exactly as before.'))
    for physical in [False,True]:
        for family in FAMILIES:
            for mass in [200,420]:
                rows+=previous.simulate(family,mass,'switch',physical,save=True,label='centered')
                print('dynamic',physical,family,mass,flush=True)
    csvwrite(previous.RESULTS/'per_road.csv',rows)
    dump(previous.RESULTS/'summary.json',previous.summarize(rows))


def ramps():
    import experiments as previous
    previous.MassConditionedPolicy=lambda *args,**kwargs:EquilibriumPolicy(deployment_policy())
    previous.RESULTS=RESULTS/'dynamic';previous.RESULTS.mkdir(exist_ok=True)
    rows=[]
    for mass in [200,420]:
        rows+=previous.simulate('sine',mass,'ramp',True,save=True,label='centered')
    csvwrite(previous.RESULTS/'ramp_per_road.csv',rows)
    dump(previous.RESULTS/'ramp_summary.json',previous.summarize(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['loss','robustness','dynamic','ramp']);args=parser.parse_args()
    with threadpool_limits(limits=1):{'loss':loss_tests,'robustness':robustness,'dynamic':dynamic,'ramp':ramps}[args.stage]()
