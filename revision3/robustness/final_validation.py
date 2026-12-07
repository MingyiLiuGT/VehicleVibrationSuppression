"""Revalidate the selected NN on the manuscript's existing complete protocols."""
from study import *
from driving_observer import DrivingObserver
from parked_experiments import roads,FAMILIES
from controlled_tests import run as direct_run
import final_suite,experiments,argparse

FINAL=OUT/'final';FINAL.mkdir(exist_ok=True)
def selected():return ROOT/json.loads((OUT/'learning_selection.json').read_text())['path']

def held_run(road,steps,mass,identity,mode,ks=core.KS,preload_error=0.,state_bias_mm=0.,force_sensor_bias=0.):
    pol=EquilibriumPolicy(selected());eq=equilibrium(mass,ks,preload_error);initial=eq+road[0]*HEIGHT
    bias=np.array([state_bias_mm/1000,0.,0.,0.]);observed_initial=initial+bias
    rng=np.random.default_rng(identity+410000);samples=np.tile(observed_initial,(100,1))
    samples[:,0]+=rng.normal(0,.0005,100);samples[:,2]+=rng.normal(0,.0001,100)
    forces=rng.normal(0,2,100)+force_sensor_bias;cal=calibrate(samples,forces,np.full(100,road[0]))
    noise=rng.normal(0,.05,steps);cm=float(np.clip(cal.mass,200,450))
    used=300. if mode=='fixed' else mass if mode=='true' else cm
    # One common measured reference and calibrated prediction model isolate
    # policy mass interpolation in the F/H/T comparison.
    ref=observed_initial-road[0]*HEIGHT;obs=DrivingObserver(cm,observed_initial-ref)
    held=HeldPolicy(pol,used,np.zeros(4));q=AdaptiveMPC(cm) if mode=='mpc_calibrated' else None
    x=initial.copy();ad,bd,ed=core.discrete(mass,ks)
    hist={k:[] for k in ['x','u','raw','acc','mass_used','reference','controller_state']}
    for k in range(steps):
        preview=road[k:k+30];state=obs.x.copy()
        if q:u=raw=q.solve(state,preview)
        else:u,raw=held.action(state,preview)
        acc,_,_=body_outputs(x,u,road[k],mass,ks,preload_error)
        for key,val in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('mass_used',used),('reference',ref.copy()),('controller_state',state)]:hist[key].append(val)
        obs.update(u,road[k],x[[1,3]])
        x=eq+ad@(x-eq)+bd*u+ed*road[k]
    tr={k:np.asarray(v) for k,v in hist.items()}
    tr.update(road=road[:steps],road_full=road,noise=noise,final_x=x,initial=initial,
        calibration_mass=np.array(cal.mass),calibration_samples=samples,calibration_forces=forces,
        observed_initial=observed_initial,ks=np.array(ks),preload_error=np.array(preload_error))
    return tr

def parked():
    methods=['fixed','calibrated','continuous','true','mpc_calibrated'];rows=[];folder=FINAL/'parked_traces';folder.mkdir(exist_ok=True)
    dump(FINAL/'parked_protocol.json',dict(policy_sha256=sha(selected()),masses=[200,240,255,270,285,300,315,330,345,360,420],
        methods=methods,reference='Observed settled reference initializes a common calibrated velocity-innovation predictor in F/H/T and MPC; only policy interpolation changes in F/H/T. Continuous RLS retains the direct nominal-state dynamic mode.',
        comparison='Same physical initial state, road, static calibration samples and acceleration noise as the preceding manuscript. Every previous road is retained.'))
    for family in FAMILIES:
        rr,ids,steps=roads(family)
        for mass in [200,240,255,270,285,300,315,330,345,360,420]:
            stored=[]
            for road,identity in zip(rr,ids):
                traces={}
                for mode in methods:
                    tr=direct_run(road,steps,mass,int(identity),selected(),mode) if mode=='continuous' else held_run(road,steps,mass,int(identity),mode)
                    if mode=='continuous':tr['controller_state']=tr['x']-tr['reference']
                    traces[mode]=tr
                    rows.append(dict(family=family,mass=mass,road_id=int(identity),method=mode,
                        calibration_mass=float(tr['calibration_mass']),calibration_abs_error_kg=abs(float(tr['calibration_mass'])-mass),
                        **metrics(tr,mass,start=200 if family=='measured' else 0)))
                stored.append(traces)
            keys=['x','u','raw','acc','mass_used','reference','controller_state','road','road_full','noise','final_x','initial','calibration_mass','calibration_samples','calibration_forces']
            data={k:np.stack([[tr[m][k] for m in methods] for tr in stored]) for k in keys}
            np.savez_compressed(folder/f'{family}_{mass}.npz',**data,method=np.array(methods),road_id=ids,mass=np.array(mass),family=np.array(family))
            csvwrite(FINAL/'parked_per_road.csv',rows);print('final parked',family,mass,flush=True)

def uniform():
    from uniform_prediction import main
    main()

def dynamic():
    experiments.RESULTS=FINAL/'dynamic';experiments.RESULTS.mkdir(exist_ok=True)
    experiments.MassConditionedPolicy=lambda *a,**kw:EquilibriumPolicy(selected())
    rows=[]
    for physical in [False,True]:
        for family in FAMILIES:
            for mass in [200,420]:
                rows+=experiments.simulate(family,mass,'switch',physical,save=True,label='selected')
                print('final dynamic',physical,family,mass,flush=True)
    csvwrite(experiments.RESULTS/'per_road.csv',rows);dump(experiments.RESULTS/'summary.json',experiments.summarize(rows))
    ramps=[]
    for mass in [200,420]:ramps+=experiments.simulate('sine',mass,'ramp',True,save=True,label='selected')
    csvwrite(experiments.RESULTS/'ramp_per_road.csv',ramps);dump(experiments.RESULTS/'ramp_summary.json',experiments.summarize(ramps))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['parked','uniform','dynamic']);a=p.parse_args()
    with threadpool_limits(limits=1):globals()[a.stage]()
