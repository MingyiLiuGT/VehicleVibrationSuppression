"""Shared final-load simulations, with explicit independent reference error."""
from environment import *
from fair_networks import InputPolicy

def policy(path):
    with np.load(path) as z:inputs=len(z['mean'])
    return InputPolicy(path) if inputs==35 else EquilibriumPolicy(path)

def run(road, steps, mass, identity, path=FINAL_PATH, mode='calibrated',
        reference_error_mm=0., mass_error_kg=0., ks=core.KS):
    p=policy(path);eq=equilibrium(mass,ks);initial=eq+road[0]*HEIGHT
    rng=np.random.default_rng(int(identity)+410000)
    samples=np.tile(initial,(100,1));samples[:,0]+=rng.normal(0,.0005,100);samples[:,2]+=rng.normal(0,.0001,100)
    forces=rng.normal(0,2,100);cal=calibrate(samples,forces,np.full(100,road[0]))
    noise=rng.normal(0,.05,steps);used=mass if mode in ['true','mpc_true'] else 300 if mode=='fixed' else cal.mass
    used=float(np.clip(used+mass_error_kg,200,450));ref=initial-road[0]*HEIGHT
    ref=ref.copy();ref[0]+=reference_error_mm/1000
    est=Estimator(True);est.theta=300/cal.mass;est.p=max(1e-8,(300/cal.mass**2*cal.mass_standard_error)**2/.05**2)
    q=AdaptiveMPC(used) if mode.startswith('mpc') else None
    held=p.prepared(used,ref) if isinstance(p,InputPolicy) else HeldPolicy(p,used,ref)
    x=initial.copy();ad,bd,ed=core.discrete(mass,ks)
    hist={k:[] for k in ['x','u','raw','acc','mass_used','reference']}
    for k in range(steps):
        preview=road[k:k+30]
        if mode=='continuous':
            used=float(np.clip(est.mass,200,450));ref=equilibrium(used);u,raw=p.action(x-ref,preview,used)
        elif q is not None:u=raw=q.solve(x-ref,preview)
        else:u,raw=held.action(x,preview)
        acc,_,_=body_outputs(x,u,road[k],mass,ks)
        for key,val in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('mass_used',used),('reference',ref.copy())]:hist[key].append(val)
        est.update(x,u,acc+noise[k]);x=eq+ad@(x-eq)+bd*u+ed*road[k]
    tr={k:np.asarray(v) for k,v in hist.items()}
    tr.update(road=road[:steps],road_full=road,noise=noise,final_x=x,initial=initial,
              calibration_mass=np.array(cal.mass),calibration_samples=samples,calibration_forces=forces,
              reference_error_mm=np.array(reference_error_mm),mass_error_kg=np.array(mass_error_kg),ks=np.array(ks))
    return tr

