"""Complete fair held and dynamic paths after the focused controller changes."""
from study import *
from driving_observer import DrivingObserver
from final_validation import FINAL,selected
from timing import FastPolicy,stats
from preview_alignment import PreviewBuffer
import gc,time,platform,osqp

def main():
    out=FINAL/'timing';out.mkdir(exist_ok=True);pol=EquilibriumPolicy(selected());fast=FastPolicy(pol)
    rows=[];prep=[];checks=[];held=[]
    for mass in [240,300,360]:
        with np.load(FINAL/f'parked_traces/multisine_{mass}.npz') as z:
            j=int(np.flatnonzero(z['method']=='calibrated')[0]);d={k:z[k][0,j] for k in ['x','u','road_full','controller_state','reference','mass_used','initial','calibration_mass','calibration_samples','calibration_forces']}
        held.append((mass,d))
    q=AdaptiveMPC()
    for i in range(300):
        mass,d=held[i%3]
        for method in ['NN_prepare','MPC_prepare'][i%2:]+['NN_prepare','MPC_prepare'][:i%2]:
            t0=time.perf_counter_ns();cal=calibrate(d['calibration_samples'],d['calibration_forces'],np.full(100,d['road_full'][0]))
            m=float(np.clip(cal.mass,200,450));ref=d['initial']-d['road_full'][0]*HEIGHT;t1=time.perf_counter_ns()
            ob=DrivingObserver(m,d['initial']-ref)
            if method=='NN_prepare':p=HeldPolicy(pol,m,np.zeros(4))
            else:q.update_model(m)
            t2=time.perf_counter_ns();prep.append(dict(method=method,index=i,mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=(t2-t1)/1e6,solve_ms=0.,total_ms=(t2-t0)/1e6))
    counter=0
    for mass,d in held:
        m=float(d['mass_used'][0]);p=HeldPolicy(pol,m,np.zeros(4));q=AdaptiveMPC(m)
        obs={name:DrivingObserver(m,d['initial']-d['reference'][0]) for name in ['NN_held','MPC_held']}
        buffers={name:PreviewBuffer(d['road_full'][0]) for name in obs}
        for _ in range(100):p.action(np.zeros(4),np.zeros(30));q.solve(np.zeros(4),np.zeros(30))
        for k,x in enumerate(d['x']):
            for method in ['NN_held','MPC_held'][counter%2:]+['NN_held','MPC_held'][:counter%2]:
                ob=obs[method];t0=time.perf_counter_ns();preview=buffers[method].align(d['road_full'][k:k+30]);state=ob.x.copy();velocity=x[[1,3]]
                t1=time.perf_counter_ns();u=p.action(state,preview)[0] if method=='NN_held' else q.solve(state,preview)
                t2=time.perf_counter_ns();ob.update(d['u'][k],preview[0],velocity);t3=time.perf_counter_ns()
                rows.append(dict(method=method,index=counter,family='multisine',mass=mass,preprocess_ms=(t1-t0+t3-t2)/1e6,model_update_ms=0.,solve_ms=(t2-t1)/1e6,total_ms=(t3-t0)/1e6))
                if method=='NN_held':checks.append(dict(kind='held',nn_error=abs(u-d['u'][k]),state_error=float(np.max(abs(state-d['controller_state'][k]))),mpc_error=0.,objective_error=0.,residual=0.))
            assert np.array_equal(obs['NN_held'].x,obs['MPC_held'].x)
            counter+=1
            if counter==5000:break
        if counter==5000:break
    counter=0;names=['NN_adaptive','MPC_reuse','MPC_rebuild']
    for family,mass in [('sine',200),('multisine',420),('sine',420)]:
        with np.load(FINAL/f'dynamic/traces/selected_payload_{family}_switch_{mass}.npz') as z:
            j=int(np.flatnonzero(z['mode']=='adaptive')[0]);x,u,road,acc,noise=[z[k][j] for k in ['x','u','road','acc','noise']]
        qs={name:AdaptiveMPC(reuse=name!='MPC_rebuild') for name in names if name.startswith('MPC')};es={name:Estimator(True) for name in names}
        for _ in range(100):
            fast.action(np.zeros(4),np.zeros(30),300)
            for q in qs.values():q.solve(np.zeros(4),np.zeros(30))
        for k in range(len(x)):
            actions={}
            for method in names[counter%3:]+names[:counter%3]:
                t0=time.perf_counter_ns();r=road[k:k+30].copy();est=es[method]
                if k:est.update(x[k-1],u[k-1],acc[k-1]+noise[k-1])
                m=float(np.clip(est.mass,200,450));state=x[k]-equilibrium(m);t1=time.perf_counter_ns()
                if method.startswith('MPC'):qs[method].update_model(m)
                t2=time.perf_counter_ns();actions[method]=fast.action(state,r,m) if method=='NN_adaptive' else qs[method].solve(state,r);t3=time.perf_counter_ns()
                rows.append(dict(method=method,index=counter,family=family,mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=(t2-t1)/1e6,solve_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6))
            a,b=qs['MPC_reuse'],qs['MPC_rebuild'];assert np.array_equal(a.h,b.h) and np.array_equal(a.f,b.f)
            checks.append(dict(kind='adaptive',nn_error=abs(actions['NN_adaptive']-u[k]),state_error=0.,mpc_error=abs(actions['MPC_reuse']-actions['MPC_rebuild']),objective_error=abs(.5*a.v@a.h@a.v+a.f@a.v-(.5*b.v@b.h@b.v+b.f@b.v)),residual=a.residual()))
            counter+=1
            if counter==5000:break
        if counter==5000:break
    errors={k:max(r[k] for r in checks) for k in ['nn_error','state_error','mpc_error','objective_error','residual']}
    assert errors['nn_error']<1e-8 and errors['state_error']<1e-10 and errors['mpc_error']<.02 and errors['residual']<1e-4,errors
    csvwrite(out/'samples.csv',rows);csvwrite(out/'preparation.csv',prep);csvwrite(out/'equivalence.csv',checks)
    dump(out/'summary.json',dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,osqp=osqp.__version__,calls_per_path=5000,preparation_calls=300,methods=stats(rows),preparation=stats(prep),equivalence=errors,policy_sha256=sha(selected()),
        scope='Held preparation includes 100-sample calibration, exact discretization, Riccati observer gain and NN specialization or MPC model/factorization. Both driving paths include preview, the same velocity innovation update and inference/QP/projection. Recorded actuator force drives each observer during identical-input timing replay. Adaptive timing includes identical causal RLS, coordinate shift, model and numerical Hessian/factorization update, warm-start solve and projection. Single BLAS thread, rotated path order, all observations retained, 100 warm-ups.'))
    print('timing',errors,{k:v['total_ms']['mean'] for k,v in stats(rows).items()},flush=True)

if __name__=='__main__':
    gc.collect();gc.disable()
    try:
        with threadpool_limits(limits=1):main()
    finally:gc.enable()
