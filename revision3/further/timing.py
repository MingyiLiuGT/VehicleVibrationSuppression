"""Fair prepared-load and changing-load software paths, same inputs per mode."""
from environment import *
from fair_networks import InputPolicy
from load_adaptation import calibrate, HeldPolicy, HEIGHT, equilibrium
from threadpoolctl import threadpool_info
import gc,time,platform,osqp


class FastPolicy:
    def __init__(self,p):
        self.w0=p.w[0]/p.scale[:,None];self.b0=p.b[0]-p.mean@self.w0
        self.w1,self.b1=p.w[1],p.b[1];self.w2=p.w[2]*500
        self.b2=p.b[2]*500-p.zero_force;self.grid=p.grid
    def action(self,x,r,m):
        h=np.maximum(np.r_[x,r]@self.w0+self.b0,0)
        h=np.maximum(h@self.w1+self.b1,0);v=h@self.w2+self.b2
        hi=int(np.clip(np.searchsorted(self.grid,m,side='right'),1,7));lo=hi-1
        a=(m-self.grid[lo])/(self.grid[hi]-self.grid[lo])
        return float(np.clip((1-a)*v[lo]+a*v[hi],-500,500))


class PreparedMPC(AdaptiveMPC):
    def prepare(self,m,ref):
        self.update_model(m);self.offset=-self.fx@ref
    def solve(self,x,r):
        self.f=self.fx@x+self.fr@r+self.offset
        self.solver.update(q=self.f);res=self.solver.solve(raise_error=True)
        if res.info.status!='solved':raise RuntimeError(res.info.status)
        self.v=res.x.copy();self.info=res.info
        return float(np.clip(res.x[0]*500,-500,500))


def stats(rows):
    result={}
    for method in dict.fromkeys(r['method'] for r in rows):
        result[method]={}
        for key in ['preprocess_ms','model_update_ms','solve_ms','total_ms']:
            v=np.array([r[key] for r in rows if r['method']==method])
            result[method][key]=dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),p95=float(np.percentile(v,95)),max=float(v.max()))
    return result


def main():
    out=RESULTS/'timing';out.mkdir(exist_ok=True)
    policy=EquilibriumPolicy(FINAL_PATH);fast=FastPolicy(policy);rows=[];checks=[];prep=[]
    # Files are decompressed and all measurement streams prepared outside timing.
    held=[]
    for mass in [240,300,360]:
        path=(BASE/'results/final' if mass==300 else RESULTS)/f'parked_traces/multisine_{mass}.npz'
        with np.load(path) as z:d={k:z[k] for k in z.files}
        label='parked' if mass==300 else 'calibrated'
        j=int(np.flatnonzero(d['method']==label)[0]);one={k:v[0,j] for k,v in d.items() if k not in ['method','road_id','mass','family']}
        if 'observed_origin' not in one:one['observed_origin']=one['initial']
        held.append((mass,one))
    ordinary=InputPolicy(RESULTS/'fair_networks/input_lambda25.npz')
    q=PreparedMPC()
    for i in range(300):
        mass,d=held[i%3]
        for method in (['NN_prepare','MPC_prepare','Input_NN_prepare'][i%3:]+['NN_prepare','MPC_prepare','Input_NN_prepare'][:i%3]):
            t0=time.perf_counter_ns()
            cal=calibrate(d['calibration_samples'],d['calibration_forces'],np.full(100,d['road_full'][0]))
            ref=d['observed_origin']-d['road_full'][0]*HEIGHT;t1=time.perf_counter_ns()
            mass_used=float(np.clip(cal.mass,200.,450.))
            if method=='NN_prepare':p=HeldPolicy(policy,mass_used,ref)
            elif method=='Input_NN_prepare':p=ordinary.prepared(mass_used,ref)
            else:q.prepare(mass_used,ref)
            t2=time.perf_counter_ns()
            prep.append(dict(method=method,index=i,mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=(t2-t1)/1e6,solve_ms=0.,total_ms=(t2-t0)/1e6))
    counter=0
    for mass,d in held:
        m=float(d['mass_used'][0]);ref=d['reference'][0]
        p=HeldPolicy(policy,m,ref);ip=ordinary.prepared(m,ref);q=PreparedMPC(m);q.prepare(m,ref);verify=AdaptiveMPC(m)
        for _ in range(100):p.action(d['x'][0],d['road_full'][:30]);q.solve(d['x'][0],d['road_full'][:30])
        for k,x in enumerate(d['x']):
            actions={}
            for method in (['NN_held','MPC_held','Input_NN_held'][counter%3:]+['NN_held','MPC_held','Input_NN_held'][:counter%3]):
                t0=time.perf_counter_ns();r=d['road_full'][k:k+30].copy();t1=time.perf_counter_ns()
                u=p.action(x,r)[0] if method=='NN_held' else ip.action(x,r)[0] if method=='Input_NN_held' else q.solve(x,r)
                t2=time.perf_counter_ns();actions[method]=u
                rows.append(dict(method=method,index=counter,family='multisine',mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=0.,solve_ms=(t2-t1)/1e6,total_ms=(t2-t0)/1e6))
            assert abs(actions['Input_NN_held']-ordinary.action(x-ref,r,m)[0])<1e-8
            checks.append(dict(kind='held',index=counter,nn_error=abs(actions['NN_held']-d['u'][k]),mpc_error=abs(actions['MPC_held']-verify.solve(x-ref,r)),objective_error=0.,residual=q.residual()))
            counter+=1
            if counter==5000:break
        if counter==5000:break
    counter=0;methods=['NN_adaptive','MPC_reuse','MPC_rebuild']
    for family,mass in [('sine',200),('multisine',420),('sine',420)]:
        with np.load(BASE/f'results/final/dynamic/traces/centered_payload_{family}_switch_{mass}.npz') as z:d={k:z[k] for k in z.files}
        j=int(np.flatnonzero(d['mode']=='adaptive')[0]);x,u,road,acc,noise=[d[k][j] for k in ['x','u','road','acc','noise']]
        qs={name:AdaptiveMPC(reuse=name!='MPC_rebuild') for name in methods if name.startswith('MPC')};es={name:Estimator(True) for name in methods}
        for _ in range(100):
            fast.action(np.zeros(4),np.zeros(30),300)
            for q in qs.values():q.solve(np.zeros(4),np.zeros(30))
        for k in range(len(x)):
            actions={};masses={}
            for method in methods[counter%3:]+methods[:counter%3]:
                t0=time.perf_counter_ns();r=road[k:k+30].copy();est=es[method]
                if k:est.update(x[k-1],u[k-1],acc[k-1]+noise[k-1])
                m=float(np.clip(est.mass,200,450));xx=x[k]-equilibrium(m);t1=time.perf_counter_ns()
                if method.startswith('MPC'):qs[method].update_model(m)
                t2=time.perf_counter_ns();action=fast.action(xx,r,m) if method=='NN_adaptive' else qs[method].solve(xx,r);t3=time.perf_counter_ns()
                actions[method]=action;masses[method]=m
                rows.append(dict(method=method,index=counter,family=family,mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=(t2-t1)/1e6,solve_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6))
            assert len(set(masses.values()))==1
            a,b=qs['MPC_reuse'],qs['MPC_rebuild'];assert np.array_equal(a.h,b.h) and np.array_equal(a.f,b.f)
            checks.append(dict(kind='dynamic',index=counter,nn_error=abs(actions['NN_adaptive']-u[k]),mpc_error=abs(actions['MPC_reuse']-actions['MPC_rebuild']),objective_error=abs(.5*a.v@a.h@a.v+a.f@a.v-(.5*b.v@b.h@b.v+b.f@b.v)),residual=a.residual()))
            counter+=1
            if counter==5000:break
        if counter==5000:break
    errors={k:max(c[k] for c in checks) for k in ['nn_error','mpc_error','objective_error','residual']}
    assert errors['nn_error']<1e-8 and errors['mpc_error']<.02 and errors['residual']<1e-4,errors
    csvwrite(out/'samples.csv',rows);csvwrite(out/'preparation.csv',prep);csvwrite(out/'equivalence.csv',checks)
    dump(out/'summary.json',dict(platform=platform.platform(),processor=platform.processor(),python=platform.python_version(),numpy=np.__version__,osqp=osqp.__version__,threads=threadpool_info(),calls_per_path=5000,preparation_calls=300,methods=stats(rows),preparation=stats(prep),equivalence=errors,policy_sha256=sha(FINAL_PATH),scope='Held-load preparation averages 100 static force-balance samples, resets the observed origin and specializes the NN or updates the reused MPC model, matrices and numerical factorization. Its 1 s acquisition window is not software latency. Driving timing includes preview assembly and inference/solve/projection. Both controllers reuse held-load calculations. Dynamic timing includes identical causal RLS, reference shift, exact model update, condensation, numerical factorization, warm-start solve and projection. All paths float64, one BLAS thread; 100 warm-ups per sequence, rotating execution order, all observations retained, GC disabled. Sensor acquisition/physical actuation and initial object construction excluded.'))
    print('timing complete',stats(rows),errors,flush=True)


if __name__=='__main__':
    gc.collect();gc.disable()
    try:
        with threadpool_limits(limits=1):main()
    finally:gc.enable()
