"""Matched chronological replay, all update/factorization costs timed."""
from runtime import *
from physics import *
from mass_controller import MassConditionedPolicy
from threadpoolctl import threadpool_limits,threadpool_info
import gc,time,platform

def main():
 p=MassConditionedPolicy();methods=['NN_fixed','NN_adaptive','MPC_fixed','MPC_rebuild','MPC_reuse'];records=[];checks=[];out=RESULTS/'timing';out.mkdir(exist_ok=True)
 cases=[('sine',200),('multisine',420),('sine',420)];ncall=5000;counter=0
 # Read all traces before timing; use one road / physical sensor stream for all paths.
 for family,mass in cases:
  tr=np.load(RESULTS/'traces'/f'final_payload_{family}_switch_{mass}.npz');i=int(np.flatnonzero(tr['mode']=='adaptive')[0]);x=tr['x'][i];road=tr['road'][i];u=tr['u'][i];acc=tr['acc'][i];noise=tr['noise'][i]
  qps={m:AdaptiveMPC(reuse=m!='MPC_rebuild') for m in methods if m.startswith('MPC')};ests={m:Estimator(True) for m in methods};updates={m:0 for m in qps}
  for _ in range(100):
   for m in methods:
    if m.startswith('NN'):p.action(np.zeros(4),np.zeros(30),300.)
    else:qps[m].solve(np.zeros(4),np.zeros(30))
  for k in range(len(x)):
   actions={};effective_masses={}
   for method in methods[counter%len(methods):]+methods[:counter%len(methods)]:
    t0=time.perf_counter_ns();preview=road[k+np.arange(30)].copy()
    adaptive=method in ['NN_adaptive','MPC_rebuild','MPC_reuse'];est=ests[method]
    if adaptive and k:est.update(x[k-1],u[k-1],acc[k-1]+noise[k-1])
    mass_used=float(np.clip(est.mass,200,450)) if adaptive else 300.;xx=x[k]-equilibrium(mass_used);t1=time.perf_counter_ns()
    if method.startswith('MPC'):qps[method].update_model(mass_used)
    t2=time.perf_counter_ns()
    if method.startswith('NN'):action,_=p.action(xx,preview,mass_used)
    else:action=qps[method].solve(xx,preview)
    t3=time.perf_counter_ns();actions[method]=action;effective_masses[method]=mass_used
    records.append(dict(method=method,index=counter,family=family,mass=mass,preprocess_ms=(t1-t0)/1e6,model_update_ms=(t2-t1)/1e6,solve_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6,osqp_update_ms=(1000*qps[method].info.update_time if method.startswith('MPC') else 0.),iterations=(qps[method].info.iter if method.startswith('MPC') else 0)))
   assert effective_masses['NN_adaptive']==effective_masses['MPC_reuse']==effective_masses['MPC_rebuild']
   checks.append(dict(index=counter,nn_replay_error=abs(actions['NN_adaptive']-u[k]),mpc_action_error=abs(actions['MPC_rebuild']-actions['MPC_reuse']),reuse_residual=qps['MPC_reuse'].residual(),objective_error=abs(.5*qps['MPC_reuse'].v@qps['MPC_reuse'].h@qps['MPC_reuse'].v+qps['MPC_reuse'].f@qps['MPC_reuse'].v-(.5*qps['MPC_rebuild'].v@qps['MPC_rebuild'].h@qps['MPC_rebuild'].v+qps['MPC_rebuild'].f@qps['MPC_rebuild'].v))))
   counter+=1
   if counter>=ncall:break
  if counter>=ncall:break
 csvwrite(out/'samples.csv',records);csvwrite(out/'equivalence.csv',checks)
 summary={m:{k:{'mean':float(np.mean(v:=[r[k] for r in records if r['method']==m])),'sd':float(np.std(v,ddof=1)),'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in ['preprocess_ms','model_update_ms','solve_ms','total_ms']} for m in methods}
 err={k:max(r[k] for r in checks) for k in checks[0] if k!='index'}
 assert err['nn_replay_error']<1e-8 and err['mpc_action_error']<.02 and err['reuse_residual']<1e-4
 dump(out/'summary.json',dict(platform=platform.platform(),processor=platform.processor(),python=platform.python_version(),numpy=np.__version__,osqp=osqp.__version__,threads=threadpool_info(),calls=ncall,warmup_per_path_per_sequence=100,methods=summary,equivalence=err,scope='Identical recorded states, forces, noise and chronological RLS. Includes preview, RLS, estimated-equilibrium transformation, exact discretization, vectorized condensation, Hessian update/refactorization, solve and force projection. Rebuild and reuse use identical matrix builder. No precomputed mass grid, mass rounding or update skipping. OSQP automatic primal/dual warm start retained in reuse. Initialization excluded; garbage collector disabled. Sensor acquisition and physical actuation excluded.',sources=[{'path':str(f.relative_to(ROOT)),'sha256':sha(f)} for f in [HERE/'physics.py',HERE/'benchmark.py']]))
 print(summary,err,flush=True)
if __name__=='__main__':
 gc.collect();gc.disable()
 try:
  with threadpool_limits(limits=1):main()
 finally:gc.enable()
