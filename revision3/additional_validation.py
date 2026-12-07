from runtime import *
from physics import *
from experiments import roads,simulate,summarize
from threadpoolctl import threadpool_limits
import argparse

def ramps():
 rows=[]
 for mass in [200,420]:rows+=simulate('sine',mass,'ramp',True,modes=['fixed','adaptive','oracle'],save=True)
 csvwrite(RESULTS/'ramp_per_road.csv',rows);dump(RESULTS/'ramp_summary.json',summarize(rows))

def mpc():
 rows=[]
 # All focused validation roads, both loading directions, identical physical model.
 for mass in [200,420]:
  rr,ids,n,on,off=roads('sine',mass)
  for i,(road,seed) in enumerate(zip(rr,ids)):
   for mode in ['fixed','adaptive','oracle']:
    qp=AdaptiveMPC();est=Estimator();x=np.zeros(4);hist={k:[] for k in ['acc','u','travel','fz','estimate','x','mass']};rng=np.random.default_rng(int(seed)+80000);rng.normal(0,0,len(road));noise=rng.normal(0,.05,n)
    for k in range(n):
     actual=mass if on<=k<off else 300.;m=float(np.clip(est.mass,200,450)) if mode=='adaptive' else (300. if mode=='fixed' else actual)
     qp.update_model(m);u=qp.solve(x-equilibrium(m),road[k:k+30]);acc,travel,fz=output(x,u,road[k],actual,True)
     for key,val in [('x',x.copy()),('acc',acc),('travel',travel),('fz',fz),('u',u),('estimate',est.mass),('mass',actual)]:hist[key].append(val)
     est.update(x,u,acc+noise[k]);ad,bd,ed=core.discrete(actual) if k in [0,on,off] else (ad,bd,ed);eq=equilibrium(actual);x=eq+ad@(x-eq)+bd*u+ed*road[k]
    hist={k:np.array(v) for k,v in hist.items()};path=RESULTS/'mpc_traces';path.mkdir(exist_ok=True);np.savez_compressed(path/f'{mass}_{i}_{mode}.npz',**hist,road=road,dt=.01)
    sl=slice(on,off);rows.append(dict(mass=mass,road_id=int(seed),mode=mode,acc_rms=float(np.sqrt(np.mean(hist['acc'][sl]**2))),travel_peak_mm=float(max(abs(hist['travel'][sl]))*1000),min_contact_ratio=float(min(hist['fz'][sl]/((mass+40)*G))),saturation_pct=float(100*np.mean(abs(hist['u'][sl])>=495))))
   print('mpc',mass,i,flush=True)
   csvwrite(RESULTS/'mpc_payload.csv',rows)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['ramp','mpc']);args=ap.parse_args()
 with threadpool_limits(limits=1):ramps() if args.stage=='ramp' else mpc()
