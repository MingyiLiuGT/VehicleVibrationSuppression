"""Frozen broad protocol; every road, mass direction and controller is retained."""
from runtime import *
from physics import *
from mass_controller import MassConditionedPolicy,DEFAULT_POLICY
from threadpoolctl import threadpool_limits
import argparse

MODES=['fixed','adaptive','oracle','reference_only','adaptive_reference_only']

def roads(family,mass):
 if family=='measured':
  groups=[np.load(ROOT/'results/road_halfcar/road_inputs.npz')['profiles'][:,:,0],np.load(ROOT/'results/road_coverage/new_measured_inputs.npz')['profiles'],np.load(ROOT/'results/road_coverage_centered/new_measured_inputs.npz')['profiles']]
  return np.vstack(groups),np.arange(24)+31000,800,200,600
 if family=='sine':
  cases=json.loads((ROOT/'results/mass_regime_study/validation_cases.json').read_text());cases=[c for c in cases if c['mass']==mass and c['mode']=='NN_fixed']
  rr=[core.road_profile('sine',c['seed'],24,amplitude=c['amplitude'],frequency=c['frequency'])[1] for c in cases]
  return np.array(rr),np.array([c['seed'] for c in cases]),2400,400,2000
 if family=='bump':
  seeds=np.arange(4300,4308);return np.array([core.road_profile('bump',int(s),6)[1] for s in seeds]),seeds,600,50,500
 seeds=np.arange(16100,16112) if family=='multisine' else np.arange(32000,32008)
 rr=[core.road_profile('flat' if family=='flat' else 'multisine',int(s),24,amplitude=.0001 if family=='low' else None)[1] for s in seeds]
 return np.array(rr),seeds,2400,400,2000

def simulate(family,mass,schedule,physical=True,policy_path=DEFAULT_POLICY,modes=None,save=True,label='final'):
 modes=modes or (MODES if physical else MODES[:3]);pol=MassConditionedPolicy(policy_path)
 road,ids,n,on,off=roads(family,mass if mass!=300 else 420);nr=len(ids);nm=len(modes)
 rr=np.repeat(road,nm,axis=0);rids=np.repeat(ids,nm);mode=np.tile(np.array(modes),nr);count=len(rr)
 rngs=[np.random.default_rng(int(i)+80000) for i in ids]
 for rng,r in zip(rngs,road):rng.normal(0,0,len(r))  # Preserve the original acceleration-noise stream.
 noise=np.repeat(np.array([rng.normal(0,.05,n) for rng in rngs]),nm,axis=0)
 initial=mass if schedule=='constant' else 300.
 x=np.zeros((count,4));x[:,0]=rr[:,0];x[:,2]=rr[:,0]
 if physical:x+=equilibrium(initial)
 theta=np.ones(count);p=np.full(count,100.);a,b,e=core.discrete(300);am,bm,em=core.discrete(mass)
 hist={k:np.empty((count,n)+(s,)) if s else np.empty((count,n)) for k,s in [('x',4),('acc',0),('travel',0),('fz',0),('u',0),('raw',0),('estimate',0),('true_mass',0),('sensitivity_N',0)]}
 max_step_residual=0.
 for k in range(n):
  actual=mass if schedule=='constant' or on<=k<off else 300.
  if schedule=='ramp':actual=300+(mass-300)*min(max((k-on)/50,0),1)*(1-min(max((k-off)/50,0),1))
  active=actual==mass;ad,bd,ed=(am,bm,em) if active else (a,b,e)
  if schedule=='ramp' and actual not in [300.,mass]:ad,bd,ed=core.discrete(actual)
  estimates=np.where(np.isin(mode,['adaptive','adaptive_reference_only']),300/theta,np.where(mode=='fixed',300.,actual))
  effective=np.clip(estimates,200,450);headmass=np.where(np.isin(mode,['reference_only','adaptive_reference_only']),300.,effective)
  xx=x-equilibrium(effective) if physical else x
  hh=pol.heads(np.column_stack((xx,rr[:,k:k+30])))
  hi=np.clip(np.searchsorted(pol.grid,headmass,side='right'),1,7);lo=hi-1;alpha=(headmass-pol.grid[lo])/(pol.grid[hi]-pol.grid[lo]);ii=np.arange(count)
  raw=(1-alpha)*hh[ii,lo]+alpha*hh[ii,hi];u=np.clip(raw,-500,500)
  acc,tr,fz=output(x,u,rr[:,k],actual,physical)
  # Head-conditioning effect at identical transformed state, independent of reference shift.
  sensitivity=u-np.clip(hh[:,3],-500,500)
  for key,val in [('x',x),('acc',acc),('travel',tr),('fz',fz),('u',u),('raw',raw),('estimate',estimates),('true_mass',actual),('sensitivity_N',sensitivity)]:hist[key][:,k]=val
  force=-core.KS*(x[:,0]-x[:,2])-core.CS*(x[:,1]-x[:,3])+u
  phi=force/300+(G if physical else 0);y=acc+noise[:,k]+(G if physical else 0);gate=abs(phi)>=.02;gain=p*phi/(.97+phi*phi*p)
  theta=np.where(gate,np.clip(theta+gain*(y-phi*theta),300/480,300/180),theta);p=np.where(gate,np.clip((p-gain*phi*p)/.97,1e-8,1e4),p)
  eq=equilibrium(actual) if physical else np.zeros(4)
  x=eq+(x-eq)@ad.T+u[:,None]*bd+rr[:,k,None]*ed
 hist['final_x']=x;hist['road']=rr;hist['noise']=noise;hist['road_id']=rids;hist['mode']=mode;hist['dt']=np.array(.01)
 lo,hi=(on,off) if schedule in ['switch','ramp'] else ((200,n) if family=='measured' else (0,n))
 if save:
  file=RESULTS/'traces'/f'{label}_{"payload" if physical else "inertial"}_{family}_{schedule}_{int(mass)}.npz';file.parent.mkdir(exist_ok=True);np.savez_compressed(file,**hist)
 rows=[]
 for i in range(count):
  sl=slice(lo,hi);eqtravel=-(hist['true_mass'][i] -300)*G/core.KS if physical else np.zeros(n)
  for window,ss in [('whole',sl),('early',slice(lo,min(lo+100,hi))),('settled',slice(min(lo+100,hi-1),hi))]:
   ac=hist['acc'][i,ss];travel=hist['travel'][i,ss];massvec=hist['true_mass'][i,ss];est=hist['estimate'][i,ss];force=hist['u'][i,ss]
   rows.append(dict(model=label,interpretation='payload' if physical else 'inertial',family=family,schedule=schedule,mass=int(mass),road_id=int(rids[i]),mode=str(mode[i]),window=window,start_s=ss.start*.01,end_s=ss.stop*.01,acc_rms=float(np.sqrt(np.mean(ac**2))),acc_peak=float(np.max(abs(ac))),travel_rms_mm=float(1000*np.sqrt(np.mean(travel**2))),travel_peak_mm=float(1000*np.max(abs(travel))),dynamic_travel_rms_mm=float(1000*np.sqrt(np.mean((travel-eqtravel[ss])**2))),min_contact_ratio=float(np.min(hist['fz'][i,ss]/(((massvec if physical else 300.)+40)*G))),saturation_pct=float(100*np.mean(abs(force)>=495)),force_rms_N=float(np.sqrt(np.mean(force**2))),head_change_rms_N=float(np.sqrt(np.mean(hist['sensitivity_N'][i,ss]**2))),mass_mae_pct=float(np.mean(abs(est-massvec)/massvec)*100),terminal_mass_mae_pct=float(np.mean(abs(hist['estimate'][i,max(lo,hi-200):hi]-hist['true_mass'][i,max(lo,hi-200):hi])/hist['true_mass'][i,max(lo,hi-200):hi])*100)))
 return rows

def summarize(rows):
 import itertools
 keys=['model','interpretation','family','schedule','mass','window'];groups={}
 for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
 out=[]
 for kk,rr in groups.items():
  base=dict(zip(keys,kk));mm={m:[r for r in rr if r['mode']==m] for m in dict.fromkeys(r['mode'] for r in rr)}
  ref=np.mean([r['acc_rms'] for r in mm['fixed']]) if 'fixed' in mm else None
  for mode,v in mm.items():
   result=dict(base,mode=mode,n=len(v))
   for key in ['acc_rms','travel_rms_mm','dynamic_travel_rms_mm','saturation_pct','force_rms_N','head_change_rms_N','mass_mae_pct','terminal_mass_mae_pct']:result[key]=float(np.mean([r[key] for r in v]))
   result['travel_peak_mm']=max(r['travel_peak_mm'] for r in v);result['min_contact_ratio']=min(r['min_contact_ratio'] for r in v)
   result['gain_pct']=100*(1-result['acc_rms']/ref) if ref and ref>1e-12 else None
   out.append(result)
 return out

def main():
 protocol=dict(policy_sha256=sha(DEFAULT_POLICY),families=['sine','multisine','bump','measured','low','flat'],switch_masses=[200,420],constant_masses=[200,300,420],modes=MODES,interpretations=['inertial','payload'],sensor_noise_std=.05,selection='All cases retained. Existing sinusoidal ranges are labeled focused; broader families use the full existing sets. No model retraining or estimator tuning.',coordinates='Fixed 300 kg equilibrium; upward positive. Payload gravity -(m-300)g. Load transfer has body velocity, no impact.',controller='Same final frozen NN. Payload reference e(clipped estimate) is subtracted from nominal state; road unchanged. Reference-only controls change equilibrium reference but hold output interpolation at 300 kg.',windows='Sine/multisine/low/flat switch 4–20 s of 24 s; bump 0.5–5 s of 6 s; measured 2–6 s of 8 s; constant measured excludes 2 s run-in, others full duration.')
 dump(RESULTS/'broad_protocol.json',protocol)
 rows=[]
 for physical in [False,True]:
  for family in protocol['families']:
   for schedule,masses in [('switch',[200,420]),('constant',[200,300,420])]:
    for mass in masses:
     rows+=simulate(family,mass,schedule,physical)
     print('broad',physical,family,schedule,mass,flush=True)
   csvwrite(RESULTS/'broad_per_road.csv',rows)
 dump(RESULTS/'broad_summary.json',summarize(rows))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
