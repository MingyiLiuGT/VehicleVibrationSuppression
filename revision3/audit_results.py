from runtime import *
from physics import *
from experiments import summarize
from threadpoolctl import threadpool_limits

def main():
 errors={k:0. for k in ['acceleration','contact','travel','discrete_step','rls','force_bound','reported_metrics']};full={};count=0
 records={}
 for source in ['broad_per_road.csv','ramp_per_road.csv','ablation/closed_loop.csv']:
  with (RESULTS/source).open() as f:
   for row in csv.DictReader(f):
    key=tuple(row[k] for k in ['model','interpretation','family','schedule','mass'])
    records.setdefault(key,[]).append(row)
 for path in sorted((RESULTS/'traces').glob('*.npz')):
  # Cache each compressed member once; indexing NpzFile inside a time loop
  # otherwise repeatedly decompresses the complete member.
  with np.load(path) as archive:h={key:archive[key] for key in archive.files}
  physical='_payload_' in path.name;x=h['x'];u=h['u'];m=h['true_mass'];road=h['road'][:,:u.shape[1]]
  acc,tr,fz=output(x,u,road,m,physical)
  errors['acceleration']=max(errors['acceleration'],float(np.max(abs(acc-h['acc']))));errors['contact']=max(errors['contact'],float(np.max(abs(fz-h['fz']))));errors['travel']=max(errors['travel'],float(np.max(abs(tr-h['travel']))));errors['force_bound']=max(errors['force_bound'],float(np.max(abs(u))-500))
  # Independent affine dynamics, all samples and transitions, including return load step.
  xn=np.concatenate([x[:,1:],h['final_x'][:,None,:]],axis=1)
  for mass in np.unique(m):
   ix=m==mass;ad,bd,ed=core.discrete(mass);z=x[ix];dd=(np.eye(4)-ad)@equilibrium(mass) if physical else np.zeros(4)
   pred=z@ad.T+u[ix,None]*bd+road[ix,None]*ed+dd
   errors['discrete_step']=max(errors['discrete_step'],float(np.max(abs(pred-xn[ix]))))
  # Scalar implementation replay checks every adaptive row against vectorized RLS.
  for i in np.flatnonzero(h['mode']=='adaptive'):
   est=Estimator(physical)
   for k in range(u.shape[1]):
    errors['rls']=max(errors['rls'],abs(est.mass-h['estimate'][i,k]));est.update(x[i,k],u[i,k],acc[i,k]+h['noise'][i,k])
  label,interpretation,family,schedule,mass=path.stem.split('_')
  index={(str(rid),str(mode)):i for i,(rid,mode) in enumerate(zip(h['road_id'],h['mode']))}
  for row in records[(label,interpretation,family,schedule,mass)]:
   i=index[row['road_id'],row['mode']];lo=round(float(row['start_s'])/.01);hi=round(float(row['end_s'])/.01);ss=slice(lo,hi)
   values=dict(acc_rms=float(np.sqrt(np.mean(acc[i,ss]**2))),travel_peak_mm=float(np.max(abs(tr[i,ss]))*1000),min_contact_ratio=float(np.min(fz[i,ss]/(((m[i,ss] if physical else 300)+40)*G))),saturation_pct=float(np.mean(abs(u[i,ss])>=495)*100))
   errors['reported_metrics']=max(errors['reported_metrics'],max(abs(v-float(row[k])) for k,v in values.items()))
  full[path.stem]=dict(trajectories=len(u),travel_peak_mm=float(np.max(abs(tr))*1000),min_contact_ratio=float(np.min(fz/(((m if physical else 300)+40)*G))),max_force_N=float(np.max(abs(u))))
  count+=len(u)
  print('checked',path.name,len(u),flush=True)
 # The physical MPC runs use the same force and contact identities. Check all
 # saved samples and reproduce their complete loaded-interval CSV metrics.
 from experiments import roads
 with (RESULTS/'mpc_payload.csv').open() as f:mpc_rows=list(csv.DictReader(f))
 mpc_index={(int(r['mass']),int(r['road_id']),r['mode']):r for r in mpc_rows};mpc_full={}
 for path in sorted((RESULTS/'mpc_traces').glob('*.npz')):
  mass,i,mode=path.stem.split('_');mass=int(mass);i=int(i)
  with np.load(path) as archive:h={key:archive[key] for key in archive.files}
  x=h['x'];u=h['u'];m=h['mass'];road=h['road'][:len(u)]
  acc,tr,fz=output(x,u,road,m,True)
  for key,value in [('acceleration',np.max(abs(acc-h['acc']))),('contact',np.max(abs(fz-h['fz']))),('travel',np.max(abs(tr-h['travel']))),('force_bound',np.max(abs(u))-500)]:errors[key]=max(errors[key],float(value))
  for mm in np.unique(m):
   ix=m[:-1]==mm;ad,bd,ed=core.discrete(mm);dd=(np.eye(4)-ad)@equilibrium(mm)
   pred=x[:-1][ix]@ad.T+u[:-1][ix,None]*bd+road[:-1][ix,None]*ed+dd
   errors['discrete_step']=max(errors['discrete_step'],float(np.max(abs(pred-x[1:][ix]))))
  _,ids,_,on,off=roads('sine',mass);row=mpc_index[mass,int(ids[i]),mode];ss=slice(on,off)
  values=dict(acc_rms=float(np.sqrt(np.mean(acc[ss]**2))),travel_peak_mm=float(np.max(abs(tr[ss]))*1000),min_contact_ratio=float(np.min(fz[ss]/((mass+40)*G))),saturation_pct=float(np.mean(abs(u[ss])>=495)*100))
  errors['reported_metrics']=max(errors['reported_metrics'],max(abs(v-float(row[k])) for k,v in values.items()))
  mpc_full[path.stem]=dict(travel_peak_mm=float(np.max(abs(tr))*1000),min_contact_ratio=float(np.min(fz/((m+40)*G))),max_force_N=float(np.max(abs(u))))
 assert errors['acceleration']<1e-10 and errors['contact']<1e-9 and errors['travel']<1e-12 and errors['discrete_step']<1e-9 and errors['rls']<1e-8 and errors['force_bound']<1e-8 and errors['reported_metrics']<1e-9,errors
 dump(Path(os.environ.get('REVISION3_AUDIT_OUTPUT',str(RESULTS/'trajectory_audit.json'))),dict(status='passed',trajectories=count,mpc_trajectories=len(mpc_full),errors=errors,full_run=full,mpc_full_run=mpc_full))
 print('audit',count,errors,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
