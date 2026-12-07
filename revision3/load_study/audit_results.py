"""Independent saved-sample checks; no experiments or manuscript edits."""
from study_env import *
from load_adaptation import G,HEIGHT
from physics import equilibrium,output


def main():
    errors={k:0. for k in ['acceleration','discrete_step','calibration','initial_state','force_projection','force_bound','rls','csv_metrics']};counts={};contacts={};travel={}
    for folder in ['parked_traces','loss_traces','robustness_traces']:
        total=0;min_contact=10.;max_travel=0.
        for path in sorted((RESULTS/folder).glob('*.npz')):
            with np.load(path) as z:d={k:z[k] for k in z.files}
            nr,nm,n=d['u'].shape;m=float(d['mass']);ks=float(d.get('ks',core.KS));preload=float(d.get('preload_error',0.))
            x=d['x'];u=d['u'];r=d['road'];ad,bd,ed=core.discrete(m,ks)
            eq=equilibrium(m);eq[0]=eq[2]+(preload-(m-300)*G)/ks
            acc=(-ks*(x[...,0]-x[...,2])-core.CS*(x[...,1]-x[...,3])+u+preload-(m-300)*G)/m
            xn=np.concatenate((x[:,:,1:],d['final_x'][:,:,None,:]),axis=2)
            predicted=eq+(x-eq)@ad.T+u[...,None]*bd+r[...,None]*ed
            values=dict(acceleration=np.max(abs(acc-d['acc'])),discrete_step=np.max(abs(predicted-xn)),initial_state=np.max(abs(x[:,:,0]-d['initial'])),force_projection=np.max(abs(u-np.clip(d['raw'],-500,500))),force_bound=max(0.,float(np.max(abs(u))-500)))
            # Every controller receives the same physical initial position.
            assert np.all(x[:,:,0]==x[:,0,None,0])
            cs=d['calibration_samples'];cf=d['calibration_forces'];estimated=300+np.mean(core.KS*(cs[...,2]-cs[...,0])+cf,axis=-1)/G
            values['calibration']=np.max(abs(estimated-d['calibration_mass']))
            for k,v in values.items():errors[k]=max(errors[k],float(v))
            force_bias=float(d.get('force_sensor_bias',0.))
            for j,method in enumerate(d['method']):
                if method!='continuous':continue
                # Scalar RLS implementation independently replays each road.
                for i in range(nr):
                    est=Estimator(True);est.theta=300/float(d['calibration_mass'][i,j]);se=float(d['calibration_se'][i,j]);mm=est.mass
                    est.p=max(1e-8,(300/mm**2*se)**2/.05**2)
                    for k in range(n):
                        errors['rls']=max(errors['rls'],abs(np.clip(est.mass,200,450)-d['mass_used'][i,j,k]))
                        est.update(x[i,j,k]+d['state_bias'][i,j],u[i,j,k]+force_bias,acc[i,j,k]+d['noise'][i,j,k])
            fz=(300+40)*G-core.KT*(x[...,2]-r);min_contact=min(min_contact,float(np.min(fz/((m+40)*G))));max_travel=max(max_travel,float(np.max(abs(x[...,0]-x[...,2]))*1000));total+=nr*nm
            print('audited',folder,path.name,flush=True)
        counts[folder]=total;contacts[folder]=min_contact;travel[folder]=max_travel
    total=0;min_contact=10.;max_travel=0.
    for path in sorted((RESULTS/'dynamic/traces').glob('*.npz')):
        with np.load(path) as z:d={k:z[k] for k in z.files}
        phy='_payload_' in path.name;x=d['x'];u=d['u'];m=d['true_mass'];r=d['road'][:,:u.shape[1]]
        acc,tr,fz=output(x,u,r,m,phy);errors['acceleration']=max(errors['acceleration'],float(np.max(abs(acc-d['acc']))))
        errors['force_projection']=max(errors['force_projection'],float(np.max(abs(u-np.clip(d['raw'],-500,500)))))
        xn=np.concatenate((x[:,1:],d['final_x'][:,None,:]),axis=1)
        for mm in np.unique(m):
            ix=m==mm;ad,bd,ed=core.discrete(mm);eq=equilibrium(mm) if phy else np.zeros(4)
            pred=eq+(x[ix]-eq)@ad.T+u[ix,None]*bd+r[ix,None]*ed
            errors['discrete_step']=max(errors['discrete_step'],float(np.max(abs(pred-xn[ix]))))
        min_contact=min(min_contact,float(np.min(fz/(((m if phy else 300)+40)*G))));max_travel=max(max_travel,float(np.max(abs(tr))*1000));total+=len(u)
    counts['dynamic']=total;contacts['dynamic']=min_contact;travel['dynamic']=max_travel
    # Recompute every main-table RMS and stage cost from saved trajectories.
    records=list(csv.DictReader((RESULTS/'parked_per_road.csv').open()))
    for path in (RESULTS/'parked_traces').glob('*.npz'):
        with np.load(path) as z:d={k:z[k] for k in z.files}
        m=float(d['mass']);family=str(d['family']);start=200 if family=='measured' else 0
        for row in records:
            if int(row['mass'])!=m or row['family']!=family:continue
            i=int(np.flatnonzero(d['road_id']==int(row['road_id']))[0]);j=int(np.flatnonzero(d['method']==row['method'])[0]);x=d['x'][i,j,start:];u=d['u'][i,j,start:];a=d['acc'][i,j,start:];r=d['road'][i,j,start:];eq=equilibrium(m)
            cost=np.mean(a*a+.02*((x[:,0]-x[:,2]-eq[0]+eq[2])/.08)**2+.02*(core.KT*(x[:,2]-eq[2]-r)/3335.4)**2+.005*(u/500)**2)
            errors['csv_metrics']=max(errors['csv_metrics'],abs(cost-float(row['stage_cost'])),abs(np.sqrt(np.mean(a*a))-float(row['acc_rms'])))
    assert max(errors.values())<1e-8,errors
    assert min(contacts.values())>0,contacts
    dump(Path(os.environ.get('AUDIT_REPORT_PATH', RESULTS/'trajectory_audit.json')),dict(status='passed',trajectories=counts,total_trajectories=sum(counts.values()),errors=errors,min_contact=contacts,max_physical_travel_mm=travel))
    print('audit complete',counts,errors,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
