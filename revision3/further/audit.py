"""Independent checks of every newly saved physical trajectory and table metric."""
from environment import *
from analyze import read
from controlled_tests import policy
from final_suite import selected

def main():
    err={k:0. for k in ['acceleration','discrete_step','force_projection','calibration','csv_rms','csv_cost','rls','specialization']};counts={};contact={};travel={}
    for folder,csvfile,kind in [('parked_traces','parked_per_road.csv','parked'),('fair_traces','fair_per_road.csv','fair'),('reference_traces','reference_per_road.csv','reference')]:
        records=read(csvfile);total=0;cm=10.;tm=0.
        for path in sorted((RESULTS/folder).glob('*.npz')):
            with np.load(path) as z:d={k:z[k] for k in z.files}
            mass=float(d['mass']);family=str(d['family']);eq=equilibrium(mass);x,u,r,raw,acc=[d[k] for k in ['x','u','road','raw','acc']];ad,bd,ed=core.discrete(mass)
            expected=(-core.KS*(x[...,0]-x[...,2])-core.CS*(x[...,1]-x[...,3])+u-(mass-300)*9.81)/mass
            xn=np.concatenate((x[:,:,1:],d['final_x'][:,:,None,:]),axis=2);pred=eq+(x-eq)@ad.T+u[...,None]*bd+r[...,None]*ed
            err['acceleration']=max(err['acceleration'],float(abs(expected-acc).max()));err['discrete_step']=max(err['discrete_step'],float(abs(xn-pred).max()));err['force_projection']=max(err['force_projection'],float(abs(u-np.clip(raw,-500,500)).max()))
            assert abs(u).max()<=500 and np.all(x[:,:,0]==x[:,0,None,0])
            cal=300+np.mean(core.KS*(d['calibration_samples'][...,2]-d['calibration_samples'][...,0])+d['calibration_forces'],axis=-1)/9.81
            err['calibration']=max(err['calibration'],float(abs(cal-d['calibration_mass']).max()))
            for i,identity in enumerate(d['road_id']):
                for j,method in enumerate(d['method']):
                    where={'mass':mass,'family':family,'road_id':int(identity),('model' if kind=='fair' else 'method'):str(method)}
                    if kind=='reference':where['condition']=path.stem.rsplit('_'+family,1)[0]
                    found=[row for row in records if all(row[k]==v for k,v in where.items())];assert len(found)==1,where
                    row=found[0];sl=slice(200 if family=='measured' else 0,None);xx=x[i,j,sl];uu=u[i,j,sl];aa=acc[i,j,sl];rr=r[i,j,sl]
                    cost=np.mean(aa*aa+.02*((xx[:,0]-xx[:,2]-eq[0]+eq[2])/.08)**2+.02*(core.KT*(xx[:,2]-eq[2]-rr)/3335.4)**2+.005*(uu/500)**2)
                    err['csv_cost']=max(err['csv_cost'],abs(cost-row['stage_cost']));err['csv_rms']=max(err['csv_rms'],abs(np.sqrt(np.mean(aa*aa))-row['acc_rms']))
                    if method=='continuous':
                        cc=calibrate(d['calibration_samples'][i,j],d['calibration_forces'][i,j],np.full(100,r[i,j,0]));est=Estimator(True);est.theta=300/cc.mass;est.p=max(1e-8,(300/cc.mass**2*cc.mass_standard_error)**2/.05**2)
                        for k in range(len(u[i,j])):
                            err['rls']=max(err['rls'],abs(np.clip(est.mass,200,450)-d['mass_used'][i,j,k]));est.update(x[i,j,k],u[i,j,k],acc[i,j,k]+d['noise'][i,j,k])
            fz=(300+40)*9.81-core.KT*(x[...,2]-r);cm=min(cm,float((fz/((mass+40)*9.81)).min()));tm=max(tm,float(abs(x[...,0]-x[...,2]).max()*1000));total+=u.shape[0]*u.shape[1]
        counts[kind]=total;contact[kind]=cm;travel[kind]=tm;print('checked',kind,total,flush=True)
    p=policy(selected());rng=np.random.default_rng(61000)
    for mass in [200,240,255,285,300,315,345,360,420,450]:
        ref=equilibrium(mass);held=HeldPolicy(p,mass,ref)
        for _ in range(100):
            xx=rng.normal(0,[.02,.1,.01,.1]);r=rng.normal(0,.02,30)
            err['specialization']=max(err['specialization'],abs(held.action(xx+ref,r)[1]-p.action(xx,r,mass)[1]))
    uniform=0
    for path in (RESULTS/'uniform_traces').glob('*.npz'):
        z=np.load(path);mass=330 if path.name.startswith('unseen_mass') else 300;ad,bd,ed=core.discrete(mass);x=z['x'];u=z['u'];road=z['road'][:len(u)]
        pred=x[:-1]@ad.T+u[:-1,None]*bd+road[:-1,None]*ed;err['discrete_step']=max(err['discrete_step'],float(abs(pred-x[1:]).max()));err['force_projection']=max(err['force_projection'],float(abs(u-np.clip(z['raw'],-500,500)).max()));uniform+=1
    counts['unified_NN']=uniform
    assert max(err.values())<1e-8,err
    assert min(contact.values())>0,contact
    old=json.loads((BASE/'results/final/trajectory_audit.json').read_text());assert old['status']=='passed'
    dump(Path(os.environ.get('AUDIT_REPORT_PATH', RESULTS/'audit.json')),dict(status='passed',new_trajectories=counts,total_new=sum(counts.values()),reused_main_trajectories=1020,earlier_audit=old['total_trajectories'],maximum_errors=err,min_contact=contact,max_travel_mm=travel,policy_sha256=sha(selected())))
    print('audit passed',counts,err,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
