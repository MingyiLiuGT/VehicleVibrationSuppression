"""Independent final-check reconstruction, including delayed measurements."""
from study import *
from predictor_final import DEST,FINAL_CASES,force_jacobian,local_matrix
from driving_observer import DrivingObserver
from controller import Controller
from predictor_sensitivity import discrete,measure

def main():
    pol=EquilibriumPolicy(OUT/'nominal1.npz');errors={k:0. for k in ['dynamics','acceleration','neural','predictor','velocity','road','metrics','public']}
    counts={};minimum=1.;maximum=0.;public_samples=0
    def check(k,a,tol=1e-8):
        errors[k]=max(errors[k],float(np.max(abs(a))));assert errors[k]<tol,(k,errors[k])
    for label in ['confirmation','fresh']:
        records=list(csv.DictReader((DEST/(label+'.csv')).open()));count=0
        protocol=json.loads((DEST/(label+'_protocol.json')).read_text());configs=dict(protocol['cases'])
        assert protocol['selection_sha256']==sha(DEST/'selection.json')
        for path in sorted((DEST/(label+'_traces')).glob('*.npz')):
            with np.load(path) as source:z={k:source[k] for k in source.files}
            mass=float(z['mass']);ks,cs,kt=[float(z[k]) for k in ['ks','cs','kt']];used=float(z['mass_used']);a,b,e=discrete(mass,ks,cs,kt)
            family=path.stem.split('_')[0];case=path.stem.split('_',2)[2];kw=configs[case];n=z['u'].shape[-1];start=200 if family=='measured' else 0
            eq=np.array([-(mass-300)*9.81*(1/ks+1/kt),0,-(mass-300)*9.81/kt,0.])
            for i,identity in enumerate(z['road_id']):
                rng=np.random.default_rng(int(identity)+9100000);nv=rng.normal(0,kw.get('velocity_sd',.001),(n,2));nr=rng.normal(0,kw.get('road_sd',0.),(n,30));fixed=rng.normal(0,kw.get('road_sd',0.),len(z['road_full'][i]))
                windows=np.lib.stride_tricks.sliding_window_view(z['road_full'][i],30)[:n].copy();mode=kw.get('noise_mode','current');frame=windows.copy()
                if mode=='current':frame[:,0]+=nr[:,0]
                elif mode=='frame':frame+=nr
                else:frame+=np.lib.stride_tricks.sliding_window_view(fixed,30)[:n]
                if kw.get('average'):
                    total=frame.copy();weights=np.ones_like(total)
                    for age in [1,2]:total[age:,:-age]+=frame[:-age,age:];weights[age:,:-age]+=1
                    frame=total/weights
                current=frame[:,0];preview=windows if mode=='current' else frame
                for j,method in enumerate(z['method']):
                    x=z['x'][i,j];u=z['u'][i,j];h=z['controller_state'][i,j];v=z['velocity'][i,j];wheel=.2 if str(method).startswith('old') else .1
                    predicted=eq+(x-eq)@a.T+u[:,None]*b+z['road'][i,:,None]*e
                    check('dynamics',predicted[:-1]-x[1:]);check('dynamics',predicted[-1]-z['final_x'][i,j])
                    acc=(-ks*(x[:,0]-x[:,2])-cs*(x[:,1]-x[:,3])+u-(mass-300)*9.81)/mass
                    check('acceleration',acc-z['acc'][i,j]);check('road',current-z['road_input'][i,j]);check('road',preview-z['preview'][i,j])
                    delay=kw.get('delay',0);expected_v=x[np.maximum(0,np.arange(n)-delay)][:,[1,3]]+nv
                    check('velocity',expected_v-v)
                    ob=DrivingObserver(used,z['initial'][i,j]-z['reference'][i,j],wheel)
                    predicted=h@ob.a.T+u[:,None]*ob.b+current[:,None]*ob.e
                    if kw.get('compensate'):
                        assert delay==1
                        lag=np.linalg.solve(ob.a,(h[1:]-u[:-1,None]*ob.b-current[:-1,None]*ob.e).T).T
                        predicted[1:]+=(v[1:]-lag@ob.C.T)@(ob.a@ob.l).T
                    else:predicted+=(v-h@ob.C.T)@ob.l.T
                    check('predictor',h[0]-ob.x);check('predictor',predicted[:-1]-h[1:])
                    if str(method).endswith('NN'):
                        raw=pol.predict(np.c_[h,preview,np.full(n,used)])
                        check('neural',raw-z['raw'][i,j]);check('neural',u-np.clip(raw,-500,500))
                    assert max(abs(u))<=500+1e-9
                    row=next(r for r in records if r['family']==family and float(r['mass'])==mass and int(r['road_id'])==int(identity) and r['condition']==case and r['method']==method)
                    tr=dict(x=x,u=u,road=z['road'][i],acc=acc,eq=eq,mass=mass,kt=kt,controller_state=h)
                    metrics=measure(tr,start)
                    for k,value in metrics.items():check('metrics',value-float(row[k]))
                    minimum=min(minimum,metrics['contact_min']);maximum=max(maximum,metrics['applied_peak_N']);count+=1
                    if label=='confirmation' and i==0 and method=='new_NN' and mass==255 and family in ['measured','flat'] and case in ['velocity_aligned','combined_sensing','road_frame_average']:
                        c=Controller();c.prepare(used,z['initial'][i,j],z['reference'][i,j],velocity_delay_samples=delay if kw.get('compensate') else 0)
                        for k in range(n):
                            check('public',c.observer.x-h[k]);cu,cr=c.held_action(v[k],preview[k],current[k]);check('public',cu-u[k]);check('public',cr-z['raw'][i,j,k]);public_samples+=1
        counts[label]=count
    # Full long unforced trajectories retain saturation and NN nonlinearities.
    long_rows=list(csv.DictReader((DEST/'long_transient.csv').open()))
    for row in long_rows:
        mass=float(row['mass']);wheel=float(row['wheel_scale']);kind=row['kind'];case=row['case'];z=np.load(DEST/f'long_traces/{case}_{int(mass)}_{wheel}_{kind}.npz')
        a,b,e=discrete(mass,float(z['ks']),float(z['cs']),float(z['kt']));x=z['x'];u=z['u'];eq=z['eq'];h=z['controller_state']
        pred=eq+(x-eq)@a.T+u[:,None]*b
        check('dynamics',pred[:-1]-x[1:]);check('dynamics',pred[-1]-z['final_x'])
        ob=DrivingObserver(float(z['mass_used']),h[0],wheel);pred=h@ob.a.T+u[:,None]*ob.b+(x[:,[1,3]]-h@ob.C.T)@ob.l.T
        check('predictor',pred[:-1]-h[1:])
        if kind=='NN':check('neural',pol.predict(np.c_[h,np.zeros((len(u),30)),np.full(len(u),float(z['mass_used']))])-z['raw'])
        if case=='combined' and kind=='NN':
            check('metrics',float(row['early_modal_growth'])-float(row['radius']),1e-7)
            if wheel==.1:assert float(row['late_acc_rms'])<2e-9
    counts['long']=len(long_rows)
    aligned_rows=list(csv.DictReader((DEST/'alignment/per_road.csv').open()));counts['alignment']=0
    for path in sorted((DEST/'alignment').glob('*.npz')):
        identity,case,kind=path.stem.split('_')
        with np.load(path) as source:z={k:source[k] for k in source.files}
        x,u,h=z['x'],z['u'],z['controller_state'];a,b,e=discrete(300,core.KS,core.CS,core.KT)
        pred=x@a.T+u[:,None]*b+z['road'][:,None]*e
        check('dynamics',pred[:-1]-x[1:]);check('dynamics',pred[-1]-z['final_x'])
        acc=(-core.KS*(x[:,0]-x[:,2])-core.CS*(x[:,1]-x[:,3])+u)/300
        check('acceleration',acc-z['acc'])
        ob=DrivingObserver(300,z['initial']-z['reference'])
        pred=h@ob.a.T+u[:,None]*ob.b+z['road_input'][:,None]*ob.e+(z['velocity']-h@ob.C.T)@ob.l.T
        check('predictor',h[0]-ob.x);check('predictor',pred[:-1]-h[1:])
        if kind=='NN':check('neural',pol.predict(np.c_[h,z['preview'],np.full(len(u),300)])-z['raw'])
        check('neural',u-np.clip(z['raw'],-500,500))
        row=next(r for r in aligned_rows if int(r['road_id'])==int(identity) and r['case']==case and r['method']==kind)
        for k,value in measure(z).items():check('metrics',value-float(row[k]))
        if kind=='NN' and case=='aligned':
            c=Controller();c.prepare(300,z['initial'],z['reference'])
            for k in range(len(u)):
                received=z['road_full'][np.clip(k+np.arange(30)-2,0,len(z['road_full'])-1)]
                cu,cr=c.held_action(z['velocity'][k],received,preview_offset_s=-.02)
                check('public',cu-u[k]);check('public',cr-z['raw'][k]);public_samples+=1
        counts['alignment']+=1
    assert counts==dict(confirmation=4320,fresh=480,long=16,alignment=48),counts
    # Independent frame averaging cannot remove an error fixed to road location.
    dev=list(csv.DictReader((DEST/'input_development.csv').open()));fixed_error=0.
    for r in dev:
        if r['average']=='True' and r['noise_mode']=='profile':
            old=next(x for x in dev if all(x[k]==r[k] for k in ['family','road_id','mass','wheel_scale','noise_mode']) and x['average']=='False')
            fixed_error=max(fixed_error,abs(float(r['acc_rms'])-float(old['acc_rms'])))
    assert fixed_error<1e-10
    dump(DEST/'audit.json',dict(status='passed',trajectories=counts,maximum_errors=errors,minimum_contact=minimum,max_force=maximum,
        public_replay_samples=public_samples,fixed_profile_averaging_difference=fixed_error,policy_sha256=sha(OUT/'nominal1.npz'),
        local_scope='Joint plant/predictor equilibrium linearization, checked against exact NN Jacobians and 60-s nonlinear zero-input trajectories. Parameter vertices and sampled masses are finite checks, not a continuous global certificate.'))
    print('Final-check independent audit passed',counts,errors,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
