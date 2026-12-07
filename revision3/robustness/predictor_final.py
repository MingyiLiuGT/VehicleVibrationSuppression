"""Final predictor check: matched gain, delayed innovation and repeated road samples.

No neural weights or MPC costs are changed. Candidate selection uses new synthetic
development roads; existing and fresh confirmation roads are evaluated afterwards.
"""
from study import *
from reference_observer import VelocityObserver
from predictor_sensitivity import discrete, measure
from scipy.linalg import solve_discrete_are
from wheelhop_coverage import profile
from physics import matrices
from collections import deque
from itertools import product
import argparse

DEST=OUT/'final_check';DEST.mkdir(exist_ok=True)
POLICY=OUT/'nominal1.npz'

from driving_observer import DrivingObserver

class CheckedObserver(DrivingObserver):
    """Keep the preceding 0.2 design as the explicit experimental comparator."""
    def __init__(self,mass,initial,wheel_scale=.2,delay=0):
        super().__init__(mass,initial,wheel_scale,delay)

class RepeatAverage:
    """Average repeated observations of the same road location, without time lag.

    Frames have already been timestamp-aligned. Only points actually present in
    each received frame contribute; the unobserved horizon tail is not repeated.
    """
    def __init__(self):self.frames=deque(maxlen=2)
    def apply(self,frame):
        value=np.asarray(frame,dtype=float).copy();count=np.ones(len(value))
        for age,old in enumerate(reversed(self.frames),1):
            value[:-age]+=old[age:];count[:-age]+=1
        self.frames.append(np.asarray(frame).copy())
        return value/count

def run(road,n,mass,identity,wheel=.2,kind='NN',velocity_sd=.001,road_sd=0.,
        delay=0,compensate=False,average=False,noise_mode='current',ks=1.,cs=1.,kt=1.,
        mass_error=0.,error_mm=0.,initial_perturb=None):
    used=float(np.clip(mass+mass_error,200,450));ks*=core.KS;cs*=core.CS;kt*=core.KT
    eq=np.array([-(mass-300)*9.81*(1/ks+1/kt),0,-(mass-300)*9.81/kt,0.])
    ref=eq.copy();ref[0]+=error_mm/1000
    x=eq+road[0]*HEIGHT
    if initial_perturb is not None:x+=initial_perturb
    initial=x.copy()
    ob=CheckedObserver(used,x-ref,wheel,delay if compensate else 0)
    pol=HeldPolicy(EquilibriumPolicy(POLICY),used,np.zeros(4));qp=AdaptiveMPC(used) if kind=='MPC' else None
    rng=np.random.default_rng(identity+9100000)
    nv=rng.normal(0,velocity_sd,(n,2));nr=rng.normal(0,road_sd,(n,30));fixed=rng.normal(0,road_sd,len(road))
    history=[];avg=RepeatAverage();a,b,e=discrete(mass,ks,cs,kt)
    h={key:[] for key in ['x','u','raw','acc','controller_state','velocity','road_input','preview']}
    for k in range(n):
        history.append(x[[1,3]].copy());v=history[max(0,k-delay)]+nv[k]
        frame=road[k:k+30].copy()
        if noise_mode=='current':frame[0]+=nr[k,0]
        elif noise_mode=='frame':frame+=nr[k]
        elif noise_mode=='profile':frame+=fixed[k:k+30]
        else:raise ValueError(noise_mode)
        preview=avg.apply(frame) if average else frame
        # Current-only noise is an independent channel, as in the earlier test.
        # Frame/profile noise affects both predictor and policy preview inputs.
        current=preview[0]
        if noise_mode=='current':preview=road[k:k+30].copy()
        state=ob.x.copy()
        if qp:u=raw=qp.solve(state,preview)
        else:u,raw=pol.action(state,preview)
        acc=(-ks*(x[0]-x[2])-cs*(x[1]-x[3])+u-(mass-300)*9.81)/mass
        for key,value in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('controller_state',state),('velocity',v),('road_input',current),('preview',preview)]:h[key].append(value)
        ob.update(u,current,v);x=eq+a@(x-eq)+b*u+e*road[k]
    tr={k:np.asarray(v) for k,v in h.items()}
    tr.update(road=road[:n],road_full=road,final_x=x,reference=ref,initial=initial,
        eq=eq,ks=ks,cs=cs,kt=kt,mass=mass,mass_used=used,velocity_noise=nv)
    return tr

def force_jacobian(mass,kind):
    if kind=='MPC':
        h,fx,_=matrices(mass);return -500*np.linalg.solve(h,fx)[0]
    p=EquilibriumPolicy(POLICY);z=-p.mean/p.scale;h0=z@p.w[0]+p.b[0];h1=np.maximum(h0,0)@p.w[1]+p.b[1]
    jac=((p.w[0]/p.scale[:,None]*(h0>0))@p.w[1]*(h1>0))@p.w[2]*500
    return np.array([np.interp(mass,GRID,jac[j]) for j in range(4)])

def local_matrix(mass,wheel,kind,ks,cs,kt,dm,delay=0,compensate=False):
    used=mass+dm;ob=CheckedObserver(used,np.zeros(4),wheel);a,b,_=discrete(mass,ks*core.KS,cs*core.CS,kt*core.KT)
    f=force_jacobian(used,kind);aa,bb,L,C=ob.a,ob.b,ob.l,ob.C
    if delay==0:return np.block([[a,np.outer(b,f)],[L@C,aa+np.outer(bb,f)-L@C]])
    assert delay==1
    if not compensate:
        return np.block([[a,np.outer(b,f),np.zeros((4,4))],[np.zeros((4,4)),aa+np.outer(bb,f)-L@C,L@C],[np.eye(4),np.zeros((4,8))]])
    # z=[plant x_k, lag prior xhat_{k-1}, plant x_{k-1}, applied u_{k-1}].
    M=np.zeros((13,13));M[:4,:4]=a;M[:4,4:8]=np.outer(b,f)@aa;M[:4,12]=b*(f@bb)
    M[4:8,4:8]=aa-L@C;M[4:8,8:12]=L@C;M[4:8,12]=bb
    M[8:12,:4]=np.eye(4);M[12,4:8]=f@aa;M[12,12]=f@bb
    return M

def local():
    rows=[]
    for wheel in [.2,.1,.05]:
        for mass in [200,240,255,300,345,360,420,450]:
            for kind in ['NN','MPC']:
                for ks,cs,kt,dm in [(1,1,1,0),*product([.9,1.1],[.8,1.2],[.9,1.1],[-2,2])]:
                    # Policy clips only beyond training endpoints, so retain its
                    # exact clipping in the NN local comparison.
                    used=float(np.clip(mass+dm,200,450));dm=used-mass
                    for delay,comp in [(0,False),(1,False),(1,True)]:
                        M=local_matrix(mass,wheel,kind,ks,cs,kt,dm,delay,comp);ev=np.linalg.eigvals(M);i=np.argmax(abs(ev))
                        rows.append(dict(wheel_scale=wheel,mass=mass,kind=kind,ks=ks,cs=cs,kt=kt,dm=dm,delay=delay,compensate=comp,
                            radius=float(abs(ev[i])),frequency_hz=float(abs(np.angle(ev[i]))/(2*np.pi*.01))))
        print('local',wheel,flush=True)
    csvwrite(DEST/'local.csv',rows)
    for w in [.2,.1,.05]:
        for de,co in [(0,False),(1,False),(1,True)]:
            a=[r for r in rows if r['wheel_scale']==w and r['delay']==de and r['compensate']==co]
            print(w,de,co,'maximum rho',max(r['radius'] for r in a),flush=True)

DEV_CASES=[('nominal',dict(velocity_sd=0.)),('noise',{}),('reference',dict(error_mm=.2)),
    ('road01',dict(road_sd=.0001)),('road05',dict(road_sd=.0005)),('velocity5',dict(velocity_sd=.005)),
    ('delay',dict(delay=1)),('correct_delay',dict(delay=1,compensate=True)),
    ('corner',dict(ks=.9,cs=.8,kt=.9,mass_error=2))]

def development():
    dump(DEST/'protocol.json',dict(policy_sha256=sha(POLICY),gain_candidates=[.2,.1,.05],
        fixed_body_scale=.002,velocity_design_sd=.001,development_ids=[910000+j*10+i for j in range(5) for i in range(2)],
        selection='Use the local vertex grid and fresh synthetic development only. Preserve noiseless responses; evaluate sensor-noise and reference-error tradeoffs before any confirmation.',
        road_noise='Current-channel noise for direct comparison; both independent-frame and fixed-profile noise are additionally tested before adopting repeated-sample averaging.',
        held_policy='Unchanged nominal1 model; no retraining or test-selected policy.'))
    rows=[]
    if (DEST/'development.csv').exists():
        for row in csv.DictReader((DEST/'development.csv').open()):
            rows.append({k:(v if k in ['family','condition'] else float(v)) for k,v in row.items()})
    completed={(r['road_id'],r['mass'],r['wheel_scale'],r['condition']) for r in rows}
    for j,family in enumerate(['multisine','bump','wideband','low','flat']):
        n=800 if family!='flat' else 2400
        for i in range(2):
            identity=910000+j*10+i
            r=profile(identity)[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,identity,n*.01,amplitude=.0001 if family=='low' else None)[1]
            for mass in [255,345]:
                for wheel in [.2,.1,.05]:
                    for label,kw in DEV_CASES:
                        if (identity,mass,wheel,label) in completed:continue
                        tr=run(r,n,mass,identity,wheel,**kw)
                        rows.append(dict(family=family,road_id=identity,mass=mass,wheel_scale=wheel,condition=label,**measure(tr)))
        csvwrite(DEST/'development.csv',rows);print('development',family,flush=True)
    summary=[]
    for family in ['multisine','bump','wideband','low','flat']:
        for label,_ in DEV_CASES:
            for wheel in [.2,.1,.05]:
                a=[r for r in rows if r['family']==family and r['condition']==label and r['wheel_scale']==wheel]
                summary.append(dict(family=family,condition=label,wheel_scale=wheel,
                    **{k:float(np.mean([r[k] for r in a])) for k in ['acc_rms','stage_cost','force_rms','state_error_mm']},
                    contact_min=min(r['contact_min'] for r in a)))
    dump(DEST/'development_summary.json',summary)

def input_development():
    rows=[]
    for j,family in enumerate(['multisine','bump','wideband','low','flat']):
        n=800 if family!='flat' else 2400
        for i in range(2):
            identity=910000+j*10+i
            r=profile(identity)[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,identity,n*.01,amplitude=.0001 if family=='low' else None)[1]
            for mass in [255,345]:
                for mode in ['current','frame','profile']:
                    for wheel,average in [(.2,False),(.1,False),(.1,True)]:
                        tr=run(r,n,mass,identity,wheel,road_sd=.0005,noise_mode=mode,average=average)
                        rows.append(dict(family=family,road_id=identity,mass=mass,noise_mode=mode,wheel_scale=wheel,average=average,**measure(tr)))
        csvwrite(DEST/'input_development.csv',rows);print('input development',family,flush=True)

def selection_replay():
    """Reconstruct the frozen gain choice without using confirmation results."""
    local_rows=list(csv.DictReader((DEST/'local.csv').open()))
    dev=json.loads((DEST/'development_summary.json').read_text())
    frozen=json.loads((DEST/'selection.json').read_text());candidates=[]
    for wheel in [.2,.1,.05]:
        grid=[float(r['radius']) for r in local_rows if float(r['wheel_scale'])==wheel
              and (int(r['delay'])==0 or r['compensate']=='True')]
        ratios=[];nominal=[]
        for r in dev:
            if r['wheel_scale']!=wheel or r['condition'] not in ['noise','reference','nominal']:continue
            b=next(x for x in dev if x['wheel_scale']==.2 and x['family']==r['family'] and x['condition']==r['condition'])
            if r['condition']=='nominal':
                if b['stage_cost']>1e-20:nominal.append(abs(r['stage_cost']/b['stage_cost']-1))
                else:assert abs(r['stage_cost']-b['stage_cost'])<1e-20
            else:ratios.append(r['stage_cost']/b['stage_cost'])
        rho=max(grid);ratio=max(ratios);error=max(nominal)
        candidates.append(dict(wheel_scale=wheel,local_radius_max=rho,
            noisy_reference_cost_ratio_max=ratio,nominal_cost_ratio_error=error,
            eligible=rho<1 and ratio<=1.01 and error<1e-10))
    selected=next(r for r in candidates if r['eligible'])
    assert selected['wheel_scale']==frozen['wheel_scale']
    assert abs(selected['local_radius_max']-frozen['local_max_radius'])<1e-10
    assert abs(selected['noisy_reference_cost_ratio_max']-frozen['development_max_noisy_family_cost_ratio'])<1e-10
    dump(DEST/'selection_replay.json',dict(status='passed',selected=selected['wheel_scale'],candidates=candidates))
    print('Frozen selection reproduced from development only:',selected['wheel_scale'],flush=True)

FINAL_CASES=[('velocity_noise',{}),('road_current',dict(road_sd=.0005)),
    ('road_frame',dict(road_sd=.0005,noise_mode='frame')),
    ('road_frame_average',dict(road_sd=.0005,noise_mode='frame',average=True)),
    ('road_profile',dict(road_sd=.0005,noise_mode='profile')),
    ('velocity_delay',dict(delay=1)),('velocity_aligned',dict(delay=1,compensate=True)),
    ('combined',dict(ks=.9,cs=.8,kt=.9,mass_error=2)),
    ('combined_sensing',dict(ks=.9,cs=.8,kt=.9,mass_error=2,road_sd=.0001,noise_mode='frame',average=True,delay=1,compensate=True))]

def confirmation(fresh=False):
    from parked_experiments import roads
    label='fresh' if fresh else 'confirmation';folder=DEST/(label+'_traces');folder.mkdir(exist_ok=True)
    conditions=FINAL_CASES if not fresh else [FINAL_CASES[j] for j in [0,3,6,7,8]]
    methods=[('old_NN',.2,'NN'),('new_NN',.1,'NN'),('old_MPC',.2,'MPC'),('new_MPC',.1,'MPC')]
    if fresh:methods=[v for v in methods if v[0].startswith('new')]
    families=['multisine','bump','measured','low','flat'] if not fresh else ['sine','multisine','bump','wideband','low','flat']
    protocol=dict(policy_sha256=sha(POLICY),selection_sha256=sha(DEST/'selection.json'),cases=conditions,methods=methods,
        masses=[255,345],families=families,scope='All original roads retained.' if not fresh else 'Four new independently generated synthetic roads per family, IDs 920000+10*family_index+0..3. Frozen after development selection, without retraining.',
        sensor_noise='Same independent measurement realizations for every controller/gain arm. Frame errors affect all 30 received elevations; profile errors are fixed to road location and therefore persist across repeated frames.',
        averaging='Optional arithmetic mean of up to three already received observations at each same road coordinate. No future truth or fitted delay is supplied.',velocity_delay='One sample, known from acquisition timestamps. Compensation uses a delayed innovation and exact propagation of applied inputs.')
    path=DEST/(label+'_protocol.json')
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:dump(path,protocol)
    rows=[]
    for fi,family in enumerate(families):
        if fresh:
            ids=np.arange(920000+fi*10,920004+fi*10);n=2400 if family in ['flat','low'] else 800
            rr=np.array([profile(int(i))[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,int(i),n*.01,amplitude=.0001 if family=='low' else None)[1] for i in ids])
        else:rr,ids,n=roads(family)
        for mass in [255,345]:
            for name,kw in conditions:
                target=folder/f'{family}_{mass}_{name}.npz';stored=[]
                if target.exists():
                    with np.load(target) as z:
                        for i,identity in enumerate(ids):
                            for j,(method,wheel,kind) in enumerate(methods):
                                tr={k:z[k][i,j] for k in ['x','u','acc','controller_state','eq']};tr.update(road=rr[i,:n],mass=mass,kt=float(z['kt']))
                                rows.append(dict(family=family,mass=mass,road_id=int(identity),condition=name,method=method,**measure(tr,200 if family=='measured' else 0)))
                    continue
                for road,identity in zip(rr,ids):
                    part=[]
                    for method,wheel,kind in methods:
                        tr=run(road,n,mass,int(identity),wheel,kind=kind,**kw);part.append(tr)
                        rows.append(dict(family=family,mass=mass,road_id=int(identity),condition=name,method=method,**measure(tr,200 if family=='measured' else 0)))
                    stored.append(part)
                keys=['x','u','raw','acc','controller_state','velocity','road_input','preview','final_x','reference','initial','eq']
                np.savez_compressed(target,**{k:np.stack([[tr[k] for tr in part] for part in stored]) for k in keys},
                    road=rr[:,:n],road_full=rr,road_id=ids,method=np.array([v[0] for v in methods]),mass=mass,
                    mass_used=stored[0][0]['mass_used'],ks=stored[0][0]['ks'],cs=stored[0][0]['cs'],kt=stored[0][0]['kt'])
            csvwrite(DEST/(label+'.csv'),rows);print(label,family,mass,flush=True)
    summary=[]
    for family in families:
        for name,kw in conditions:
            for method,_,_ in methods:
                a=[r for r in rows if r['family']==family and r['condition']==name and r['method']==method]
                summary.append(dict(family=family,condition=name,method=method,n=len(a),
                    **{k:float(np.mean([r[k] for r in a])) for k in ['acc_rms','stage_cost','force_rms','state_error_mm']},
                    contact_min=min(r['contact_min'] for r in a),travel_peak_mm=max(r['travel_peak_mm'] for r in a)))
    dump(DEST/(label+'_summary.json'),summary)

def long_transient():
    rows=[];folder=DEST/'long_traces';folder.mkdir(exist_ok=True)
    for mass in [255,345]:
        for wheel in [.2,.1]:
            for kind in ['NN','MPC']:
                for case,kw in [('nominal',{}),('combined',dict(ks=.9,cs=.8,kt=.9,mass_error=2))]:
                    n=6000;tr=run(np.zeros(n+30),n,mass,930000,wheel,kind=kind,velocity_sd=0.,initial_perturb=np.array([0.,0.,1e-8,0.]),**kw)
                    M=local_matrix(mass,wheel,kind,kw.get('ks',1),kw.get('cs',1),kw.get('kt',1),kw.get('mass_error',0))
                    ev,V=np.linalg.eig(M);left=np.linalg.inv(V);j=int(np.argmax(abs(ev)))
                    z=np.c_[tr['x']-tr['eq'],tr['controller_state']];modal=abs(z@left[j])
                    # Verify the actual closed-loop local Jacobian independently.
                    used=tr['mass_used'];ob=CheckedObserver(used,np.zeros(4),wheel);A,B,_=discrete(mass,tr['ks'],tr['cs'],tr['kt'])
                    held=HeldPolicy(EquilibriumPolicy(POLICY),used,np.zeros(4));K=force_jacobian(used,kind)
                    def step(z):
                        xp,xh=z[:4],z[4:];u=held.action(xh,np.zeros(30))[0] if kind=='NN' else K@xh
                        return np.r_[A@xp+B*u,ob.a@xh+ob.b*u+ob.l@(ob.C@xp-ob.C@xh)]
                    eps=1e-9;J=np.column_stack([(step(eps*v)-step(-eps*v))/(2*eps) for v in np.eye(8)])
                    error=float(np.max(abs(J-M)));assert error<1e-4,error
                    np.savez_compressed(folder/f'{case}_{mass}_{wheel}_{kind}.npz',**tr,local_eigenvalues=ev,modal_amplitude=modal,linear_modal_prediction=modal[0]*abs(ev[j])**np.arange(n))
                    row=dict(case=case,mass=mass,wheel_scale=wheel,kind=kind,radius=float(max(abs(ev))),jacobian_error=error,
                        early_modal_growth=float((modal[800]/modal[200])**(1/600)),
                        late_acc_rms=float(np.sqrt(np.mean(tr['acc'][-2000:]**2))),late_force_rms=float(np.sqrt(np.mean(tr['u'][-2000:]**2))),**measure(tr))
                    rows.append(row)
    csvwrite(DEST/'long_transient.csv',rows);print('Long unforced transients and local Jacobians checked',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--local',action='store_true');ap.add_argument('--development',action='store_true');ap.add_argument('--input-development',action='store_true');ap.add_argument('--select',action='store_true');ap.add_argument('--confirm',action='store_true');ap.add_argument('--fresh',action='store_true');ap.add_argument('--long',action='store_true');args=ap.parse_args()
    with threadpool_limits(limits=1):
        if args.local:local()
        if args.development:development()
        if args.input_development:input_development()
        if args.select:selection_replay()
        if args.confirm:confirmation()
        if args.fresh:confirmation(True)
        if args.long:long_transient()
