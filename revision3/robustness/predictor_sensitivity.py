"""Current-state correction and input-error sensitivity, with fixed development/test sets."""
from study import *
from reference_observer import VelocityObserver
from scipy.linalg import solve_discrete_are,expm
from wheelhop_coverage import profile
from parked_experiments import roads
from load_adaptation import stage_cost
from preview_alignment import align_preview,PreviewBuffer
import argparse

DEST=OUT/'final_round'/'predictor';DEST.mkdir(parents=True,exist_ok=True)
POLICY=OUT/'nominal1.npz'

class CurrentObserver:
    """Same four states/sensors, measurement correction before control.

    Road uncertainty is propagated through its actual discrete input column,
    preserving its position/velocity covariance instead of adding a new state.
    """
    C=np.eye(4)[[1,3]]
    def __init__(self,mass,initial,road_sd=.0005):
        self.a,self.b,self.e=core.discrete(mass)
        g=np.array([[.5*.01**2,0],[.01,0],[0,.5*.01**2],[0,.01]])
        q=g@np.diag([.002**2,.2**2])@g.T+road_sd**2*np.outer(self.e,self.e)
        r=np.eye(2)*.001**2
        p=solve_discrete_are(self.a.T,self.C.T,q,r)
        self.gain=p@self.C.T@np.linalg.inv(self.C@p@self.C.T+r)
        self.x=np.asarray(initial).copy()
    def correct(self,velocity):
        self.x+=self.gain@(velocity-self.C@self.x)
        return self.x
    def predict(self,u,road):self.x=self.a@self.x+self.b*u+self.e*road

METHODS={'prior':None,'current0':0.,'current05':.0005,'current2':.002}
PARTIAL={'partial10':.1,'partial15':.15}
CONDITIONS=[('exact',{}),('reference',dict(error_mm=.2)),
    ('road_plus',dict(road_bias=.0005)),('road_minus',dict(road_bias=-.0005)),
    ('road_noise',dict(road_noise=.0005)),('road_lag',dict(road_shift=-2)),
    ('road_lead',dict(road_shift=2)),('common_lag',dict(road_shift=-2,preview_shift=-2)),
    ('common_lead',dict(road_shift=2,preview_shift=2)),('velocity_high',dict(velocity_sd=.005)),
    ('spring_minus',dict(ks=.9)),('spring_plus',dict(ks=1.1)),
    ('damping_minus',dict(cs=.8)),('damping_plus',dict(cs=1.2)),
    ('tire_minus',dict(kt=.9)),('tire_plus',dict(kt=1.1)),
    ('mass_minus',dict(mass_error=-2)),('mass_plus',dict(mass_error=2)),
    ('velocity_lag',dict(velocity_shift=-1))]

def discrete(mass,ks,cs,kt):
    a,b,e=core.continuous(mass,ks,cs);a[3,2]=-(ks+kt)/core.MU;e[3]=kt/core.MU
    aug=np.zeros((6,6));aug[:4,:4]=a;aug[:4,4]=b;aug[:4,5]=e
    z=expm(.01*aug);return z[:4,:4],z[:4,4],z[:4,5]

def run(road,n,mass,identity,method,kind='NN',path=POLICY,error_mm=0.,road_bias=0.,road_noise=0.,
        road_shift=0,preview_shift=0,velocity_sd=.001,ks=1.,cs=1.,kt=1.,mass_error=0.,velocity_shift=0,
        aligned=False,velocity_bias=0.,speed_error=0.,alignment_mode='buffer',observer_scale=.2):
    ks*=core.KS;cs*=core.CS;kt*=core.KT;used=float(np.clip(mass+mass_error,200,450))
    eq=equilibrium(mass,ks);eq[2]=-(mass-300)*9.81/kt;eq[0]=eq[2]-(mass-300)*9.81/ks
    ref=eq.copy();ref[0]+=error_mm/1000;x=eq+road[0]*HEIGHT
    ob=VelocityObserver(used,x-ref,'robust') if method=='prior' or method in PARTIAL else CurrentObserver(used,x-ref,METHODS[method])
    if method=='prior' and observer_scale!=.2:
        from driving_observer import DrivingObserver
        ob=DrivingObserver(used,x-ref,observer_scale)
    pol=HeldPolicy(EquilibriumPolicy(path),used,np.zeros(4));qp=AdaptiveMPC(used) if kind=='MPC' else None
    rng=np.random.default_rng(identity+820000);nv=rng.normal(0,velocity_sd,(n,2));nr=rng.normal(0,road_noise,n)
    buffer=PreviewBuffer(road[0])
    a,b,e=discrete(mass,ks,cs,kt);velocities=[]
    h={k:[] for k in ['x','u','raw','acc','controller_state','velocity','road_input','preview','mass_used']}
    for k in range(n):
        velocities.append(x[[1,3]].copy());v=velocities[max(0,k+velocity_shift)]+nv[k]+np.array([velocity_bias,0.])
        if method=='prior' or method in PARTIAL:
            state=ob.x.copy()
            if method in PARTIAL:state+=PARTIAL[method]*ob.e/ob.e[3]*(v[1]-state[3])
        else:state=ob.correct(v).copy()
        ind=k+np.arange(30)*(1+speed_error)+preview_shift
        preview=np.interp(ind,np.arange(len(road)),road)
        current=road[np.clip(k+road_shift,0,len(road)-1)]+road_bias+nr[k]
        if aligned:
            preview=buffer.align(preview,preview_shift*.01) if alignment_mode=='buffer' else align_preview(preview,preview_shift*.01)
            current=preview[0]+road_bias+nr[k]
        u,raw=(lambda v:(v,v))(qp.solve(state,preview)) if qp else pol.action(state,preview)
        acc=(-ks*(x[0]-x[2])-cs*(x[1]-x[3])+u-(mass-300)*9.81)/mass
        for key,value in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('controller_state',state),
                ('velocity',v),('road_input',current),('preview',preview),('mass_used',used)]:h[key].append(value)
        if method=='prior' or method in PARTIAL:ob.update(u,current,v)
        else:ob.predict(u,current)
        x=eq+a@(x-eq)+b*u+e*road[k]
    tr={k:np.asarray(v) for k,v in h.items()};tr.update(road=road[:n],road_full=road,final_x=x,reference=ref,
        initial=eq+road[0]*HEIGHT,eq=eq,ks=ks,cs=cs,kt=kt,mass=mass,velocity_noise=nv,current_road_noise=nr)
    return tr

def confirmation():
    # Decision frozen from development and local analysis: retain the original
    # predictor; compensate a KNOWN timestamp offset in the available preview.
    # Neither high-gain correction nor a new process state is deployed.
    cases=[('exact',dict(velocity_sd=0.)),('noise_1',{}),('noise_5',dict(velocity_sd=.005)),
       ('reference_plus',dict(error_mm=.2)),('reference_minus',dict(error_mm=-.2)),
       ('road_plus',dict(road_bias=.0005)),('road_minus',dict(road_bias=-.0005)),
       ('road_noise_01',dict(road_noise=.0001)),('road_noise_05',dict(road_noise=.0005)),
       ('road_lag10',dict(road_shift=-1)),('road_lag20',dict(road_shift=-2)),
       ('road_lead20',dict(road_shift=2)),('common_lag20',dict(road_shift=-2,preview_shift=-2)),
       ('aligned_lag20',dict(road_shift=-2,preview_shift=-2,aligned=True)),
       ('common_lead20',dict(road_shift=2,preview_shift=2)),
       ('aligned_lead20',dict(road_shift=2,preview_shift=2,aligned=True)),
       ('velocity_lag10',dict(velocity_shift=-1)),('velocity_bias_plus',dict(velocity_bias=.001)),
       ('velocity_bias_minus',dict(velocity_bias=-.001)),('speed_plus2',dict(speed_error=.02)),
       ('speed_minus2',dict(speed_error=-.02)),('spring_minus',dict(ks=.9)),('spring_plus',dict(ks=1.1)),
       ('damping_minus',dict(cs=.8)),('damping_plus',dict(cs=1.2)),
       ('tire_minus',dict(kt=.9)),('tire_plus',dict(kt=1.1)),
       ('mass_minus',dict(mass_error=-2)),('mass_plus',dict(mass_error=2)),
       ('combined',dict(ks=.9,cs=.8,kt=.9,mass_error=2))]
    dump(DEST/'confirmation_protocol.json',dict(cases=cases,masses=[255,345],families=['multisine','bump','measured','low','flat'],
        methods=['NN','MPC'],predictor='prior',policy_sha256=sha(POLICY),
        selection='Predictor and policy frozen before this confirmation. All original roads retained.',
        alignment='The supplied 30 elevations, their timestamps and two previously received frames are used. Leading gaps use cached elevations (the parked height at startup); linear extrapolation covers at most two missing far-horizon samples for lagging frames. No true future samples or fitted delay are supplied.',
        noise='Identical independent body/wheel velocity noise for NN/MPC, default SD 0.001 m/s. Current road noise affects the predictor input only. Speed error rescales the preview sampling distance. Body velocity bias and measurement delay tested separately.',
        limitations='Single-parameter tests do not imply a joint uncertainty guarantee; a combined corner is also retained.'))
    folder=DEST/'traces';folder.mkdir(exist_ok=True);rows=[]
    for family in ['multisine','bump','measured','low','flat']:
        rr,ids,n=roads(family)
        for mass in [255,345]:
            for label,kw in cases:
                path=folder/f'{family}_{mass}_{label}.npz'
                if path.exists():
                    with np.load(path) as d:
                        for i,identity in enumerate(d['road_id']):
                            for j,kind in enumerate(d['method']):
                                tr={k:d[k][i,j] for k in ['x','u','acc','controller_state','eq']}
                                tr.update(road=d['road'][i],mass=float(d['mass']),kt=float(d['kt']))
                                rows.append(dict(family=family,mass=mass,road_id=int(identity),condition=label,method=str(kind),**measure(tr,200 if family=='measured' else 0)))
                    continue
                stored=[]
                for road,identity in zip(rr,ids):
                    per=[]
                    for kind in ['NN','MPC']:
                        tr=run(road,n,mass,int(identity),'prior',kind=kind,**kw)
                        rows.append(dict(family=family,mass=mass,road_id=int(identity),condition=label,method=kind,
                            **measure(tr,200 if family=='measured' else 0)))
                        per.append(tr)
                    stored.append(per)
                # Exact samples for independent propagation, sensor/alignment and
                # controller checks; floats are retained at full precision.
                keys=['x','u','raw','acc','controller_state','velocity','road_input','preview','mass_used','final_x','reference','initial','eq']
                np.savez_compressed(folder/f'{family}_{mass}_{label}.npz',
                    **{k:np.stack([[tr[k] for tr in ts] for ts in stored]) for k in keys},
                    road=rr[:,:n],road_full=rr,road_id=ids,method=np.array(['NN','MPC']),
                    mass=mass,ks=stored[0][0]['ks'],cs=stored[0][0]['cs'],kt=stored[0][0]['kt'])
            csvwrite(DEST/'confirmation.csv',rows);print('predictor confirmation',family,mass,flush=True)
    summary=[]
    for family in ['multisine','bump','measured','low','flat']:
        for condition,kw in cases:
            for method in ['NN','MPC']:
                rr=[r for r in rows if r['family']==family and r['condition']==condition and r['method']==method]
                summary.append(dict(family=family,condition=condition,method=method,n=len(rr),
                    **{k:float(np.mean([r[k] for r in rr])) for k in ['acc_rms','stage_cost','force_rms','state_error_mm']},
                    contact_min=min(r['contact_min'] for r in rr),travel_peak_mm=max(r['travel_peak_mm'] for r in rr)))
    dump(DEST/'confirmation_summary.json',summary)

def measure(tr,start=0):
    sl=slice(start,None);x,u,r,a=[tr[k][sl] for k in ['x','u','road','acc']];eq=tr['eq'];m=tr['mass']
    travel=x[:,0]-x[:,2];dyn=travel-(eq[0]-eq[2]);tire=tr['kt']*(x[:,2]-eq[2]-r)
    return dict(acc_rms=float(np.sqrt(np.mean(a*a))),stage_cost=float(np.mean(stage_cost(a,dyn,tire,u))),
        force_rms=float(np.sqrt(np.mean(u*u))),travel_peak_mm=float(1000*max(abs(travel))),
        contact_min=float(np.min(1-tire/((m+core.MU)*9.81))),
        state_error_mm=float(1000*np.sqrt(np.mean((tr['controller_state'][sl,0]-(x[:,0]-eq[0]))**2))),
        applied_peak_N=float(max(abs(u))))

def development(partial=False):
    active=PARTIAL if partial else METHODS
    dump(DEST/'protocol.json',dict(methods=METHODS,conditions=CONDITIONS,masses=[255,345],
        design='Current measurement correction; road covariance E E^T sigma_r^2. All four candidates retain the same four states, measurements and controller weights.',
        development='Fresh 83000-series synthetic roads, two per family, 8 s; flat/low 16 s. All candidates and conditions are retained.',
        decision='Require nominal/noisy vibration and reference recovery, positive contact and robust local poles. Prefer the smallest road covariance that removes most road-mismatch amplification without worsening velocity-noise response. Measured roads excluded from selection.'))
    rows=[]
    for fi,family in enumerate(['multisine','bump','wideband','low','flat']):
        n=1600 if family in ['low','flat'] else 800
        for rep in range(2):
            identity=83000+fi*100+rep
            road=profile(identity)[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,identity,n*.01,amplitude=.0001 if family=='low' else None)[1]
            n0=min(n,len(road)-30)
            for m in [255,345]:
                for condition,kw in CONDITIONS:
                    for method in active:
                        tr=run(road,n0,m,identity,method,**kw)
                        rows.append(dict(family=family,road_id=identity,mass=m,condition=condition,method=method,**measure(tr)))
        csvwrite(DEST/('partial_development.csv' if partial else 'development.csv'),rows);print('predictor development',family,flush=True)
    summary=[]
    for condition,kw in CONDITIONS:
        for method in active:
            rr=[r for r in rows if r['condition']==condition and r['method']==method]
            summary.append(dict(condition=condition,method=method,**{k:float(np.mean([r[k] for r in rr])) for k in ['acc_rms','stage_cost','force_rms']},contact_min=min(r['contact_min'] for r in rr)))
    dump(DEST/('partial_development_summary.json' if partial else 'development_summary.json'),summary)

def endpoint_comparison():
    folder=DEST/'endpoint_extrapolation';folder.mkdir(exist_ok=True);rows=[]
    for family in ['multisine','bump','measured','low','flat']:
        rr,ids,n=roads(family)
        for m in [255,345]:
            stored=[]
            for road,identity in zip(rr,ids):
                per=[]
                for kind in ['NN','MPC']:
                    tr=run(road,n,m,int(identity),'prior',kind=kind,road_shift=2,preview_shift=2,aligned=True,alignment_mode='extrapolate')
                    rows.append(dict(family=family,mass=m,road_id=int(identity),condition='aligned_lead20',method=kind,**measure(tr,200 if family=='measured' else 0)));per.append(tr)
                stored.append(per)
            keys=['x','u','raw','acc','controller_state','velocity','road_input','preview','mass_used','final_x','reference','initial','eq']
            np.savez_compressed(folder/f'{family}_{m}_aligned_lead20.npz',**{k:np.stack([[t[k] for t in ts] for ts in stored]) for k in keys},
                road=rr[:,:n],road_full=rr,road_id=ids,method=np.array(['NN','MPC']),mass=m,ks=core.KS,cs=core.CS,kt=core.KT)
    csvwrite(folder/'per_road.csv',rows)
    dump(folder/'interpretation.json',dict(method='Stateless backward endpoint extrapolation',traces=len(rows),
        retained_reason='A leading frame omits the current elevation. The final input buffer uses already acquired elevations instead of backward extrapolation.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--confirm',action='store_true');p.add_argument('--endpoint',action='store_true');args=p.parse_args()
    with threadpool_limits(limits=1):endpoint_comparison() if args.endpoint else confirmation() if args.confirm else development(args.partial)
