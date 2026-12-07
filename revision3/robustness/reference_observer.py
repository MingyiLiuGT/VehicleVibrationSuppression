"""Reference-error recovery using measurements already in the state feedback.

The held-load observer predicts vibration coordinates and corrects them with
body/wheel velocities. Position-reference error enters only the initialization,
not every feedback sample. All plant travel/contact metrics use physical truth.
"""
from study import *
from scipy.signal import place_poles
from scipy.linalg import solve_discrete_are
from wheelhop_coverage import profile
from reference_weights import WeightedMPC

class VelocityObserver:
    C=np.eye(4)[[1,3]]
    def __init__(self,mass,initial,rate=2.,wheel_scale=.2):
        self.a,self.b,self.e=core.discrete(mass)
        if rate in ['kalman','robust']:
            g=np.array([[.5*.01**2,0],[.01,0],[0,.5*.01**2],[0,.01]])
            body_scale=.002 if rate=='robust' else .05
            q=g@np.diag([body_scale**2,wheel_scale**2])@g.T;r=np.eye(2)*.001**2
            p=solve_discrete_are(self.a.T,self.C.T,q,r)
            self.l=self.a@p@self.C.T@np.linalg.inv(self.C@p@self.C.T+r)
        else:self.l=place_poles(self.a.T,self.C.T,np.exp(-.01*np.array([rate,rate*1.5,20.,25.]))).gain_matrix.T
        self.x=np.asarray(initial).copy()
    def update(self,u,road,velocity):
        self.x=self.a@self.x+self.b*u+self.e*road+self.l@(velocity-self.C@self.x)

def run(road,steps,mass,identity,method='original',path=FINAL_PATH,error_mm=0.,mass_error=0.,
        ks=core.KS,velocity_sd=0.,acc_sd=.05,kind='NN'):
    pol=EquilibriumPolicy(path);used=float(np.clip(mass+mass_error,200,450));eq=equilibrium(mass,ks)
    initial=eq+road[0]*HEIGHT;ref=eq.copy();ref[0]+=error_mm/1000
    obs=VelocityObserver(used,initial-ref,rate=method if method in ['kalman','robust'] else float(method[-1])) if method.startswith('observer') or method in ['kalman','robust'] else None
    if method=='balanced':
        from driving_observer import DrivingObserver
        obs=DrivingObserver(used,initial-ref)
    qp=WeightedMPC(used) if kind=='MPC' else None
    rng=np.random.default_rng(identity+510000);noise_a=rng.normal(0,acc_sd,steps);noise_v=rng.normal(0,velocity_sd,(steps,2))
    ad,bd,ed=core.discrete(mass,ks);x=initial.copy();bias=0.;beta=1-np.exp(-.01/2)
    hist={k:[] for k in ['x','u','raw','acc','mass_used','controller_state','bias']}
    for k in range(steps):
        state=obs.x.copy() if obs else x-ref
        if obs is None:state=state.copy();state[[1,3]]+=noise_v[k]
        if method=='residual2':state=state.copy();state[0]+=bias
        preview=road[k:k+30]
        if qp:u=raw=qp.solve(state,preview)
        else:u,raw=pol.action(state,preview,used)
        acc,_,_=body_outputs(x,u,road[k],mass,ks)
        for key,val in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('mass_used',used),('controller_state',state),('bias',bias)]:hist[key].append(val)
        if obs:obs.update(u,road[k],x[[1,3]]+noise_v[k])
        if method=='residual2':
            unc=x-ref
            unc=unc.copy();unc[[1,3]]+=noise_v[k]
            target=(-core.KS*(unc[0]-unc[2])-core.CS*(unc[1]-unc[3])+u-used*(acc+noise_a[k]))/core.KS
            bias+=beta*(target-bias)
        x=eq+ad@(x-eq)+bd*u+ed*road[k]
    tr={k:np.asarray(v) for k,v in hist.items()};tr.update(road=road[:steps],road_full=road,final_x=x,
        velocity_noise=noise_v,acceleration_noise=noise_a,reference=ref,initial=initial)
    return tr

def main():
    methods=['original','residual2','observer2','observer4','kalman'];rows=[]
    dump(OUT/'reference_development_protocol.json',dict(methods=methods,masses=[255,345],errors_mm=[0,.2],
        velocity_noise_sd_m_s=[0,.001],acceleration_noise_sd_m_s2=.05,
        measurement_fairness='The same velocity noise stream enters direct state feedback, residual feedback, and observer updates. Acceleration noise enters the residual method only; observers use velocities.',
        development='Same 72000-series synthetic pilot, no final or measured roads.',
        selection='Require recovery of initial reference error without persistent force, retain nominal comfort within 1% on each energetic family and assess sensor/model mismatch.'))
    for method in methods:
        for mass in [255,345]:
            for j,family in enumerate(['sine','multisine','bump','wideband','flat']):
                identity=72000+10*j;steps=2400 if family=='flat' else 800
                r=profile(identity)[0] if family=='wideband' else core.road_profile(family,identity,steps*.01)[1]
                for error,sd in [(0.,0.),(.2,0.),(.2,.001)]:
                    tr=run(r,steps,mass,identity,method,error_mm=error,velocity_sd=sd)
                    rows.append(dict(method=method,mass=mass,family=family,error_mm=error,velocity_sd=sd,**metrics(tr,mass),
                        terminal_force_N=float(np.mean(tr['u'][-200:])),terminal_force_rms_N=float(np.sqrt(np.mean(tr['u'][-200:]**2)))))
        print('reference candidate',method,flush=True)
    csvwrite(OUT/'reference_development.csv',rows)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
