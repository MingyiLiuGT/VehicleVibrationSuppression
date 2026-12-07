"""Local DC mechanism and a small prespecified weight/reference comparison.

Weight changes are confined to construction of the teacher, never plant or
reported physical metrics. All candidates are evaluated on the same roads.
"""
from study import *
from physics import matrices
from scipy import sparse
import osqp
from wheelhop_coverage import profile

class WeightedMPC(AdaptiveMPC):
    def __init__(self,mass=300.,travel=1.,effort=1.):
        self.travel_multiplier=travel;self.effort_multiplier=effort
        super().__init__(mass)
    def update_model(self,m):
        if self.mass==m:return
        weights,effort=core.WEIGHTS.copy(),core.EFFORT
        try:
            core.WEIGHTS=weights*np.array([1.,self.travel_multiplier,1.])
            core.EFFORT=effort*self.effort_multiplier
            super().update_model(m)
        finally:core.WEIGHTS=weights;core.EFFORT=effort

def simulate(road,steps,mass,controller,error_mm=0.,washout_hz=0.):
    eq=equilibrium(mass);ref=eq.copy();ref[0]+=error_mm/1000
    x=eq+road[0]*HEIGHT;ad,bd,ed=core.discrete(mass)
    force_mean=0.;alpha=1-np.exp(-2*np.pi*washout_hz*.01)
    hist={k:[] for k in ['x','u','raw','acc','mass_used']}
    for k in range(steps):
        r=road[k:k+30]
        raw=controller.solve(x-ref,r) if hasattr(controller,'solve') else controller.action(x-ref,r,mass)[1]
        u=float(np.clip(raw-force_mean,-500,500))
        # A diagnostic washout, not adopted without stability/performance checks.
        force_mean+=alpha*(raw-force_mean)
        acc,_,_=body_outputs(x,u,road[k],mass)
        for key,value in [('x',x.copy()),('u',u),('raw',raw),('acc',acc),('mass_used',mass)]:hist[key].append(value)
        x=eq+ad@(x-eq)+bd*u+ed*road[k]
    tr={k:np.asarray(v) for k,v in hist.items()};tr.update(road=road[:steps],road_full=road,final_x=x)
    return tr

def main():
    configs={'original':(1.,1.,0.),'travel4':(4.,1.,0.),'travel16':(16.,1.,0.),
             'effort4':(1.,4.,0.),'washout003':(1.,1.,.03)}
    dump(OUT/'mechanism_protocol.json',dict(configs=configs,development_ids=[72000,72010,72020,72030,72040],
        masses=[255,345],reference_errors_mm=[0,.2],selection='First assess DC sensitivity and stability, then road-cost/comfort tradeoffs; no held-out outcomes used.'))
    rows=[];local=[]
    for name,(travel,effort,wash) in configs.items():
        for mass in [255,300,345]:
            q=WeightedMPC(mass,travel,effort);k=-500*np.linalg.solve(q.h,q.fx)[0]
            ad,bd,ed=core.discrete(mass);cl=ad+np.outer(bd,k)
            bias=-k[0];steady_x=np.linalg.solve(np.eye(4)-cl,bd*bias)
            dc=float(k@steady_x+bias)
            local.append(dict(name=name,mass=mass,gain=k.tolist(),radius=float(max(abs(np.linalg.eigvals(cl)))),
                              force_per_mm_N=dc/1000,body_travel_per_mm=float(steady_x[0])))
            if mass==300:continue
            for j,family in enumerate(['sine','multisine','bump','wideband','flat']):
                identity=72000+10*j;steps=2400 if family=='flat' else 800
                if family=='wideband':r,_=profile(identity)
                else:_,r=core.road_profile(family,identity,steps*.01)
                for error in [0.,.2]:
                    q=WeightedMPC(mass,travel,effort);tr=simulate(r,steps,mass,q,error,wash)
                    rows.append(dict(candidate=name,family=family,mass=mass,error_mm=error,**metrics(tr,mass),
                        terminal_force_N=float(np.mean(tr['u'][-200:]))))
        print('mechanism',name,flush=True)
    csvwrite(OUT/'mechanism_per_road.csv',rows);dump(OUT/'local_weights.json',local)
    summary={name:{f:{str(e):{k:float(np.mean([r[k] for r in rows if r['candidate']==name and r['family']==f and r['error_mm']==e]))
                             for k in ['acc_rms','stage_cost','force_rms_N','terminal_force_N']}
                          for e in [0.,.2]} for f in ['sine','multisine','bump','wideband','flat']} for name in configs}
    dump(OUT/'mechanism_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
