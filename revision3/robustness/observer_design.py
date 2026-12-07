"""Local noise/robustness design, using the physical parameter envelope.

The Riccati covariance matrices are tuning weights, not claimed measured
process covariances. Test-road metrics do not enter this calculation.
"""
from study import *
from reference_observer import VelocityObserver
from scipy.linalg import solve_discrete_lyapunov
from physics import matrices

def main():
    p=EquilibriumPolicy(ROOT/json.loads((OUT/'learning_selection.json').read_text())['path'])
    x=-p.mean/p.scale;h0=x@p.w[0]+p.b[0];h1=np.maximum(h0,0)@p.w[1]+p.b[1]
    jac=((p.w[0]/p.scale[:,None]*(h0>0))@p.w[1]*(h1>0))@p.w[2]*500
    rows=[]
    for mode in ['kalman','robust']:
        for mass in [200,240,255,300,345,360,420,450]:
            for dm in [-2,0,2]:
                assumed=float(np.clip(mass+dm,200,450));ob=VelocityObserver(assumed,np.zeros(4),mode)
                k=np.array([np.interp(assumed,GRID,jac[j]) for j in range(4)])
                h,fx,fr=matrices(assumed);km=-500*np.linalg.solve(h,fx)[0]
                for kind,K in [('NN',k),('MPC',km)]:
                    for ks in [18000,19000,20000,21000,22000]:
                        a,b,e=core.discrete(mass,ks)
                        aug=np.block([[a,np.outer(b,K)],[ob.l@ob.C,ob.a+np.outer(ob.b,K)-ob.l@ob.C]])
                        radius=float(max(abs(np.linalg.eigvals(aug))))
                        rows.append(dict(mode=mode,mass=mass,mass_error=dm,ks=ks,kind=kind,radius=radius))
    csvwrite(OUT/'observer_local_stability.csv',rows)
    summary={mode:dict(max_radius=max(r['radius'] for r in rows if r['mode']==mode),
                      unstable_cases=sum(r['radius']>=1 for r in rows if r['mode']==mode)) for mode in ['kalman','robust']}
    assert summary['robust']['max_radius']<1,summary
    dump(OUT/'observer_design.json',dict(selected='robust',body_process_design_scale=.002,wheel_process_design_scale=.2,velocity_design_scale=.001,
        principle='Reduce the body-velocity innovation gain to prevent the near-cancellation of suspension stiffness from amplifying low-frequency measurement noise and model mismatch.',
        interpretation='Steady-state Kalman/Riccati gain parameterization; covariance values are design weights. The original 0.05 body scale is retained as a comparison.',
        stability='Local unsaturated linearization at zero vibration; not a global stability certificate for saturation.',summary=summary))
    print(summary,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
