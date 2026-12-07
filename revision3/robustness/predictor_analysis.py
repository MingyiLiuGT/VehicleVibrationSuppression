"""Local mechanism and model-envelope checks; no road outcomes select a gain."""
from predictor_sensitivity import *
from physics import matrices

def main():
    p=EquilibriumPolicy(POLICY);z=-p.mean/p.scale;h0=z@p.w[0]+p.b[0];h1=np.maximum(h0,0)@p.w[1]+p.b[1]
    jac=((p.w[0]/p.scale[:,None]*(h0>0))@p.w[1]*(h1>0))@p.w[2]*500
    rows=[]
    changes=[('nominal',1,1,1),('spring_minus',.9,1,1),('spring_plus',1.1,1,1),
        ('damping_minus',1,.8,1),('damping_plus',1,1.2,1),('tire_minus',1,1,.9),('tire_plus',1,1,1.1),
        ('combined',.9,.8,.9)]
    for m in [200,240,255,300,345,360,420,450]:
        ob=VelocityObserver(m,np.zeros(4),'robust');h,fx,fr=matrices(m)
        gains={'MPC':-500*np.linalg.solve(h,fx)[0],'NN':np.array([np.interp(m,GRID,jac[j]) for j in range(4)])}
        for method in ['prior','current0','current05','current2','partial10','partial15']:
            cur=CurrentObserver(m,np.zeros(4),METHODS[method]) if method in METHODS and method!='prior' else None
            for kind,F in gains.items():
                for label,ks,cs,kt in changes:
                    a,b,e=discrete(m,ks*core.KS,cs*core.CS,kt*core.KT)
                    if cur:
                        J=cur.gain@cur.C;S=np.eye(4)-J
                        M=np.block([[a+np.outer(b,F)@J,np.outer(b,F)@S],
                            [(cur.a+np.outer(cur.b,F))@J,(cur.a+np.outer(cur.b,F))@S]])
                    else:
                        J=PARTIAL.get(method,0.)*np.outer(ob.e/ob.e[3],ob.C[1]);S=np.eye(4)-J
                        M=np.block([[a+np.outer(b,F)@J,np.outer(b,F)@S],
                            [ob.l@ob.C+np.outer(ob.b,F)@J,ob.a-ob.l@ob.C+np.outer(ob.b,F)@S]])
                    rows.append(dict(mass=m,method=method,kind=kind,condition=label,radius=float(max(abs(np.linalg.eigvals(M))))))
    csvwrite(DEST/'local_stability.csv',rows)
    exact_corner=[]
    for m in [255,345]:
        used=m+2;ob=VelocityObserver(used,np.zeros(4),'robust');a,b,e=discrete(m,18000,1600,180000)
        h,fx,fr=matrices(used)
        for kind,F in [('MPC',-500*np.linalg.solve(h,fx)[0]),('NN',np.array([np.interp(used,GRID,jac[j]) for j in range(4)]))]:
            M=np.block([[a,np.outer(b,F)],[ob.l@ob.C,ob.a+np.outer(ob.b,F)-ob.l@ob.C]])
            exact_corner.append(dict(mass=m,mass_error=2,kind=kind,radius=float(max(abs(np.linalg.eigvals(M))))))
    development=list(csv.DictReader((DEST/'development.csv').open()))+list(csv.DictReader((DEST/'partial_development.csv').open()))
    summary={}
    for method in ['prior','current0','current05','current2','partial10','partial15']:
        rr=[r for r in rows if r['method']==method]
        summary[method]=dict(single_parameter_max=max(r['radius'] for r in rr if r['condition']!='combined'),
            combined_max=max(r['radius'] for r in rr if r['condition']=='combined'),
            development={condition:float(np.mean([float(r['acc_rms']) for r in development if r['method']==method and r['condition']==condition])) for condition,kw in CONDITIONS})
    dump(DEST/'decision.json',dict(selected='prior',preview_handling='Timestamp alignment of the received finite vector',
        rationale='Full current correction suppresses road-input errors but destabilizes local modes under reduced damping and raises noise-driven acceleration. Partial correction offers modest input-error improvements with less damping margin. Retain the existing predictor and correct the independently known timing offset at the input; no state, gain or learned-weight change.',
        local_scope='Unsaturated equilibrium linearization; nominal, individual parameter perturbations and a combined corner. The combined corner is not uniformly stable and is not claimed as a robust operating envelope.',
        methods=summary,exact_confirmation_corner=exact_corner))
    print({m:(v['single_parameter_max'],v['combined_max']) for m,v in summary.items()},flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
