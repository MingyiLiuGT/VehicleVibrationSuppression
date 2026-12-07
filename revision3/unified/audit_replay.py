"""Independently verify physical steps and replay all model/family combinations."""
from study import *
from evaluate import PATHS
from controlled_tests import run
from residual_study import datasets
import argparse

def main(report_path):
    rows=list(csv.DictReader((OUT/'confirmation_per_road.csv').open()))
    err={k:0. for k in ['state_step','acceleration','projection','metric','replay']};count=0;replay=0;contact=1.
    for path in sorted((OUT/'confirmation_traces').glob('*.npz')):
        with np.load(path) as z:d={k:z[k] for k in z.files}
        family=path.stem.rsplit('_',1)[0];mass=float(d['mass']);eq=equilibrium(mass);ad,bd,ed=core.discrete(mass)
        x,u,r,raw,acc=[d[k] for k in ['x','u','road','raw','acc']]
        xn=np.concatenate((x[:,:,1:],d['final_x'][:,:,None,:]),axis=2)
        expect=eq+(x-eq)@ad.T+u[...,None]*bd+r[...,None]*ed
        aa=(-core.KS*(x[...,0]-x[...,2])-core.CS*(x[...,1]-x[...,3])+u-(mass-300)*9.81)/mass
        err['state_step']=max(err['state_step'],float(abs(xn-expect).max()))
        err['acceleration']=max(err['acceleration'],float(abs(aa-acc).max()))
        err['projection']=max(err['projection'],float(abs(u-np.clip(raw,-500,500)).max()))
        assert abs(u).max()<=500
        fz=(300+40)*9.81-core.KT*(x[...,2]-r);contact=min(contact,float((fz/((mass+40)*9.81)).min()))
        for i,identity in enumerate(d['road_id']):
            for j,model in enumerate(d['method']):
                tr={k:v[i,j] for k,v in d.items() if k not in ['method','road_id','mass']}
                row=next(a for a in rows if (a['family'],float(a['mass']),int(a['road_id']),a['model'])==(family,mass,int(identity),model))
                met=metrics(tr,mass,start=200 if family=='measured' else 0)
                err['metric']=max(err['metric'],max(abs(v-float(row[k])) for k,v in met.items()));count+=1
                if i==0 and mass==255:
                    modelpath=FINAL_PATH if model=='MPC' else PATHS[str(model)]
                    fresh=run(tr['road_full'],len(tr['u']),mass,int(identity),modelpath,'mpc_true' if model=='MPC' else 'true')
                    err['replay']=max(err['replay'],max(float(np.max(abs(v-tr[k]),initial=0)) for k,v in fresh.items()));replay+=1
        print('audited',family,mass,flush=True)
    assert count==680 and replay==30 and max(err.values())<1e-8 and contact>0,(count,replay,err,contact)
    # Exact equivalence of the full residual initialization checks the common
    # action/correction reparameterization independently of closed-loop tests.
    nominal=EquilibriumPolicy(FINAL_PATH);full=EquilibriumPolicy(OUT/'residual7_initial.npz')
    x=datasets('validation')[0][0]
    residual_identity=float(np.max(abs(nominal.heads(x)-full.heads(x))))
    assert residual_identity<1e-8
    dump(report_path,dict(status='passed',audited_trajectories=count,replayed_trajectories=replay,
        maximum_errors=err,min_contact_ratio=contact,full_residual_reparameterization_error_N=residual_identity))
    print('Audit passed',err,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path,default=OUT/'audit.json');a=parser.parse_args()
    with threadpool_limits(limits=1):main(a.report)
