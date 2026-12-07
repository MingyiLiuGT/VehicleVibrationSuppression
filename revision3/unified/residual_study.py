"""A bounded exploration of a nominal action plus mass-correction representation.

The residual basis uses training labels only. Two final-epoch candidates use
the same 300-epoch schedule; no closed-loop test outcome selects a checkpoint.
The rank-two candidate has three outputs; the full residual control retains
eight outputs. Both explicitly supervise nominal force and projected changes.
"""
from study import *
import ablation, time, argparse

def datasets(split):
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);high=np.load(BASE/'results/wheelhop/dataset.npz')
    return [(old[split+'_x'][:,0,:-1],old[split+'_y']),
            (low[split+'_x'],low[split+'_y']),(high[split+'_x'],high[split+'_y'])]

def save(path, base, w, b, basis):
    # Expand only for compatibility with the frozen simulation driver.
    expansion=np.vstack((np.ones(8),basis))
    np.savez(path,mean=base.mean,scale=base.scale,grid=GRID,
             w0=w[0],b0=b[0],w1=w[1],b1=b[1],w2=w[2]@expansion,b2=b[2]@expansion,
             component_w=w[2],component_b=b[2],mass_basis=basis)

def evaluate(path, centered=False):
    p=EquilibriumPolicy(path);out={}
    for key,(x,y) in zip(['paired','low','high'],datasets('validation')):
        v=np.clip(p.heads(ablation.center(x) if centered else x)/500,-1,1);delta=(v-v[:,3,None])-(y-y[:,3,None])
        out[key]=dict(action_rmse_N=float(500*np.sqrt(np.mean((v-y)**2))),
                      difference_rmse_N=float(500*np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))))
    return out

def initialize(rank):
    data=datasets('train');p=EquilibriumPolicy(FINAL_PATH)
    residual=np.concatenate([(y-y[:,3,None])*np.sqrt(weight/len(y))
                             for (x,y),weight in zip(data,[1,4,4])])
    u,s,vt=np.linalg.svd(residual,full_matrices=False)
    basis=vt[:rank].copy();basis[:,3]=0.
    basis=np.linalg.qr(basis.T)[0].T  # orthonormal; nominal column remains zero
    dw=p.w[2]-p.w[2][:,3,None];db=p.b[2]-p.b[2][3]
    w=p.w[:2]+[np.column_stack((p.w[2][:,3],dw@basis.T))]
    b=p.b[:2]+[np.r_[p.b[2][3],db@basis.T]]
    return p,[a.copy() for a in w],[a.copy() for a in b],basis,s

def train(rank):
    p,w,b,basis,s=initialize(rank);label=f'residual{rank}'
    initial=OUT/(label+'_initial.npz');save(initial,p,w,b,basis)
    raw,labels=map(list,zip(*datasets('train')))
    raw=[ablation.center(a) for a in raw]
    params=w+b;mom=[np.zeros_like(v) for v in params];vel=[np.zeros_like(v) for v in params]
    rng=np.random.default_rng(61001);step=0;history=[];start=time.perf_counter()
    expansion=np.vstack((np.ones(8),basis));zero=(-p.mean/p.scale)[None,:]
    for epoch in range(1,301):
        order=rng.permutation(len(raw[0]));ii=[order]+[rng.choice(len(a),len(order),replace=True) for a in raw[1:]]
        lr=3e-5 if epoch<=200 else 9e-6
        for st in range(0,len(order),128):
            ids=[a[st:st+128] for a in ii];n=len(ids[0]);sign=rng.choice([-1.,1.],size=(3*n,1))
            x=(np.concatenate([a[i] for a,i in zip(raw,ids)])*sign-p.mean)/p.scale
            y=np.concatenate([a[i] for a,i in zip(labels,ids)])*sign
            coeff,a=ablation.forward(np.vstack((x,zero)),w,b)
            raw_force=(coeff[:-1]-coeff[-1])@expansion;v=np.clip(raw_force,-1,1)
            delta=(v-v[:,3,None])-(y-y[:,3,None]);mask=(raw_force>-1)&(raw_force<1)
            ww=np.repeat([1.,4.,4.],n)[:,None]
            # Nominal action is learned explicitly; the small mass corrections
            # receive their own objective, without a second neural branch.
            gd=50*delta/raw_force.size;gd[:,3]-=gd.sum(1)
            gp=gd*mask;gp[:,3]+=2*(raw_force[:,3]-y[:,3])/len(y)
            grad=(ww*gp)@expansion.T;grad=np.vstack((grad,-grad.sum(0)))
            gw=[None]*3;gb=[None]*3
            for j in [2,1,0]:
                gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
                if j:grad=(grad@w[j].T)*(a[j]>0)
            step+=1
            for par,mo,ve,g in zip(params,mom,vel,gw+gb):
                mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g
                par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
        if epoch%50==0:
            path=OUT/(label+'.npz');save(path,p,w,b,basis);sc=evaluate(path,centered=True)
            history.append(dict(epoch=epoch,**{k+'_'+m:v for k,t in sc.items() for m,v in t.items()}))
            print(label,epoch,sc,'seconds',round(time.perf_counter()-start,1),flush=True)
    # Projection onto height-invariant inputs restores exact invariance after
    # optimization, using the same deterministic preprocessing as every arm.
    aa=np.r_[np.zeros(4),np.full(30,1/30)];cc=np.r_[1.,0.,1.,0.,np.ones(30)]
    oldw=w[0]/p.scale[:,None];neww=oldw-aa[:,None]*(cc@oldw)[None,:]
    w[0]=p.scale[:,None]*neww;b[0]+=p.mean@(neww-oldw)
    path=OUT/(label+'.npz');save(path,p,w,b,basis)
    report=dict(rank=rank,outputs=rank+1,seconds=time.perf_counter()-start,
                initial_validation=evaluate(initial),validation=evaluate(path),sha256=sha(path))
    dump(OUT/(label+'_report.json'),report);csvwrite(OUT/(label+'_history.csv'),history)

def protocol():
    report=dict(frozen_initial_sha256=sha(FINAL_PATH),rank=2,control_rank=7,epochs=300,
        loss='MSE of normalized nominal action plus 25 times mean squared projected action differences from nominal.',
        correction_basis='Training-only weighted SVD of paired MPC differences, weights 1:4:4 for original/low/wheel-hop coverage; no validation/test labels in the basis.',
        candidates=['retained','input25','residual2_initial','residual2','residual7'],
        development='New 61000-series synthetic roads: four off-grid masses, three roads each, sine/multisine/bump/0.15-20-Hz wideband/low. Correct mass and equilibrium; no measured or final test profile.',
        selection='Require <=0.5% overall development stage-cost increase, <=2% increase within each road family, <=5% action-RMSE increase on every validation split, and no force/contact regression. Prefer rank-two compression if it passes; a full residual refit must improve overall cost by >=1%. Otherwise keep the validated policy. Architecture/loss final test data do not select the method.',
        scope='Two trained candidates, one loss weight, final epochs, existing paired data only; matched 0/25 architectures are retained separately.')
    dump(OUT/'protocol.json',report)
    stats={}
    for name,(x,y) in zip(['paired','low','high'],datasets('train')):
        delta=500*(y-y[:,3,None]);s=np.linalg.svd(delta,compute_uv=False)
        stats[name]=dict(action_rms_N=float(500*np.sqrt(np.mean(y*y))),difference_rms_N=float(np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))),
            rank_errors_N={str(k):float(np.sqrt(np.sum(s[k:]**2)/delta.size)) for k in [1,2,3]},singular_values=s.tolist())
    dump(OUT/'training_structure.json',stats)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        protocol()
        for rank in [2,7]:train(rank)
