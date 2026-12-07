"""Matched deployment-aware fine tuning; original 0/25 ablation is retained.

All five arms start at the same frozen checkpoint and use the same training
samples, schedule and last epoch. Only the difference weight/centering changes.
"""
from study import *
import ablation,time

def data(split):
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);high=np.load(BASE/'results/wheelhop/dataset.npz')
    return [(old[split+'_x'][:,0,:-1],old[split+'_y']),
            (low[split+'_x'],low[split+'_y']),(high[split+'_x'],high[split+'_y'])]

def score(path,split='validation'):
    p=EquilibriumPolicy(path);result={}
    for name,(x,y) in zip(['paired','low','high'],data(split)):
        raw=p.heads(x)/500;v=np.clip(raw,-1,1);error=v-y
        delta=error-error[:,3,None]
        result[name]={'action_rmse_N':float(500*np.sqrt(np.mean(error**2))),
            'difference_rmse_N':float(500*np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))),
            'raw_rmse_N':float(500*np.sqrt(np.mean((raw-y)**2)))}
    return result

def train(weight,centered=False):
    start=time.perf_counter();p=EquilibriumPolicy(FINAL_PATH)
    w=[a.copy() for a in p.w];b=[a.copy() for a in p.b]
    dataset=data('train');xx=[ablation.center(a) for a,y in dataset];yy=[y for a,y in dataset]
    params=w+b;mom=[np.zeros_like(a) for a in params];vel=[np.zeros_like(a) for a in params]
    rng=np.random.default_rng(73001);step=0;history=[]
    label=('centered' if centered else 'nominal')+str(weight);zero=(-p.mean/p.scale)[None,:]
    for epoch in range(1,301):
        order=rng.permutation(len(xx[0]));ii=[order]+[rng.choice(len(a),len(order),replace=True) for a in xx[1:]]
        lr=3e-5 if epoch<=200 else 9e-6
        for st in range(0,len(order),128):
            idx=[a[st:st+128] for a in ii];n=len(idx[0]);sign=rng.choice([-1.,1.],(3*n,1))
            x=(np.concatenate([a[i] for a,i in zip(xx,idx)])*sign-p.mean)/p.scale
            y=np.concatenate([a[i] for a,i in zip(yy,idx)])*sign
            pred,a=ablation.forward(np.vstack([x,zero]),w,b);raw=pred[:-1]-pred[-1]
            v=np.clip(raw,-1,1);error=v-y
            if centered:
                delta=error-error.mean(1,keepdims=True);gd=2*weight*delta/raw.size
            else:
                delta=error-error[:,3,None];gd=2*weight*delta/raw.size;gd[:,3]-=gd.sum(1)
            # Match the deployed zero correction and force projection. A small
            # raw range penalty prevents unconstrained drift beyond saturation.
            mask=(raw>-1)&(raw<1)
            grad=(2*error/raw.size+gd)*mask+.02*(raw-v)/raw.size
            grad*=np.repeat([1.,4.,4.],n)[:,None]
            grad=np.vstack([grad,-grad.sum(0)])
            gw=[None]*3;gb=[None]*3
            for j in [2,1,0]:
                gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
                if j:grad=(grad@w[j].T)*(a[j]>0)
            step+=1
            for par,mo,ve,g in zip(params,mom,vel,gw+gb):
                mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g
                par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
        if epoch%50==0:
            validation={}
            zz,_=ablation.forward(zero,w,b)
            for key,(vx,vy) in zip(['paired','low','high'],data('validation')):
                vp,_=ablation.forward((ablation.center(vx)-p.mean)/p.scale,w,b)
                ve=np.clip(vp-zz,-1,1)-vy;de=ve-ve[:,3,None]
                validation[key]={'action_rmse_N':float(500*np.sqrt(np.mean(ve**2))),
                    'difference_rmse_N':float(500*np.sqrt(np.mean(de[:,np.arange(8)!=3]**2)))}
            history.append({'epoch':epoch,'seconds':time.perf_counter()-start,'validation':validation});print(label,epoch,flush=True)
    aa=np.r_[np.zeros(4),np.full(30,1/30)];cc=np.r_[1.,0.,1.,0.,np.ones(30)]
    oldw=w[0]/p.scale[:,None];neww=oldw-aa[:,None]*(cc@oldw)[None,:]
    w[0]=p.scale[:,None]*neww;b[0]+=p.mean@(neww-oldw)
    path=OUT/(label+'.npz')
    np.savez(path,mean=p.mean,scale=p.scale,grid=GRID,**{f'w{i}':a for i,a in enumerate(w)},**{f'b{i}':a for i,a in enumerate(b)})
    report=dict(weight=weight,centering='mean' if centered else 'nominal',epochs=300,sha256=sha(path),
                initial_sha256=sha(FINAL_PATH),seconds=time.perf_counter()-start,validation=score(path),history=history)
    dump(OUT/(label+'_report.json'),report);print(label,report['validation'],flush=True)

def main():
    dump(OUT/'learning_protocol.json',dict(initial_sha256=sha(FINAL_PATH),weights=[0,1,5,25],centered_weight=5,epochs=300,
        objective='Projected absolute action MSE plus weighted projected difference MSE and 0.01 raw range excess MSE; zero-input correction differentiated during training.',
        symmetry='Centered error subtracts the per-state mean over mass nodes, equivalent to mean all-pair difference error up to a constant.',
        selection='Use only existing independent validation labels and new 74000-series synthetic development roads. Prefer a simple candidate with improved absolute and difference validation, no family cost increase over 1%, no contact loss. Final tests and measured roads are not used for selection.',
        relation='Common-checkpoint refinement, not a replacement for the original identical-initialization 0/25 ablation. All outcomes retained.'))
    dump(OUT/'learning_baseline.json',score(FINAL_PATH))
    for weight in [0,1,5,25]:train(weight)
    train(5,True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
