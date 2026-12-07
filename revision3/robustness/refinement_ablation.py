"""Matched final-stage factorial: extra epochs, deployed loss and mass supervision.

The warm checkpoint, samples, augmentation, order, budget and last epoch are
identical in all six arms. The retained from-initialization 0/25 study addresses
learning from scratch; this experiment isolates the final refinement stage.
"""
from study import *
from learning import data, score
import ablation, time, argparse

DEST=OUT/'final_round'/'learning';DEST.mkdir(parents=True,exist_ok=True)

def test_score(path):
    old=np.load(ablation.OLD);p=EquilibriumPolicy(path)
    raw=p.heads(old['test_x'][:,0,:-1]);y=500*old['test_y'];err=np.clip(raw,-500,500)-y
    diff=err-err[:,3,None]
    return dict(action_rmse_N=float(np.sqrt(np.mean(err**2))),
        difference_rmse_N=float(np.sqrt(np.mean(diff[:,np.arange(8)!=3]**2))),
        raw_rmse_N=float(np.sqrt(np.mean((raw-y)**2))))

def train(weight,deployed):
    p=EquilibriumPolicy(FINAL_PATH);w=[a.copy() for a in p.w];b=[a.copy() for a in p.b]
    dataset=data('train');xx=[ablation.center(x) for x,y in dataset];yy=[y for x,y in dataset]
    params=w+b;mom=[np.zeros_like(a) for a in params];vel=[np.zeros_like(a) for a in params]
    rng=np.random.default_rng(73001);step=0;zero=(-p.mean/p.scale)[None,:];history=[]
    label=('deployed' if deployed else 'raw')+str(weight);start=time.perf_counter()
    for epoch in range(1,301):
        order=rng.permutation(len(xx[0]));ii=[order]+[rng.choice(len(x),len(order),replace=True) for x in xx[1:]]
        lr=3e-5 if epoch<=200 else 9e-6
        for st in range(0,len(order),128):
            idx=[v[st:st+128] for v in ii];n=len(idx[0]);sign=rng.choice([-1.,1.],(3*n,1))
            x=(np.concatenate([a[i] for a,i in zip(xx,idx)])*sign-p.mean)/p.scale
            y=np.concatenate([a[i] for a,i in zip(yy,idx)])*sign
            pred,a=ablation.forward(np.vstack([x,zero]) if deployed else x,w,b)
            raw=pred[:-1]-pred[-1] if deployed else pred
            v=np.clip(raw,-1,1);error=v-y;delta=error-error[:,3,None]
            gd=2*weight*delta/raw.size;gd[:,3]-=gd.sum(1)
            mask=(raw>-1)&(raw<1)
            grad=((2*error/raw.size+gd)*mask+.02*(raw-v)/raw.size if deployed
                  else 2*(raw-y)/raw.size+gd*mask)
            grad*=np.repeat([1.,4.,4.],n)[:,None]
            if deployed:grad=np.vstack([grad,-grad.sum(0)])
            gw=[None]*3;gb=[None]*3
            for j in [2,1,0]:
                gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
                if j:grad=(grad@w[j].T)*(a[j]>0)
            step+=1
            for par,mo,ve,g in zip(params,mom,vel,gw+gb):
                mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g
                par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
        if epoch%100==0:print(label,epoch,flush=True)
    aa=np.r_[np.zeros(4),np.full(30,1/30)];cc=np.r_[1.,0.,1.,0.,np.ones(30)]
    old=w[0]/p.scale[:,None];new=old-aa[:,None]*(cc@old)[None,:]
    w[0]=p.scale[:,None]*new;b[0]+=p.mean@(new-old)
    path=DEST/(label+'.npz')
    np.savez(path,mean=p.mean,scale=p.scale,grid=GRID,**{f'w{i}':v for i,v in enumerate(w)},**{f'b{i}':v for i,v in enumerate(b)})
    dump(DEST/(label+'.json'),dict(weight=weight,deployed=deployed,epochs=300,seconds=time.perf_counter()-start,
         sha256=sha(path),validation=score(path),test=test_score(path)))
    if deployed:
        previous=OUT/f'nominal{weight}.npz'
        with np.load(previous) as a,np.load(path) as b:
            assert all(np.array_equal(a[k],b[k]) for k in a.files),'Matched implementation changed'

def main():
    dump(DEST/'protocol.json',dict(initial_sha256=sha(FINAL_PATH),weights=[0,1,25],deployed=[False,True],epochs=300,
        rng=73001,batch_size=128,learning_rates=[3e-5,9e-6],domain_weights=[1,4,4],
        raw_objective='Raw action MSE plus projected mass-difference MSE, as in the preceding training stage.',
        deployed_objective='Zero-corrected projected action and difference MSE plus 0.01 raw range excess MSE.',
        interpretation='Frozen versus raw25 isolates additional training with the preceding objective; paired raw/deployed arms isolate loss handling at fixed difference weight; 0/1/25 within each row isolates continued mass-difference supervision. The common checkpoint already learned mass differences; this does not replace the from-initialization 0/25 ablation.',
        selection='The final deployed1 model is frozen before this ablation. No additional selection from test or measured roads.'))
    for deployed in [False,True]:
        for weight in [0,1,25]:train(weight,deployed)
    dump(DEST/'frozen.json',dict(sha256=sha(FINAL_PATH),validation=score(FINAL_PATH),test=test_score(FINAL_PATH)))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
