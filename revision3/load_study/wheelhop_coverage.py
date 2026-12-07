"""Physically motivated synthetic coverage beyond the wheel-hop frequency.

No measured profile or final-road outcome selects these models. The existing
network is retained unless validation criteria and development cost both pass.
"""
from study_env import *
from load_adaptation import EquilibriumPolicy, HEIGHT
import ablation
import time

OUT=RESULTS/'wheelhop';OUT.mkdir(exist_ok=True)
GRID=np.array([200,240,270,300,330,360,420,450.])


def profile(seed):
    rng=np.random.default_rng(seed);t=np.arange(901)*.01
    f=np.exp(rng.uniform(np.log(.15),np.log(20),24));phase=rng.uniform(0,2*np.pi,24)
    r=np.sum(np.sin(2*np.pi*t[:,None]*f+phase)/f[None,:],axis=1)
    amplitude=float(np.exp(rng.uniform(np.log(.0005),np.log(.008))))
    r*=amplitude/np.sqrt(np.mean(r*r));r*=np.minimum(t/.4,1)**2
    r+=rng.uniform(-.03,.03)
    return r,dict(seed=seed,frequencies=f.tolist(),road_rms_m=amplitude)


def make_data():
    protocol=dict(train_ids=list(range(47000,47032)),validation_ids=list(range(48000,48008)),
        motivation='The original expanded training ends at 8 Hz, below the approximately 11.8 Hz wheel-hop frequency of the stated plant.',
        frequencies_hz=[.15,20],components=24,amplitude_spectrum='1/f',road_rms_m=[.0005,.008],
        selection='No measured roads. Final 300-epoch checkpoint. Require at least 10% new synthetic validation action-RMSE improvement, no more than 5% deterioration on either original validation split, and no more than 1% higher mean cost on the earlier 36000-series development roads.',
        loss_weights=[0,1,25],fine_tuning_epochs=300,learning_rate=[.00003,.000009],
        reuse='All previous weights and data retained. Identical added data/order/schedule for loss variants; only their inherited loss weight differs.')
    dump(OUT/'protocol.json',protocol)
    if (OUT/'dataset.npz').exists():return
    qps={m:AdaptiveMPC(m) for m in GRID};data={};scenarios=[]
    for split,seeds in [('train',protocol['train_ids']),('validation',protocol['validation_ids'])]:
        xx=[];yy=[];ids=[]
        for j,seed in enumerate(seeds):
            m=GRID[j%8];r,desc=profile(seed);desc.update(split=split,mass=float(m));scenarios.append(desc)
            ad,bd,ed=core.discrete(m);x=r[0]*HEIGHT
            for k in range(800):
                u=qps[m].solve(x,r[k:k+30])
                if k%4==0:
                    xx.append(np.r_[x,r[k:k+30]])
                    yy.append([qps[g].solve(x,r[k:k+30])/500 for g in GRID]);ids.append(seed)
                x=ad@x+bd*u+ed*r[k]
            print('coverage data',split,seed,flush=True)
        data[split+'_x']=np.array(xx);data[split+'_y']=np.array(yy);data[split+'_scenario']=np.array(ids)
    np.savez_compressed(OUT/'dataset.npz',**data);dump(OUT/'scenarios.json',scenarios)


def finetune(name,path,weight):
    start=time.perf_counter();z=np.load(path)
    mean,scale=z['mean'].copy(),z['scale'].copy()
    w=[z[f'w{i}'].copy() for i in range(3)];b=[z[f'b{i}'].copy() for i in range(3)]
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);new=np.load(OUT/'dataset.npz')
    raw=[ablation.center(old['train_x'][:,0,:-1]),ablation.center(low['train_x']),ablation.center(new['train_x'])]
    labels=[old['train_y'],low['train_y'],new['train_y']]
    params=w+b;mom=[np.zeros_like(p) for p in params];vel=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(49000);step=0;history=[]
    for epoch in range(1,301):
        order=rng.permutation(len(raw[0]));ii=[order,rng.choice(len(raw[1]),len(order),replace=True),rng.choice(len(raw[2]),len(order),replace=True)]
        lr=.00003 if epoch<=200 else .000009
        for st in range(0,len(order),128):
            selected=[v[st:st+128] for v in ii];n=len(selected[0]);sign=rng.choice([-1.,1.],size=(3*n,1))
            x=(np.concatenate([a[idx] for a,idx in zip(raw,selected)])*sign-mean)/scale
            y=np.concatenate([a[idx] for a,idx in zip(labels,selected)])*sign
            ww=np.repeat([1.,4.,4.],n)[:,None]
            pred,a=ablation.forward(x,w,b);v=np.clip(pred,-1,1)
            delta=(v-v[:,3,None])-(y-y[:,3,None]);gd=2*weight*delta/pred.size;gd[:,3]-=gd.sum(1)
            grad=ww*(2*(pred-y)/pred.size+gd*((pred>-1)&(pred<1)))
            gw=[None]*3;gb=[None]*3
            for j in [2,1,0]:
                gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
                if j:grad=(grad@w[j].T)*(a[j]>0)
            step+=1
            for par,mo,ve,g in zip(params,mom,vel,gw+gb):
                mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g
                par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
        if epoch%50==0:
            score=ablation.score((ablation.center(new['validation_x'])-mean)/scale,new['validation_y'],w,b)
            history.append(dict(epoch=epoch,**score));print('coverage train',name,epoch,score,flush=True)
    aa=np.r_[np.zeros(4),np.full(30,1/30)];cc=np.r_[1.,0.,1.,0.,np.ones(30)]
    oldw=w[0]/scale[:,None];neww=oldw-aa[:,None]*(cc@oldw)[None,:]
    w[0]=scale[:,None]*neww;b[0]+=mean@(neww-oldw)
    target=OUT/f'policy_{name}.npz'
    np.savez(target,mean=mean,scale=scale,grid=GRID,**{f'w{i}':a for i,a in enumerate(w)},**{f'b{i}':a for i,a in enumerate(b)})
    csvwrite(OUT/f'history_{name}.csv',history)
    report=dict(name=name,weight=weight,seconds=time.perf_counter()-start,initial_sha256=sha(path),sha256=sha(target))
    for key,x,y in [('original_validation',old['validation_x'][:,0,:-1],old['validation_y']),
                    ('expanded_validation',low['validation_x'],low['validation_y']),
                    ('wheelhop_validation',new['validation_x'],new['validation_y'])]:
        report[key]=ablation.score((x-mean)/scale,y,w,b)
    dump(OUT/f'report_{name}.json',report)


def main():
    make_data()
    paths={'final':(DEFAULT_POLICY,25),'lambda0':(PREVIOUS/'results/ablation/policy_lambda0.npz',0),
           'lambda1':(RESULTS/'loss_study/policy_lambda1.npz',1),'lambda25':(PREVIOUS/'results/ablation/policy_lambda25.npz',25)}
    for name,(path,weight) in paths.items():
        if not (OUT/f'report_{name}.json').exists():finetune(name,path,weight)
    # The deployment decision is made separately from validation/development
    # results. This script never evaluates a measured or final test road.


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
