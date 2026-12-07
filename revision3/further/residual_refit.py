"""Test decoupled mass corrections without changing the nominal learned policy.

Only the last-layer mass corrections are fitted. The feature map and nominal
300 kg output remain fixed. Selection uses validation and development only.
"""
from environment import *
import ablation,time
OUT=RESULTS/'residual_refit';OUT.mkdir(exist_ok=True)

def hidden(p,x):
    h=(x-p.mean)/p.scale
    for w,b in zip(p.w[:-1],p.b[:-1]):h=np.maximum(h@w+b,0)
    return h

def main():
    dump(OUT/'protocol.json',dict(initial_sha256=sha(FINAL_PATH),epochs=250,learning_rate=1e-5,weight=25,
        method='Fix hidden features and nominal head. Optimize only residual mass output columns using zero-equilibrium features and paired actions.',
        acceptance='At least 10% paired-validation difference-RMSE improvement, no more than 2% action-RMSE degradation on any validation split, and no more than 1% mean development-cost increase. No final tests select the candidate.'))
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);high=np.load(BASE/'results/wheelhop/dataset.npz');pol=EquilibriumPolicy(FINAL_PATH)
    data=[(old['train_x'][:,0,:-1],old['train_y']),(low['train_x'],low['train_y']),(high['train_x'],high['train_y'])]
    h0=hidden(pol,np.zeros((1,34)));ff=[];yy=[]
    for x,y in data:
        ff.append(np.stack([hidden(pol,x)-h0,hidden(pol,-x)-h0]))
        yy.append(y)
    w=pol.w[-1].copy();mom=np.zeros_like(w);vel=np.zeros_like(w);rng=np.random.default_rng(52000);history=[];step=0;start=time.perf_counter()
    for epoch in range(1,251):
        order=rng.permutation(len(data[0][0]));inds=[order]+[rng.choice(len(a),len(order),replace=True) for a,b in data[1:]]
        for st in range(0,len(order),128):
            idx=[v[st:st+128] for v in inds];n=len(idx[0]);sgn=rng.integers(0,2,3*n)
            f=np.concatenate([a[sgn[j*n:(j+1)*n],ii] for j,(a,ii) in enumerate(zip(ff,idx))]);y=np.concatenate([a[ii] for a,ii in zip(yy,idx)])*(1-2*sgn[:,None])
            raw=f@w;v=np.clip(raw,-1,1);delta=(v-v[:,3,None])-(y-y[:,3,None]);gd=50*delta/raw.size
            grad=np.repeat([1.,4.,4.],n)[:,None]*(2*(raw-y)/raw.size+gd*((raw>-1)&(raw<1)))
            grad[:,3]=0;g=f.T@grad;step+=1;mom=.9*mom+.1*g;vel=.999*vel+.001*g*g
            w-=1e-5*(mom/(1-.9**step))/(np.sqrt(vel/(1-.999**step))+1e-8)
        if epoch%50==0:history.append(dict(epoch=epoch,training_loss=float(np.mean((raw-y)**2))));print('residual',epoch,flush=True)
    z=dict(np.load(FINAL_PATH));z['w2']=w;z['b2']=(-h0@w).ravel();path=OUT/'policy.npz';np.savez(path,**z)
    new=EquilibriumPolicy(path);report=dict(seconds=time.perf_counter()-start,sha256=sha(path))
    for key,x,y in [('paired',old['validation_x'][:,0,:-1],old['validation_y']),('low',low['validation_x'],low['validation_y']),('high',high['validation_x'],high['validation_y'])]:
        v=np.clip(new.heads(x)/500,-1,1);delta=(v-v[:,3,None])-(y-y[:,3,None]);report[key]=dict(action_rmse_N=float(500*np.sqrt(np.mean((v-y)**2))),difference_rmse_N=float(500*np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))))
    report['nominal_output_error_N']=float(np.max(abs(new.heads(old['validation_x'][:,0,:-1])[:,3]-pol.heads(old['validation_x'][:,0,:-1])[:,3])))
    dump(OUT/'validation.json',report);csvwrite(OUT/'history.csv',history);print(report,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
