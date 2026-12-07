"""Matched mass-input network, with the same paired data and training schedules.

Architecture comparisons use the independently matched eight-output arms,
not the historically selected final checkpoint. All endpoints are retained.
"""
from environment import *
import ablation
import time, argparse
OUT = RESULTS / 'fair_networks'
OUT.mkdir(exist_ok=True)


class InputPolicy:
    def __init__(self, path):
        z=np.load(path);self.mean=z['mean'];self.scale=z['scale']
        self.w=[z[f'w{i}'] for i in range(3)];self.b=[z[f'b{i}'] for i in range(3)]
        self.grid=GRID
    def predict(self, x):
        h=(np.asarray(x)-self.mean)/self.scale
        for w,b in zip(self.w[:-1],self.b[:-1]):h=np.maximum(h@w+b,0)
        return (h@self.w[-1]+self.b[-1])[...,0]*500
    def action(self,x,r,m):
        m=float(np.clip(m,200,450));zero=np.r_[np.zeros(34),m]
        raw=float(self.predict(np.r_[x,r,m])-self.predict(zero))
        return float(np.clip(raw,-500,500)),raw
    def prepared(self,m,reference):
        return InputHeld(self,m,reference)


class InputHeld:
    def __init__(self,p,m,reference):
        m=float(np.clip(m,200,450));self.w0=p.w[0][:-1]/p.scale[:-1,None]
        offset=p.mean[:-1].copy();offset[:4]+=reference
        self.b0=p.b[0]-offset@self.w0+(m-p.mean[-1])/p.scale[-1]*p.w[0][-1]
        self.w1,self.b1=p.w[1],p.b[1]
        self.w2=p.w[2][:,0]*500;self.b2=float(p.b[2][0]*500-p.predict(np.r_[np.zeros(34),m]))
    def action(self,x,r):
        h=np.maximum(np.r_[x,r]@self.w0+self.b0,0);h=np.maximum(h@self.w1+self.b1,0)
        raw=float(h@self.w2+self.b2);return float(np.clip(raw,-500,500)),raw


def features(x):
    return np.concatenate((np.repeat(x[:,None,:],8,axis=1),np.broadcast_to(GRID[None,:,None],(len(x),8,1))),axis=2).reshape(-1,35)


def score(raw,y,w,b,mean,scale,correct=True):
    pred,_=ablation.forward((features(raw)-mean)/scale,w,b)
    pred=pred.reshape(-1,8)
    if correct:
        z,_=ablation.forward((features(np.zeros((1,34)))-mean)/scale,w,b);pred-=z.reshape(1,8)
    v=np.clip(pred,-1,1);delta=(v-v[:,3,None])-(y-y[:,3,None])
    return dict(action_rmse_N=float(500*np.sqrt(np.mean((v-y)**2))),
                difference_rmse_N=float(500*np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))))


def train(weight):
    old=np.load(ablation.OLD);low=np.load(ablation.EXTRA);high=np.load(BASE/'results/wheelhop/dataset.npz')
    raw0=old['train_x'][:,0,:-1];base=np.load(ROOT/'results/models/policy.npz')
    mean=np.r_[raw0.mean(0),300.];scale=np.r_[np.maximum(raw0.std(0),1e-6),100.]
    w0=base['w0'][:-1].copy()*(scale[:-1]/base['scale'][:-1])[:,None]
    b0=base['b0'].copy()+(mean[:-1]-base['mean'][:-1])/base['scale'][:-1]@base['w0'][:-1]+(300-base['mean'][-1])/base['scale'][-1]*base['w0'][-1]
    w=[np.vstack((w0,np.zeros((1,128)))),base['w1'].copy(),base['w2'].copy()]
    b=[b0,base['b1'].copy(),base['b2'].copy()]
    start=time.perf_counter();history=[]
    for stage,epochs,seed in [(1,1100,17001),(2,800,23001),(3,300,49000)]:
        rng=np.random.default_rng(seed)
        if stage==1:
            for i,j in [(34,128),(128,128),(128,8)]:rng.normal(0,np.sqrt(2/i),(i,j))
        raw=[raw0] if stage==1 else [ablation.center(raw0),ablation.center(low['train_x'])]
        labels=[old['train_y']] if stage==1 else [old['train_y'],low['train_y']]
        if stage==3:raw.append(ablation.center(high['train_x']));labels.append(high['train_y'])
        params=w+b;mom=[np.zeros_like(p) for p in params];vel=[np.zeros_like(p) for p in params];step=0
        for epoch in range(1,epochs+1):
            order=rng.permutation(len(raw0));idxs=[order]+[rng.choice(len(a),len(order),replace=True) for a in raw[1:]]
            lr=(.001*(.3 if epoch>500 else 1)*(.3 if epoch>1000 else 1)) if stage==1 else (.0001*(.3 if epoch>400 else 1)*(.3 if epoch>650 else 1)) if stage==2 else (.00003 if epoch<=200 else .000009)
            for st in range(0,len(order),128):
                inds=[a[st:st+128] for a in idxs];n=len(inds[0]);xx=np.concatenate([a[ii] for a,ii in zip(raw,inds)]);y=np.concatenate([a[ii] for a,ii in zip(labels,inds)])
                if stage>1:
                    sign=rng.choice([-1.,1.],size=(len(xx),1));xx*=sign;y*=sign
                x=(features(xx)-mean)/scale
                pred,a=ablation.forward(x,w,b);v=np.clip(pred.reshape(-1,8),-1,1)
                delta=(v-v[:,3,None])-(y-y[:,3,None]);gd=2*weight*delta/v.size;gd[:,3]-=gd.sum(1)
                ww=np.repeat([1.]+[4.]*(len(raw)-1),n)[:,None]
                gp=ww*(2*(pred.reshape(-1,8)-y)/v.size+gd*((pred.reshape(-1,8)>-1)&(pred.reshape(-1,8)<1)))
                grad=gp.reshape(-1,1);gw=[None]*3;gb=[None]*3
                for j in [2,1,0]:
                    gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
                    if j:grad=(grad@w[j].T)*(a[j]>0)
                step+=1
                for par,mo,ve,g in zip(params,mom,vel,gw+gb):
                    mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g
                    par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
            if epoch%100==0 or epoch==epochs:
                val=old['validation_x'][:,0,:-1];val=ablation.center(val) if stage>1 else val
                sc=score(val,old['validation_y'],w,b,mean,scale)
                history.append(dict(stage=stage,epoch=epoch,**sc))
                print('input',weight,stage,epoch,sc,'seconds',round(time.perf_counter()-start,1),flush=True)
        np.savez(OUT/f'input_lambda{weight}_stage{stage}.npz',mean=mean,scale=scale,grid=GRID,**{f'w{i}':v for i,v in enumerate(w)},**{f'b{i}':v for i,v in enumerate(b)})
    aa=np.r_[np.zeros(4),np.full(30,1/30),0.];cc=np.r_[1.,0.,1.,0.,np.ones(30),0.]
    oldw=w[0]/scale[:,None];neww=oldw-aa[:,None]*(cc@oldw)[None,:];w[0]=scale[:,None]*neww;b[0]+=mean@(neww-oldw)
    path=OUT/f'input_lambda{weight}.npz';np.savez(path,mean=mean,scale=scale,grid=GRID,**{f'w{i}':v for i,v in enumerate(w)},**{f'b{i}':v for i,v in enumerate(b)})
    report=dict(weight=weight,seconds=time.perf_counter()-start,sha256=sha(path),parameters=sum(v.size for v in w+b))
    for key,x,y in [('paired_validation',old['validation_x'][:,0,:-1],old['validation_y']),('low_validation',low['validation_x'],low['validation_y']),('high_validation',high['validation_x'],high['validation_y'])]:report[key]=score(x,y,w,b,mean,scale)
    dump(OUT/f'input_lambda{weight}_report.json',report);csvwrite(OUT/f'input_lambda{weight}_history.csv',history)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('weight',type=int,choices=[0,25]);args=parser.parse_args()
    dump(OUT/'protocol.json',dict(architecture=[35,128,128,1],counterpart=[34,128,128,8],weights=[0,25],epochs=[1100,800,300],
        initialization='Identical nominal-300-kg baseline function; input mass row starts at zero; eight-output initialization repeats nominal output.',
        matches='Paired states and all eight labels, normalization, batch order, augmentations, Adam, weight decay, learning rates and final-epoch retention match the archived eight-output ablation.',
        deployment='Common height invariance; subtract each mass-dependent zero-input response; specialize held mass in first-layer bias.',
        selection='Architecture research only. Validation and separately generated development roads decide changes, never final road tests.'))
    with threadpool_limits(limits=1):train(args.weight)
