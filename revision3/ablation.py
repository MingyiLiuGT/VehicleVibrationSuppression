"""Matched 0/25 loss ablation, identical initialization/data/order/budget.

Both stages are retrained; neither arm starts from a difference-loss checkpoint.
The final epoch is used in both arms, avoiding checkpoint-selection differences.
"""
from runtime import *
from physics import GRID
from mass_controller import MassConditionedPolicy
from experiments import simulate,summarize
from threadpoolctl import threadpool_limits
import time,argparse
OUT=RESULTS/'ablation';OUT.mkdir(exist_ok=True)
OLD=ROOT/'results/mass_optimization/paired_dense/paired_dataset.npz'
EXTRA=ROOT/'results/road_coverage/dataset.npz'

def center(x):
 x=x.copy();mean=x[:,4:].mean(1);x[:,0]-=mean;x[:,2]-=mean;x[:,4:]-=mean[:,None];return x

def forward(x,w,b):
 a=[x]
 for wi,bi in zip(w[:-1],b[:-1]):a.append(np.maximum(a[-1]@wi+bi,0))
 return a[-1]@w[-1]+b[-1],a

def score(x,y,w,b):
 p,_=forward(x,w,b);v=np.clip(p,-1,1);de=(v-v[:,3,None])-(y-y[:,3,None]);mask=np.arange(8)!=3
 return dict(action_rmse_N=float(500*np.sqrt(np.mean((v-y)**2))),difference_rmse_N=float(500*np.sqrt(np.mean(de[:,mask]**2))))

def train(weight):
 old=np.load(OLD);extra=np.load(EXTRA);base=np.load(ROOT/'results/models/policy.npz')
 raw=old['train_x'][:,0,:-1];mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-6)
 w=[base['w0'][:-1].copy()*(scale/base['scale'][:-1])[:,None],base['w1'].copy(),np.repeat(base['w2'],8,axis=1)]
 b=[base['b0'].copy()+(mean-base['mean'][:-1])/base['scale'][:-1]@base['w0'][:-1]+(300-base['mean'][-1])/base['scale'][-1]*base['w0'][-1],base['b1'].copy(),np.repeat(base['b2'],8)]
 hist=[];start=time.perf_counter()
 for stage,epochs,seed in [(1,1100,17001),(2,800,23001)]:
  rng=np.random.default_rng(seed)
  if stage==1:
   # Match the random draws consumed by initialization in train_mass_heads.py.
   for i,j in [(34,128),(128,128),(128,8)]:rng.normal(0,np.sqrt(2/i),(i,j))
  params=w+b;mom=[np.zeros_like(p) for p in params];vel=[np.zeros_like(p) for p in params];step=0
  raw1=raw if stage==1 else center(raw);raw2=center(extra['train_x']);x1=(raw1-mean)/scale;y1=old['train_y'];y2=extra['train_y']
  for epoch in range(1,epochs+1):
   order=rng.permutation(len(raw));extra_order=rng.choice(len(raw2),len(raw),replace=True) if stage==2 else None
   lr=(.001*(.3 if epoch>500 else 1)*(.3 if epoch>1000 else 1)) if stage==1 else (.0001*(.3 if epoch>400 else 1)*(.3 if epoch>650 else 1))
   for st in range(0,len(order),128):
    ids=order[st:st+128]
    if stage==1:x=x1[ids];y=y1[ids];ww=1.
    else:
     jj=extra_order[st:st+128];sign=rng.choice([-1.,1.],size=(len(ids)+len(jj),1));x=(np.r_[raw1[ids],raw2[jj]]*sign-mean)/scale;y=np.r_[y1[ids],y2[jj]]*sign;ww=np.r_[np.ones(len(ids)),np.full(len(jj),4.)][:,None]
    pred,a=forward(x,w,b);v=np.clip(pred,-1,1);delta=(v-v[:,3,None])-(y-y[:,3,None]);gd=2*weight*delta/pred.size;gd[:,3]-=gd.sum(1);grad=ww*(2*(pred-y)/pred.size+gd*((pred>-1)&(pred<1)))
    gw=[None]*3;gb=[None]*3
    for j in [2,1,0]:
     gw[j]=a[j].T@grad+1e-7*w[j];gb[j]=grad.sum(0)
     if j:grad=(grad@w[j].T)*(a[j]>0)
    step+=1
    for par,mo,ve,g in zip(params,mom,vel,gw+gb):
     mo*=.9;mo+=.1*g;ve*=.999;ve+=.001*g*g;par-=lr*(mo/(1-.9**step))/(np.sqrt(ve/(1-.999**step))+1e-8)
   if epoch%100==0 or epoch==epochs:
    xx=old['validation_x'][:,0,:-1];xx=center(xx) if stage==2 else xx
    sc=score((xx-mean)/scale,old['validation_y'],w,b);hist.append(dict(stage=stage,epoch=epoch,**sc));print('ablation',weight,stage,epoch,sc,'seconds',round(time.perf_counter()-start,1),flush=True)
  np.savez(OUT/f'stage{stage}_lambda{weight}_unfolded.npz',mean=mean,scale=scale,grid=GRID,**{f'w{i}':v for i,v in enumerate(w)},**{f'b{i}':v for i,v in enumerate(b)})
 # Fold height centering, identical to the final policy implementation.
 aa=np.r_[np.zeros(4),np.full(30,1/30)];cc=np.r_[1.,0.,1.,0.,np.ones(30)];oldw=w[0]/scale[:,None];neww=oldw-aa[:,None]*(cc@oldw)[None,:];w[0]=scale[:,None]*neww;b[0]+=mean@(neww-oldw)
 path=OUT/f'policy_lambda{weight}.npz';np.savez(path,mean=mean,scale=scale,grid=GRID,**{f'w{i}':v for i,v in enumerate(w)},**{f'b{i}':v for i,v in enumerate(b)})
 report=dict(weight=weight,seconds=time.perf_counter()-start,test=score((old['test_x'][:,0,:-1]-mean)/scale,old['test_y'],w,b),expanded_validation=score((extra['validation_x']-mean)/scale,extra['validation_y'],w,b),sha256=sha(path))
 dump(OUT/f'report_lambda{weight}.json',report);csvwrite(OUT/f'history_lambda{weight}.csv',hist)
 return report

def main():
 dump(OUT/'protocol.json',dict(weights=[0,25],architecture=[34,128,128,8],stages=[1100,800],batch_size=128,initialization='Both arms identically initialized from baseline at 300 kg before any paired training.',selection='Final epoch in each stage, no early stopping or test selection.',data_sha256={str(f.relative_to(ROOT)):sha(f) for f in [OLD,EXTRA]},evaluation='Same paired held-out actions; same broad roads; true mass first, fixed mass reference. Physical payload and inertial switch separately.',preprocessing='Identical normalization, preview centering and sign augmentation in stage 2.'))
 for weight in [0,25]:
  if not (OUT/f'report_lambda{weight}.json').exists():train(weight)
 rows=[]
 for weight in [0,25]:
  for physical in [False,True]:
   for family in ['sine','multisine','bump','measured','low','flat']:
    for mass in [200,420]:
     rows+=simulate(family,mass,'switch',physical,OUT/f'policy_lambda{weight}.npz',modes=['fixed','oracle'],save=True,label=f'lambda{weight}')
   print('ablation closed loop',weight,physical,flush=True)
 csvwrite(OUT/'closed_loop.csv',rows);dump(OUT/'closed_loop_summary.json',summarize(rows))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
