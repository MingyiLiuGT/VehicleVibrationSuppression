"""Compare actual inference graphs; final whole-path timings stay unchanged."""
from study import *
from timing import FastPolicy
from residual_study import datasets
import time,gc,platform

class ReducedPolicy:
    def __init__(self,path):
        p=EquilibriumPolicy(path);z=np.load(path)
        self.w0=p.w[0]/p.scale[:,None];self.b0=p.b[0]-p.mean@self.w0
        self.w1,self.b1=p.w[1],p.b[1];self.w2=z['component_w']*500
        h=np.maximum(self.b0,0);h=np.maximum(h@self.w1+self.b1,0)
        self.b2=-h@self.w2;self.basis=np.vstack((np.ones(8),z['mass_basis']));self.grid=p.grid
    def action(self,x,r,m):
        h=np.maximum(np.r_[x,r]@self.w0+self.b0,0);h=np.maximum(h@self.w1+self.b1,0)
        v=h@self.w2+self.b2;hi=int(np.clip(np.searchsorted(self.grid,m,side='right'),1,7));lo=hi-1
        a=(m-self.grid[lo])/(self.grid[hi]-self.grid[lo]);mix=(1-a)*self.basis[:,lo]+a*self.basis[:,hi]
        return float(np.clip(v@mix,-500,500))

def main():
    old=EquilibriumPolicy(FINAL_PATH);compact=EquilibriumPolicy(OUT/'residual2.npz')
    ordinary=__import__('fair_networks').InputPolicy(RESULTS/'fair_networks/input_lambda25.npz')
    varying={'retained':FastPolicy(old),'compact':ReducedPolicy(OUT/'residual2.npz')}
    fixed={'retained':HeldPolicy(old,285,np.zeros(4)),
           'compact':HeldPolicy(compact,285,np.zeros(4)),
           'input25':ordinary.prepared(285,np.zeros(4))}
    x=datasets('validation')[0][0];rng=np.random.default_rng(63000);ix=rng.choice(len(x),5000);m=rng.uniform(200,450,5000)
    errors=[];rows=[];gc.disable()
    try:
        for mode,pp in [('held',fixed),('changing',varying)]:
            for p in pp.values():
                for k in range(100):
                    if mode=='held':p.action(x[k,:4],x[k,4:])
                    else:p.action(x[k,:4],x[k,4:],m[k])
            keys=list(pp)
            for k,i in enumerate(ix):
                for name in keys[k%len(keys):]+keys[:k%len(keys)]:
                    t=time.perf_counter_ns()
                    a=pp[name].action(x[i,:4],x[i,4:]) if mode=='held' else pp[name].action(x[i,:4],x[i,4:],m[k])
                    end=time.perf_counter_ns();rows.append(dict(mode=mode,model=name,call=k,microseconds=(end-t)/1000))
                    if mode=='changing' and name=='compact':errors.append(abs(a-compact.action(x[i,:4],x[i,4:],m[k])[0]))
    finally:gc.enable()
    csvwrite(OUT/'inference_samples.csv',rows);summ={}
    for mode,pp in [('held',fixed),('changing',varying)]:
        summ[mode]={}
        for name in pp:
            v=np.array([r['microseconds'] for r in rows if r['mode']==mode and r['model']==name]);summ[mode][name]=dict(mean_us=float(v.mean()),p95_us=float(np.percentile(v,95)),max_us=float(v.max()))
    assert max(errors)<1e-8
    dump(OUT/'inference_summary.json',dict(platform=platform.platform(),calls_per_path=5000,all_samples_retained=True,
        scope='Inference only, same features/masses and rotated order; the final manuscript whole-cycle measurements are unchanged.',
        compact_expansion_equivalence_N=max(errors),methods=summ))
    print(summ,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
