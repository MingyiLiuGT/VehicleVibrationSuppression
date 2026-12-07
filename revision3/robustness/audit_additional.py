"""Audit original-road/preview and exact measured-profile final trajectories."""
from study import *
from final_validation import FINAL, selected
from driving_observer import DrivingObserver

def main():
    p=EquilibriumPolicy(selected());worst={k:0. for k in ['dynamics','outputs','neural_raw','observer','metrics','public_replay']}
    count=0;minimum=1.;maximum=0.
    def check(key,error):
        worst[key]=max(worst[key],float(np.max(abs(error))));assert worst[key]<1e-8,(key,worst[key])
    for folder,common in [(FINAL/'uniform_traces',False),(FINAL/'uniform_common_shift',True)]:
        rows=list(csv.DictReader((folder/'per_road.csv' if common else FINAL/'uniform_per_road.csv').open()))
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as z:d={k:z[k] for k in z.files}
            method='MPC_no_preview' if path.stem.endswith('MPC_no_preview') else path.stem.split('_')[-1]
            identity=next(int(v) for v in path.stem.split('_') if v.isdigit())
            m=float(d['mass'][0]);x=d['x'];u=d['u'];r=d['road'];state=d['controller_state'];ad,bd,ed=core.discrete(m)
            pred=x@ad.T+u[:,None]*bd+r[:,None]*ed
            check('dynamics',pred[:-1]-x[1:]);check('dynamics',pred[-1]-d['final_x'])
            y=np.array([core.outputs(xx,uu,rr,m) for xx,uu,rr in zip(x,u,r)]);check('outputs',y-d['y'])
            check('outputs',u-np.clip(d['raw'],-500,500))
            if method=='NN':check('neural_raw',p.predict(np.c_[state,d['preview'],d['mass']])-d['raw'])
            ob=DrivingObserver(m,np.zeros(4));input_r=d['preview'][:,0] if common else r
            pred=state@ob.a.T+u[:,None]*ob.b+input_r[:,None]*ob.e+(x[:,[1,3]]-state@ob.C.T)@ob.l.T
            check('observer',state[0]);check('observer',pred[:-1]-state[1:])
            metric=core.metrics(d);row=next(v for v in rows if int(float(v['seed']))==identity and v['method']==method)
            for key,v in metric.items():check('metrics',v-float(row[key]))
            minimum=min(minimum,metric['min_contact_ratio']);maximum=max(maximum,float(max(abs(u))));count+=1
            if method=='NN' and identity==4500:
                from controller import Controller
                c=Controller(selected());c.prepare(m,np.zeros(4),np.zeros(4))
                for k in range(len(u)):
                    _,raw=c.held_action(x[k,[1,3]],d['preview'][k],None if common else r[k])
                    check('public_replay',raw-d['raw'][k])
    with np.load(FINAL/'measured_matched.npz') as z:
        for i in range(len(z['u'])):
            d={k:z[k][i] for k in z.files};x=d['x'];u=d['u'];r=d['road'];ad,bd,ed=core.discrete(300.)
            pred=x@ad.T+u[:,None]*bd+r[:,None]*ed;check('dynamics',pred[:-1]-x[1:]);check('dynamics',pred[-1]-d['final_x'])
            acc=np.array([core.outputs(xx,uu,rr,300.)[0] for xx,uu,rr in zip(x,u,r)]);check('outputs',acc-d['acc'])
            previews=np.lib.stride_tricks.sliding_window_view(d['road_full'],30)[:len(u)]
            check('neural_raw',p.predict(np.c_[d['controller_state'],previews,np.full(len(u),300.)])-d['raw'])
            state=d['controller_state'];ob=DrivingObserver(300.,d['initial']-d['reference'])
            pred=state@ob.a.T+u[:,None]*ob.b+r[:,None]*ob.e+(x[:,[1,3]]-state@ob.C.T)@ob.l.T
            check('observer',state[0]-ob.x);check('observer',pred[:-1]-state[1:]);count+=1
    assert count==160 and minimum>0 and maximum<=500
    dump(OUT/'additional_audit.json',dict(status='passed',trajectories=count,maximum_errors=worst,
        min_contact_ratio=minimum,max_force=maximum,public_replay_samples=1200,policy_sha256=sha(selected())))
    print('Additional audit passed:',count,worst,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
