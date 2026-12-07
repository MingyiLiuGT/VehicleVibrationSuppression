"""Use the deployed predictor in every original NN/MPC road comparison."""
from study import *
from driving_observer import DrivingObserver

CASES=[('in_domain','sine',300.,0,0),('unseen_sine','unseen_sine',300.,0,1),
       ('unseen_mass','multisine',330.,0,2),('bump','bump',300.,0,3),
       ('preview_delay','multisine',300.,-2,5)]

def rollout(kind,identity,mass,shift,method,path,common_shift=False,**extra):
    t,road=core.road_profile(kind,identity,**extra);n=600
    pol=EquilibriumPolicy(path);held=HeldPolicy(pol,mass,np.zeros(4))
    ob=DrivingObserver(mass,np.zeros(4));qp=AdaptiveMPC(mass)
    a,b,e=core.discrete(mass);x=np.zeros(4)
    h={k:[] for k in ['x','u','raw','y','controller_state','preview','teacher']}
    for k in range(n):
        ids=np.clip(k+np.arange(30)+shift,0,len(road)-1)
        preview=road[ids] if method!='MPC_no_preview' else np.full(30,road[k])
        state=ob.x.copy();teacher=qp.solve(state,preview)
        u,raw=held.action(state,preview) if method=='NN' else (teacher,teacher)
        for key,value in [('x',x.copy()),('u',u),('raw',raw),('y',core.outputs(x,u,road[k],mass)),
                          ('controller_state',state),('preview',preview),('teacher',teacher)]:h[key].append(value)
        # Current road is the measured exogenous input already available to
        # the no-preview baseline. Future preview alignment is a separate input.
        ob.update(u,preview[0] if common_shift else road[k],x[[1,3]])
        x=a@x+b*u+e*road[k]
    tr={k:np.asarray(v) for k,v in h.items()}
    tr.update(t=t[:n],road=road[:n],road_full=road,mass=np.full(n,mass),estimate=np.full(n,mass),
              final_x=x,kkt=np.array([]))
    return tr

def main():
    from final_validation import FINAL,selected
    folder=FINAL/'uniform_traces';folder.mkdir(exist_ok=True);rows=[];actions=[]
    dump(FINAL/'uniform_protocol.json',dict(policy_sha256=sha(selected()),
        state_handling='All NN/MPC paths use the selected held-load predictor. Current road height is supplied separately from the shifted preview, as in the no-preview baseline. An additional common-input-shift experiment perturbs both channels.',
        baseline='Unchanged passive and FFPD trajectories; all forty original road cases retained. Exact nominal prediction matches direct state feedback to numerical precision.'))
    for group,kind,mass,shift,ci in CASES:
        targets=[];raw=[]
        for rep in range(8):
            identity=4000+ci*100+rep;extra=dict(frequency=3.4+.1*rep,amplitude=.018) if kind=='unseen_sine' else {}
            for method in ['NN','MPC','MPC_no_preview']:
                tr=rollout(kind,identity,mass,shift,method,selected(),**extra)
                rows.append(dict(group=group,seed=identity,method=method,**core.metrics(tr)))
                np.savez_compressed(folder/f'{group}_{identity}_{method}.npz',**tr)
                if method=='NN':targets.extend(tr['teacher']);raw.extend(tr['raw'])
        y=np.asarray(targets);r=np.asarray(raw);v=np.clip(r,-500,500);sat=abs(y)>=450;ex=np.maximum(abs(r)-500,0)
        actions.append(dict(group=group,rmse_N=float(np.sqrt(np.mean((y-v)**2))),
            sat_mae_N=float(np.mean(abs(y[sat]-v[sat]))),raw_over_pct=float(100*np.mean(ex>0)),
            mean_excess_N=float(ex[ex>0].mean()) if np.any(ex>0) else 0.,max_excess_N=float(ex.max()),applied_over_pct=float(100*np.mean(abs(v)>500))))
        print('uniform prediction',group,flush=True)
    for r in csv.DictReader((ROOT/'results/closed_loop.csv').open()):
        if r['group'] in [a[0] for a in CASES] and r['method'] in ['passive','FFPD']:
            rows.append({k:v if k in ['group','method'] else float(v) for k,v in r.items()})
    csvwrite(FINAL/'uniform_per_road.csv',rows);dump(FINAL/'uniform_action_errors.json',actions)
    folder=FINAL/'uniform_common_shift';folder.mkdir(exist_ok=True);common=[]
    for rep in range(8):
        for method in ['NN','MPC']:
            tr=rollout('multisine',4500+rep,300.,-2,method,selected(),common_shift=True)
            common.append(dict(group='common_shift',seed=4500+rep,method=method,**core.metrics(tr)))
            np.savez_compressed(folder/f'{4500+rep}_{method}.npz',**tr)
    csvwrite(folder/'per_road.csv',common)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
