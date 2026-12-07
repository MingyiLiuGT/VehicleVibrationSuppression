"""Factorial equilibrium/mass correction and causal-RLS contribution tests."""
from study import *
import experiments
from load_adaptation import stage_cost

MODES=['neither','reference_only','mass_only','both_true','reference_rls',
       'mass_rls','both_rls','true_reference_rls_mass']

def simulate(family,mass,schedule,path):
    road,ids,n,on,off=experiments.roads(family,mass);nm=len(MODES)
    rr=np.repeat(road,nm,axis=0);mode=np.tile(MODES,len(road));count=len(rr)
    initial_mass=mass if schedule=='constant' else 300.
    eq0=equilibrium(initial_mass);x=eq0+rr[:,0,None]*HEIGHT
    rngs=[np.random.default_rng(int(i)+810000) for i in ids]
    noise=np.repeat(np.array([g.normal(0,.05,n) for g in rngs]),nm,axis=0)
    theta=np.full(count,300/initial_mass);p=np.full(count,100.)
    policy=EquilibriumPolicy(path);lookup={m:core.discrete(m) for m in [300.,mass]}
    hist={k:np.empty((count,n,4)) if k=='x' else np.empty((count,n)) for k in ['x','u','raw','acc','mass_estimate','mass_used','reference_mass','true_mass']}
    ii=np.arange(count)
    for k in range(n):
        actual=mass if schedule=='constant' or on<=k<off else 300.
        est=np.clip(300/theta,200,450)
        refmass=np.where(np.isin(mode,['reference_only','both_true','true_reference_rls_mass']),actual,
                         np.where(np.isin(mode,['reference_rls','both_rls']),est,300.))
        headmass=np.where(np.isin(mode,['mass_only','both_true']),actual,
                          np.where(np.isin(mode,['mass_rls','both_rls','true_reference_rls_mass']),est,300.))
        state=x-equilibrium(refmass);hh=policy.heads(np.c_[state,rr[:,k:k+30]])
        hi=np.clip(np.searchsorted(GRID,headmass,side='right'),1,7);lo=hi-1;alpha=(headmass-GRID[lo])/(GRID[hi]-GRID[lo])
        raw=(1-alpha)*hh[ii,lo]+alpha*hh[ii,hi];u=np.clip(raw,-500,500)
        acc,_,_=body_outputs(x,u,rr[:,k],actual)
        for key,v in [('x',x),('u',u),('raw',raw),('acc',acc),('mass_estimate',est),('mass_used',headmass),('reference_mass',refmass),('true_mass',actual)]:hist[key][:,k]=v
        force=-core.KS*(x[:,0]-x[:,2])-core.CS*(x[:,1]-x[:,3])+u
        phi=force/300+9.81;y=acc+noise[:,k]+9.81;gain=p*phi/(.97+phi*phi*p);gate=abs(phi)>=.02
        theta=np.where(gate,np.clip(theta+gain*(y-phi*theta),300/480,300/180),theta)
        p=np.where(gate,np.clip((p-gain*phi*p)/.97,1e-8,1e4),p)
        ad,bd,ed=lookup[actual];eq=equilibrium(actual);x=eq+(x-eq)@ad.T+u[:,None]*bd+rr[:,k,None]*ed
    hist.update(road=rr,noise=noise,mode=mode,road_id=np.repeat(ids,nm),final_x=x)
    folder=OUT/'contribution_traces';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'{family}_{mass}_{schedule}.npz',**hist)
    start,stop=(on,off) if schedule=='switch' else (200 if family=='measured' else 0,n)
    rows=[]
    for i in range(count):
        for window,sl in [('whole',slice(start,stop)),('late',slice(max(start,stop-200),stop))]:
            state=hist['x'][i,sl];force=hist['u'][i,sl];acc=hist['acc'][i,sl];m=hist['true_mass'][i,sl];eq=equilibrium(m)
            travel=state[:,0]-state[:,2];dyn=travel-(eq[:,0]-eq[:,2]);tire=core.KT*(state[:,2]-eq[:,2]-rr[i,sl]);contact=340*9.81-core.KT*(state[:,2]-rr[i,sl])
            rows.append(dict(family=family,mass=mass,schedule=schedule,road_id=int(hist['road_id'][i]),mode=str(mode[i]),window=window,
                acc_rms=float(np.sqrt(np.mean(acc**2))),stage_cost=float(np.mean(stage_cost(acc,dyn,tire,force))),
                force_rms_N=float(np.sqrt(np.mean(force**2))),dynamic_travel_rms_mm=float(1000*np.sqrt(np.mean(dyn**2))),
                physical_travel_peak_mm=float(1000*np.max(abs(travel))),min_contact_ratio=float(np.min(contact/((m+40)*9.81))),
                saturation_pct=float(100*np.mean(abs(force)>=495)),mass_error_kg=float(np.mean(abs(hist['mass_estimate'][i,sl]-m)))))
    return rows

def main():
    choice=json.loads((OUT/'learning_selection.json').read_text());path=ROOT/choice['path'];rows=[]
    dump(OUT/'contributions_protocol.json',dict(modes=MODES,masses=[255,345],families=['multisine','bump','measured','low','flat'],
        schedules=['constant','switch'],policy_sha256=sha(path),initialization='All RLS arms start at the known settled initial mass with P=100; identical causal noise streams. This isolates continuous updates after initialization, independently of static weighing error.',
        reference='2x2 true-reference and true-mass factorial; three RLS substitutions plus true reference with estimated policy mass. True-reference arms are diagnostic oracles, not proposed causal measurements.',
        windows='Full loaded interval and final 2 s, no transient omission in the primary metric.',selection='Every profile in each named family is included.'))
    for family in ['multisine','bump','measured','low','flat']:
        for mass in [255,345]:
            for schedule in ['constant','switch']:rows+=simulate(family,mass,schedule,path)
            csvwrite(OUT/'contributions.csv',rows);print('contribution',family,mass,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
