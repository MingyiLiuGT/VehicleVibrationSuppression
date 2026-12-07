"""Independent reconstruction of the final sensitivity and training comparisons."""
from study import *
from reference_observer import VelocityObserver
from predictor_sensitivity import DEST,discrete,measure
from refinement_ablation import DEST as LEARNING
from controller import Controller
from load_adaptation import stage_cost

def main():
    worst={k:0. for k in ['dynamics','acceleration','neural_raw','predictor','metrics','public_alignment']}
    counts={'sensitivity':0,'learning':0,'alignment':0};p=EquilibriumPolicy(OUT/'nominal1.npz');public_samples=0
    def check(k,d,tol=1e-8):
        worst[k]=max(worst[k],float(np.max(abs(d))));assert worst[k]<tol,(k,worst[k])
    records=list(csv.DictReader((DEST/'confirmation.csv').open()));index={(r['family'],int(float(r['mass'])),r['condition'],int(r['road_id']),r['method']):r for r in records}
    mincontact=1.;maxforce=0.
    for path in sorted((DEST/'traces').glob('*.npz')):
        family,mm,label=path.stem.split('_',2)
        with np.load(path) as d:
            mass=float(d['mass']);ks=float(d['ks']);cs=float(d['cs']);kt=float(d['kt']);a,b,e=discrete(mass,ks,cs,kt)
            for i,identity in enumerate(d['road_id']):
                for j,kind in enumerate(d['method']):
                    x,u,acc,state,velocity,rin,preview,eq=[d[k][i,j] for k in ['x','u','acc','controller_state','velocity','road_input','preview','eq']]
                    road=d['road'][i];used=float(d['mass_used'][i,j,0]);ob=VelocityObserver(used,d['initial'][i,j]-d['reference'][i,j],'robust')
                    xn=eq+(x-eq)@a.T+u[:,None]*b+road[:,None]*e
                    check('dynamics',xn[:-1]-x[1:]);check('dynamics',xn[-1]-d['final_x'][i,j])
                    aa=(-ks*(x[:,0]-x[:,2])-cs*(x[:,1]-x[:,3])+u-(mass-300)*9.81)/mass
                    check('acceleration',aa-acc)
                    pred=state@ob.a.T+u[:,None]*ob.b+rin[:,None]*ob.e+(velocity-state@ob.C.T)@ob.l.T
                    check('predictor',state[0]-ob.x);check('predictor',pred[:-1]-state[1:])
                    if kind=='NN':check('neural_raw',p.predict(np.c_[state,preview,np.full(len(u),used)])-d['raw'][i,j])
                    check('neural_raw',u-np.clip(d['raw'][i,j],-500,500))
                    sl=slice(200 if family=='measured' else 0,None);xx=x[sl];uu=u[sl];rr=road[sl];ac=aa[sl]
                    travel=xx[:,0]-xx[:,2];dyn=travel-(eq[0]-eq[2]);tire=kt*(xx[:,2]-eq[2]-rr)
                    metric=dict(acc_rms=np.sqrt(np.mean(ac*ac)),stage_cost=np.mean(stage_cost(ac,dyn,tire,uu)),
                        force_rms=np.sqrt(np.mean(uu*uu)),travel_peak_mm=1000*max(abs(travel)),contact_min=np.min(1-tire/((mass+40)*9.81)),
                        state_error_mm=1000*np.sqrt(np.mean((state[sl,0]-(xx[:,0]-eq[0]))**2)),applied_peak_N=max(abs(uu)))
                    row=index[(family,int(mm),label,int(identity),str(kind))]
                    for k,v in metric.items():check('metrics',v-float(row[k]))
                    mincontact=min(mincontact,metric['contact_min']);maxforce=max(maxforce,max(abs(u)));counts['sensitivity']+=1
                    if kind=='NN' and i==0 and label=='aligned_lead20':
                        c=Controller();c.prepare(used,d['initial'][i,j],d['reference'][i,j],observer_scale=.2)
                        for k in range(len(u)):
                            received=d['road_full'][i][np.clip(k+np.arange(30)+2,0,len(d['road_full'][i])-1)]
                            uu,raw=c.held_action(velocity[k],received,preview_offset_s=.02)
                            check('public_alignment',uu-u[k]);check('public_alignment',raw-d['raw'][i,j,k]);public_samples+=1
    for path in sorted((LEARNING/'traces').glob('*.npz')):
        with np.load(path) as d:
            m=float(d['mass']);eq=equilibrium(m);a,b,e=core.discrete(m)
            for j,model in enumerate(d['model']):
                pol=EquilibriumPolicy(FINAL_PATH if model=='frozen' else LEARNING/f'{model}.npz')
                for i,identity in enumerate(d['road_id']):
                    x,u,r,ref=[d[k][i,j] for k in ['x','u','road','reference']]
                    xn=eq+(x-eq)@a.T+u[:,None]*b+r[:,None]*e
                    check('dynamics',xn[:-1]-x[1:]);check('dynamics',xn[-1]-d['final_x'][i,j])
                    acc=(-core.KS*(x[:,0]-x[:,2])-core.CS*(x[:,1]-x[:,3])+u-(m-300)*9.81)/m
                    check('acceleration',acc-d['acc'][i,j]);pv=np.lib.stride_tricks.sliding_window_view(d['road_full'][i,j],30)[:len(u)]
                    check('neural_raw',pol.predict(np.c_[x-ref,pv,np.full(len(u),m)])-d['raw'][i,j])
                    check('neural_raw',u-np.clip(d['raw'][i,j],-500,500));counts['learning']+=1
    for path in sorted((DEST/'alignment_original').glob('*.npz')):
        identity,case,kind=path.stem.split('_')
        with np.load(path) as d:
            counts['alignment']+=1
            if kind!='NN' or case!='aligned':continue
            c=Controller();c.prepare(300,np.zeros(4),np.zeros(4),observer_scale=.2)
            for k in range(len(d['u'])):
                received=d['road_full'][np.clip(k+np.arange(30)-2,0,len(d['road_full'])-1)]
                u,raw=c.held_action(d['velocity'][k],received,preview_offset_s=-.02)
                check('public_alignment',u-d['u'][k]);check('public_alignment',raw-d['raw'][k])
                public_samples+=1
    assert counts==dict(sensitivity=7200,learning=952,alignment=48),counts
    assert maxforce<=500
    dump(OUT/'final_round/audit.json',dict(status='passed',trajectories=counts,maximum_errors=worst,max_applied_force_N=maxforce,
        minimum_contact_in_stress_tests=mincontact,interpretation='Adverse stress cases are included; contact loss, if present, is reported rather than discarded.',
        public_timestamp_replay_samples=public_samples,policy_sha256=sha(OUT/'nominal1.npz')))
    print('Final study audit:',counts,worst,'minimum contact',mincontact,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
