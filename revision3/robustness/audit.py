"""Independent reconstruction of saved dynamics, actions and observer recursion."""
from study import *
from final_validation import FINAL,selected
from reference_observer import VelocityObserver
from driving_observer import DrivingObserver
import argparse

def main(calibration_only=False):
    final=EquilibriumPolicy(selected());old=EquilibriumPolicy(FINAL_PATH)
    worst={k:0. for k in ['dynamics','acceleration','applied_force','neural_raw','observer_step','observer_initial']}
    files=0;trajectories=0;minimum_contact=1.;max_force=0.
    def check(key,error,tol):
        value=float(np.max(abs(error)));worst[key]=max(worst[key],value);assert value<tol,(key,value)
    groups=[(FINAL/'parked_traces','held'),(OUT/'reference_final_traces','reference'),(OUT/'confirmation_traces','initial_observer')]
    if calibration_only:groups=[(FINAL/'calibration_traces','calibration')]
    for folder,group in groups:
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as z:d={k:z[k] for k in z.files}
            mass=float(d['mass']);ks=float(np.asarray(d.get('ks',core.KS)).flat[0]);preload=float(np.asarray(d.get('preload_error',0.)).flat[0]);x=d['x'];u=d['u'];road=d['road'];n=x.shape[-2]
            eq=equilibrium(mass,ks,preload);ad,bd,ed=core.discrete(mass,ks)
            pred=eq+(x-eq)@ad.T+u[...,None]*bd+road[...,None]*ed
            check('dynamics',pred[...,:-1,:]-x[...,1:,:],1e-11);check('dynamics',pred[...,-1,:]-d['final_x'],1e-11)
            acc=(-ks*(x[...,0]-x[...,2])-2000*(x[...,1]-x[...,3])+u+preload-(mass-300)*9.81)/mass
            check('acceleration',acc-d['acc'],1e-11);check('applied_force',u-np.clip(d['raw'],-500,500),1e-10)
            contact=340*9.81-200000*(x[...,2]-road);minimum_contact=min(minimum_contact,float(np.min(contact/((mass+40)*9.81))))
            max_force=max(max_force,float(np.max(abs(u))))
            for j,method in enumerate(d['method']):
                pol=old if method=='old_direct' else final
                state=d['controller_state'][:,j];rf=d['road_full'][:,j]
                preview=np.lib.stride_tricks.sliding_window_view(rf,30,axis=-1)[:,:n,:]
                if not str(method).startswith('mpc'):
                    raw=pol.predict(np.c_[state.reshape(-1,4),preview.reshape(-1,30),d['mass_used'][:,j].reshape(-1)]).reshape(state.shape[:-1])
                    check('neural_raw',raw-d['raw'][:,j],1e-8)
                observed=(group in ['held','calibration'] and method!='continuous') or str(method).endswith('observer')
                if observed:
                    for i in range(len(x)):
                        m=float(d['calibration_mass'][i,j]) if group in ['held','calibration'] else float(d['mass_used'][i,j,0]);m=float(np.clip(m,200,450))
                        ref=d['reference'][i,j,0] if group in ['held','calibration'] else d['reference'][i,j]
                        initial=d['observed_initial'][i,j] if group=='calibration' else d['initial'][i,j]
                        ob=VelocityObserver(m,initial-ref,'kalman') if group=='initial_observer' else DrivingObserver(m,initial-ref)
                        check('observer_initial',state[i,0]-ob.x,1e-12)
                        velocity=x[i,j][:,[1,3]]+(d['velocity_noise'][i,j] if group not in ['held','calibration'] else 0)
                        predicted=state[i]@ob.a.T+d['u'][i,j,:,None]*ob.b+road[i,j,:,None]*ob.e+(velocity-state[i]@ob.C.T)@ob.l.T
                        check('observer_step',predicted[:-1]-state[i,1:],1e-10)
            trajectories+=x.shape[0]*x.shape[1];files+=1
    # The factorial study and mass switches use time-dependent physical mass.
    for folder in ([] if calibration_only else [OUT/'contribution_traces',FINAL/'dynamic/traces']):
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as z:d={k:z[k] for k in z.files}
            physical='inertial' not in path.name;x=d['x'];u=d['u'];m=d['true_mass'];n=x.shape[1];road=d['road'][:,:n]
            gravity=(m-300)*9.81 if physical else 0.
            acc=(-20000*(x[...,0]-x[...,2])-2000*(x[...,1]-x[...,3])+u-gravity)/m
            check('acceleration',acc-d['acc'],1e-11);check('applied_force',u-np.clip(d['raw'],-500,500),1e-10)
            predicted=np.empty_like(x)
            for mass in np.unique(m):
                ad,bd,ed=core.discrete(float(mass));eq=equilibrium(float(mass)) if physical else np.zeros(4);mask=m==mass
                predicted[mask]=eq+(x[mask]-eq)@ad.T+u[mask,None]*bd+road[mask,None]*ed
            check('dynamics',predicted[:,:-1]-x[:,1:],1e-11);check('dynamics',predicted[:,-1]-d['final_x'],1e-11)
            if 'reference_mass' in d:
                state=x-equilibrium(d['reference_mass']);hm=d['mass_used']
            else:
                used=np.clip(d['estimate'],200,450);state=x-equilibrium(used) if physical else x
                hm=np.where(np.isin(d['mode'],['reference_only','adaptive_reference_only'])[:,None],300,used)
            previews=np.lib.stride_tricks.sliding_window_view(d['road'],30,axis=-1)[:,:n]
            raw=final.predict(np.c_[state.reshape(-1,4),previews.reshape(-1,30),hm.reshape(-1)]).reshape(u.shape)
            check('neural_raw',raw-d['raw'],1e-8)
            contact=340*9.81-200000*(x[...,2]-road);denom=(m+40)*9.81 if physical else 340*9.81
            minimum_contact=min(minimum_contact,float(np.min(contact/denom)));max_force=max(max_force,float(np.max(abs(u))))
            trajectories+=len(x);files+=1
    assert minimum_contact>0 and max_force<=500
    # Public held-load interface must reproduce the simulation, including the
    # predicted state; this exercises actual deployed preparation and stepping.
    from controller import Controller
    replay_samples=0
    for mass in ([] if calibration_only else [240,300,360]):
        with np.load(FINAL/f'parked_traces/multisine_{mass}.npz') as z:
            j=int(np.flatnonzero(z['method']=='calibrated')[0]);c=Controller(selected());c.prepare(float(z['calibration_mass'][0,j]),z['initial'][0,j],z['reference'][0,j,0])
            for k in range(len(z['u'][0,j])):
                u,raw=c.held_action(z['x'][0,j,k,[1,3]],z['road_full'][0,j,k:k+30])
                check('neural_raw',raw-z['raw'][0,j,k],1e-8);replay_samples+=1
    dump(OUT/('calibration_audit.json' if calibration_only else 'audit.json'),dict(status='passed',files=files,trajectories=trajectories,maximum_errors=worst,min_contact_ratio=minimum_contact,max_applied_force=max_force,public_interface_replay_samples=replay_samples,policy_sha256=sha(selected())))
    print('audit passed',files,trajectories,worst,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--calibration-only',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):main(args.calibration_only)
