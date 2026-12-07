"""Replay the unified public interface against existing independent traces."""
from study import *
from controller import Controller
from controlled_tests import run
from residual_study import datasets
import time,gc

def main():
    c=Controller();pol=c.policy;errs=[];held=[];dynamic=[];count=0
    for family in ['sine','multisine','bump','measured','low','flat']:
        for mass in [255,345]:
            path=RESULTS/'parked_traces'/f'{family}_{mass}.npz'
            with np.load(path) as z:
                j=int(np.flatnonzero(z['method']=='calibrated')[0]);x=z['x'][0,j];u=z['u'][0,j];r=z['road_full'][0,j]
                used=float(z['mass_used'][0,j,0]);ref=z['reference'][0,j,0];c.prepare(used,ref)
                for k in range(len(u)):
                    force,raw=c.held_action(x[k],r[k:k+30]);f0,delta=c.components(x[k]-ref,r[k:k+30],used)
                    held.append(abs(force-u[k]));errs.append(abs(raw-(f0+delta)));count+=1
    for family,mass in [('sine',200),('multisine',420),('bump',200),('measured',420)]:
        path=BASE/f'results/final/dynamic/traces/centered_payload_{family}_switch_{mass}.npz'
        with np.load(path) as z:
            j=np.flatnonzero(z['mode']=='adaptive');x=z['x'][j];r=z['road'][j];u=z['u'][j]
            # The archive stores the causal estimate before controller clipping.
            mass_used=z['estimate'][j]
            for road_index in range(len(x)):
                for k in range(len(x[road_index])):
                    a=c.changing_load_action(x[road_index,k],r[road_index,k:k+30],mass_used[road_index,k])[0]
                    dynamic.append(abs(a-u[road_index,k]))
    # Independent states also cover both force saturation signs and off-grid masses.
    rng=np.random.default_rng(62001);xx=datasets('validation')[0][0][::4]
    for a in xx:
        m=float(rng.uniform(200,450));f0,delta=c.components(a[:4],a[4:],m)
        errs.append(abs(f0+delta-pol.action(a[:4],a[4:],m)[1]))
    report=dict(held_samples=count,changing_samples=len(dynamic),
        max_held_force_error_N=float(max(held)),max_changing_force_error_N=float(max(dynamic)),
        max_nominal_residual_identity_error_N=float(max(errs)),policy_sha256=sha(FINAL_PATH))
    assert max(report[k] for k in ['max_held_force_error_N','max_changing_force_error_N','max_nominal_residual_identity_error_N'])<1e-8,report
    dump(OUT/'interface_verification.json',dict(status='passed',**report));print(report)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
