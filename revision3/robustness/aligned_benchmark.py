"""Full held-load NN/MPC timing with nonzero road timestamp alignment."""
from study import *
from driving_observer import DrivingObserver
from preview_alignment import PreviewBuffer
from timing import stats
import time,gc,platform

def main(velocity_delay=0):
    dest=OUT/'final_check/timing';dest.mkdir(parents=True,exist_ok=True)
    p=EquilibriumPolicy(OUT/'nominal1.npz');held=HeldPolicy(p,300,np.zeros(4));rows=[];counter=0;error=0.
    for identity in [*range(4500,4508),4500]:
        with np.load(OUT/f'final_check/alignment/{identity}_aligned_NN.npz') as z:d={k:z[k] for k in z.files}
        q=AdaptiveMPC(300);names=['NN_aligned','MPC_aligned'];ob={m:DrivingObserver(300,np.zeros(4),delay=velocity_delay) for m in names};buf={m:PreviewBuffer(0.) for m in names}
        for _ in range(100):held.action(np.zeros(4),np.zeros(30));q.solve(np.zeros(4),np.zeros(30))
        for k in range(len(d['u'])):
            # The received frame itself is an acquired input; aligning it, copying
            # it into the buffer and correcting the predictor are timed equally.
            received=d['road_full'][np.clip(k+np.arange(30)-2,0,len(d['road_full'])-1)]
            for m in names[counter%2:]+names[:counter%2]:
                t0=time.perf_counter_ns();preview=buf[m].align(received,-.02);state=ob[m].x.copy();v=d['velocity'][max(0,k-velocity_delay)];t1=time.perf_counter_ns()
                u=held.action(state,preview)[0] if m=='NN_aligned' else q.solve(state,preview);t2=time.perf_counter_ns()
                ob[m].update(d['u'][k],preview[0],v);t3=time.perf_counter_ns()
                rows.append(dict(method=m,index=counter,preprocess_ms=(t1-t0+t3-t2)/1e6,model_update_ms=0.,solve_ms=(t2-t1)/1e6,total_ms=(t3-t0)/1e6))
                if m=='NN_aligned':error=max(error,abs(u-d['u'][k]))
            assert np.array_equal(ob[names[0]].x,ob[names[1]].x)
            counter+=1
            if counter==5000:break
        if counter==5000:break
    assert error<1e-8,error
    result=stats(rows);ratio=result['MPC_aligned']['total_ms']['mean']/result['NN_aligned']['total_ms']['mean']
    suffix='_velocity' if velocity_delay else ''
    csvwrite(dest/f'aligned{suffix}_samples.csv',rows);dump(dest/f'aligned{suffix}_summary.json',dict(methods=result,ratio=ratio,nn_replay_error=error,
        platform=platform.platform(),calls_per_path=5000,offset_s=-.02,velocity_delay_samples=velocity_delay,
        scope='Both complete held-load paths include finite-vector timestamp alignment, cache maintenance, state prediction and force computation on identical chronological input records. Preparation is outside the driving interval. One BLAS thread, rotated order, 100 warm-ups per sequence, all observations retained.'))
    print('Aligned complete-path mean ratio',ratio,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--velocity-delay',type=int,default=0);a=p.parse_args()
    gc.collect();gc.disable()
    try:
        with threadpool_limits(limits=1):main(a.velocity_delay)
    finally:gc.enable()
