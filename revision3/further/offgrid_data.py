"""Independent teacher queries at masses absent from the training grid."""
from environment import *
import ablation
MASSES=np.array([255.,285.,315.,345.])

def main():
    old=np.load(ablation.OLD);out={}
    dump(RESULTS/'offgrid_protocol.json',dict(masses=MASSES.tolist(),selection='Every fourth paired validation/test state, fixed before evaluation; no new training labels.',samples_per_split=1000,teacher='Same force-constrained QP at each exact intermediate mass; warm starts, tolerance 1e-7.'))
    for split in ['validation','test']:
        x=old[split+'_x'][::4,0,:-1];y=[];interp=[]
        qps={m:AdaptiveMPC(m) for m in MASSES}
        grid_y=old[split+'_y'][::4]*500
        for i,row in enumerate(x):
            y.append([qps[m].solve(row[:4],row[4:]) for m in MASSES])
            interp.append([np.interp(m,GRID,grid_y[i]) for m in MASSES])
        out.update({split+'_x':x,split+'_y':np.array(y),split+'_teacher_interpolated':np.array(interp),split+'_nominal_y':grid_y[:,3],split+'_scenario':old[split+'_scenario'][::4]})
        print('off-grid teachers',split,flush=True)
    np.savez_compressed(RESULTS/'offgrid_data.npz',masses=MASSES,**out)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
