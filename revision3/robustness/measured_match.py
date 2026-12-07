"""Same 300-kg measured profiles as the existing Figure 6 comparison."""
from study import *
from final_validation import FINAL,selected
from reference_observer import run
from parked_experiments import roads

def main():
    rr,ids,n=roads('measured');traces=[];rows=[]
    for road,identity in zip(rr,ids):
        tr=run(road,n,300,int(identity),'balanced',selected());traces.append(tr)
        rows.append(dict(road_id=int(identity),**metrics(tr,300,start=200)))
    np.savez_compressed(FINAL/'measured_matched.npz',**{k:np.stack([t[k] for t in traces]) for k in traces[0]},road_id=ids)
    csvwrite(FINAL/'measured_matched.csv',rows)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
