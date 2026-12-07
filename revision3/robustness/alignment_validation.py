"""Same eight original shifted-preview roads, with recorded timestamps available."""
from predictor_sensitivity import *

def main(current=False):
    folder=OUT/'final_check/alignment' if current else DEST/'alignment_original';folder.mkdir(parents=True,exist_ok=True);rows=[]
    cases={'exact':dict(),'uncompensated':dict(road_shift=-2,preview_shift=-2),
           'aligned':dict(road_shift=-2,preview_shift=-2,aligned=True)}
    for identity in range(4500,4508):
        r=core.road_profile('multisine',identity)[1]
        for case,kw in cases.items():
            for kind in ['NN','MPC']:
                tr=run(r,600,300,identity,'prior',kind=kind,velocity_sd=0.,observer_scale=.1 if current else .2,**kw)
                np.savez_compressed(folder/f'{identity}_{case}_{kind}.npz',**tr)
                rows.append(dict(road_id=identity,case=case,method=kind,**measure(tr)))
                if case=='uncompensated' and current:
                    old=np.load(OUT/f'final/uniform_common_shift/{identity}_{kind}.npz')
                    assert np.max(abs(tr['u']-old['u']))<1e-8
    csvwrite(folder/'per_road.csv',rows)
    dump(folder/'summary.json',[dict(case=c,method=m,acc_rms=float(np.mean([r['acc_rms'] for r in rows if r['case']==c and r['method']==m])),
        stage_cost=float(np.mean([r['stage_cost'] for r in rows if r['case']==c and r['method']==m]))) for c in cases for m in ['NN','MPC']])
    print(json.loads((folder/'summary.json').read_text()),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--current',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=1):main(a.current)
