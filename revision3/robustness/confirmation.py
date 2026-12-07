"""Frozen confirmation of learning and reference handling on all existing roads."""
from study import *
from reference_observer import run
from parked_experiments import roads,FAMILIES
import argparse

def main(observer='kalman',stem='confirmation'):
    decision=json.loads((OUT/'learning_selection.json').read_text());path=ROOT/decision['path']
    methods={'old_direct':(FINAL_PATH,'original','NN'),'new_direct':(path,'original','NN'),
             'new_observer':(path,observer,'NN'),'mpc_direct':(path,'original','MPC'),
             'mpc_observer':(path,observer,'MPC')}
    conditions=[('exact',0.,0.,0.,1.),('reference_plus',.2,.001,0.,1.),('reference_minus',-.2,.001,0.,1.),
                ('mass_plus',.2,.001,2.,1.),('mass_minus',.2,.001,-2.,1.),
                ('spring_plus',.2,.001,0.,1.05),('spring_minus',.2,.001,0.,.95)]
    if observer in ['robust','balanced']:conditions += [('noise_only',0.,.001,0.,1.),('reference_small_plus',.05,.001,0.,1.),
        ('reference_small_minus',-.05,.001,0.,1.),('spring_plus10',.2,.001,0.,1.1),('spring_minus10',.2,.001,0.,.9)]
    dump(OUT/(stem+'_protocol.json'),dict(learning_selection_sha256=sha(OUT/'learning_selection.json'),
        path=str(path.relative_to(ROOT)),methods={k:[str(v[0].relative_to(ROOT)),*v[1:]] for k,v in methods.items()},
        conditions=conditions,masses=[255,345],families=FAMILIES,
        scope='Exact and positive reference-error conditions use every road family. Sign and model-uncertainty tests use every measured, low and flat road. Full records retained; measured metrics exclude the existing 2 s run-in.',
        observer=f'Held-load velocity-innovation predictor, gain design {observer}; parameters and analytical selection in '+('final_check/selection.json.' if observer=='balanced' else 'observer_design.json.'),
        initialization='Stored reference enters the initial vibration state. Observer uses only road, applied force and noisy velocities after initialization. Same velocity measurements enter direct feedback.'))
    folder=OUT/(stem+'_traces');folder.mkdir(exist_ok=True);rows=[]
    for family in FAMILIES:
        rr,ids,steps=roads(family)
        for mass in [255,345]:
            for label,err,noise,dm,ksmult in conditions:
                if label not in ['exact','reference_plus'] and family not in ['measured','low','flat']:continue
                names=list(methods) if label in ['exact','reference_plus'] else ['new_direct','new_observer','mpc_direct','mpc_observer']
                stored=[]
                for road,identity in zip(rr,ids):
                    traces={}
                    for name in names:
                        p,method,kind=methods[name]
                        tr=run(road,steps,mass,int(identity),method,p,err,dm,core.KS*ksmult,noise,kind=kind)
                        metrics0=metrics(tr,mass,ks=core.KS*ksmult,start=200 if family=='measured' else 0)
                        rows.append(dict(condition=label,family=family,mass=mass,road_id=int(identity),method=name,
                            **metrics0,terminal_force_rms_N=float(np.sqrt(np.mean(tr['u'][-200:]**2)))))
                        traces[name]=tr
                    stored.append(traces)
                data={k:np.stack([[tr[m][k] for m in names] for tr in stored]) for k in stored[0][names[0]]}
                np.savez_compressed(folder/f'{family}_{mass}_{label}.npz',**data,method=np.array(names),road_id=ids,
                    mass=np.array(mass),reference_error_mm=np.array(err),mass_error_kg=np.array(dm),ks=np.array(core.KS*ksmult))
                csvwrite(OUT/(stem+'.csv'),rows)
            print('confirmation',family,mass,flush=True)
    summary=[]
    for condition in dict.fromkeys(r['condition'] for r in rows):
        for family in FAMILIES:
            for method in methods:
                group=[r for r in rows if r['condition']==condition and r['family']==family and r['method']==method]
                if not group:continue
                summary.append(dict(condition=condition,family=family,method=method,n=len(group),
                    **{k:float(np.mean([r[k] for r in group])) for k in ['acc_rms','stage_cost','force_rms_N','terminal_force_rms_N','dynamic_travel_rms_mm','tire_rms_N']},
                    min_contact_ratio=min(r['min_contact_ratio'] for r in group),max_physical_travel_mm=max(r['physical_travel_peak_mm'] for r in group)))
    dump(OUT/(stem+'_summary.json'),summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--robust',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):main('balanced','reference_final') if args.robust else main()
