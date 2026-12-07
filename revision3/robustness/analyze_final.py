"""Compute every revised manuscript value from retained road-level outcomes."""
from study import *
from final_validation import FINAL,selected
from learning import score as learning_score
import ablation

TEXT={'model','method','family','group','condition','schedule','mode','window'}
def read(path):return [{k:(v if k in TEXT else float(v)) for k,v in r.items()} for r in csv.DictReader(Path(path).open())]
def avg(rows,key,**where):return float(np.mean([r[key] for r in rows if all(r[k]==v for k,v in where.items())]))
def action_scores(target,raw):
    applied=np.clip(raw,-500,500);ex=np.maximum(abs(raw)-500,0);sat=abs(target)>=450
    return dict(rmse_N=float(np.sqrt(np.mean((target-applied)**2))),sat_mae_N=float(np.mean(abs(target[sat]-applied[sat]))),
        raw_over_pct=float(100*np.mean(ex>0)),mean_excess_N=float(np.mean(ex[ex>0])) if np.any(ex>0) else 0.,max_excess_N=float(ex.max()))

def main():
    p=EquilibriumPolicy(selected());z=np.load(ROOT/'results/dataset.npz');s=action_scores(500*z['test_y'],p.predict(z['test_x']))
    paired=np.load(ablation.OLD);grid_raw=p.heads(paired['test_x'][:,0,:-1]);pa=action_scores(500*paired['test_y'],grid_raw)
    err=np.clip(grid_raw,-500,500)-500*paired['test_y'];pa['difference_rmse_N']=float(np.sqrt(np.mean((err-err[:,3,None])[:,np.arange(8)!=3]**2)))
    parked=read(FINAL/'parked_per_road.csv');primary=[r for r in parked if 240<=r['mass']<=360];uniform=read(FINAL/'uniform_per_road.csv')
    masses=sorted({r['mass'] for r in primary});families=['sine','multisine','bump','measured','low','flat']
    out=dict(policy_sha256=sha(selected()),primary_masses=masses,original_test_actions=s,paired_test_actions=pa,uniform=[],parked=[],by_mass=[])
    for group in ['in_domain','unseen_sine','unseen_mass','bump','preview_delay']:
        out['uniform'].append(dict(group=group,**{m:avg(uniform,'acc_rms',group=group,method=m) for m in ['passive','FFPD','MPC_no_preview','MPC','NN']}))
    for f in families:
        a={m:avg(primary,'acc_rms',family=f,method=m) for m in ['fixed','calibrated','continuous','true','mpc_calibrated']}
        out['parked'].append(dict(family=f,**a,cost_ratio=avg(primary,'stage_cost',family=f,method='calibrated')/max(avg(primary,'stage_cost',family=f,method='mpc_calibrated'),1e-25)))
        for mass in sorted({r['mass'] for r in parked}):
            a={m:avg(parked,'acc_rms',family=f,mass=mass,method=m) for m in ['fixed','calibrated','continuous','true','mpc_calibrated']}
            cost=avg(parked,'stage_cost',family=f,mass=mass,method='calibrated')/max(avg(parked,'stage_cost',family=f,mass=mass,method='mpc_calibrated'),1e-25)
            out['by_mass'].append(dict(family=f,mass=mass,**a,cost_ratio=cost,rms_gain_pct=100*(1-a['calibrated']/a['fixed']) if a['fixed']>1e-15 else 0.,cal_vs_true_pct=100*(a['calibrated']/a['true']-1) if a['true']>1e-15 else 0.))
    for label,group in [('main',primary),('extended',[r for r in parked if r['mass'] in [200,420]])]:
        rows=[r for r in group if r['method']=='calibrated']
        out[label+'_contact_min']=min(r['min_contact_ratio'] for r in rows);out[label+'_travel_peak_mm']=max(r['physical_travel_peak_mm'] for r in rows)
        mset={r['mass'] for r in group}
        for key,ff in [('cost',families[:3]),('measured_cost',['measured'])]:
            a=[r['cost_ratio'] for r in out['by_mass'] if r['family'] in ff and r['mass'] in mset]
            out[label+'_'+key+'_ratio_range']=[min(a),max(a)]
    out['calibration_rms_error_pct_max']=max(abs(r['cal_vs_true_pct']) for r in out['by_mass'] if r['family'] in families[:4] and r['mass'] in masses)
    t=json.loads((FINAL/'timing/summary.json').read_text());tm=t['methods']
    out['timing_ratios']={mode:tm[mpc]['total_ms']['mean']/tm[nn]['total_ms']['mean'] for mode,mpc,nn in [('held','MPC_held','NN_held'),('adaptive','MPC_reuse','NN_adaptive')]}
    out['reference']=json.loads((OUT/'reference_final_summary.json').read_text())
    dynamic=json.loads((FINAL/'dynamic/summary.json').read_text());out['dynamic']=dynamic
    dynamic_rows=list(csv.DictReader((FINAL/'dynamic/per_road.csv').open()))
    out['dynamic_adaptive_travel_peak_mm']=max(float(r['travel_peak_mm']) for r in dynamic_rows if r['interpretation']=='payload' and r['mode']=='adaptive' and r['window']=='whole')
    c=read(OUT/'contributions.csv');out['contributions']=[]
    for schedule in ['constant','switch']:
        for family in families[1:]:
            for mode in dict.fromkeys(r['mode'] for r in c):
                out['contributions'].append(dict(schedule=schedule,family=family,mode=mode,**{key:avg(c,key,schedule=schedule,family=family,mode=mode,window='whole') for key in ['acc_rms','stage_cost','force_rms_N']}))
    # Retain all four architecture/0-25 ablation arms unchanged; add before/after
    # refinement curves, with the selected model evaluated on the same test pairs.
    off=json.loads((RESULTS/'offline_scores.json').read_text())
    old=next(r for r in off['models'] if r['model']=='final');old['model']='previous'
    d=np.load(RESULTS/'offgrid_data.npz');x=d['test_x'];hh=p.heads(x)
    row=dict(model='final',sha256=sha(selected()),action_rmse_N=pa['rmse_N'],difference_rmse_N=pa['difference_rmse_N'],offgrid=[])
    for j,m in enumerate(d['masses']):
        hi=np.clip(np.searchsorted(GRID,m,side='right'),1,7);lo=hi-1;a=(m-GRID[lo])/(GRID[hi]-GRID[lo]);pred=np.clip((1-a)*hh[:,lo]+a*hh[:,hi],-500,500);nom=np.clip(hh[:,3],-500,500)
        row['offgrid'].append(dict(mass=float(m),action_rmse_N=float(np.sqrt(np.mean((pred-d['test_y'][:,j])**2))),difference_rmse_N=float(np.sqrt(np.mean(((pred-nom)-(d['test_y'][:,j]-d['test_nominal_y']))**2)))))
    off['models'].append(row);dump(FINAL/'offline_scores.json',off)
    # Original measured-road controllers and profiles are unchanged.
    measured=[];matched=read(FINAL/'measured_matched.csv')
    for group,(lo,hi,oldfile) in {'existing':(0,8,ROOT/'results/road_coverage/measured_results.csv'),
                                'additional':(8,16,ROOT/'results/road_coverage/measured_results.csv'),
                                'centered':(16,24,ROOT/'results/road_coverage_centered/measured_results.csv')}.items():
        nn=[r for r in matched if 31000+lo<=r['road_id']<31000+hi]
        # Source CSV uses existing/new labels; the centered file contains the
        # shared original set and its separately centered new set.
        original=list(csv.DictReader(oldfile.open()));label='existing' if group=='existing' else 'new'
        original=[r for r in original if r['group']==label]
        mm={m:float(np.mean([float(r['acc_rms']) for r in original if r['method']==m])) for m in ['FFPD','MPC','MPC_no_preview']}
        measured.append(dict(group=group,NN=float(np.mean([r['acc_rms'] for r in nn])),**mm))
    out['measured']=measured
    common=read(FINAL/'uniform_common_shift/per_road.csv')
    out['common_preview_shift']={m:avg(common,'acc_rms',method=m) for m in ['MPC','NN']}
    cal=read(FINAL/'calibration_per_road.csv');out['calibration']=[]
    for condition in dict.fromkeys(r['condition'] for r in cal):
        for family in ['multisine','measured']:
            for mode in ['calibrated','mpc_calibrated']:
                group=[r for r in cal if r['condition']==condition and r['family']==family and r['method']==mode]
                out['calibration'].append(dict(condition=condition,family=family,method=mode,acc_rms=float(np.mean([r['acc_rms'] for r in group])),mass_error_kg=float(np.mean([abs(r['calibration_mass']-r['mass']) for r in group]))))
    dump(FINAL/'findings.json',out)
    dump(OUT/'deployment_decision.json',dict(policy=str(selected().relative_to(ROOT)),sha256=sha(selected()),
        learning='Common-checkpoint deployment-aware refinement at selected difference weight 1; unchanged nodal architecture.',
        observer='Held-load four-state predictor with body/wheel design scales 0.002/0.1 m/s^2 and velocity scale 0.001 m/s; final_check/selection.json records the choice. Known velocity delays use a timestamped innovation. Dynamic RLS retains nominal-coordinate force balance and direct equilibrium transport.',
        basis='Independent validation/development selection for learning and analytical local robustness across the parameter envelope for observer gain. Complete confirmation retained, including the initial observer failure.',
        weights_and_teacher='Original MPC weights, force bound, prediction horizon, physical gravity model and training labels retained.'))
    print({k:v for k,v in out.items() if k not in ['by_mass','dynamic','reference','contributions']},flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
