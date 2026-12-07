"""Derive manuscript values from complete, prespecified test records."""
from environment import *
from controlled_tests import policy
from final_suite import selected

def read(name):
    return [{k:(v if k in ['model','method','family','group','condition'] else float(v)) for k,v in r.items()} for r in csv.DictReader((RESULTS/name).open())]
def filt(rows,**where):return [r for r in rows if all(r[k]==v for k,v in where.items())]
def avg(rows,key,**where):return float(np.mean([r[key] for r in filt(rows,**where)]))
def score(target,raw):
    applied=np.clip(raw,-500,500);sat=abs(target)>=450;ex=np.maximum(abs(raw)-500,0)
    return dict(rmse_N=float(np.sqrt(np.mean((target-applied)**2))),sat_mae_N=float(np.mean(abs(target[sat]-applied[sat]))),raw_over_pct=float(100*np.mean(ex>0)),mean_excess_N=float(ex[ex>0].mean()),max_excess_N=float(ex.max()),applied_over_pct=float(100*np.mean(abs(applied)>500)))
def main():
    p=policy(selected());z=np.load(ROOT/'results/dataset.npz');raw=p.predict(z['test_x']);s=score(500*z['test_y'],raw)
    dump(RESULTS/'original_test_actions.json',s)
    parked=read('parked_per_road.csv');uniform=read('uniform_per_road.csv');fair=read('fair_per_road.csv');ref=read('reference_per_road.csv')
    masses=sorted({r['mass'] for r in parked});families=['sine','multisine','bump','measured','low','flat'];out={'policy_sha256':sha(selected()),'primary_masses':masses,'counts':{k:len(v) for k,v in [('parked',parked),('uniform',uniform),('fair',fair),('reference',ref)]},'uniform':[],'parked':[],'by_mass':[],'fair':[],'reference':[]}
    for group in ['in_domain','unseen_sine','unseen_mass','bump','preview_delay']:
        out['uniform'].append(dict(group=group,**{m:avg(uniform,'acc_rms',group=group,method=m) for m in ['passive','FFPD','MPC_no_preview','MPC','NN']}))
    for f in families:
        row=dict(family=f,**{m:avg(parked,'acc_rms',family=f,method=m) for m in ['fixed','calibrated','continuous','true','mpc_calibrated']})
        row['cost_ratio']=avg(parked,'stage_cost',family=f,method='calibrated')/max(avg(parked,'stage_cost',family=f,method='mpc_calibrated'),1e-25);out['parked'].append(row)
        for m in masses:
            rms={mode:avg(parked,'acc_rms',family=f,mass=m,method=mode) for mode in ['fixed','calibrated','continuous','true','mpc_calibrated']}
            j=avg(parked,'stage_cost',family=f,mass=m,method='mpc_calibrated')
            out['by_mass'].append(dict(family=f,mass=m,**rms,cost_ratio=avg(parked,'stage_cost',family=f,mass=m,method='calibrated')/max(j,1e-25),rms_gain_pct=100*(rms['fixed']-rms['calibrated'])/max(rms['fixed'],1e-20),cal_vs_true_pct=100*(rms['calibrated']-rms['true'])/max(rms['true'],1e-20)))
    h=filt(parked,method='calibrated')
    out['main_contact_min']=min(r['min_contact_ratio'] for r in h);out['main_travel_peak_mm']=max(r['physical_travel_peak_mm'] for r in h)
    out['mean_mass_error_max']=max(avg(h,'calibration_abs_error_kg',family=f,mass=m) for f in families for m in masses)
    out['main_cost_ratio_range']=[min(r['cost_ratio'] for r in out['by_mass'] if r['family'] in families[:3]),max(r['cost_ratio'] for r in out['by_mass'] if r['family'] in families[:3])]
    out['measured_cost_ratio_range']=[min(r['cost_ratio'] for r in out['by_mass'] if r['family']=='measured'),max(r['cost_ratio'] for r in out['by_mass'] if r['family']=='measured')]
    out['calibration_rms_error_pct_max']=max(abs(r['cal_vs_true_pct']) for r in out['by_mass'] if r['family'] in families[:4])
    for model in ['input0','input25','heads0','heads25','final']:
        row=dict(model=model,cost_ratios={f:avg(fair,'stage_cost',model=model,family=f)/max(avg(fair,'stage_cost',model='MPC',family=f),1e-25) for f in families},metrics={f:{k:avg(fair,k,model=model,family=f) for k in ['acc_rms','dynamic_travel_rms_mm','tire_rms_N','force_rms_N']} for f in families})
        out['fair'].append(row)
    for condition in dict.fromkeys(r['condition'] for r in ref):
        for f in ['measured','low','flat']:
            for method in ['true','mpc_true']:
                rr=filt(ref,condition=condition,family=f,method=method)
                row=dict(condition=condition,family=f,method=method,**{k:float(np.mean([r[k] for r in rr])) for k in ['acc_rms','stage_cost','dynamic_travel_rms_mm','force_rms_N','saturation_pct']},min_contact=min(r['min_contact_ratio'] for r in rr),max_travel_mm=max(r['physical_travel_peak_mm'] for r in rr))
                nom=avg(ref,'acc_rms',condition='nominal',family=f,method=method)
                row['acc_change_pct']=100*(row['acc_rms']-nom)/max(nom,1e-20);out['reference'].append(row)
    timing=json.loads((RESULTS/'timing/summary.json').read_text());tm=timing['methods']
    out['timing_ratios']={mode:tm[mpc]['total_ms']['mean']/tm[nn]['total_ms']['mean'] for mode,mpc,nn in [('held','MPC_held','NN_held'),('adaptive','MPC_reuse','NN_adaptive')]}
    out['original_test_actions']=s;dump(RESULTS/'findings.json',out)
    print(json.dumps({k:v for k,v in out.items() if k not in ['reference','by_mass','fair']},indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
