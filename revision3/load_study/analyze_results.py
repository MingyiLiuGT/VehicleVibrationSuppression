"""Tabulated research findings from all retained final experiments."""
from study_env import *
from load_adaptation import *


def main():
    rows=list(csv.DictReader((RESULTS/'parked_per_road.csv').open()))
    summary=json.loads((RESULTS/'parked_summary.json').read_text())
    def s(f,m,method):return next(r for r in summary if (r['family'],r['mass'],r['method'])==(f,m,method))
    final=EquilibriumPolicy(deployment_policy());paired=np.load(ROOT/'results/mass_optimization/paired_dense/paired_dataset.npz');y=500*paired['test_y']
    raw=final.heads(paired['test_x'][:,0,:-1]);pred=np.clip(raw,-500,500);err=pred-y
    delta=(pred-pred[:,3,None])-(y-y[:,3,None]);sat=abs(y)>=450
    action=dict(mae_N=float(np.mean(abs(err))),rmse_N=float(np.sqrt(np.mean(err**2))),saturation_mae_N=float(np.mean(abs(err[sat]))),raw_over_pct=float(100*np.mean(abs(raw)>500)),applied_over_pct=float(100*np.mean(abs(pred)>500+1e-6)),difference_rmse_N=float(np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))))
    normal=[r for r in summary if r['method']=='parked' and r['family'] in ['sine','multisine','bump']]
    measured=[]
    sources=[ROOT/'results/road_coverage/measured_results.csv',ROOT/'results/road_coverage_centered/measured_results.csv']
    old=[list(csv.DictReader(p.open())) for p in sources]
    for group,(source,setname) in enumerate([(old[0],'existing'),(old[0],'new'),(old[1],'new')]):
        gg=[r for r in rows if r['family']=='measured' and int(r['mass'])==300 and r['method']=='oracle' and group*8<=int(r['road_id'])-31000<(group+1)*8]
        # The original CSV field is inspected by the builder; fail on schema drift.
        ref=[r for r in source if r['group']==setname and r['method']=='FFPD']
        a=float(np.mean([float(r['acc_rms']) for r in gg]));b=float(np.mean([float(r['acc_rms']) for r in ref]))
        measured.append(dict(group=group,acc_rms=a,ffpd_rms=b,gain_pct=100*(1-a/b)))
    loss=json.loads((RESULTS/'loss_study/parked_summary.json').read_text());loss_table=[]
    for weight in [0,1,25]:
        item=dict(weight=weight)
        for family in ['sine','multisine','bump','measured']:
            j=np.mean([r['stage_cost'] for r in loss if r['family']==family and r['model']==f'lambda{weight}'])
            base=np.mean([r['stage_cost'] for r in loss if r['family']==family and r['model']=='MPC'])
            item[family]=float(j/base)
        loss_table.append(item)
    robust=json.loads((RESULTS/'robustness_summary.json').read_text());rsummary=[]
    for condition in dict.fromkeys(r['condition'] for r in robust):
        group=[r for r in robust if r['condition']==condition and r['method']=='parked']
        ref=[next(q for q in robust if q['condition']==condition and q['family']==r['family'] and q['mass']==r['mass'] and q['method']=='mpc_parked') for r in group]
        rsummary.append(dict(condition=condition,max_mass_bias_kg=max(abs(r['calibration_mass']-r['mass']) for r in group),max_cost_ratio_to_mpc=max(r['stage_cost']/q['stage_cost'] for r,q in zip(group,ref)),max_acc_rms_change_vs_nominal_pct=max(100*abs(r['acc_rms']/next(q['acc_rms'] for q in robust if q['condition']=='nominal' and q['family']==r['family'] and q['mass']==r['mass'] and q['method']=='parked')-1) for r in group),min_contact_ratio=min(r['min_contact_ratio'] for r in group)))
    dump(RESULTS/'findings.json',dict(action=action,ordinary_cost_ratio_range=[min(r['cost_ratio_to_mpc'] for r in normal),max(r['cost_ratio_to_mpc'] for r in normal)],parked_max_mean_mass_error_kg=max(r['calibration_abs_error_kg'] for r in summary),parked_min_contact=min(r['min_contact_ratio'] for r in summary if r['method']=='parked'),parked_max_travel_mm=max(r['physical_travel_peak_mm'] for r in summary if r['method']=='parked'),measured=measured,measured_gain_all_pct=100*(1-np.mean([r['acc_rms'] for r in measured])/np.mean([r['ffpd_rms'] for r in measured])),loss_cost_ratios=loss_table,robustness=rsummary,small_mass_head_gains=[s(f,m,'parked')['rms_gain_vs_reference_only_pct'] for f in ['sine','multisine','bump','measured'] for m in [270,330]]))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
