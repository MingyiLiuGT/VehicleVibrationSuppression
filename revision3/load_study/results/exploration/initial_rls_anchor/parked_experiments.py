"""Frozen parked-load experiment; all predeclared roads and masses are retained."""
from study_env import *
from load_adaptation import *
from pilot import run_road
import experiments as previous_experiments

FAMILIES = ['sine', 'multisine', 'bump', 'measured', 'low', 'flat']
MASSES = [200, 270, 300, 330, 420]
METHODS = ['nominal', 'parked_nominal', 'parked', 'continuous_anchor',
           'oracle', 'mpc_parked', 'baseline_parked', 'static_theory']


def roads(family):
    if family == 'sine':
        ids = np.arange(4000, 4008)
        return np.array([core.road_profile('sine', int(i), 6)[1] for i in ids]), ids, 600
    rr, ids, steps, _, _ = previous_experiments.roads(family, 200)
    return rr, ids, steps


def summarize(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ['family', 'mass', 'method'])
        groups.setdefault(key, []).append(r)
    out = []
    for (family, mass, method), group in groups.items():
        row = dict(family=family, mass=mass, method=method, n=len(group))
        for key in ['acc_rms','acc_peak','stage_cost','dynamic_travel_rms_mm','tire_rms_N',
                    'force_rms_N','saturation_pct','mass_abs_error_kg','calibration_abs_error_kg']:
            row[key] = float(np.mean([g[key] for g in group]))
        row['physical_travel_peak_mm'] = max(g['physical_travel_peak_mm'] for g in group)
        row['min_contact_ratio'] = min(g['min_contact_ratio'] for g in group)
        out.append(row)
    for row in out:
        group = {r['method']: r for r in out if r['family']==row['family'] and r['mass']==row['mass']}
        jref = group['mpc_parked']['stage_cost']
        row['cost_ratio_to_mpc'] = row['stage_cost']/jref if jref>1e-12 else None
        row['rms_gain_vs_reference_only_pct'] = (100*(1-row['acc_rms']/group['parked_nominal']['acc_rms'])
                                                if group['parked_nominal']['acc_rms']>1e-12 else None)
    return out


def main():
    decision = json.loads((RESULTS/'model_decision.json').read_text())
    assert decision['selected'] == 'final'
    protocol = dict(families=FAMILIES,masses_kg=MASSES,methods=METHODS,
        policy_sha256=sha(DEFAULT_POLICY),calibration_samples=100,calibration_duration_s=1.,
        calibration_noise=dict(body_channel_mm=.5,wheel_channel_mm=.1,force_N=2.),
        dynamic_acceleration_noise=.05,force_limit_N=500.,
        reference='Vibration displacements are measured relative to the settled pre-drive state. Their coordinate origin is reset at standstill; the noisy static deflection channel is used for mass estimation, not for re-offsetting the vibration-state feedback.',
        feedback='Original exact vibration-state feedback assumption. Persistent position offsets are shared by the recorded origin and subsequent observations. Calibration-channel uncertainty is tested separately.',
        output_correction='Subtract the final NN zero-input output at each mass head before interpolation/projection. No learned weights are retrained.',
        initial_state='Every method starts from the same true physical settled position at the actual load and current road height.',
        timing='Parked mass and reference are held; continuous RLS starts from the same estimate/covariance and updates the reference relative to its calibration anchor.',
        evaluation='Entire driving record; measured profiles exclude their existing 2 s run-in. All six families and all five masses retained.',
        selection='Protocol frozen after synthetic development; no final road selects a method or loss weight.')
    dump(RESULTS/'parked_protocol.json',protocol)
    rows=[]
    for family in FAMILIES:
        profiles, ids, steps=roads(family)
        for mass in MASSES:
            stored=[]
            for road,identity in zip(profiles,ids):
                cal,traces=run_road(road,steps,mass,int(identity),METHODS,equilibrium_correct=True)
                for method,tr in traces.items():
                    rows.append(dict(family=family,mass=mass,road_id=int(identity),method=method,
                        calibration_mass=cal.mass,calibration_abs_error_kg=abs(cal.mass-mass),
                        **metrics(tr,mass,start=200 if family=='measured' else 0)))
                stored.append(traces)
            data={k:np.stack([[tr[method][k] for method in METHODS] for tr in stored]) for k in stored[0][METHODS[0]]}
            data.update(method=np.array(METHODS),road_id=ids,mass=np.array(mass),family=np.array(family))
            path=RESULTS/'parked_traces'/f'{family}_{mass}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**data)
            csvwrite(RESULTS/'parked_per_road.csv',rows)
            print('parked',family,mass,flush=True)
    dump(RESULTS/'parked_summary.json',summarize(rows))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
