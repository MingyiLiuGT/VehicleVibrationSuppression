"""Small development study; no measured roads or final test results select a method."""
from study_env import *
from load_adaptation import *


def run_road(road, steps, mass, seed, methods, ks=core.KS, preload_error=0.,
             state_bias_mm=0., force_sensor_bias=0., policy_path=DEFAULT_POLICY,
             equilibrium_correct=False):
    policy = (EquilibriumPolicy if equilibrium_correct else MassConditionedPolicy)(policy_path)
    eq = equilibrium(mass, ks, preload_error)
    initial = eq + road[0] * HEIGHT
    rng = np.random.default_rng(seed + 410000)
    bias = np.array([state_bias_mm / 1000, 0., 0., 0.])
    samples = np.repeat((initial + bias)[None, :], 100, axis=0)
    samples[:, 0] += rng.normal(0., .0005, 100)
    samples[:, 2] += rng.normal(0., .0001, 100)
    forces = rng.normal(0., 2., 100) + force_sensor_bias
    calibration = calibrate(samples, forces, np.full(100, road[0]))
    noise = rng.normal(0., .05, steps)
    ad, bd, ed = core.discrete(mass, ks)
    traces = {}
    for method in methods:
        x = initial.copy()
        estimator = Estimator(True)
        estimator.theta = M0 / calibration.mass
        # Static measurement uncertainty supplies the initial parameter covariance.
        estimator.p = max(1e-8, (M0 / calibration.mass ** 2 * calibration.mass_standard_error) ** 2 / .05 ** 2)
        ref = (np.zeros(4) if method == 'nominal' else
               initial + bias - road[0] * HEIGHT if 'parked' in method else
               eq + bias if method in ['oracle', 'mpc_oracle'] else
               calibration.theoretical_reference if method == 'static_theory' else calibration.reference)
        used = (M0 if method in ['nominal', 'reference_only', 'parked_nominal'] else mass if method in ['oracle', 'mpc_oracle'] else calibration.mass)
        # Match the effective deployment range for NN, baseline NN and MPC.
        # Keep the raw calibration separately for identification-error reporting.
        used=float(np.clip(used,200.,450.))
        if method=='static_theory':ref=equilibrium(used)
        qp = AdaptiveMPC(used) if method.startswith('mpc') else None
        baseline = core.Policy(ROOT / 'results/models/policy.npz') if method in ['baseline_static','baseline_parked'] else None
        offset = 0.
        if method in ['parked','parked_nominal','baseline_parked']:
            base_policy = baseline if baseline is not None else policy
            offset = base_policy.action(road[0] * HEIGHT, np.full(30,road[0]), used)[1]
        hist = {k: [] for k in ['x', 'u', 'raw', 'acc', 'mass_used', 'reference']}
        for k in range(steps):
            observed = x + bias
            if method in ['continuous', 'continuous_anchor']:
                used = float(np.clip(estimator.mass, 200, 450))
                ref = equilibrium(used)
                if method == 'continuous_anchor':
                    ref += calibration.reference - equilibrium(calibration.mass)
            preview = road[k:k+30]
            if qp is not None:
                u = raw = qp.solve(observed - ref, preview)
            elif baseline is not None:
                u, raw = baseline.action(observed - ref, preview, used)
                raw -= offset
                u = float(np.clip(raw,-500,500))
            else:
                u, raw = policy.action(observed - ref, preview, used)
                raw -= offset
                u = float(np.clip(raw,-500,500))
            acc, _, _ = body_outputs(x, u, road[k], mass, ks, preload_error)
            for key, val in [('x', x.copy()), ('u', u), ('raw', raw), ('acc', acc), ('mass_used', used), ('reference', ref.copy())]:
                hist[key].append(val)
            estimator.update(observed, u + force_sensor_bias, acc + noise[k])
            x = eq + ad @ (x - eq) + bd * u + ed * road[k]
        trace = {k: np.asarray(v) for k, v in hist.items()}
        trace.update(road=road[:steps], road_full=road, noise=noise, final_x=x, calibration_samples=samples,
                     calibration_forces=forces, initial=initial, state_bias=bias,
                     calibration_mass=np.array(calibration.mass), calibration_se=np.array(calibration.mass_standard_error),
                     calibration_reference=calibration.reference, calibration_theoretical_reference=calibration.theoretical_reference,
                     zero_force_offset=np.array(offset), observed_origin=initial+bias)
        traces[method] = trace
    return calibration, traces


def main():
    methods = ['nominal', 'reference_only', 'static', 'static_theory', 'continuous', 'oracle', 'mpc_static', 'baseline_static']
    rows = []
    for family in ['sine', 'multisine', 'bump', 'low', 'flat']:
        for mass in [200, 300, 420]:
            for i in range(3):
                seed = 36000 + i + 10 * ['sine', 'multisine', 'bump', 'low', 'flat'].index(family)
                _, road = core.road_profile('multisine' if family == 'low' else family, seed, 6., amplitude=.0001 if family == 'low' else None)
                cal, traces = run_road(road, 600, mass, seed, methods)
                for method, trace in traces.items():
                    rows.append(dict(family=family, mass=mass, road_id=seed, method=method,
                                     calibration_mass=cal.mass, **metrics(trace, mass)))
            print('pilot', family, mass, flush=True)
    csvwrite(RESULTS / 'pilot.csv', rows)
    summary = []
    for family in ['sine', 'multisine', 'bump', 'low', 'flat']:
        for mass in [200, 300, 420]:
            for method in methods:
                group = [r for r in rows if r['family'] == family and r['mass'] == mass and r['method'] == method]
                summary.append(dict(family=family, mass=mass, method=method, n=len(group),
                                    **{k:float(np.mean([r[k] for r in group])) for k in ['acc_rms','stage_cost','mass_abs_error_kg','force_rms_N']}))
    dump(RESULTS / 'pilot_summary.json', summary)
    dump(RESULTS / 'pilot_protocol.json', dict(development_ids=list(range(36000,36043)),
        separation='New synthetic development roads; no measured or final test roads.', samples=100,
        measurement_sd=dict(body_position_mm=.5,wheel_position_mm=.1,force_N=2.,driving_acceleration=.05), methods=methods))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
