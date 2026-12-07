"""Regenerate representative final cases and compare every saved sample.

The full audits cover all trajectories. This small replay checks portability
and path completeness without changing archived models, traces or timing.
"""
from environment import *
from controlled_tests import run, policy
from final_suite import selected, models


def main():
    archive = STUDY / 'results'
    records = []

    def compare(trace, stored, i, j, label, mass, family, row):
        error = max(float(np.max(np.abs(value - stored[key][i, j])))
                    for key, value in trace.items())
        calculated = metrics(trace, mass, start=200 if family == 'measured' else 0)
        metric_error = max(abs(value - float(row[key])) for key, value in calculated.items())
        records.append(dict(case=label, trace_error=error, metric_error=metric_error))

    cases = [('sine', 255, 0), ('multisine', 345, 1), ('bump', 240, 0),
             ('measured', 360, 1), ('low', 285, 0), ('flat', 315, 0)]
    rows = list(csv.DictReader((archive / 'parked_per_road.csv').open()))
    for family, mass, i in cases:
        with np.load(archive / 'parked_traces' / f'{family}_{mass}.npz') as z:
            identity = int(z['road_id'][i]); steps = z['acc'].shape[-1]
            for j, mode in enumerate(z['method']):
                trace = run(z['road_full'][i, j], steps, mass, identity, selected(), str(mode))
                row = next(r for r in rows if (r['family'], float(r['mass']),
                           int(float(r['road_id'])), r['method']) == (family, mass, identity, mode))
                compare(trace, z, i, j, f'parked/{family}/{mass}/{mode}', mass, family, row)
        print('Replayed', family, mass, flush=True)

    family, mass, i = 'measured', 255, 2
    rows = list(csv.DictReader((archive / 'fair_per_road.csv').open()))
    paths = models()
    with np.load(archive / 'fair_traces' / f'{family}_{mass}.npz') as z:
        identity = int(z['road_id'][i]); steps = z['acc'].shape[-1]
        for j, model in enumerate(z['method']):
            path = selected() if model == 'MPC' else paths[str(model)]
            mode = 'mpc_true' if model == 'MPC' else 'true'
            trace = run(z['road_full'][i, j], steps, mass, identity, path, mode)
            row = next(r for r in rows if (r['family'], float(r['mass']),
                       int(float(r['road_id'])), r['model']) == (family, mass, identity, model))
            compare(trace, z, i, j, f'fair/{model}', mass, family, row)

    rows = list(csv.DictReader((archive / 'reference_per_road.csv').open()))
    for condition, family, mass, i, reference, dm in [
            ('reference_plus005', 'measured', 345, 1, .05, 0.),
            ('mass_minus2', 'low', 255, 0, 0., -2.)]:
        with np.load(archive / 'reference_traces' / f'{condition}_{family}_{mass}.npz') as z:
            identity = int(z['road_id'][i]); steps = z['acc'].shape[-1]
            for j, mode in enumerate(z['method']):
                trace = run(z['road_full'][i, j], steps, mass, identity, selected(),
                            str(mode), reference_error_mm=reference, mass_error_kg=dm)
                row = next(r for r in rows if (r['condition'], r['family'], float(r['mass']),
                           int(float(r['road_id'])), r['method']) == (condition, family, mass, identity, mode))
                compare(trace, z, i, j, f'reference/{condition}/{mode}', mass, family, row)

    with np.load(archive / 'uniform_traces/bump_4300_NN.npz') as z:
        trace = core.rollout('bump', 4300, 'NN', policy=policy(selected()))
        error = max(float(np.max(np.abs(v - z[k]), initial=0.)) for k, v in trace.items())
        records.append(dict(case='uniform/bump', trace_error=error, metric_error=0.))
    max_trace = max(r['trace_error'] for r in records)
    max_metric = max(r['metric_error'] for r in records)
    assert max_trace < 1e-7 and max_metric < 1e-7, (max_trace, max_metric)
    assert Path(core.__file__).resolve().parent == ROOT
    dump(RESULTS / 'smoke_replay.json', dict(status='passed', trajectories=len(records),
         max_trace_error=max_trace, max_metric_error=max_metric, cases=records,
         core_module=str(Path(core.__file__).resolve()), selected_policy_sha256=sha(selected())))
    print('Final-study replay passed:', len(records), 'trajectories', max_trace, max_metric, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
