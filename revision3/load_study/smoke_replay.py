"""Replay archived cases without modifying the archived experiments.

This small portability check complements the full 7,440-trajectory audit.
It regenerates the same measurement streams and all eight controllers.
"""
from study_env import *
from pilot import run_road
from load_adaptation import metrics


def main():
    source = HERE / 'results/final'
    cases = [('measured', 300, 1), ('low', 300, 0),
             ('bump', 200, 0), ('multisine', 420, 0)]
    rows = list(csv.DictReader((source / 'parked_per_road.csv').open()))
    errors = []
    for family, mass, road_index in cases:
        stored = np.load(source / 'parked_traces' / f'{family}_{mass}.npz')
        methods = stored['method'].tolist()
        road = stored['road_full'][road_index, 0]
        identity = int(stored['road_id'][road_index])
        steps = stored['acc'].shape[-1]
        cal, traces = run_road(road, steps, mass, identity, methods,
                              policy_path=deployment_policy(), equilibrium_correct=True)
        for j, method in enumerate(methods):
            tr = traces[method]
            largest = max(float(np.max(np.abs(value - stored[key][road_index, j])))
                          for key, value in tr.items())
            row = next(r for r in rows if (r['family'], int(r['mass']),
                       int(r['road_id']), r['method']) == (family, mass, identity, method))
            calculated = metrics(tr, mass, start=200 if family == 'measured' else 0)
            metric_error = max(abs(value - float(row[key])) for key, value in calculated.items())
            errors.append(dict(family=family, mass=mass, road_id=identity, method=method,
                               trace_error=largest, metric_error=metric_error))
        print('Replayed', family, mass, identity, flush=True)
    max_trace = max(r['trace_error'] for r in errors)
    max_metric = max(r['metric_error'] for r in errors)
    # Allow small BLAS/platform differences; these bounds are not training tolerances.
    assert max_trace < 1e-7 and max_metric < 1e-7, (max_trace, max_metric)
    dump(RESULTS / 'smoke_replay.json', dict(status='passed', trajectories=len(errors),
         max_trace_error=max_trace, max_metric_error=max_metric, cases=errors,
         core_module=str(Path(core.__file__).resolve()),
         selected_policy_sha256=sha(deployment_policy())))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
