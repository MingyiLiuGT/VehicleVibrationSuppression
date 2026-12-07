"""Replay the selected study without overwriting archived results."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE / 'results'

def smoke(output):
    archive = ROOT / "reproduction/fixtures"
    if not (archive / "provenance.json").is_file():
        archive = ARCHIVE
    from study import np, threadpool_limits, sha
    from final_validation import held_run, selected
    from reference_observer import run
    rows = []
    def compare(label, fresh, saved):
        errors = {}
        for key in fresh:
            if key in saved and np.issubdtype(np.asarray(fresh[key]).dtype, np.number):
                assert np.shape(fresh[key]) == np.shape(saved[key]), (label, key)
                errors[key] = float(np.max(np.abs(fresh[key] - saved[key])))
        assert max(errors.values()) < 1e-8, (label, errors)
        np.savez_compressed(output / (label + '.npz'), **fresh)
        rows.append(dict(case=label, maximum_error=max(errors.values()), fields=errors))
    with threadpool_limits(limits=1):
        for mass, mode in [(240, 'calibrated'), (300, 'calibrated'),
                           (360, 'calibrated'), (240, 'mpc_calibrated')]:
            with np.load(archive/f'final/parked_traces/multisine_{mass}.npz') as z:
                j = int(np.flatnonzero(z['method'] == mode)[0])
                fresh = held_run(z['road_full'][0,j], len(z['u'][0,j]), mass,
                                 int(z['road_id'][0]), mode)
                compare(f'held_{mass}_{mode}', fresh,
                        {k:z[k][0,j] for k in fresh if k in z})
        for mass in [255, 345]:
            for condition in ['reference_plus', 'reference_minus']:
                with np.load(archive/f'reference_final_traces/measured_{mass}_{condition}.npz') as z:
                    j = int(np.flatnonzero(z['method'] == 'new_observer')[0])
                    fresh = run(z['road_full'][0,j], len(z['u'][0,j]), mass,
                                int(z['road_id'][0]), 'balanced', selected(),
                                float(z['reference_error_mm']), velocity_sd=.001)
                    compare(f'{condition}_{mass}', fresh, {k:z[k][0,j] for k in fresh})
        with np.load(archive/'final/measured_matched.npz') as z:
            fresh = run(z['road_full'][0], len(z['u'][0]), 300,
                        int(z['road_id'][0]), 'balanced', selected())
            compare('measured_matched_300', fresh, {k:z[k][0] for k in fresh})
        from uniform_prediction import rollout
        for common in [False,True]:
            for method in ['NN','MPC']:
                path=archive/('final/uniform_common_shift/'+f'4500_{method}.npz' if common else 'final/uniform_traces/'+f'preview_delay_4500_{method}.npz')
                with np.load(path) as z:
                    fresh=rollout('multisine',4500,300.,-2,method,selected(),common_shift=common)
                    compare(f'preview_{common}_{method}',{k:v for k,v in fresh.items() if np.asarray(v).size},
                            {k:z[k] for k in fresh if z[k].size})
        from predictor_sensitivity import run as sensitivity_run
        for mass,condition,kwargs in [(255,'aligned_lead20',dict(road_shift=2,preview_shift=2,aligned=True)),
                                      (345,'road_noise_05',dict(road_noise=.0005))]:
            with np.load(archive/f'final_round/predictor/traces/measured_{mass}_{condition}.npz') as z:
                for j,kind in enumerate(z['method']):
                    fresh=sensitivity_run(z['road_full'][0],len(z['u'][0,j]),mass,int(z['road_id'][0]),'prior',kind=str(kind),**kwargs)
                    saved={k:z[k][0,j] for k in ['x','u','raw','acc','controller_state','velocity','road_input','preview','mass_used','final_x','reference','initial','eq']}
                    saved.update({k:z[k][0] for k in ['road','road_full']});saved.update({k:z[k] for k in ['mass','ks','cs','kt']})
                    compare(f'{condition}_{mass}_{kind}',fresh,saved)
        for kind in ['NN','MPC']:
            with np.load(archive/f'final_round/predictor/alignment_original/4500_aligned_{kind}.npz') as z:
                fresh=sensitivity_run(z['road_full'],600,300,4500,'prior',kind=kind,velocity_sd=0.,road_shift=-2,preview_shift=-2,aligned=True)
                compare(f'aligned_lag_{kind}',fresh,{k:z[k] for k in z.files})
            with np.load(archive/f'final_check/alignment/4500_aligned_{kind}.npz') as z:
                fresh=sensitivity_run(z['road_full'],600,300,4500,'prior',kind=kind,velocity_sd=0.,road_shift=-2,preview_shift=-2,aligned=True,observer_scale=.1)
                compare(f'current_aligned_lag_{kind}',fresh,{k:z[k] for k in z.files})
        from predictor_final import run as final_run,FINAL_CASES
        for label,family,mass,case in [('confirmation','measured',255,'velocity_aligned'),
                                      ('confirmation','bump',345,'combined'),
                                      ('confirmation','measured',345,'road_frame_average'),
                                      ('fresh','wideband',255,'combined_sensing')]:
            with np.load(archive/f'final_check/{label}_traces/{family}_{mass}_{case}.npz') as z:
                for kind in ['NN','MPC']:
                    j=int(np.flatnonzero(z['method']=='new_'+kind)[0]);kw=dict(FINAL_CASES)[case]
                    fresh=final_run(z['road_full'][0],len(z['u'][0,j]),mass,int(z['road_id'][0]),.1,kind=kind,**kw)
                    stacked=['x','u','raw','acc','controller_state','velocity','road_input','preview','final_x','reference','initial','eq']
                    saved={k:z[k][0,j] for k in stacked};saved.update({k:z[k][0] for k in ['road','road_full']})
                    saved.update({k:z[k] for k in ['mass','mass_used','ks','cs','kt']})
                    compare(f'{label}_{family}_{mass}_{case}_{kind}',fresh,saved)
    receipt = dict(status='passed', policy_sha256=sha(selected()),
                   trajectories=len(rows), cases=rows)
    (output/'smoke.json').write_text(json.dumps(receipt, indent=2))
    print('Replayed', len(rows), 'complete trajectories; maximum difference',
          max(r['maximum_error'] for r in rows), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--smoke', action='store_true', help='Twenty-nine complete saved-road replays')
    g.add_argument('--audit-only', action='store_true', help='Audit archived numerical trajectories')
    g.add_argument('--full', action='store_true', help='Regenerate all focused-study experiments')
    p.add_argument('--train', action='store_true', help='With --full, retrain the five refinement arms')
    p.add_argument('--output', type=Path, default=ROOT/'replay_results/robustness')
    a = p.parse_args(); out = a.output.resolve()
    if a.train and not a.full: p.error('--train requires --full')
    if out == ARCHIVE or ARCHIVE in out.parents: p.error('Choose an output outside archived results')
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke: smoke(out); return
    env = os.environ.copy()
    def execute(script, *args):
        subprocess.run([sys.executable, str(HERE/script), *args], cwd=ROOT, env=env, check=True)
    if a.audit_only:
        execute('audit.py'); execute('audit.py', '--calibration-only'); execute('audit_additional.py'); execute('final_round_audit.py'); execute('final_check_audit.py'); execute('data_independence.py'); execute('predictor_final.py','--select'); return
    if a.train and not out.is_relative_to(ROOT): p.error('Training output must be inside the extracted project root')
    env['ROBUSTNESS_RESULTS'] = str(out)
    # Small frozen training/selection records support complete re-evaluation.
    for src in ARCHIVE.iterdir():
        if src.is_file() and src.suffix in ['.json', '.csv', '.npz']:
            shutil.copy2(src, out/src.name)
    (out/'final_check').mkdir(exist_ok=True)
    shutil.copy2(ARCHIVE/'final_check/selection.json',out/'final_check/selection.json')
    if a.train: execute('learning.py'); execute('learning_evaluate.py')
    for script in ['reference_weights.py', 'reference_observer.py', 'observer_design.py',
                   'confirmation.py']:
        execute(script)
    execute('confirmation.py', '--robust')
    execute('contributions.py')
    for stage in ['parked', 'uniform', 'dynamic']: execute('final_validation.py', stage)
    execute('measured_match.py'); execute('calibration_check.py')
    learning_out=out/'final_round/learning';learning_out.mkdir(parents=True,exist_ok=True)
    if a.train:execute('refinement_ablation.py')
    else:
        for src in (ARCHIVE/'final_round/learning').iterdir():
            if src.is_file() and src.suffix in ['.json','.npz']:shutil.copy2(src,learning_out/src.name)
    execute('refinement_evaluate.py')
    execute('predictor_sensitivity.py');execute('predictor_sensitivity.py','--partial');execute('predictor_analysis.py')
    execute('predictor_sensitivity.py','--confirm');execute('predictor_sensitivity.py','--endpoint');execute('alignment_validation.py')
    execute('predictor_final.py','--local','--development','--input-development','--select')
    execute('predictor_final.py','--confirm','--fresh','--long');execute('alignment_validation.py','--current')
    execute('data_independence.py')
    # Timing runs alone after all simulations; it retains all observations.
    execute('benchmark.py');execute('aligned_benchmark.py');execute('aligned_benchmark.py','--velocity-delay','1')
    execute('analyze_final.py');execute('submission_findings.py');execute('make_figures.py')
    execute('audit.py'); execute('audit.py', '--calibration-only'); execute('audit_additional.py');execute('final_round_audit.py');execute('final_check_audit.py')
    print('Complete study:', out, flush=True)

if __name__ == '__main__': main()
