"""Replay the final third-round study into a separate output directory."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
BASE = H.parent / 'load_study'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / 'replay_results/latest')
parser.add_argument('--smoke', action='store_true', help='Replay 41 final and 32 retained trajectories.')
parser.add_argument('--audit-only', action='store_true', help='Audit all archived samples; write new reports only.')
parser.add_argument('--train-input', action='store_true', help='Also regenerate both matched mass-input networks.')
args = parser.parse_args()
out = args.output.resolve()
for source in [H / 'results', BASE / 'results']:
    if out == source or source in out.parents:
        parser.error('Choose an output outside the frozen results directories.')
out.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['FURTHER_RESULTS'] = str(out)
env['LOAD_STUDY_RESULTS'] = str(out / 'physical_checks')
env['MPLCONFIGDIR'] = str(out / '.mplconfig')


def call(script, *arguments, extra=None):
    child = env.copy()
    child.update(extra or {})
    subprocess.run([sys.executable, str(script), *arguments], env=child, check=True)


if args.audit_only:
    call(BASE / 'validate_revision.py')
    call(BASE / 'audit_results.py', extra={
        'LOAD_STUDY_RESULTS': str(BASE / 'results/final'),
        'AUDIT_REPORT_PATH': str(out / 'retained_trajectory_audit.json')})
    call(H / 'audit.py', extra={'FURTHER_RESULTS': str(H / 'results'),
                              'AUDIT_REPORT_PATH': str(out / 'final_trajectory_audit.json')})
else:
    for name in ['selection.json', 'study_protocol.json']:
        shutil.copy2(H / 'results' / name, out / name)
    (out / 'fair_networks').mkdir(exist_ok=True)
    for weight in [0, 25]:
        name = f'input_lambda{weight}.npz'
        shutil.copy2(H / 'results/fair_networks' / name, out / 'fair_networks' / name)
    if args.smoke:
        call(H / 'smoke_replay.py')
        call(BASE / 'smoke_replay.py')
        call(BASE / 'validate_revision.py')
    else:
        if args.train_input:
            for weight in [0, 25]:
                call(H / 'fair_networks.py', str(weight))
        call(BASE / 'validate_revision.py')
        call(H / 'offgrid_data.py')
        for stage in ['parked', 'uniform', 'offline', 'fairloop', 'reference']:
            call(H / 'final_suite.py', stage)
        call(H / 'mechanism_pilot.py')
        call(H / 'audit.py')
        # Run timing sequentially, after all numerical experiment processes stop.
        call(H / 'timing.py')
        call(H / 'analyze.py')
        call(H / 'figures.py')
        call(H / 'figure_framework.py')
print('Reproduction outputs:', out)
