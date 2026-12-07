"""Reproduce the current manuscript from a standalone repository checkout."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT/'revision3/robustness'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['verify', 'smoke', 'check', 'all', 'figures'])
    p.add_argument('--output', type=Path, default=ROOT/'replay_results/current')
    p.add_argument('--train', action='store_true', help='With all, retrain the final-stage candidates and ablations.')
    a = p.parse_args()
    if a.train and a.stage != 'all':
        p.error('--train requires all')
    if a.stage == 'verify':
        manifest = json.loads((ROOT/'reproduction/manifest.json').read_text())
        for row in manifest['files']:
            f = ROOT/row['path']
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != row['sha256']:
                raise RuntimeError('Missing or changed published file: '+row['path'])
        print('Verified', len(manifest['files']), 'published files.')
        return
    env = os.environ.copy()
    if a.stage == 'check':
        source = Path(env.get('ROBUSTNESS_RESULTS', STUDY/'results')).resolve()
        # Do not report a partial archive as a complete numerical audit.
        required = ['final/parked_traces/sine_240.npz',
                    'final_check/confirmation_traces/measured_255_velocity_aligned.npz',
                    'final_check/fresh_traces/wideband_255_combined_sensing.npz']
        if any(not (source/x).is_file() for x in required):
            p.error('Complete trajectories are not included in Git. Run "python reproduce.py all", '
                    'then use ROBUSTNESS_RESULTS=<output directory> python reproduce.py check. '
                    'For a quick checkout test, use "python reproduce.py smoke".')
    if a.stage == 'figures':
        subprocess.run([sys.executable, str(ROOT/'reproduction/make_publication_figures.py')],
                       cwd=ROOT, env=env, check=True)
        return
    flags = {'smoke':['--smoke'], 'check':['--audit-only'], 'all':['--full']}[a.stage]
    if a.train: flags.append('--train')
    subprocess.run([sys.executable, str(STUDY/'run_reproduction.py'), *flags,
                    '--output', str(a.output.resolve())], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
