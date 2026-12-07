"""Extract the existing 29 regression cases without changing their samples.

Requires the complete local trajectory archive. This is a packaging step, not
an experiment selector: it retains exactly the cases already used by --smoke.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'revision3/.deps'))
import numpy as np

ARCHIVE = ROOT/'revision3/robustness/results'
DEST = Path(__file__).resolve().parent/'fixtures'


def main():
    paths = [f'final/parked_traces/multisine_{m}.npz' for m in [240, 300, 360]]
    paths += [f'reference_final_traces/measured_{m}_{c}.npz'
              for m in [255, 345] for c in ['reference_plus', 'reference_minus']]
    paths += ['final/measured_matched.npz']
    paths += [f'final/uniform_common_shift/4500_{m}.npz' for m in ['NN', 'MPC']]
    paths += [f'final/uniform_traces/preview_delay_4500_{m}.npz' for m in ['NN', 'MPC']]
    paths += ['final_round/predictor/traces/measured_255_aligned_lead20.npz',
              'final_round/predictor/traces/measured_345_road_noise_05.npz']
    paths += [f'{folder}/4500_aligned_{m}.npz' for m in ['NN', 'MPC']
              for folder in ['final_round/predictor/alignment_original', 'final_check/alignment']]
    paths += [f'final_check/{group}_traces/{name}.npz' for group, name in [
        ('confirmation','measured_255_velocity_aligned'),
        ('confirmation','bump_345_combined'),
        ('confirmation','measured_345_road_frame_average'),
        ('fresh','wideband_255_combined_sensing')]]
    rows = []
    for name in paths:
        source = ARCHIVE/name
        with np.load(source) as z:
            count = len(z['road_id']) if 'road_id' in z and z['road_id'].ndim else None
            values = {}
            for k in z.files:
                v = z[k]
                values[k] = v[:1] if count and v.ndim and v.shape[0] == count and k != 'method' else v
        out = DEST/name
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **values)
        rows.append(dict(path=name, source=str(source.relative_to(ROOT)),
                         source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                         subset='First archived road, all methods and all time samples' if count else 'Complete archived file'))
    (DEST/'provenance.json').write_text(json.dumps(dict(
        purpose='Portable regression fixtures; scientific summaries retain all roads.',
        files=rows), indent=2)+'\n')
    print('Exported', len(rows), 'archives for the existing 29 complete replays.')


if __name__ == '__main__':
    main()
