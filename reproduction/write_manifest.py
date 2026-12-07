"""Record published file hashes from the staged file list; no archive is built."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'reproduction/manifest.json'


def main():
    names = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().strip('\0').split('\0')
    entries = []
    for name in sorted(names):
        p=ROOT/name
        if p==DEST:continue
        assert p.is_file(),p
        entries.append(dict(path=name,bytes=p.stat().st_size,
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    value=dict(repository='https://github.com/MingyiLiuGT/VehicleVibrationSuppression',
               policy='revision3/robustness/results/nominal1.npz',
               policy_sha256=hashlib.sha256((ROOT/'revision3/robustness/results/nominal1.npz').read_bytes()).hexdigest(),
               files=entries,total_bytes=sum(x['bytes'] for x in entries),
               scope='Published code, inputs, weights, full per-road summaries and regression fixtures. Dense generated trajectories are local and reproducible, not versioned.')
    DEST.write_text(json.dumps(value,indent=2)+'\n')
    print('Recorded',len(entries),'published files.')


if __name__=='__main__':main()
