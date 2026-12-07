"""Additive research using the frozen preceding implementation and data."""
from pathlib import Path
import os
import sys
import json
import csv
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'revision3'
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.mplconfig'))
for path in [PREVIOUS / '.deps', ROOT, PREVIOUS]:
    sys.path.insert(0, str(path))
import numpy as np
from threadpoolctl import threadpool_limits
import core
from mass_controller import MassConditionedPolicy, DEFAULT_POLICY
from physics import AdaptiveMPC, Estimator

RESULTS = Path(os.environ.get('LOAD_STUDY_RESULTS', HERE / 'results')).resolve()
RESULTS.mkdir(parents=True, exist_ok=True)


def deployment_policy():
    """Frozen validation-selected path, independent of the output directory."""
    decision=json.loads((HERE/'results/deployment_decision.json').read_text())
    return ROOT/decision['policy_path']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def csvwrite(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

