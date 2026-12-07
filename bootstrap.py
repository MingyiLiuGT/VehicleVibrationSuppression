"""Optional project-local dependencies; ordinary virtual environments also work."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for dependencies in [ROOT / 'revision3/.deps', ROOT / '.deps']:
    if dependencies.exists():
        sys.path.insert(0, str(dependencies))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))

