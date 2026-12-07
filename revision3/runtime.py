"""Local, additive revision: imports the unchanged second-round implementation."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mplconfig'))
sys.path.insert(0,str(HERE/'.deps'))
sys.path.insert(0,str(ROOT))
RESULTS=Path(os.environ.get('REVISION3_RESULTS',str(HERE/'results'))).resolve();RESULTS.mkdir(parents=True,exist_ok=True)
import numpy as np
import json,csv,hashlib

def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def csvwrite(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
