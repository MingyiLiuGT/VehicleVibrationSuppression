"""Further work within the third review round; retain earlier frozen inputs."""
from pathlib import Path
import sys, os
STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT / 'revision3/load_study'))
from study_env import *
BASE = HERE
STUDY = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('FURTHER_RESULTS', STUDY / 'results')).resolve()
RESULTS.mkdir(parents=True, exist_ok=True)
from load_adaptation import EquilibriumPolicy, HeldPolicy, equilibrium, HEIGHT, metrics, body_outputs, calibrate
FINAL_PATH = BASE / 'results/wheelhop/policy_final.npz'
GRID = np.array([200.,240.,270.,300.,330.,360.,420.,450.])

