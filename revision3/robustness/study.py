"""Focused robustness and learning study, continuing the third review round."""
from pathlib import Path
import sys, os
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'further'))
from environment import *
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('ROBUSTNESS_RESULTS', HERE/'results')).resolve()
OUT.mkdir(parents=True, exist_ok=True)

