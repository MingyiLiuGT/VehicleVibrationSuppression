"""Focused policy-structure study using frozen third-round data."""
from pathlib import Path
import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'further'))
from environment import *
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('UNIFIED_RESULTS', HERE / 'results')).resolve()
OUT.mkdir(parents=True, exist_ok=True)
