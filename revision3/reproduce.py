"""Compatibility entry point; the current driver is ../reproduce.py."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parents[1]/'reproduce.py'), *sys.argv[1:]]))
