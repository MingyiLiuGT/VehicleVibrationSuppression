"""Reproduce the complete final experiment suite without overwriting archives."""
import argparse,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=H/'results/replay');p.add_argument('--audit-only',action='store_true');a=p.parse_args()
env=os.environ.copy();env['LOAD_STUDY_RESULTS']=str(a.output.resolve())
jobs=[['audit_results.py']] if a.audit_only else [
 ['validate_revision.py'],['parked_experiments.py'],['additional_experiments.py','loss'],
 ['additional_experiments.py','robustness'],['additional_experiments.py','dynamic'],
 ['additional_experiments.py','ramp'],['audit_results.py'],['analyze_results.py'],
 ['benchmark.py'],['figures.py']]
for job in jobs:subprocess.run([sys.executable,str(H/job[0]),*job[1:]],env=env,check=True)

