"""Regenerate all matched losses and coverage models in a separate directory."""
from study_env import *
import argparse,ablation,wheelhop_coverage as coverage
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'results/retrained');args=p.parse_args()
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
with threadpool_limits(limits=1):
    ablation.OUT=out/'initial';ablation.OUT.mkdir(exist_ok=True)
    for weight in [0,1,25]:ablation.train(weight)
    coverage.OUT=out/'wheelhop';coverage.OUT.mkdir(exist_ok=True);coverage.make_data()
    coverage.finetune('final',DEFAULT_POLICY,25)
    for weight in [0,1,25]:coverage.finetune(f'lambda{weight}',ablation.OUT/f'policy_lambda{weight}.npz',weight)
    errors={}
    for label in ['final','lambda0','lambda1','lambda25']:
        fresh=np.load(coverage.OUT/f'policy_{label}.npz');frozen=np.load(HERE/f'results/wheelhop/policy_{label}.npz')
        errors[label]=max(float(np.max(abs(fresh[k]-frozen[k]))) for k in fresh.files)
    dump(out/'weight_comparison.json',dict(max_absolute_array_difference=errors,note='Floating-point/library differences can change training roundoff. The archive contains the exact reported deployment weights.'))

