"""One intermediate loss weight, with selection confined to synthetic development data."""
import os
from pathlib import Path
os.environ['REVISION3_RESULTS'] = str(Path(__file__).resolve().parent / 'results')
from study_env import *
import ablation


def main():
    out = RESULTS / 'loss_study'
    out.mkdir(exist_ok=True)
    protocol = dict(weights=[0, 1, 25], reused_weights=[0, 25], new_weight=1,
                    motivation='A unit difference penalty tests a balanced absolute/contrast objective between the existing endpoints.',
                    stages=[1100, 800], initialization='Identical original 300 kg baseline; final epoch of each stage.',
                    selection='Retain the deployed network unless the candidate reduces mean normalized development-road stage cost by at least 1% and does not increase either original or expanded validation action RMSE. Final tests are not used for selection.',
                    development_roads='The synthetic 36000-series pilot; true-mass inputs; identical physical initial states.',
                    original_data_sha256=sha(ablation.OLD), expanded_data_sha256=sha(ablation.EXTRA))
    dump(out / 'protocol.json', protocol)
    # Reuse the fully matched trainer. Its final report contains test scores for
    # reproducibility, but selection code below reads validation/dev scores only.
    ablation.OUT = out
    if not (out / 'report_lambda1.json').exists():
        ablation.train(1)
    old, extra = np.load(ablation.OLD), np.load(ablation.EXTRA)
    rows = []
    paths = {'final': DEFAULT_POLICY, 'lambda1': out / 'policy_lambda1.npz',
             'lambda0': PREVIOUS / 'results/ablation/policy_lambda0.npz',
             'lambda25': PREVIOUS / 'results/ablation/policy_lambda25.npz'}
    for name, path in paths.items():
        z = np.load(path)
        w, b = [z[f'w{i}'] for i in range(3)], [z[f'b{i}'] for i in range(3)]
        rows.append(dict(model=name,
                         original_validation=ablation.score((old['validation_x'][:, 0, :-1] - z['mean']) / z['scale'], old['validation_y'], w, b),
                         expanded_validation=ablation.score((extra['validation_x'] - z['mean']) / z['scale'], extra['validation_y'], w, b)))
    dump(out / 'validation_scores.json', rows)
    print('Validation scoring complete.', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
