"""Final-round result provenance used directly by the Word builders."""
from study import *

def main():
    folder=OUT/'final_round';p=folder/'predictor';l=folder/'learning'
    s=json.loads((p/'confirmation_summary.json').read_text());a=json.loads((p/'alignment_original/summary.json').read_text())
    off=json.loads((l/'offline.json').read_text());closed=json.loads((l/'closed_summary.json').read_text())
    out=dict(policy_sha256=sha(OUT/'nominal1.npz'),predictor='Unchanged robust prior-state predictor',
        input_improvement='Timestamp alignment with two cached frames and far-horizon linear extrapolation',
        alignment=a,sensitivity=s,learning=off,learning_closed=closed,
        selection='Existing policy retained; added ablations evaluate a frozen decision. Current-state observer alternatives are retained as rejected development comparisons.',
        scope='All 7200 final sensitivity, 952 matched-learning and 48 original alignment trajectories; no roads removed.')
    dump(folder/'findings.json',out)
    rows=[]
    for model in ['frozen','raw0','raw1','raw25','deployed0','deployed1','deployed25']:
        r=next(t for t in off if t['model']==model);co=[t['cost_ratio'] for t in closed if t['model']==model and t['family']!='flat']
        rows.append(dict(model=model,**r['test'],closed_cost_ratio_min=min(co),closed_cost_ratio_max=max(co)))
    csvwrite(folder/'learning_comparison.csv',rows)
    print('Submission findings:',len(s),'sensitivity summaries',len(rows),'learning arms',flush=True)

if __name__=='__main__':main()
