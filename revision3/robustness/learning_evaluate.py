"""Development-only selection, then independent comparisons of frozen candidates."""
from study import *
from controlled_tests import run
from wheelhop_coverage import profile
from learning import score
import argparse

def paths():
    return {'original':FINAL_PATH,**{name:OUT/(name+'.npz') for name in ['nominal0','nominal1','nominal5','nominal25','centered5']}}

def development():
    rows=[];families=['sine','multisine','bump','wideband','low']
    for fi,family in enumerate(families):
        for mass in [250,280,320,350]:
            for rep in range(3):
                identity=74000+fi*100+rep
                r=profile(identity)[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,identity,6,amplitude=.0001 if family=='low' else None)[1]
                for name,path in paths().items():
                    tr=run(r,600,mass,identity,path=path,mode='true')
                    rows.append(dict(family=family,mass=mass,road_id=identity,model=name,**metrics(tr,mass)))
        print('learning development',family,flush=True)
    csvwrite(OUT/'learning_development.csv',rows)
    baseline=score(FINAL_PATH);candidates={}
    for name,path in paths().items():
        validation=score(path)
        ratios={f:float(np.mean([r['stage_cost'] for r in rows if r['family']==f and r['model']==name])/np.mean([r['stage_cost'] for r in rows if r['family']==f and r['model']=='original'])) for f in families}
        vr={s:{metric:validation[s][metric]/baseline[s][metric] for metric in ['action_rmse_N','difference_rmse_N']} for s in baseline}
        balanced=float(np.mean([np.log(v) for r in vr.values() for v in r.values()]))
        eligible=max(ratios.values())<=1.01 and max(v for r in vr.values() for v in r.values())<1 and all(r['min_contact_ratio']>0 for r in rows if r['model']==name)
        candidates[name]=dict(validation=validation,validation_ratios=vr,development_cost_ratios=ratios,eligible=eligible,balanced_log_ratio=balanced,sha256=sha(path))
    eligible=[n for n,c in candidates.items() if c['eligible']]
    selected=min(eligible,key=lambda n:candidates[n]['balanced_log_ratio']) if eligible else 'original'
    dump(OUT/'learning_selection.json',dict(selected=selected,path=str(paths()[selected].relative_to(ROOT)),candidates=candidates,
        selection='All six independent validation action/difference measures improve; every development-family cost increase <=1%; positive tire contact. Among eligible candidates minimize mean log validation-error ratio. Test results not read.',final_tests_used=False))
    print('selected',selected,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):development()
