"""Audit scenario lineage, preprocessing and cross-split samples without fitting."""
from study import *
import ablation
from wheelhop_coverage import profile as wide_profile
from refine_road_coverage import profile as low_profile
from parked_experiments import roads
from itertools import combinations

DEST=OUT/'final_check';DEST.mkdir(exist_ok=True)

def hashes(x):
    q=np.round(np.asarray(x),12);q[q==0]=0
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in q}

def canonical(x):
    x=ablation.center(x);sign=np.where(x[np.arange(len(x)),np.argmax(abs(x),axis=1)]<0,-1.,1.)
    return x*sign[:,None]

def main():
    files={'original':ROOT/'results/dataset.npz','paired':ablation.OLD,'low':ablation.EXTRA,
        'wide':ROOT/'revision3/load_study/results/wheelhop/dataset.npz'}
    sets={};rows=[];lineage=[]
    manifest=json.loads((ROOT/'results/split_manifest.json').read_text());descriptions={r['seed']:r for r in manifest}
    for name,path in files.items():
        z=np.load(path)
        for split in ['train','validation','test']:
            if split+'_x' not in z:continue
            x=z[split+'_x'];x=x[:,0,:-1] if x.ndim==3 else x[:,:34]
            ids=z[split+'_scenario'];ids_set=set(map(int,ids));key=name+'_'+split
            sets[key]=dict(ids=ids_set,features=hashes(canonical(x)),preview=hashes(canonical(np.c_[np.zeros((len(x),4)),x[:,4:]])[:,4:]))
            mismatches=[]
            for identity in sorted(ids_set):
                if name in ['original','paired']:
                    desc=descriptions[identity];assert desc['split']==split
                    r=core.road_profile(desc['road'],identity,4.)[1]
                else:r=(low_profile(identity) if name=='low' else wide_profile(identity))[0]
                windows=np.lib.stride_tricks.sliding_window_view(r,30)
                allowed=hashes(windows);actual=hashes(x[ids==identity,4:])
                if actual-allowed:mismatches.append(identity)
            assert not mismatches,(key,mismatches)
            rows.append(dict(dataset=name,split=split,scenarios=len(ids_set),samples=len(x),
                scenario_ids=sorted(ids_set),file_sha256=sha(path),synthetic_preview_provenance='Every window regenerated and matched to its declared synthetic road.'))
    original=np.load(files['original']);paired=np.load(files['paired'])
    for split in ['train','validation','test']:
        assert np.array_equal(original[split+'_x'][::2,:34],paired[split+'_x'][:,0,:34])
        assert np.array_equal(original[split+'_scenario'][::2],paired[split+'_scenario'])
        assert np.all(paired[split+'_x'][:,:,-1]==GRID)
        lineage.append(dict(split=split,paired_source='Every second source row, with the road split unchanged; all mass labels remain together.'))
    overlaps=[]
    for a,b in combinations(sets,2):
        # Original/paired are explicitly nested representations in the same
        # split. Only cross-split matches constitute data leakage here.
        if a.rsplit('_',1)[1]==b.rsplit('_',1)[1]:continue
        overlaps.append(dict(left=a,right=b,scenario_overlap=len(sets[a]['ids']&sets[b]['ids']),
            feature_overlap_after_height_and_sign_symmetry=len(sets[a]['features']&sets[b]['features']),
            preview_overlap_after_height_and_sign_symmetry=len(sets[a]['preview']&sets[b]['preview'])))
    assert all(not r['scenario_overlap'] and not r['feature_overlap_after_height_and_sign_symmetry'] and not r['preview_overlap_after_height_and_sign_symmetry'] for r in overlaps)
    p=np.load(OUT/'nominal1.npz');raw=paired['train_x'][:,0,:34]
    norm=dict(mean_max_error=float(np.max(abs(p['mean']-raw.mean(0)))),scale_max_error=float(np.max(abs(p['scale']-np.maximum(raw.std(0),1e-6)))))
    assert max(norm.values())<1e-14
    off=np.load(ROOT/'revision3/further/results/offgrid_data.npz')
    for split in ['validation','test']:
        assert np.array_equal(off[split+'_x'],paired[split+'_x'][::4,0,:34])
        assert np.array_equal(off[split+'_scenario'],paired[split+'_scenario'][::4])
    assert not set(off['masses'])&set(GRID)
    test_roads=[]
    used_training=set().union(*(v['ids'] for k,v in sets.items() if k.endswith('_train')))
    used_validation=set().union(*(v['ids'] for k,v in sets.items() if k.endswith('_validation')))
    for family in ['sine','multisine','bump','low','flat','measured']:
        rr,ids,n=roads(family);test_roads.append(dict(family=family,count=len(ids),ids=list(map(int,ids)),sha256=hashlib.sha256(rr.tobytes()).hexdigest()))
        assert not set(ids)&(used_training|used_validation)
    # Measured profiles share a physical source. Evaluation intervals, rather
    # than their overlapping run-in/preview padding, define distinct segments.
    measured_intervals=[dict(group=g,segment=i,start_m=base+i*60+20,end_m=base+i*60+80)
        for g,base in [('original',0),('additional',1000),('centered',2000)] for i in range(8)]
    for a,b in combinations(measured_intervals,2):assert max(a['start_m'],b['start_m'])>=min(a['end_m'],b['end_m'])
    predictor_sets=[];previous_ids=set().union(*(s['ids'] for s in sets.values()),*(set(r['ids']) for r in test_roads))
    prior_previews=set().union(*(s['preview'] for s in sets.values()))
    for label,base,count,families in [('development',910000,2,['multisine','bump','wideband','low','flat']),
                                    ('fresh_confirmation',920000,4,['sine','multisine','bump','wideband','low','flat'])]:
        all_ids=[];duplicate=0;nonflat=set()
        for fi,family in enumerate(families):
            n=2400 if family=='flat' or (label=='fresh_confirmation' and family=='low') else 800
            for i in range(count):
                identity=base+10*fi+i;all_ids.append(identity)
                road=wide_profile(identity)[0] if family=='wideband' else core.road_profile('multisine' if family=='low' else family,identity,n*.01,amplitude=.0001 if family=='low' else None)[1]
                pv=np.lib.stride_tricks.sliding_window_view(road,30)[:n]
                hh=hashes(canonical(np.c_[np.zeros((len(pv),4)),pv])[:,4:]);duplicate+=len(hh&prior_previews)
                nonflat.update(hh-hashes(np.zeros((1,30))))
        assert not set(all_ids)&previous_ids and duplicate==0
        previous_ids.update(all_ids)
        # The zero windows on flat roads and either side of a bump are intentional.
        if label=='development':development_previews=nonflat
        else:assert not nonflat&development_previews
        predictor_sets.append(dict(group=label,road_ids=all_ids,overlap_with_training_validation_test_previews=duplicate,
            flat_road_note='Zero windows on flat roads and before/after bumps are deliberately identical; all nonzero development/confirmation preview windows differ.'))
    report=dict(status='passed',datasets=rows,cross_split_checks=overlaps,paired_lineage=lineage,
        normalization=norm,offgrid='Validation/test subsetting only; all four masses absent from the training grid.',
        closed_loop_tests=test_roads,measured_evaluation_intervals=measured_intervals,predictor_sets=predictor_sets,
        distinction='Measured segments are from one road source, with non-overlapping evaluation intervals and overlapping padding within each group. They are not independent source roads. Existing tests have been revisited during revision and are treated as regression evidence; the final predictor also receives a fresh frozen synthetic confirmation set.',
        training_code=['run_experiments.py','train_mass_heads.py','refine_road_coverage.py','revision3/load_study/wheelhop_coverage.py','revision3/robustness/learning.py'],
        final_policy_sha256=sha(OUT/'nominal1.npz'))
    dump(DEST/'data_independence.json',report)
    print('Data audit passed:',len(rows),'dataset/split groups,',len(overlaps),'cross-split checks; normalization errors',norm,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
