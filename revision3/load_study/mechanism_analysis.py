"""Evaluate the original MPC objective on already-saved matched loss trajectories."""
from study_env import *
from load_adaptation import equilibrium, stage_cost


def main():
    rows = []
    for weight in [0, 25]:
        for interpretation in ['inertial', 'payload']:
            for family in ['sine', 'multisine', 'bump', 'measured', 'low', 'flat']:
                for mass in [200, 420]:
                    path = PREVIOUS / 'results/traces' / f'lambda{weight}_{interpretation}_{family}_switch_{mass}.npz'
                    with np.load(path) as z:
                        lo, hi = (50, 500) if family == 'bump' else (200, 600) if family == 'measured' else (400, 2000)
                        for i, mode in enumerate(z['mode']):
                            x, u, road, acc = [z[k][i, lo:hi] for k in ['x', 'u', 'road', 'acc']]
                            eq = equilibrium(mass) if interpretation == 'payload' else np.zeros(4)
                            travel = (x[:, 0] - eq[0]) - (x[:, 2] - eq[2])
                            tire = core.KT * (x[:, 2] - eq[2] - road)
                            cost = stage_cost(acc, travel, tire, u)
                            rows.append(dict(weight=weight, interpretation=interpretation, family=family,
                                             mass=mass, road_id=int(z['road_id'][i]), mode=str(mode),
                                             stage_cost=float(np.mean(cost)), acc_rms=float(np.sqrt(np.mean(acc**2))),
                                             dynamic_travel_rms_mm=float(1000*np.sqrt(np.mean(travel**2))),
                                             tire_rms_N=float(np.sqrt(np.mean(tire**2))), force_rms_N=float(np.sqrt(np.mean(u**2))),
                                             saturation_pct=float(100*np.mean(abs(u)>=495))))
    csvwrite(RESULTS / 'previous_loss_cost_per_road.csv', rows)
    summary = []
    for interpretation in ['inertial', 'payload']:
        for family in ['sine', 'multisine', 'bump', 'measured', 'low', 'flat']:
            for mass in [200, 420]:
                for weight in [0, 25]:
                    group = [r for r in rows if r['interpretation']==interpretation and r['family']==family and r['mass']==mass and r['weight']==weight and r['mode']=='oracle']
                    summary.append(dict(weight=weight, interpretation=interpretation, family=family, mass=mass,
                                        **{k:float(np.mean([r[k] for r in group])) for k in ['stage_cost','acc_rms','dynamic_travel_rms_mm','tire_rms_N','force_rms_N','saturation_pct']}))
    dump(RESULTS / 'previous_loss_cost_summary.json', summary)
    data = np.load(ROOT / 'results/mass_optimization/paired_dense/paired_dataset.npz')
    teacher = data['train_y'] * 500
    delta = teacher - teacher[:, 3, None]
    dump(RESULTS / 'training_signal_scales.json', dict(split='training', n_states=len(teacher),
         teacher_force_rms_N=float(np.sqrt(np.mean(teacher**2))),
         nonnominal_difference_rms_N=float(np.sqrt(np.mean(delta[:,np.arange(8)!=3]**2))),
         variance_identity='Mean squared action error equals squared mean-head error plus variance of head errors. Differences cancel the common error.'))
    print('Existing trajectories scored with the original MPC objective.',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
