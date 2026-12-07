"""Revalidate retained static-calibration perturbations with the selected path."""
from study import *
from final_validation import held_run,FINAL,selected
from parked_experiments import roads

def main():
    conditions=[('nominal',{}),('ks_minus10',{'ks':18000.}),('ks_plus10',{'ks':22000.}),
        ('preload_minus20',{'preload_error':-20.}),('preload_plus20',{'preload_error':20.}),
        ('position_minus1',{'state_bias_mm':-1.}),('position_plus1',{'state_bias_mm':1.}),
        ('force_minus10',{'force_sensor_bias':-10.}),('force_plus10',{'force_sensor_bias':10.})]
    rows=[];folder=FINAL/'calibration_traces';folder.mkdir(exist_ok=True)
    dump(FINAL/'calibration_protocol.json',dict(conditions=conditions,masses=[200,420],families=['multisine','measured'],
        scope='Same complete calibration perturbation cases as the preceding manuscript, with the selected NN and shared held-load prediction in NN/MPC. Shared position offset cancels in initialization; mass weighing and model mismatch remain physical.'))
    methods=['calibrated','mpc_calibrated']
    for label,kw in conditions:
        for family in ['multisine','measured']:
            rr,ids,steps=roads(family)
            for mass in [200,420]:
                stored=[]
                for road,identity in zip(rr,ids):
                    traces={}
                    for mode in methods:
                        tr=held_run(road,steps,mass,int(identity),mode,**kw);traces[mode]=tr
                        rows.append(dict(condition=label,family=family,mass=mass,road_id=int(identity),method=mode,
                            calibration_mass=float(tr['calibration_mass']),**metrics(tr,mass,kw.get('ks',core.KS),kw.get('preload_error',0.),start=200 if family=='measured' else 0)))
                    stored.append(traces)
                data={k:np.stack([[tr[m][k] for m in methods] for tr in stored]) for k in stored[0][methods[0]]}
                np.savez_compressed(folder/f'{label}_{family}_{mass}.npz',**data,method=np.array(methods),road_id=ids,mass=np.array(mass))
                csvwrite(FINAL/'calibration_per_road.csv',rows)
        print('calibration',label,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
