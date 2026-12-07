from environment import *
from controlled_tests import run
from physics import matrices

def main():
    p=EquilibriumPolicy(FINAL_PATH);x=-p.mean/p.scale
    d0=(x@p.w[0]+p.b[0])>0;h=np.maximum(x@p.w[0]+p.b[0],0);d1=(h@p.w[1]+p.b[1])>0
    jac=(p.w[0]/p.scale[:,None]*d0)@p.w[1]*d1
    jac=jac@p.w[2]*500;local=[]
    for mass in [200,240,270,300,330,360,420,450]:
        hi=int(np.clip(np.searchsorted(p.grid,mass,side='right'),1,7));lo=hi-1;a=(mass-p.grid[lo])/(p.grid[hi]-p.grid[lo]);k=(1-a)*jac[:4,lo]+a*jac[:4,hi]
        ad,bd,ed=core.discrete(mass);h,fx,fr=matrices(mass);km=-500*np.linalg.solve(h,fx)[0]
        local.append(dict(mass=mass,nn_radius=float(max(abs(np.linalg.eigvals(ad+np.outer(bd,k))))),mpc_radius=float(max(abs(np.linalg.eigvals(ad+np.outer(bd,km))))),nn_gain=k.tolist(),mpc_gain=km.tolist()))
    dump(RESULTS/'local_analysis.json',local);print('local',local,flush=True)
    rows=[]
    for family in ['flat','low','multisine']:
        _,r=core.road_profile('flat' if family=='flat' else 'multisine',53000,24,amplitude=.0001 if family=='low' else None)
        for error in [0.,.05,.2,1.]:
            for mode in ['true','mpc_true']:
                tr=run(r,2400,300,53000,mode=mode,reference_error_mm=error)
                rows.append(dict(family=family,reference_error_mm=error,mode=mode,**metrics(tr,300),final_force=float(tr['u'][-1]),final_body=float(tr['final_x'][0])))
        print('reference pilot',family,flush=True)
    csvwrite(RESULTS/'reference_pilot.csv',rows)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
