"""Independent checks of coordinate reset, calibration, and deployment algebra."""
from study_env import *
from load_adaptation import *
from scipy.integrate import solve_ivp


def main():
    rng=np.random.default_rng(50001);errors={k:0. for k in ['equilibrium','coordinate_reset','continuous_step','static_mass','specialization','zero_force','contact_balance']}
    policy=EquilibriumPolicy(deployment_policy())
    for _ in range(100):
        m=float(rng.uniform(200,450));ks=float(rng.uniform(18000,22000));preload=float(rng.uniform(-20,20));r0=float(rng.uniform(-.03,.03))
        origin=equilibrium(m,ks,preload)+r0*HEIGHT
        acc,_,fz=body_outputs(origin,0.,r0,m,ks,preload)
        errors['equilibrium']=max(errors['equilibrium'],abs(acc),abs(fz-(m+core.MU)*G))
        relative=rng.normal(0,[.01,.1,.005,.1]);x=origin+relative;u=float(rng.uniform(-500,500));road=float(rng.uniform(-.02,.02))
        ad,bd,ed=core.discrete(m,ks);eq=equilibrium(m,ks,preload)
        end=eq+ad@(x-eq)+bd*u+ed*(road+r0)
        errors['coordinate_reset']=max(errors['coordinate_reset'],float(np.max(abs((end-origin)-(ad@relative+bd*u+ed*road)))))
        a,b,e=core.continuous(m,ks);gravity=np.array([0.,(preload-(m-M0)*G)/m,0.,-preload/core.MU])
        sol=solve_ivp(lambda t,q:a@q+b*u+e*(road+r0)+gravity,[0,.01],x,rtol=1e-11,atol=1e-12)
        errors['continuous_step']=max(errors['continuous_step'],float(np.max(abs(sol.y[:,-1]-end))))
        # Ideal static force balance also handles known nonzero support force;
        # the experiments use zero support, so all force authority is dynamic.
        support=float(rng.uniform(-100,100));q=equilibrium(m,core.KS,support=support)+r0*HEIGHT
        cal=calibrate(np.tile(q,(100,1)),np.full(100,support),np.full(100,r0))
        errors['static_mass']=max(errors['static_mass'],abs(cal.mass-m))
        reference=origin+rng.normal(0,[.001,0,.001,0]);prepared=HeldPolicy(policy,m,reference)
        preview=rng.normal(0,.01,30);observed=x+rng.normal(0,.001,4)
        raw=policy.action(observed-reference,preview,m)[1]
        got=prepared.action(observed,preview)[1]
        errors['specialization']=max(errors['specialization'],abs(raw-got))
        errors['zero_force']=max(errors['zero_force'],abs(policy.action(r0*HEIGHT,np.full(30,r0),m)[1]))
        acc,_,fz=body_outputs(x,u,road+r0,m,ks,preload)
        wheel=(-m*acc - (m-M0)*G - core.KT*(x[2]-(road+r0)))/core.MU
        errors['contact_balance']=max(errors['contact_balance'],abs(fz-((m+core.MU)*G+m*acc+core.MU*wheel)))
    assert max(errors.values())<1e-7,errors
    zero=AdaptiveMPC(300);force=zero.solve(np.zeros(4),np.zeros(30));assert abs(force)<1e-12
    data=np.load(ROOT/'results/mass_optimization/paired_dense/paired_dataset.npz')
    assert not np.intersect1d(data['train_scenario'],data['validation_scenario']).size
    assert not np.intersect1d(data['train_scenario'],data['test_scenario']).size
    if (HERE/'results/wheelhop/dataset.npz').exists():
        z=np.load(HERE/'results/wheelhop/dataset.npz')
        assert not np.intersect1d(z['train_scenario'],z['validation_scenario']).size
    dump(RESULTS/'verification.json',dict(status='passed',cases=100,errors=errors,
         reset_information='Only observed stationary position and current road datum define the driving coordinate origin; true mass is not used to construct this controller input.',
         calibration_information='Noisy static force/deflection samples supply the mass input. They do not redefine the vibration-state origin.',
         assumptions='The original exact vibration-state feedback assumption is retained; calibration-channel noise and constant position offsets are separately represented.',
         train_validation_test_separation=True,zero_equilibrium_mpc_force_N=force))
    print(errors,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
