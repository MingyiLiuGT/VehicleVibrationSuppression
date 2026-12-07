from runtime import *
from physics import *
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

def main():
 rng=np.random.default_rng(301);errors={k:0. for k in ['equilibrium_force','coordinate_step','contact_balance','matrices','warm_force_N','warm_objective','warm_residual']}
 warm=AdaptiveMPC();rebuilt=AdaptiveMPC(reuse=False)
 for i,m in enumerate(np.r_[200,300,420,rng.uniform(200,450,97)]):
  eq=equilibrium(m);ac,bc,ec=core.continuous(m);grav=np.array([0,-(m-300)*G/m,0,0]);a,b,e=core.discrete(m)
  errors['equilibrium_force']=max(errors['equilibrium_force'],float(max(abs(ac@eq+grav))))
  x=eq+rng.normal(0,[.015,.1,.005,.1]);u=rng.uniform(-500,500);r=rng.uniform(-.02,.02)
  step=eq+a@(x-eq)+b*u+e*r
  direct=solve_ivp(lambda t,z:ac@z+bc*u+ec*r+grav,[0,.01],x,rtol=1e-11,atol=1e-12).y[:,-1]
  errors['coordinate_step']=max(errors['coordinate_step'],float(max(abs(step-direct))))
  acc,tr,fz=output(x,u,r,m);dx=ac@x+bc*u+ec*r+grav
  errors['contact_balance']=max(errors['contact_balance'],abs(fz-((m+40)*G+m*acc+40*dx[3])))
  old=core.MPC(m);h,fx,fr=matrices(m)
  errors['matrices']=max(errors['matrices'],max(float(np.max(abs(q-v))) for q,v in [(h,old.h),(fx,old.fx),(fr,old.fr)]))
  road=rng.normal(0,.01,30);warm.update_model(m);rebuilt.update_model(m)
  ua=warm.solve(x-eq,road);ub=rebuilt.solve(x-eq,road);uc,_=old.solve(x-eq,road)
  errors['warm_force_N']=max(errors['warm_force_N'],abs(ua-ub),abs(ua-uc))
  obj=lambda v:.5*v@h@v+(fx@(x-eq)+fr@road)@v
  errors['warm_objective']=max(errors['warm_objective'],abs(obj(warm.v)-obj(rebuilt.v)))
  errors['warm_residual']=max(errors['warm_residual'],warm.residual())
 assert errors['coordinate_step']<1e-9 and errors['equilibrium_force']<1e-10 and errors['contact_balance']<1e-9 and errors['matrices']<1e-10
 assert errors['warm_force_N']<.01 and errors['warm_objective']<1e-4 and errors['warm_residual']<1e-4
 dump(RESULTS/'physics_verification.json',dict(cases=100,errors=errors,static_travel_420_mm=float((equilibrium(420)[0]-equilibrium(420)[2])*1000),interpretation='Mass changes by transfer at body velocity; no impact or rocket term. Nominal coordinates continuous, moving equilibrium coordinates jump by e(old)-e(new).'))
 print(errors,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
