"""Fixed nominal-equilibrium coordinates, exact payload transport and warm QP."""
from runtime import *
import core
from scipy import sparse
import osqp
G=9.81;M0=300.;GRID=np.array([200,240,270,300,330,360,420,450.])

def equilibrium(m):
 m=np.asarray(m);d=(m-M0)*G
 return np.stack((-d*(1/core.KS+1/core.KT),np.zeros_like(d),-d/core.KT,np.zeros_like(d)),axis=-1)

def output(x,u,r,m,physical=True):
 force=-core.KS*(x[...,0]-x[...,2])-core.CS*(x[...,1]-x[...,3])+u
 acc=(force-((m-M0)*G if physical else 0))/m
 travel=x[...,0]-x[...,2]
 fz=(M0+core.MU)*G-core.KT*(x[...,2]-r)
 return acc,travel,fz

class Estimator:
 def __init__(self,physical=True):self.theta=1.;self.p=100.;self.physical=physical
 @property
 def mass(self):return M0/self.theta
 def update(self,x,u,a):
  f=-core.KS*(x[0]-x[2])-core.CS*(x[1]-x[3])+u
  phi=f/M0+(G if self.physical else 0);y=a+(G if self.physical else 0)
  if abs(phi)<.02:return
  k=self.p*phi/(.97+phi*phi*self.p)
  self.theta=float(np.clip(self.theta+k*(y-phi*self.theta),M0/480,M0/180))
  self.p=float(np.clip((self.p-k*phi*self.p)/.97,1e-8,1e4))

def matrices(m,n=30):
 ad,bd,ed=core.discrete(m)
 ac,bc,_=core.continuous(m)
 c=np.array([ac[1],np.array([1,0,-1,0])/core.TRAVEL_SCALE,np.array([0,0,core.KT,0])/core.LOAD_SCALE])
 d=np.array([bc[1]*500,0,0]);er=np.array([0,0,-core.KT/core.LOAD_SCALE])
 powers=np.empty((n,4,4));powers[0]=np.eye(4)
 for i in range(1,n):powers[i]=ad@powers[i-1]
 gx=np.einsum('ij,kjl->kil',c,powers)
 hu=np.einsum('ij,kjl,l->ki',c,powers,bd*500)
 hr=np.einsum('ij,kjl,l->ki',c,powers,ed)
 lag=np.arange(n)[:,None]-np.arange(n)[None,:]-1
 gu=np.where((lag>=0)[...,None],hu[np.maximum(lag,0)],0).transpose(0,2,1)
 gr=np.where((lag>=0)[...,None],hr[np.maximum(lag,0)],0).transpose(0,2,1)
 for j in range(3):gu[:,j,:]+=np.eye(n)*d[j];gr[:,j,:]+=np.eye(n)*er[j]
 sw=np.sqrt(core.WEIGHTS)[None,:,None]
 gx=(gx*sw).reshape(3*n,4);gu=(gu*sw).reshape(3*n,n);gr=(gr*sw).reshape(3*n,n)
 h=2*(gu.T@gu+core.EFFORT*np.eye(n))
 return h,2*gu.T@gx,2*gu.T@gr

class AdaptiveMPC:
 """Full model and Hessian update; reuse CSC pattern, workspace and iterates."""
 def __init__(self,mass=300.,reuse=True,limit=500.):
  self.n=30;self.mass=None;self.reuse=reuse;self.limit=limit;self.solver=None
  self.cols=np.repeat(np.arange(self.n),np.arange(1,self.n+1));self.rows=np.concatenate([np.arange(j+1) for j in range(self.n)])
  self.indptr=np.r_[0,np.cumsum(np.arange(1,self.n+1))]
  self.update_model(mass)
 def update_model(self,m):
  if m==self.mass:return
  self.h,self.fx,self.fr=matrices(m,self.n);px=self.h[self.rows,self.cols]
  if self.solver is None or not self.reuse:
   self.solver=osqp.OSQP()
   self.solver.setup(P=sparse.csc_matrix((px,self.rows,self.indptr),shape=(self.n,self.n)),q=np.zeros(self.n),A=sparse.eye(self.n,format='csc'),l=np.full(self.n,-self.limit/500),u=np.full(self.n,self.limit/500),verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=20000,polishing=False,adaptive_rho=True,check_termination=10)
  else:self.solver.update(Px=px)
  self.mass=m
 def solve(self,x,road):
  self.f=self.fx@x+self.fr@road;self.solver.update(q=self.f);res=self.solver.solve(raise_error=True)
  if res.info.status!='solved':raise RuntimeError(res.info.status)
  self.v=res.x.copy();self.info=res.info
  return float(np.clip(res.x[0]*500,-self.limit,self.limit))
 def residual(self):return float(np.max(abs(self.v-np.clip(self.v-(self.h@self.v+self.f),-self.limit/500,self.limit/500))))
