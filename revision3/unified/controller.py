"""One deployed mass-conditioned policy, with held and changing-load modes.

No second neural controller is needed for calibration, RLS or fixed-load
specialization. The underlying validated force map and zero correction are
unchanged. The nominal/residual identity is available for analysis; it is not
an additional online network or a learned residual-control branch.
"""
from study import *

class Controller:
    def __init__(self, path=FINAL_PATH):
        self.policy=EquilibriumPolicy(path)
        self.reference=None
        self.prepared_policy=None

    def prepare(self, mass, reference):
        """Calibrated mass and observed settled origin for ordinary driving."""
        self.reference=np.asarray(reference,dtype=float).copy()
        self.prepared_policy=HeldPolicy(self.policy,mass,self.reference)

    def held_action(self, nominal_state, preview):
        if self.prepared_policy is None:
            raise RuntimeError('Call prepare with the parked calibration first.')
        return self.prepared_policy.action(nominal_state,preview)

    def changing_load_action(self, nominal_state, preview, mass):
        """Causal RLS mass from the previous sample; fixed nominal plant states."""
        used=float(np.clip(mass,self.policy.grid[0],self.policy.grid[-1]))
        return self.policy.action(np.asarray(nominal_state)-equilibrium(used),preview,used)

    def components(self, vibration_state, preview, mass):
        """Exactly separate nominal force and interpolated mass correction."""
        f=self.policy.heads(np.r_[vibration_state,preview])
        nominal=float(f[3])
        correction=float(np.interp(mass,self.policy.grid,f-f[3]))
        return nominal,correction

