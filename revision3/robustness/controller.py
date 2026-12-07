"""Single selected NN with held-load state prediction and dynamic RLS access."""
from study import *
from driving_observer import DrivingObserver
from preview_alignment import PreviewBuffer

def selected_path():
    return ROOT/json.loads((OUT/'learning_selection.json').read_text())['path']

class Controller:
    def __init__(self,path=None):
        self.policy=EquilibriumPolicy(selected_path() if path is None else path)
        self.held=None;self.observer=None
    def prepare(self,mass,initial_state,reference,policy_mass=None,velocity_delay_samples=0,observer_scale=.1):
        mass=float(np.clip(mass,200,450))
        self.observer=DrivingObserver(mass,np.asarray(initial_state)-reference,observer_scale,velocity_delay_samples)
        self.preview_buffer=PreviewBuffer(self.observer.x[2])
        self.held=HeldPolicy(self.policy,mass if policy_mass is None else policy_mass,np.zeros(4))
    def held_action(self,velocity,preview,current_road=None,preview_offset_s=0.):
        if self.held is None:raise RuntimeError('Prepare held load before driving.')
        preview=self.preview_buffer.align(preview,preview_offset_s)
        u,raw=self.held.action(self.observer.x,preview)
        self.observer.update(u,preview[0] if current_road is None else current_road,np.asarray(velocity))
        return u,raw
    def changing_load_action(self,nominal_state,preview,mass):
        mass=float(np.clip(mass,200,450))
        return self.policy.action(np.asarray(nominal_state)-equilibrium(mass),preview,mass)

