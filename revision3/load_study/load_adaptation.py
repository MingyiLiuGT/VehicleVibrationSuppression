"""Stationary load calibration and equilibrium-consistent policy deployment.

Calibration receives measured signals only. Plant truth is isolated in the
experiment driver. The parked actuator is set to zero; no hidden force bias
or extra force authority is introduced during driving.
"""
from study_env import *
from dataclasses import dataclass

G = 9.81
M0 = 300.
HEIGHT = np.array([1., 0., 1., 0.])


def equilibrium(mass, ks=core.KS, preload_error=0., support=0.):
    delta_weight = (np.asarray(mass) - M0) * G
    zu = -delta_weight / core.KT
    zs = zu + (preload_error + support - delta_weight) / ks
    return np.stack((zs, np.zeros_like(zs), zu, np.zeros_like(zs)), axis=-1)


@dataclass
class Calibration:
    mass: float
    reference: np.ndarray
    theoretical_reference: np.ndarray
    mass_standard_error: float
    samples: int


class EquilibriumPolicy(MassConditionedPolicy):
    """Enforce the known MPC zero equilibrium using a fixed output correction.

    Learned weights are unchanged. Subtracting the eight zero-input outputs
    commutes with mass interpolation and is absorbed in the deployed bias.
    """
    def __init__(self, path=DEFAULT_POLICY):
        super().__init__(path)
        self.zero_force = MassConditionedPolicy.heads(self, np.zeros(34))

    def heads(self, features):
        return super().heads(features) - self.zero_force


def calibrate(state_samples, force_samples, road_samples, ks=core.KS):
    """Average static force balance; relative displacement is upward positive.

    Force samples are actuator force on the body (upward positive). The routine
    is called during an externally declared stationary, settled calibration
    window. Road elevation removes the common parking height datum.
    """
    state_samples = np.asarray(state_samples)
    force_samples = np.asarray(force_samples)
    road_samples = np.asarray(road_samples)
    compression = state_samples[:, 2] - state_samples[:, 0]
    estimates = M0 + (ks * compression + force_samples) / G
    mass = float(np.clip(np.mean(estimates), 180., 480.))
    reference = np.mean(state_samples - road_samples[:, None] * HEIGHT, axis=0)
    reference[[1, 3]] = 0.
    return Calibration(mass, reference, equilibrium(mass, ks),
                       float(np.std(estimates, ddof=1) / np.sqrt(len(estimates))),
                       len(estimates))


class HeldPolicy:
    """Exactly specialize the existing eight-output NN at a held mass/reference."""
    def __init__(self, policy, mass, reference):
        mass = float(np.clip(mass, policy.grid[0], policy.grid[-1]))
        high = int(np.clip(np.searchsorted(policy.grid, mass, side='right'), 1, len(policy.grid) - 1))
        low = high - 1
        alpha = (mass - policy.grid[low]) / (policy.grid[high] - policy.grid[low])
        self.w0 = policy.w[0] / policy.scale[:, None]
        offset = policy.mean.copy()
        offset[:4] += reference
        self.b0 = policy.b[0] - offset @ self.w0
        self.w1, self.b1 = policy.w[1], policy.b[1]
        self.w2 = 500 * ((1 - alpha) * policy.w[2][:, low] + alpha * policy.w[2][:, high])
        self.b2 = float(500 * ((1 - alpha) * policy.b[2][low] + alpha * policy.b[2][high]))
        if hasattr(policy, 'zero_force'):
            self.b2 -= (1-alpha)*policy.zero_force[low] + alpha*policy.zero_force[high]

    def predict(self, features):
        h = np.maximum(np.asarray(features) @ self.w0 + self.b0, 0.)
        h = np.maximum(h @ self.w1 + self.b1, 0.)
        return h @ self.w2 + self.b2

    def action(self, state, road):
        raw = float(self.predict(np.r_[state, road]))
        return float(np.clip(raw, -500., 500.)), raw


def body_outputs(state, force, road, mass, ks=core.KS, preload_error=0.):
    net = -ks * (state[..., 0] - state[..., 2]) - core.CS * (state[..., 1] - state[..., 3]) + force
    acc = (net + preload_error - (mass - M0) * G) / mass
    travel = state[..., 0] - state[..., 2]
    contact = (M0 + core.MU) * G - core.KT * (state[..., 2] - road)
    return acc, travel, contact


def stage_cost(acceleration, dynamic_travel, dynamic_tire, force):
    """The original MPC stage objective, in its original normalization."""
    return (acceleration ** 2 + core.WEIGHTS[1] * (dynamic_travel / core.TRAVEL_SCALE) ** 2
            + core.WEIGHTS[2] * (dynamic_tire / core.LOAD_SCALE) ** 2
            + core.EFFORT * (force / core.FORCE_SCALE) ** 2)


def metrics(trace, mass, ks=core.KS, preload_error=0., start=0):
    sl = slice(start, None)
    x, force, road, acc = [trace[k][sl] for k in ['x', 'u', 'road', 'acc']]
    eq = equilibrium(mass, ks, preload_error)
    travel = x[:, 0] - x[:, 2]
    dynamic_travel = travel - (eq[0] - eq[2])
    tire = core.KT * (x[:, 2] - eq[2] - road)
    contact = (M0 + core.MU) * G - core.KT * (x[:, 2] - road)
    cost = stage_cost(acc, dynamic_travel, tire, force)
    return dict(acc_rms=float(np.sqrt(np.mean(acc ** 2))), acc_peak=float(np.max(abs(acc))),
                stage_cost=float(np.mean(cost)), dynamic_travel_rms_mm=float(1000 * np.sqrt(np.mean(dynamic_travel ** 2))),
                physical_travel_peak_mm=float(1000 * np.max(abs(travel))), tire_rms_N=float(np.sqrt(np.mean(tire ** 2))),
                force_rms_N=float(np.sqrt(np.mean(force ** 2))), saturation_pct=float(100 * np.mean(abs(force) >= 495)),
                min_contact_ratio=float(np.min(contact / ((mass + core.MU) * G))),
                mass_abs_error_kg=float(np.mean(abs(trace['mass_used'][sl] - mass))))

