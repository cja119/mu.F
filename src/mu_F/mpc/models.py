"""CasADi models of the case studies, built from the hydra config for the MPC benchmark."""
from abc import ABC, abstractmethod

import casadi as ca
import numpy as np

from mu_F.unit_evaluators.explicit_fn import WW_COD_IN, WW_VFA_IN, WW_PH_IN, WW_C_IN

LOG_FLOOR = 1e-30


class CasadiModel(ABC):
    """Interface every case study's CasADi model offers the MPC.

    Builds the right-hand side, path constraints (<= 0 feasible) and stage reward as CasADi Functions
    of states x, controls u, aux a and the stage's disturbance w; ShrinkingHorizonOCP reads only these.

    """

    n_x: int        # states
    n_u: int        # controls per stage
    n_a: int        # aux (e.g. the retention fraction alpha)
    n_w: int        # stage disturbance (e.g. the day's influent)

    # ---- External Methods ----

    def __init__(self, cfg):
        self.cfg = cfg
        x, u = ca.SX.sym('x', self.n_x), ca.SX.sym('u', self.n_u)
        a, w = ca.SX.sym('a', self.n_a), ca.SX.sym('w', self.n_w)
        self.rhs = ca.Function('rhs', [x, u, a, w], [self._dynamics(x, u, a, w)])
        self.g = ca.Function('g', [x], [self._path_constraints(x)])
        self.reward = ca.Function('reward', [x], [self._reward(x)])

    # ---- Base Methods ----

    @abstractmethod
    def disturbance(self, stage):
        """The stage's disturbance w as a (n_w,) array."""

    @abstractmethod
    def _dynamics(self, x, u, a, w):
        """dx/dt as a CasADi expression."""

    @abstractmethod
    def _path_constraints(self, x):
        """Path constraints g(x), <= 0 feasible, as a CasADi expression."""

    @abstractmethod
    def _reward(self, x):
        """Stage cost rate as a CasADi expression."""


class WasteWaterModel(CasadiModel):
    """AM2 anaerobic digestion (Bernard et al. 2001), mirroring the JAX step in explicit_fn.

    The control is the dilution rate D (or log D, as the JAX model reads it), the aux is the
    retention fraction alpha and the disturbance is the day's influent from the shared tables, offset by the
    scenario's day_offset, with the scenario's constant CO2 influent c_in.

    """

    n_x, n_u, n_a, n_w = 6, 1, 1, 3

    # ---- Overridden Methods ----

    def disturbance(self, stage):
        """(S1_in, S2_in, pH_in) on the stage's day of the influent scenario (stage + day_offset)."""
        day = stage + int(self.cfg.model.get('day_offset', 0))
        return np.array([float(WW_COD_IN[day]), float(WW_VFA_IN[day]), float(WW_PH_IN[day])])

    def _dynamics(self, x, u, a, w):
        """AM2 mass balances (Eqs. 20-25) with the JAX model's smoothed CO2 and pH algebra."""
        m = self.cfg.model
        X1, X2, Z, S1, S2, C = ca.vertsplit(x)
        S1_in, S2_in, pH_in = ca.vertsplit(w)
        D = u[0] if bool(m.get('linear_D', False)) else ca.exp(u[0])
        alpha = a[0]
        Z_in = (float(m.K_a) / (float(m.K_a) + 10.0 ** (-pH_in))) * S2_in

        mu_1 = float(m.mu_1_max) * S1 / (float(m.k_s1) + S1)
        mu_2 = self._mu_2(m, S2)

        k_h, p_t, kl_a = float(m.k_h), float(m.p_t), float(m.kl_a)
        co2 = _softplus(C + S2 - Z, 10.0)
        phi = co2 + k_h * p_t + (float(m.k_6) / kl_a) * mu_2 * X2
        p_c = (phi - ca.sqrt(LOG_FLOOR + _softplus(phi * phi - 4.0 * k_h * p_t * co2, 10.0))) / (2.0 * k_h)
        q_c = kl_a * (co2 - k_h * p_c)

        return ca.vertcat((mu_1 - alpha * D) * X1,
                          (mu_2 - alpha * D) * X2,
                          D * (Z_in - Z),
                          D * (S1_in - S1) - float(m.k_1) * mu_1 * X1,
                          D * (S2_in - S2) + float(m.k_2) * mu_1 * X1 - float(m.k_3) * mu_2 * X2,
                          D * (float(m.get('c_in', WW_C_IN)) - C) - q_c + float(m.k_4) * mu_1 * X1 + float(m.k_5) * mu_2 * X2)

    def _path_constraints(self, x):
        """COD, VFA, upper and lower pH and Z > S2, each normalised by its threshold."""
        m = self.cfg.model
        X1, X2, Z, S1, S2, C = ca.vertsplit(x)
        pH = (ca.log10(_softplus(Z - S2, 20.0) + LOG_FLOOR) - ca.log10(_softplus(C - Z + S2, 20.0) + LOG_FLOOR)
              - np.log10(float(m.k_b)))
        cod_max, s2_max, ph_min, ph_max = float(m.cod_max), float(m.s2_max), float(m.ph_min), float(m.ph_max)
        return ca.vertcat(((S1 + float(m.gamma) * S2) - cod_max) / cod_max,
                          (S2 - s2_max) / s2_max,
                          (pH - ph_max) / ph_max,
                          (ph_min - pH) / ph_min,
                          (S2 + float(m.eps_z_s2) - Z) / (_smooth_abs(Z) + _smooth_abs(S2)))

    def _reward(self, x):
        """-q_m / Q_M_REF, the negated methane flow."""
        m = self.cfg.model
        return -float(m.k_6) * self._mu_2(m, x[4]) * x[1] / float(m.q_m_ref)

    # ---- Private Methods ----

    @staticmethod
    def _mu_2(m, S2):
        """Haldane growth rate of the methanogens."""
        return float(m.mu_2_max) * S2 / (S2 + float(m.k_s2) + S2 * S2 / float(m.k_i2))


def _softplus(x, beta):
    """Softplus with smoothness beta, written to stay finite for large |beta x|."""
    return (ca.fmax(beta * x, 0.0) + ca.log1p(ca.exp(-ca.fabs(beta * x)))) / beta


def _smooth_abs(x, eps=1e-6):
    """Smooth |x| = sqrt(x^2 + eps^2), as in the JAX model."""
    return ca.sqrt(x * x + eps * eps)


models = {'waste_water': WasteWaterModel}
