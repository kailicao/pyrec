"""Thermohaline mixing as an option: a convection family that is YREC's (or another's) in every other respect and adds
a diffusion coefficient where the mean molecular weight increases outward in a layer stable against convection, which
pyrec.mixing.advance_composition applies (pyrec.mixing.diffuse).

Such a layer forms on the red giant branch after the bump, where 3He burns to 4He and two protons and lowers the mean
molecular weight just outside the hydrogen-burning shell. The coefficient has the form of Ulrich (1972) and
Kippenhahn, Ruschenplatt & Thomas (1980), with one number, C, for the shape of the fingers:

    D = C (kappa_T) (phi / delta) nabla_mu / (nabla - nabla_ad),    kappa_T = 16 sigma T^3 / (3 kappa rho^2 c_P),

where nabla_mu = d ln mu / d ln P is negative (mu increases outward), nabla < nabla_ad, delta = -d ln rho / d ln T, and
phi = d ln rho / d ln mu is taken as 1, the ideal gas's. C has no agreed value: 12 for the blobs of Kippenhahn
et al., 658 for Ulrich's fingers five times as long as wide, and 1000 where Charbonnel & Zahn (2007) match the surface
abundances of red giants. So C is always given.

mu is that of a fully ionized gas, computed from the State's species: the region this is for is hot. The gradients, the
opacity, c_P, and delta are the last structure's (`last_structure`: coefft's arrays).

D depends on the gradient it removes. With the gradient of the step's start, the mixed layer's front would move by one
shell a step at most, and a layer once flat would have no D at all. So the coefficients of a step are those at its
end (`end_of_step`): 1 / mu is linear in the abundances and diffuses as they do, and its implicit step, D included, is
solved for first.

The mixing comes before the step's burning (`mixing_coefficients_before_burning`): It brings 3He into shells where it
burns within the step, and the energy rate, which goes as its square, needs the burned-down abundance. The two take
turns, so the surface abundances depend on the step's length; `substeps` splits each step for them alone, and the
error falls as 1 / substeps (docs/options.md has numbers).
The light elements burn once a step, whatever it is, so 7Li needs shorter steps instead.

The inversion needs YREC's NITER3 > 0 (`solver.iterations_level3`). With NITER3 = 0, YREC keeps the composition of
iteration level 1, whose hydrogen comes from EQBURN with 3He no higher than its equilibrium abundance: 3He above that
burns to 4He without returning its protons, mu rises inward where it should fall, and this family finds nothing to
mix. It warns then, once a run.

Classes
-------
Thermohaline : YREC's convection with thermohaline mixing's coefficients, alone or beside an overshoot's.

Functions
---------
mean_molecular_weight : mu of the fully ionized gas, from the State's composition.
last_structure : The gradients, opacity, c_P, and d ln rho / d ln T of the last structure.
thermohaline_coefficients : D by interface, from the composition as it is.
end_of_step : 1 / mu after a step of its own diffusion.

"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np

from pyrec.physics.convection import Convection
from pyrec.state import State
from pyrec.support import accel

# (1 + charge) / mass number by the State's species: X, Y (4He), the metals beyond the CNO isotopes (1/2 each), 3He,
# 12C, 13C, 14N, 15N, 16O, 17O, 18O. The light elements (rows 12 to 15) are too rare to count.
PARTICLES = np.array([2.0, 3.0 / 4.0, 1.0 / 2.0, 1.0, 7.0 / 12.0, 7.0 / 13.0, 8.0 / 14.0, 8.0 / 15.0, 9.0 / 16.0,
                      9.0 / 17.0, 9.0 / 18.0])


class Thermohaline(Convection):
    """YREC's convection, adding thermohaline mixing's coefficients (`mixing_coefficients_before_burning`).

    Parameters
    ----------
    coefficient : float
        C in the formula of the module's docstring.
    overshoot : Convection, optional
        A family whose `mixing_coefficients` are added too, such as an ExponentialOvershoot; None: thermohaline mixing
        alone. (The slot `convection` takes one family.)
    substeps : int, optional
        The parts of each step in which the mixing and the burning alternate: 8, unless given.

    Methods
    -------
    mixing_coefficients : The overshoot's coefficients, after the burning.
    mixing_coefficients_before_burning : Thermohaline mixing's own.

    """

    def __init__(self, coefficient: float, overshoot: Convection | None = None, substeps: int = 8) -> None:
        if not coefficient > 0.0:
            raise ValueError('Thermohaline: coefficient > 0')
        if int(substeps) != substeps or substeps < 1:
            raise ValueError('Thermohaline: substeps, a whole number from 1')
        self.coefficient = float(coefficient)
        self.overshoot = overshoot
        self.mixing_substeps = int(substeps)
        self._warned = False

    def mixing_coefficients(self, state: State, timestep: float, out: np.ndarray) -> None:
        """The overshoot's coefficients added to out (after the burning, as without this family)."""

        if self.overshoot is not None:
            self.overshoot.mixing_coefficients(state, timestep, out)

    def mixing_coefficients_before_burning(self, state: State, timestep: float, out: np.ndarray) -> None:
        """Add thermohaline mixing's coefficients (cm^2 s^-1) to out, by interface: out[j] between shells j and
        j + 1."""

        from pyrec._translated.io import nmlpar_mod
        from pyrec.mixing import ZONE_D, couplings
        if nmlpar_mod.niter3 <= 0 and nmlpar_mod.niter4 <= 0 and not self._warned:
            self._warned = True
            warnings.warn('Thermohaline: NITER3 = 0 (solver.iterations_level3), so YREC burns 3He above its '
                          'equilibrium abundance without returning its protons, and no inversion of the mean '
                          'molecular weight forms: set it above 0', stacklevel=2)
        m = state.n_shells
        per_log = _per_log_mu(state, self.coefficient)
        if not per_log.any():
            return
        j = np.arange(1, m + 1)
        particles = 1.0 / mean_molecular_weight(state.composition[:, j])
        dm, coupling = couplings(state, timestep)
        convective = np.asarray(state.convective[j], dtype=bool)
        linear = out[1:m] + np.where(convective[:-1] & convective[1:], ZONE_D, 0.0)
        end = end_of_step(particles, dm, coupling * linear, coupling * per_log)
        out[1:m] += per_log * np.maximum(np.log(end[:-1] / end[1:]), 0.0)


def mean_molecular_weight(composition: np.ndarray) -> np.ndarray:
    """mu of the fully ionized gas, from the State's composition (rows 1 to 11, by shell)."""

    x = composition[1:12]
    metals = x[2] - x[4:].sum(axis=0)                     # Z less the CNO isotopes, which have rows of their own
    return 1.0 / (PARTICLES[[0, 1, 3]] @ x[[0, 1, 3]] + PARTICLES[2] * metals + PARTICLES[4:] @ x[4:])


def last_structure() -> SimpleNamespace:
    """coefft's arrays, set at every shell by each iteration of the solver: `gradients` (SDEL), `kappa` (SO), `cp`
    (SCP), and `dlnrho_dlnt` (PQDT). Not PHYSIC's c_P and d ln rho / d ln T (CP, SQDT; profiles.pyrec_out): Without
    rotation, YREC calls PHYSIC for the starting model alone, and they stay that model's."""

    from pyrec._translated.io import pulse1_mod
    from pyrec._translated.solver import scrtch_mod
    return SimpleNamespace(gradients=scrtch_mod.sdel, kappa=scrtch_mod.so, cp=scrtch_mod.scp,
                           dlnrho_dlnt=pulse1_mod.pqdt)


def _per_log_mu(state: State, coefficient: float, out=None) -> np.ndarray:
    """D over the rise of ln mu from shell j to j + 1, by interface (index 0: between shells 1 and 2), shape
    (n_shells - 1,): 0 where neither shell is radiative (`out`, `last_structure()` by default). The rest is the two
    shells' mean; at a convective zone's edge, the radiative shell's own values, so that the mixed layer reaches the
    zone and with it the surface."""

    from pyrec._translated.io import constants_mod
    o = last_structure() if out is None else out
    m = state.n_shells
    j = np.arange(1, m + 1)
    excess = o.gradients[2, j] - o.gradients[3, j]                     # nabla - nabla_ad
    # The shells whose values count: radiative, and reached by the solver (before a run's first structure, none is).
    valid = ~np.asarray(state.convective[j], dtype=bool) & (excess < 0.0) & (o.cp[j] > 0.0) & (o.kappa[j] > 0.0)
    k = j[valid]
    # kappa_T / (delta (nabla - nabla_ad)) at those shells, 0 at the others.
    factor = np.zeros(m)
    factor[valid] = (16.0 * 10.0 ** (constants_mod.csigl + 3.0 * state.log_temperature[k] - 2.0 * state.log_density[k])
                     / (3.0 * o.kappa[k] * o.cp[k] * np.abs(o.dlnrho_dlnt[k]) * excess[valid]))
    count = valid[:-1].astype(int) + valid[1:]
    step = np.log(10.0) * np.diff(state.log_pressure[j])
    here = (count > 0) & (step < 0.0)
    d = np.zeros(max(m - 1, 0))
    d[here] = coefficient * (factor[:-1] + factor[1:])[here] / count[here] / step[here]
    return d


def thermohaline_coefficients(state: State, coefficient: float, out=None) -> np.ndarray:
    """The module docstring's D for the composition as it is, by interface (index j: between shells j and j + 1; 0 and
    n_shells unused), shape (len(state.log_mass),): 0 where mu does not increase outward or neither shell is radiative
    (`out`, `last_structure()` by default)."""

    m = state.n_shells
    d = np.zeros(state.log_mass.shape[0])
    rise = np.diff(np.log(mean_molecular_weight(state.composition[:, 1:m + 1])))
    d[1:m] = _per_log_mu(state, coefficient, out) * np.maximum(rise, 0.0)
    return d


@accel.njit
def end_of_step(start: np.ndarray, dm: np.ndarray, linear: np.ndarray, own: np.ndarray, tolerance: float = 1.0e-12,
                iterations: int = 5000) -> np.ndarray:
    """1 / mu at the end of a step of its diffusion, implicit in D too: the w with

        dm_j (w_j - start_j) + F_j - F_{j-1} = 0,    F_j = (linear_j + own_j max(ln(w_j / w_{j+1}), 0)) (w_j - w_{j+1}).

    The flux grows with the difference, so the solution is unique. Newton's method, solved for w rather than for its
    change, since the change's right-hand side would be the difference of the zones' huge terms; the front of the mixed
    layer moves about a shell an iteration, hence their number.

    Parameters
    ----------
    start : np.ndarray, shape: `(n,)`, dtype: ``float64``
        1 / mu by shell, center to surface, at the start of the step.
    dm, linear, own : np.ndarray, shape: `(n,)`, `(n - 1,)`, `(n - 1,)`, dtype: ``float64``
        By shell and by interface, pyrec.mixing.couplings' masses and its couplings times the D that does not depend
        on mu, and times D over the rise of ln mu.
    tolerance : float
        The largest relative change of w in the last iteration.
    iterations : int
        At most so many; then the last w.

    """
    n = start.shape[0]
    w = start.copy()
    a = np.empty(n - 1)
    known = np.empty(n - 1)
    e = np.empty(n)
    u = np.empty(n)
    d = np.empty(n)
    for _ in range(iterations):
        for i in range(n - 1):
            fall = w[i] - w[i + 1]
            a[i] = linear[i]
            known[i] = 0.0
            if fall > 0.0 and own[i] > 0.0:
                slope = own[i] * 2.0 * fall / (w[i] + w[i + 1])        # own d ln(w) / d w times the fall
                a[i] += own[i] * np.log(w[i] / w[i + 1]) + slope
                known[i] = slope * fall
        # The tridiagonal system by elimination, as in pyrec.mixing.
        for i in range(n):
            lo = a[i - 1] / dm[i] if i > 0 else 0.0
            hi = a[i] / dm[i] if i < n - 1 else 0.0
            right = start[i]
            if i < n - 1:
                right += known[i] / dm[i]
            if i > 0:
                right -= known[i - 1] / dm[i]
            g = 1.0 + lo * e[i - 1] if i > 0 else 1.0
            e[i] = g / (g + hi)
            u[i] = hi / (g + hi)
            d[i] = (right + lo * d[i - 1]) / (g + hi) if i > 0 else right / (g + hi)
        change = 0.0
        new = d[n - 1]
        for i in range(n - 1, -1, -1):
            if i < n - 1:
                new = d[i] + u[i] * new
            change = max(change, abs(new - w[i]) / w[i])
            w[i] = new
        if change <= tolerance:
            break
    return w
