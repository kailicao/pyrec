"""Exponential, diffusive overshoot in the form MIST's models use (MESA's `exponential` overshoot, after Herwig 2000),
as an option beside YREC's step overshoot: a convection family that is YREC's in every other respect and adds diffusion
coefficients beyond each convective boundary, which pyrec.mixing.advance_composition applies (pyrec.mixing.diffuse).

At a boundary between a convective and a radiative shell, at radius r_b (where nabla_rad - nabla_ad changes sign,
interpolated linearly between the two shells), the switch from convective to overshoot mixing sits a distance f0 H_P
inside the convective zone, at r_0, where the mixing-length diffusion coefficient is D_0 = alpha H_P v_c / 3 (v_c the
convective velocity there, or at the zone's last shell where r_0 lies past it; alpha the mixing length in pressure
scale heights). Beyond it, on the radiative side,

    D(r) = D_0 exp(-2 |r - r_0| / (f H_P)),

down to D_min. H_P = P / (rho g) is taken at the boundary throughout. Where two boundaries reach the same interface,
the larger D is kept. The interface between the last convective shell and the first radiative one always has a
coefficient, so that the overshoot region is never cut off from the zone. Inside the convective zones nothing is added
here: YREC mixes them instantly (MIX), and pyrec.mixing.advance_composition holds them mixed during the diffusion. The
convective velocity and the gradients are the last structure's (physic's and coefft's arrays, pyrec.physics.profiles'
`pyrec_out`), so the coefficients of a step come from the model at its start.

YREC's own overshoot (LOVSTC, LOVSTE: a step of ALPHAC, ALPHAE pressure scale heights mixed instantly) stays as the
configuration has it: `convection.core_overshoot: false` and `convection.envelope_overshoot: false` turn it off, and a
run with both at one boundary warns.

Classes
-------
ExponentialOvershoot : YREC's convection with exponential overshoot at the convective boundaries asked for: one f and
    f0 for all of them, or the core's and the envelope's each with its own.

"""

from __future__ import annotations

import math
import warnings

import numpy as np

from pyrec.physics.convection import Convection
from pyrec.state import State


class ExponentialOvershoot(Convection):
    """YREC's convection, adding exponential overshoot's diffusion coefficients (`mixing_coefficients`).

    Parameters
    ----------
    f : float
        The decay length in pressure scale heights (MESA's `overshoot_f`).
    f0 : float
        How far inside the convective zone the overshoot starts, in pressure scale heights (MESA's `overshoot_f0`).
    d_min : float
        The smallest coefficient kept (cm^2 s^-1); beyond it the overshoot ends (MESA's `overshoot_D_min`).
    which : str
        The boundaries that overshoot with f and f0: 'all', 'core' (the top of a convective core), or 'envelope' (the
        base of the surface convection zone).
    core, envelope : tuple of float, optional
        In place of f, f0, and which: (f, f0) above a convective core, and (f, f0) below the envelope, as in
        `ExponentialOvershoot(core=(0.016, 0.008), envelope=(0.0174, 0.0087))`; a boundary not given has none.

    """

    def __init__(self, f: float | None = None, f0: float | None = None, d_min: float = 1.0e-2, which: str = 'all', *,
                 core: tuple[float, float] | None = None, envelope: tuple[float, float] | None = None) -> None:
        own = {'core': core, 'envelope': envelope}
        if core is None and envelope is None:
            if f is None or f0 is None:
                raise ValueError('ExponentialOvershoot: f and f0, or core and envelope')
            own = {which: (f, f0)}
        elif f is not None or f0 is not None or which != 'all':
            raise ValueError('ExponentialOvershoot: f, f0, and which, or core and envelope, not both')
        if which not in ('all', 'core', 'envelope'):
            raise ValueError("ExponentialOvershoot: which is 'all', 'core', or 'envelope'")
        self.overshoots = tuple((w, float(v[0]), float(v[1])) for w, v in own.items() if v is not None)
        if any(not fi > 0.0 or f0i < 0.0 for _, fi, f0i in self.overshoots):
            raise ValueError('ExponentialOvershoot: f > 0 and f0 >= 0')
        self.d_min = float(d_min)
        self._checked = False

    def _warn_of_yrecs_own(self) -> None:
        """A warning, once, where YREC's step overshoot is on at a boundary that overshoots here too."""

        from pyrec._translated.io import nmlpar_mod
        for zone, on, setting in (('core', nmlpar_mod.lovstc, 'core_overshoot'),
                                  ('envelope', nmlpar_mod.lovste, 'envelope_overshoot')):
            if on and any(which in ('all', zone) for which, _, _ in self.overshoots):
                warnings.warn(f"ExponentialOvershoot: YREC's own step overshoot is on at the {zone}'s boundary too; "
                              f"convection.{setting}: false turns it off", stacklevel=3)

    def mixing_coefficients(self, state: State, timestep: float, out: np.ndarray) -> None:
        """Add the overshoot's coefficients (cm^2 s^-1) to out, by interface: out[j] between shells j and j + 1 (the
        larger one where two boundaries reach the same interface)."""

        if not self._checked:
            self._checked = True
            self._warn_of_yrecs_own()
        m = state.n_shells
        total = np.zeros(m - 1)
        for which, f, f0 in self.overshoots:
            total = np.maximum(total, overshoot_coefficients(state, f, f0, self.d_min, which)[1:m])
        out[1:m] += total


def overshoot_coefficients(state: State, f: float, f0: float, d_min: float = 1.0e-2, which: str = 'all',
                           out=None) -> np.ndarray:
    """The exponential overshoot's coefficients by interface (index j: between shells j and j + 1; 0 and n_shells
    unused), shape (len(state.log_mass),), from `state` and the last structure's gradients and convective velocity
    (`out`, pyrec.physics.profiles.pyrec_out() by default)."""

    from pyrec._translated.io import constants_mod
    from pyrec.physics.profiles import pyrec_out
    o = pyrec_out() if out is None else out
    m = state.n_shells
    d = np.zeros(state.log_mass.shape[0])
    if m < 3:
        return d
    j = np.arange(1, m + 1)
    r = 10.0 ** state.log_radius[j]
    p = 10.0 ** state.log_pressure[j]
    rho = 10.0 ** state.log_density[j]
    g = 10.0 ** constants_mod.cgl * 10.0 ** state.log_mass[j] / r ** 2
    hp = p / (rho * g)
    lc = np.asarray(state.convective[j], dtype=bool)
    excess = o.gradients[1, j] - o.gradients[3, j]                   # nabla_rad - nabla_ad
    vc = o.convective_velocity[j]
    alpha = state.mixing_length
    rmid = 0.5 * (r[:-1] + r[1:])                                      # interface k (0-based): shells k+1 and k+2
    for k in range(m - 1):
        if lc[k] == lc[k + 1]:
            continue
        outward = bool(lc[k])                       # the zone below the interface: its top; else its base
        core = outward and bool(lc[:k + 1].all())          # this zone reaches the center: a convective core
        envelope = not outward and bool(lc[k + 1:].all())  # this zone reaches the surface: the convective envelope
        if which == 'core' and not core or which == 'envelope' and not envelope:
            continue
        a, b = excess[k], excess[k + 1]
        w = a / (a - b) if a != b else 0.5
        w = min(max(w, 0.0), 1.0)
        rb = r[k] + w * (r[k + 1] - r[k])
        hpb = hp[k] + w * (hp[k + 1] - hp[k])
        r0 = rb - f0 * hpb if outward else rb + f0 * hpb
        # The velocity no farther out than the zone's last shell: between it and the next, v falls to the radiative
        # shell's 0, which would cut the region off where f0 is small and the boundary near that shell.
        d0 = alpha * hpb * _at(r, vc, min(r0, r[k]) if outward else max(r0, r[k + 1])) / 3.0
        if not d0 > 0.0:
            continue
        span = range(k, m - 1) if outward else range(k, -1, -1)
        for i in span:
            # The interface that holds the boundary itself (i == k) always couples the zone to the overshoot region,
            # wherever between the two shells the boundary lies; within f0 of it D is D_0.
            dist = max((rmid[i] - r0) * (1.0 if outward else -1.0), 0.0)
            di = d0 * math.exp(-2.0 * dist / (f * hpb))
            if di < d_min:
                break
            d[i + 1] = max(d[i + 1], di)
    return d


def _at(r: np.ndarray, v: np.ndarray, x: float) -> float:
    """v at radius x, linear between the shells (r increasing), clipped to the ends."""

    return float(np.interp(x, r, v))
