"""The equation of state's thermodynamic consistency, tested on a grid of log P and log T (any EOS family, after a
case's tables are loaded: pyrec.setup).

An EOS family gives rho, delta = -(d ln rho / d ln T)_P, alpha = (d ln rho / d ln P)_T, c_P, and nabla_ad at (P, T),
but no entropy or internal energy, so the test checks what those quantities determine:

1. the derivatives against central differences of ln rho in ln T and ln P;
2. nabla_ad against P delta / (rho T c_P), which holds for any EOS (Kippenhahn, Weigert & Weiss, eq. 4.21);
3. integrability: T dS = c_P dT - (delta / rho) dP (Kippenhahn, Weigert & Weiss, eq. 4.18) makes dS an exact
   differential only if (d (c_P / T) / d P)_T = -(d (delta / (rho T)) / d T)_P, the Maxwell relation these
   quantities can test; in ln P and ln T, (1 / (T P)) (d c_P / d ln P)_T = -(1 / T) (d [delta / (rho T)] / d ln T)_P,
   both sides by central differences (`_maxwell`).

Each is a relative residual at every inner point of the grid; a table EOS shows its interpolation's inconsistency,
a blend its seams.

Functions
---------
consistency : The three residuals on a grid.

"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Consistency(NamedTuple):
    """Relative residuals on the grid's inner points (shape (n_P - 2, n_T - 2)), NaN where the EOS gave none.

    delta, alpha : the reported derivative against the central difference, (reported - numerical) / |numerical|.
    nabla_ad : (nabla_ad - P delta / (rho T c_P)) / nabla_ad.
    maxwell : the integrability condition's two sides, (left - right) / (c_P / (T P)): in units of the terms' own size
        (both sides vanish for an ideal gas, so that a ratio of the two would measure noise).
    log_pressure, log_temperature : the inner points (2-D, as the residuals).
    """

    delta: np.ndarray
    alpha: np.ndarray
    nabla_ad: np.ndarray
    maxwell: np.ndarray
    log_pressure: np.ndarray
    log_temperature: np.ndarray


def _maxwell(lp, lt, rho, delta, cp, hp, ht):
    """Both sides of (d (c_P/T) / dP)_T = -(d (delta / (rho T)) / dT)_P, in ln P and ln T:
    left = (1 / (T P)) (d c_P / d ln P)_T, right = -(1 / T) d/d ln T [delta / (rho T)]_P."""
    p = 10.0 ** lp
    t = 10.0 ** lt
    dcp_dlnp = (cp[2:, 1:-1] - cp[:-2, 1:-1]) / (2 * hp)
    left = dcp_dlnp / (t[1:-1, 1:-1] * p[1:-1, 1:-1])
    g = delta / (rho * t)
    dg_dlnt = (g[1:-1, 2:] - g[1:-1, :-2]) / (2 * ht)
    right = -dg_dlnt / t[1:-1, 1:-1]
    return left, right


def consistency(eos, log_pressure, log_temperature, x: float, z: float, composition=None) -> Consistency:
    """The residuals of `eos` (an EOS family, its tables loaded) on the grid log_pressure x log_temperature (1-D,
    evenly spaced, increasing), at X = x, Z = z.

    The grid's spacing sets the differences' accuracy: residuals of O(h^2) from the differences themselves; a few
    1e-4 at 0.01 dex for a smooth EOS.

    """
    lp1 = np.asarray(log_pressure, dtype=np.float64)
    lt1 = np.asarray(log_temperature, dtype=np.float64)
    lp, lt = np.meshgrid(lp1, lt1, indexing='ij')
    r = eos(lp, lt, x, z, want_derivatives=False, composition=composition)
    ln10 = np.log(10.0)
    hp = (lp1[1] - lp1[0]) * ln10
    ht = (lt1[1] - lt1[0]) * ln10
    lnrho = np.asarray(r.log_density) * ln10
    delta = -np.asarray(r.dlnrho_dlnt)
    alpha = np.asarray(r.dlnrho_dlnp)
    rho = np.asarray(r.density)
    cp = np.asarray(r.cp)
    inner = (slice(1, -1), slice(1, -1))
    num_delta = -(lnrho[1:-1, 2:] - lnrho[1:-1, :-2]) / (2 * ht)
    num_alpha = (lnrho[2:, 1:-1] - lnrho[:-2, 1:-1]) / (2 * hp)
    with np.errstate(divide='ignore', invalid='ignore'):
        res_delta = (delta[inner] - num_delta) / np.abs(num_delta)
        res_alpha = (alpha[inner] - num_alpha) / np.abs(num_alpha)
        p = 10.0 ** lp
        t = 10.0 ** lt
        nab = np.asarray(r.nabla_ad)
        res_nab = (nab - p * delta / (rho * t * cp))[inner] / nab[inner]
        left, right = _maxwell(lp, lt, rho, delta, cp, hp, ht)
        res_max = (left - right) * (t * p / cp)[inner]       # in units of the terms' size, c_P / (T P)
    return Consistency(res_delta, res_alpha, res_nab, res_max, lp[inner], lt[inner])
