"""Composition: the mean molecular weight of a fully ionized gas by shell, physic.f's lines 120–132 (physic's work is
pyrec.physics.profiles, and its mean molecular weight this small module). Bit for bit with the translated physic: the
same operations in the same order. The composition array may hold any number of species (rows); this formula reads
YREC's four (X, Y, Z as one metal, 3He), as physic does: a mixture with more species would add its own function beside
it (docs/design.md, Room to grow).

Functions
---------
mean_molecular_weight : mu by shell (physic's HAMU), from the composition and the surface mixture's.

Constants
---------
ATOMIC_WEIGHT : physic.f's DATA ATOMWT: H, 4He, the metals (as 12C), 3He.

"""

from __future__ import annotations

import numpy as np

from pyrec.support import accel

# physic.f's DATA ATOMWT (index 0 unused): H, 4He, the metals (as 12C), 3He.
ATOMIC_WEIGHT = np.array([0.0, 1.007825, 4.002603, 12.0, 3.01603])

# The module's names -> YREC's (physic.f), for the glossary.
NAMES = {"composition": "HCOMP", "n_shells": "M", "x_env": "XENV", "y_env": "YENV", "z_env": "ZENV",
         "he3_env": "Y3ENV", "inverse_mu_ion_env": "AMUENV", "mean_molecular_weight": "HAMU",
         "ATOMIC_WEIGHT": "ATOMWT"}


def mean_molecular_weight(composition: np.ndarray, n_shells: int, x_env: float, y_env: float, z_env: float,
                          he3_env: float, inverse_mu_ion_env: float, out: np.ndarray | None = None) -> np.ndarray:
    """The mean molecular weight mu = mu_I mu_e / (mu_I + mu_e) of a fully ionized gas at shells 1..n_shells:
    1/mu_I from the surface mixture's (inverse_mu_ion_env, YREC's AMUENV) plus each species' departure from the
    surface value over its atomic weight; 1/mu_e = X + 2 (3He/3 + 4He/4) + Z/2 (in atomic weights).

    Parameters
    ----------
    composition : np.ndarray of float64, shape (16, JSON + 1)
        Mass fractions (State.composition: X 1, Y 2, Z 3, 3He 4 read).
    n_shells : int
        The number of shells (M).
    x_env, y_env, z_env, he3_env : float
        The surface mixture's X, Y, Z, 3He (comp_mod.xenv, comp2_mod.yenv, comp_mod.zenv, comp2_mod.y3env).
    inverse_mu_ion_env : float
        The surface mixture's 1/mu_I (comp_mod.amuenv).
    out : np.ndarray of float64, shape (JSON + 1,), optional
        Where to write elements 1..n_shells (a new zero array by default; temp_mod.hamu in the translated code).

    Returns
    -------
    np.ndarray
        `out`.

    """
    mu = np.zeros(composition.shape[1]) if out is None else out
    loop = _mu_loop_nb if accel.USE_NUMBA else _mu_loop
    loop(composition, n_shells, x_env, y_env, z_env, he3_env, inverse_mu_ion_env, mu, ATOMIC_WEIGHT)
    return mu


def _mu_loop(h: np.ndarray, n_shells: int, x_env: float, y_env: float, z_env: float, he3_env: float,
             inverse_mu_ion_env: float, mu: np.ndarray, w: np.ndarray) -> None:
    """mean_molecular_weight's loop over the shells (physic.f lines 120–132), with the composition as `h` and the
    atomic weights as `w`; compiled as `_mu_loop_nb`."""
    for im in range(1, n_shells + 1):
        dfx1 = h[1, im] - x_env
        dfx2 = h[2, im] - y_env
        dfx3 = h[3, im] - z_env
        dfx4 = h[4, im] - he3_env
        temp = (inverse_mu_ion_env + dfx1 / w[1] + dfx2 / w[2]
                + dfx3 / w[3] + dfx4 / w[4])
        amu2 = 1.0 / temp
        temp = (h[1, im] / w[1]
                + 2.0 * (h[4, im] / w[4] + h[2, im] / w[2])
                + 0.5 * h[3, im])
        emu2 = 1.0 / temp
        mu[im] = amu2 * emu2 / (amu2 + emu2)


# The loop's kernel (accel.py): the same statements, compiled.
_mu_loop_nb = accel.njit(_mu_loop)
