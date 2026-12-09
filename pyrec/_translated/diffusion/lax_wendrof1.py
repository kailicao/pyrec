"""Python version of lax_wendrof1.f (YREC development, 7be4133).

Functions
---------
lax_wendrof1 : The routine (LAX_WENDROF1): lax_wendrof1_core on the modules' values.
lax_wendrof1_core : Its arithmetic, the constant, the switch, and gravez_mod's arrays as arguments; with Numba,
    compiled from the same source as `_lax_wendrof1_nb`, which microdiff_run's kernel calls.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod  # noqa: F401  (JSON, the declared size)
from pyrec._translated.diffusion import gravez_mod
from pyrec._translated.io import nmlpar_mod


def lax_wendrof1(dt: float, ecod1: np.ndarray, em: np.ndarray, npt: int, stot: float, ex_h: np.ndarray,
                 ldoli: bool) -> None:
    """First (half) step of the Lax-Wendroff scheme for settling.

    The change in X at the midpoints of the equal grid over half a time
    step, from the difference of the settling fluxes, with zero flux at
    the centre and the surface; the same for Z (``gravez_mod.ez_h`` from
    ``gravez_mod.ecod1z``) when metal diffusion is on and ``ldoli`` is
    false. LAX_WENDROF2 follows.

    Translates: lax_wendrof1.f#LAX_WENDROF1 (7be4133)

    Parameters
    ----------
    dt : float
        Time step (s).
    ecod1 : ndarray
        The settling coefficients (fluxes) on the equal grid, 1..npt.
    em : ndarray
        The mass at each grid point, 1..npt.
    npt : int
        Number of grid points.
    stot : float
        Total mass.
    ex_h : ndarray
        Set in place: the half-step changes in X, ``ex_h[1..npt-1]``.
    ldoli : bool
        True skips the metals.

    Sets ``gravez_mod.ez_h[1..npt-1]`` with metal diffusion. Nothing is
    returned.

    """

    lax_wendrof1_core(dt, ecod1, em, npt, stot, ex_h, ldoli, constants_mod.c4pi, nmlpar_mod.ldifz, gravez_mod.ecod1z,
                      gravez_mod.ez_h)


def lax_wendrof1_core(dt: float, ecod1: np.ndarray, em: np.ndarray, npt: int, stot: float, ex_h: np.ndarray,
                      ldoli: bool, c4pi: float, ldifz: bool, ecod1z: np.ndarray, ez_h: np.ndarray) -> None:
    """LAX_WENDROF1's arithmetic, as lax_wendrof1, with C4PI, LDIFZ, and gravez_mod's arrays as arguments.

    Translates: lax_wendrof1.f#LAX_WENDROF1 (7be4133)

    """

    dt2 = 0.5 * dt * c4pi

    # Central boundary condition (F_1 = 0, m_1 = 0) (Fortran lines 43–47).
    emass = em[2]
    dex_h = dt2 * ecod1[2] / emass
    ex_h[1] = dex_h

    # General case (loop 10) (Fortran lines 49–53).
    for i in range(2, npt - 1):
        emass = em[i + 1] - em[i]
        dex_h = dt2 * (ecod1[i + 1] - ecod1[i]) / emass
        ex_h[i] = dex_h

    # Surface boundary condition (F_N = 0, m_N = M): the cell holds the
    # reservoir above the grid (Fortran lines 55–57).
    emass = stot - em[npt - 1]
    dex_h = -dt2 * ecod1[npt - 1] / emass
    ex_h[npt - 1] = dex_h

    # Metal diffusion (Fortran lines 59–74).
    if ldifz and not ldoli:
        emass = em[2]
        dez_h = dt2 * ecod1z[2] / emass
        ez_h[1] = dez_h
        for i in range(2, npt - 1):
            emass = em[i + 1] - em[i]
            dez_h = dt2 * (ecod1z[i + 1] - ecod1z[i]) / emass
            ez_h[i] = dez_h
        emass = stot - em[npt - 1]
        dez_h = -dt2 * ecod1z[npt - 1] / emass
        ez_h[npt - 1] = dez_h


_lax_wendrof1_nb = accel.njit(lax_wendrof1_core, _nrt=False)
