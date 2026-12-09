"""Python version of lax_wendrof2.f (YREC development, 7be4133).

Functions
---------
lax_wendrof2 : The routine (LAX_WENDROF2): lax_wendrof2_core on the modules' values.
lax_wendrof2_core : Its arithmetic, the constant, the switch, and gravez_mod's arrays as arguments; with Numba,
    compiled from the same source as `_lax_wendrof2_nb`, which microdiff_run's kernel calls.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod  # noqa: F401  (JSON, the declared size)
from pyrec._translated.diffusion import gravez_mod
from pyrec._translated.io import nmlpar_mod


def lax_wendrof2(dt: float, ecod1_h: np.ndarray, em_h: np.ndarray, ex: np.ndarray, npt: int, stot: float,
                 ldoli: bool) -> None:
    """Second (full) step of the Lax-Wendroff scheme for settling.

    Adds to X at the grid points the change over a full time step, from
    the difference of the settling fluxes at the midpoints, with zero flux
    at the centre and the surface; the same for Z (``gravez_mod.ez`` from
    ``gravez_mod.ecod1z_h``) when metal diffusion is on and ``ldoli`` is
    false. Follows LAX_WENDROF1.

    Translates: lax_wendrof2.f#LAX_WENDROF2 (7be4133)

    Parameters
    ----------
    dt : float
        Time step (s).
    ecod1_h : ndarray
        The settling coefficients at the midpoints, 1..npt-1.
    em_h : ndarray
        The mass at the midpoints, 1..npt-1.
    ex : ndarray
        Updated in place: X at the grid points, 1..npt.
    npt : int
        Number of grid points.
    stot : float
        Total mass.
    ldoli : bool
        True skips the metals.

    Updates ``gravez_mod.ez[1..npt]`` with metal diffusion. Nothing is
    returned.

    """

    lax_wendrof2_core(dt, ecod1_h, em_h, ex, npt, stot, ldoli, constants_mod.c4pi, nmlpar_mod.ldifz,
                      gravez_mod.ecod1z_h, gravez_mod.ez)


def lax_wendrof2_core(dt: float, ecod1_h: np.ndarray, em_h: np.ndarray, ex: np.ndarray, npt: int, stot: float,
                      ldoli: bool, c4pi: float, ldifz: bool, ecod1z_h: np.ndarray, ez: np.ndarray) -> None:
    """LAX_WENDROF2's arithmetic, as lax_wendrof2, with C4PI, LDIFZ, and gravez_mod's arrays as arguments.

    Translates: lax_wendrof2.f#LAX_WENDROF2 (7be4133)

    """

    dt2 = dt * c4pi

    # Central boundary condition (Fortran lines 41–45).
    emass = em_h[1]
    dex = dt2 * ecod1_h[1] / emass
    ex[1] = ex[1] + dex

    # General case (loop 10) (Fortran lines 48–52).
    for i in range(2, npt):
        emass = em_h[i] - em_h[i - 1]
        dex = dt2 * (ecod1_h[i] - ecod1_h[i - 1]) / emass
        ex[i] = ex[i] + dex

    # Surface boundary condition (Fortran lines 54–56).
    emass = stot - em_h[npt - 1]
    dex = -dt2 * ecod1_h[npt - 1] / emass
    ex[npt] = ex[npt] + dex

    # Metal diffusion (MHP 3/94) (Fortran lines 58–72).
    if ldifz and not ldoli:
        emass = em_h[1]
        dez = dt2 * ecod1z_h[1] / emass
        ez[1] = ez[1] + dez
        for i in range(2, npt):
            emass = em_h[i] - em_h[i - 1]
            dez = dt2 * (ecod1z_h[i] - ecod1z_h[i - 1]) / emass
            ez[i] = ez[i] + dez
        emass = stot - em_h[npt - 1]
        dez = -dt2 * ecod1z_h[npt - 1] / emass
        ez[npt] = ez[npt] + dez


_lax_wendrof2_nb = accel.njit(lax_wendrof2_core, _nrt=False)
