"""Python version of deutrate.f (YREC 7be4133): the rate of deuterium
burning out of equilibrium at one point.

Functions
---------
deutrate_rdeut : The unscreened 2H(p,gamma)3He rate per deuteron mass (Fortran lines 39–62).
deutrate : The rate at one point (the routine; its Numba kernel when accel.USE_NUMBA).
kernel_args : The module variables the kernel takes, in its order.

The kernel `_deutrate_nb` is also called by mix.py's burning chain (`_mix_burn_nb`).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.mass_loss import ovrtrn_mod

# DATA C21/5.240358D-8/: seconds per Gyr over Avogadro's number, probably
# (Fortran line 30).
C21 = 5.240358e-8
# DATA AMDEUT/2.013553D0/: the bare deuteron mass in amu, the same value as
# ANUC(3) in engeb.f (keep the two in step) (Fortran lines 31–33).
AMDEUT = 2.013553


def deutrate_rdeut(dl: float, tl: float, cln: float, cc13: float, cavog: float) -> float:
    """The rate of 2H(p,gamma)3He without screening, before the cap (Fortran lines 39–62).

    T9P13**2 and T9M13**2 are the products gfortran computes.

    Parameters
    ----------
    dl, tl : float
        log10 rho and log10 T.
    cln, cc13, cavog : float
        constants_mod's ln 10, 1/3, and Avogadro's number (passed in).

    Returns
    -------
    float
        RDEUT, the rate per unit X (per s, times Avogadro's number over the deuteron's mass).

    """
    # Density and powers of T9 (Fortran lines 39–45).
    rho = math.exp(cln * dl)
    t9 = math.exp(cln * (tl - 9.0))
    t9p13 = t9**cc13
    t9p23 = t9p13 * t9p13
    t9m13 = 1.0 / t9p13
    t9m23 = t9m13 * t9m13

    # The rate without screening (Fortran lines 52–62).
    z = -3.72 * t9m13
    tfacdeut = 1.0 + 0.112 * t9p13 + 3.38 * t9p23 + 2.65 * t9
    # Avogadro's number over the deuteron's mass in amu.
    return rho * 2.240e3 * t9m23 * math.exp(z) * tfacdeut * cavog / AMDEUT


_deutrate_rdeut_nb = accel.njit(deutrate_rdeut, _nrt=False)


def deutrate(dl: float, tl: float, x: float, i: int, itlvl: int) -> None:
    """Rate of 2H(p,gamma)3He at point i, without screening, per Gyr,
    capped in the surface convection zone so that deuterium burns no
    faster than the convective overturn time.

    Translates: deutrate.f#DEUTRATE (7be4133)

    Arguments: dl, tl (log rho, log T); x, the hydrogen mass fraction;
    i, the point; itlvl, the level of iteration.

    Returns nothing: sets deuter_mod.drate[i], and at the first level of
    iteration also deuter_mod.drate0[i].

    """
    if accel.USE_NUMBA:
        _deutrate_nb(dl, tl, x, i, itlvl, *kernel_args())
        return

    # The rate without the cap (Fortran lines 39–62).
    c = constants_mod
    rdeut = deutrate_rdeut(dl, tl, c.cln, c.cc13, c.cavog)

    # Cap in the surface convection zone by the overturn time, in s
    # (Fortran lines 63–80).
    # Question (see the page): what the test taucz > 1 is for.
    if i >= deuter_mod.jcz and ovrtrn_mod.taucz > 1.0:
        rdeutmax = c.cavog / AMDEUT / ovrtrn_mod.taucz
        rdeut2 = rdeut * x
        if rdeut2 > rdeutmax:
            if x > 1.0e-6:
                rdeut = rdeutmax / x

    # The rate per Gyr, and at the first level the start-of-step rate
    # (Fortran lines 81–84).
    deuter_mod.drate[i] = x * rdeut * C21
    if itlvl == 1:
        deuter_mod.drate0[i] = deuter_mod.drate[i]


def kernel_args() -> tuple:
    """The module variables `_deutrate_nb` takes after its arguments, in its order.

    Returns
    -------
    tuple
        deuter_mod.drate, drate0 (arrays, set in place), deuter_mod.jcz (int), ovrtrn_mod.taucz,
        constants_mod.cln, cc13, cavog (floats).

    """
    c = constants_mod
    return (deuter_mod.drate, deuter_mod.drate0, deuter_mod.jcz, ovrtrn_mod.taucz, c.cln, c.cc13, c.cavog)


@accel.njit(_nrt=False)
def _deutrate_nb(dl: float, tl: float, x: float, i: int, itlvl: int, drate: np.ndarray, drate0: np.ndarray,
                 jcz: int, taucz: float, cln: float, cc13: float, cavog: float) -> None:
    """deutrate's kernel: the plain body's operations, compiled.

    Parameters
    ----------
    dl, tl, x : float
        log10 rho, log10 T, and X.
    i, itlvl : int
        The point and the iteration level.
    drate, drate0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        deuter_mod's rates; element i set in place (drate0 at itlvl = 1).
    jcz : int
        deuter_mod.jcz, the base of the surface convection zone.
    taucz : float
        ovrtrn_mod.taucz, the convective overturn time (s).
    cln, cc13, cavog : float
        constants_mod's ln 10, 1/3, and Avogadro's number.

    """
    # The rate without the cap (Fortran lines 39–62).
    rdeut = _deutrate_rdeut_nb(dl, tl, cln, cc13, cavog)

    # Cap in the surface convection zone (Fortran lines 63–80).
    if i >= jcz and taucz > 1.0:
        rdeutmax = cavog / AMDEUT / taucz
        rdeut2 = rdeut * x
        if rdeut2 > rdeutmax:
            if x > 1.0e-6:
                rdeut = rdeutmax / x

    # Fortran lines 81–84.
    drate[i] = x * rdeut * C21
    if itlvl == 1:
        drate0[i] = drate[i]
