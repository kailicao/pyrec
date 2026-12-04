"""Python version of neutrino.f (YREC 7be4133): the neutrino energy-loss
rate for a four-species composition (Grant Newsham 9/06)."""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.network.nulosses import nulosses
from pyrec_oop.network.sneut import _sneut_nb

# PARAMETER (Fortran lines 18–19).
IONMAX = 4
# The species' atomic masses and charges (Fortran lines 22–48), index 0 unused, for the kernel.
AION = (0.0, 1.0, 4.0, 12.0, 16.0)
ZION = (0.0, 1.0, 2.0, 6.0, 8.0)


def neutrino(temp: float, den: float, x: float, y: float, zc: float, zo: float, snu: float, dsnudt: float,
             dsnudd: float) -> tuple[float, float, float]:
    """Set up hydrogen, helium, carbon 12 and oxygen 16 and return the
    neutrino energy-loss rate with its derivatives in temperature and
    density, from NULOSSES.

    Translates: neutrino.f#NEUTRINO (7be4133)

    Arguments: temp (K) and den (g/cm^3), unlogged; the mass fractions x,
    y, zc, zo; snu, dsnudt and dsnudd are passed in with any value.

    Returns (snu, dsnudt, dsnudd).

    """

    # The four species: H, He, C12, O16 (Fortran lines 20–55).
    # Question (see the page): the other metals are left out, and the four
    # fractions are not renormalized.
    xmass = np.zeros(IONMAX + 1)
    ymass = np.zeros(IONMAX + 1)
    aion = np.array([0.0, 1.0, 4.0, 12.0, 16.0])
    zion = np.array([0.0, 1.0, 2.0, 6.0, 8.0])
    xmass[1] = x
    xmass[2] = y
    xmass[3] = zc
    xmass[4] = zo

    # The losses (Fortran line 58).
    snu, dsnudt, dsnudd = nulosses(temp, den, snu, xmass, ymass, aion, zion,
                                   dsnudt, dsnudd)
    return snu, dsnudt, dsnudd


@accel.njit(_nrt=False)
def _neutrino_nb(temp: float, den: float, x: float, y: float, zc: float, zo: float) -> tuple[float, float, float]:
    """neutrino's kernel (Nov 20, 2026), for engeb's: NULOSSES' AZBAR (nulosses.f, the loop over the four species in
    its order) on scalars instead of the work arrays, then sneut's kernel. Returns (snu, dsnudt, dsnudd)."""
    zbarxx = 0.0
    ytot1 = 0.0
    for i in range(1, IONMAX + 1):
        xm = x if i == 1 else (y if i == 2 else (zc if i == 3 else zo))
        ym = xm / AION[i]
        ytot1 = ytot1 + ym
        zbarxx = zbarxx + ZION[i] * ym
    abar = 1.0 / ytot1
    zbar = zbarxx * abar
    r = _sneut_nb(temp, den, abar, zbar, 0.0, 0.0, 0.0, 0.0, 0.0)
    return r[0], r[1], r[2]
