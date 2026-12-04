"""Python version of gmass06.f (YREC 7be4133): the mean mass per nucleus and number fractions for the 2006 OPAL
equation of state.

Functions
---------
gmass06 : The number fractions of Ne, O, N, C, He, H, the particles per nucleus, the ground-state energy, and the
    mean mass per nucleus.

The routine's kernel is `_gmass06_nb`, which esac06's kernel calls directly.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured Nov 15, 2026).

Module variables
----------------
eion, anum : The ground-state energies of the ions and the nuclear charges (DATA, SAVE'd).
amas : The atomic masses, set at each call (SAVE'd).

"""

import numpy as np

from pyrec_oop import accel

# The metals' number fractions within Z (Fortran lines 22–25).
XC = 0.247137766
XN = .0620782
XO = .52837118
XNE = .1624188
# The atomic masses written into amas at each call: electron, Ne, O, N, C, He, H (Fortran lines 26–32).
AMAS_E = 0.00054858
AMAS_NE = 20.179
AMAS_O = 15.9994
AMAS_N = 14.0067
AMAS_C = 12.011
AMAS_HE = 4.0026
AMAS_H = 1.0079

# DATA: the ground-state energies of the ions and the nuclear charges, in the order Ne, O, N, C, He, H (index 0
# unused) (Fortran lines 17–19).
eion = np.zeros(7 + 1)
eion[1:7] = [-3394.873554, -1974.86545, -1433.92718, -993.326315,
             -76.1959403, -15.29409]
anum = np.zeros(6 + 1)
anum[1:7] = [10., 8., 7., 6., 2., 1.]
amas = np.zeros(7 + 1)


def gmass06(x: float, z: float, amoles: float, eground: float, fracz: float,
            frac: np.ndarray) -> tuple[float, float, float, float]:
    """Split Z in fixed number proportions among C, N, O, and Ne, and compute the number fractions, the particles per
    nucleus, the ground-state energy, and the mean mass per nucleus (without electrons).

    Translates: gmass06.f#GMASS06 (7be4133)

    Parameters
    ----------
    x, z : float
        The mass fractions of hydrogen and of the metals.
    amoles, eground, fracz : float
        Set only (passed in with any value).
    frac : np.ndarray, shape: `(8,)` at least, dtype: ``float64``
        Filled in place, indices 1-6: the number fractions of Ne, O, N, C, He, H.

    Returns
    -------
    gmass06, amoles, eground, fracz : float
        The mean mass per nucleus, the particles per nucleus, the ground-state energy, and the metals' scale.

    """
    if accel.USE_NUMBA:
        return _gmass06_nb(x, z, frac, eion, anum, amas)

    # The metals' number fractions and the atomic masses (Fortran lines 22–32).
    xc = XC
    xn = XN
    xo = XO
    xne = XNE
    amas[7] = AMAS_H
    amas[6] = AMAS_HE
    amas[5] = AMAS_C
    amas[4] = AMAS_N
    amas[3] = AMAS_O
    amas[2] = AMAS_NE
    amas[1] = AMAS_E

    # The number fractions (Fortran lines 34–47).
    fracz = z / (xc * amas[5] + xn * amas[4] + xo * amas[3] + xne * amas[2])
    xc2 = fracz * xc
    xn2 = fracz * xn
    xo2 = fracz * xo
    xne2 = fracz * xne
    xh = x / amas[7]
    xhe = (1.0 - x - z) / amas[6]
    xtot = xh + xhe + xc2 + xn2 + xo2 + xne2
    frac[6] = xh / xtot
    frac[5] = xhe / xtot
    frac[4] = xc2 / xtot
    frac[3] = xn2 / xtot
    frac[2] = xo2 / xtot
    frac[1] = xne2 / xtot

    # Ground-state energy and particles per nucleus (Fortran lines 48–54).
    eground = 0.0
    amoles = 0.0
    for i in range(1, 6 + 1):
        eground = eground + eion[i] * frac[i]
        amoles = amoles + (1.0 + anum[i]) * frac[i]
    anume = amoles - 1.0  # noqa: F841  (unused in the Fortran too)

    # The mean mass per nucleus (Fortran lines 55–58).
    gmass = 0.0
    for i in range(2, 7 + 1):
        gmass = gmass + amas[i] * frac[i - 1]
    return gmass, amoles, eground, fracz


@accel.njit(_nrt=False, inline='always')
def _gmass06_nb(x: float, z: float, frac: np.ndarray, eion: np.ndarray, anum: np.ndarray,
                amas: np.ndarray) -> tuple[float, float, float, float]:
    """The Numba kernel of gmass06: the same operations, with the SAVE'd and DATA arrays passed in.

    Parameters
    ----------
    x, z : float
        As for gmass06.
    frac : np.ndarray, shape: `(8,)` at least, dtype: ``float64``
        Filled in place, indices 1-6.
    eion, anum, amas : np.ndarray, shapes: `(8,)`, `(7,)`, `(8,)`, dtype: ``float64``
        This module's arrays (amas changed in place).

    Returns
    -------
    gmass06, amoles, eground, fracz : float
        As for gmass06.

    """
    # The metals' number fractions and the atomic masses (Fortran lines 22–32).
    xc = XC
    xn = XN
    xo = XO
    xne = XNE
    amas[7] = AMAS_H
    amas[6] = AMAS_HE
    amas[5] = AMAS_C
    amas[4] = AMAS_N
    amas[3] = AMAS_O
    amas[2] = AMAS_NE
    amas[1] = AMAS_E

    # The number fractions (Fortran lines 34–47).
    fracz = z / (xc * amas[5] + xn * amas[4] + xo * amas[3] + xne * amas[2])
    xc2 = fracz * xc
    xn2 = fracz * xn
    xo2 = fracz * xo
    xne2 = fracz * xne
    xh = x / amas[7]
    xhe = (1.0 - x - z) / amas[6]
    xtot = xh + xhe + xc2 + xn2 + xo2 + xne2
    frac[6] = xh / xtot
    frac[5] = xhe / xtot
    frac[4] = xc2 / xtot
    frac[3] = xn2 / xtot
    frac[2] = xo2 / xtot
    frac[1] = xne2 / xtot

    # Ground-state energy and particles per nucleus (Fortran lines 48–54).
    eground = 0.0
    amoles = 0.0
    for i in range(1, 6 + 1):
        eground = eground + eion[i] * frac[i]
        amoles = amoles + (1.0 + anum[i]) * frac[i]

    # The mean mass per nucleus (Fortran lines 55–58).
    gmass = 0.0
    for i in range(2, 7 + 1):
        gmass = gmass + amas[i] * frac[i - 1]
    return gmass, amoles, eground, fracz
