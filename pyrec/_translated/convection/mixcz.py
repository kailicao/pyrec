"""Python version of mixcz.f (YREC 7be4133): every convection zone
homogenized, then light clean-ups of the composition.

Functions
---------
mixcz_find_zones : The convection zones as pairs (first, last shell) (loop 11).
mixcz_zones_mean : Each zone mixed to its mass-weighted mean composition (loop 100).
mixcz_clean : X floored at 0, Z capped at 1 - X, O16 floored (loop 140).
mixcz : The routine.

Each utility has its kernel (`_<name>_nb`), compiled from the same source; `mixcz` runs the kernels when
accel.USE_NUMBA (in plain Python, its loops took about 0.8 s of the solar run).

Constants
---------
NZONE_PAIRS : The length of MXZONE (12 zones, two entries each).
IEND_STANDARD, IEND_EXCOM : The species mixed, without and with LEXCOM.

Variables
---------
mxzone : np.ndarray, shape: `(25,)`, dtype: ``int``
    The Fortran's MXZONE (SAVE), index 0 unused.
xsum : np.ndarray, shape: `(16,)`, dtype: ``float64``
    The Fortran's XSUM (SAVE), index 0 unused.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import nmlpar_mod

# Fortran lines 86–87, and MXZONE's declared size.
NZONE_PAIRS = 24
IEND_STANDARD = 11
IEND_EXCOM = 15

# The Fortran's local arrays (SAVE): up to 12 zones as pairs (first, last
# shell) in mxzone[1..24], and the sums.
mxzone = np.zeros(NZONE_PAIRS + 1, dtype=int)
xsum = np.zeros(16)


def mixcz_find_zones(lcz: np.ndarray, m: int, mxzone: np.ndarray) -> None:
    """The convection zones, as pairs (first, last shell), ended by a 0 unless 12 were found (loop 11, Fortran
    lines 62–85).

    Parameters
    ----------
    lcz : np.ndarray, shape: `(JSON + 2,)`, dtype: ``bool``
        The convective flags of shells 1..m; lcz[m + 1] is set False (the sentinel, written past the model).
    m : int
        The number of shells.
    mxzone : np.ndarray, shape: `(25,)`, dtype: ``int``
        The zones, set in place: mxzone[j], mxzone[j + 1] for j = 1, 3, ...

    """
    j = 1
    lcc = False
    mp1 = m + 1
    # Suspected bug (see the page): the sentinel is written past the model.
    lcz[mp1] = False
    i1 = 0
    full = False
    for i in range(1, mp1 + 1):                          # loop 11
        if lcz[i]:
            if not lcc:
                # Start of a convection zone.
                lcc = True
                i1 = i
        elif lcc:
            # End of a convection zone (label 10).
            lcc = False
            mxzone[j] = i1
            mxzone[j + 1] = i - 1
            j = j + 2
            # More than 12 zones are ignored, without a message.
            if j >= NZONE_PAIRS:
                full = True
                break                                    # GOTO 12
    if not full:
        mxzone[j] = 0


def mixcz_zones_mean(hcomp: np.ndarray, hs2: np.ndarray, mxzone: np.ndarray, m: int, iend: int,
                     xsum: np.ndarray) -> None:
    """Mix each convection zone to its mass-weighted mean, species 1..iend (loop 100, Fortran lines 88–116).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, set in place over each zone.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    mxzone : np.ndarray, shape: `(25,)`, dtype: ``int``
        The zones (from mixcz_find_zones).
    m, iend : int
        The numbers of shells and of species mixed.
    xsum : np.ndarray, shape: `(16,)`, dtype: ``float64``
        Work array (the SAVE'd XSUM), set in place.

    """
    for j in range(1, NZONE_PAIRS + 1, 2):               # loop 100
        if mxzone[j] <= 0:
            break                                        # GOTO 110
        i1 = mxzone[j]
        i2 = min(m, mxzone[j + 1])
        # One shell is enough only at the centre.
        if i1 != 1 and i1 >= i2:
            continue
        wtsum = 0.0
        for i in range(1, iend + 1):
            xsum[i] = 0.0
        for jj in range(i1, i2 + 1):
            wtsum = wtsum + hs2[jj]
            for i in range(1, iend + 1):
                xsum[i] = xsum[i] + hcomp[i, jj] * hs2[jj]
        for i in range(1, iend + 1):
            xsum[i] = xsum[i] / wtsum
        for jj in range(i1, i2 + 1):
            for i in range(1, iend + 1):
                hcomp[i, jj] = xsum[i]


def mixcz_clean(hcomp: np.ndarray, m: int, zenvm: float) -> None:
    """At every shell, floor X at 0, cap Z at 1 - X, and floor O16 (row 9) at 0.99e-3 (Z - ZENVM) (loop 140,
    Fortran lines 117–122).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, set in place for shells 1..m.
    m : int
        The number of shells.
    zenvm : float
        COMP_MOD's ZENVM.

    """
    # Question (see the page): Y is not recomputed after these.
    for i in range(1, m + 1):                            # loop 140
        # A NaN becomes 0, as MAX makes it in the references' Fortran build (gfortran 13.2, -O3, whose SSE
        # maximum returns the 0; -O0 keeps the NaN): docs/status.md, the class exercises.
        h = hcomp[1, i]
        hcomp[1, i] = max(h, 0.0) if h == h else 0.0
        hcomp[3, i] = min(hcomp[3, i], 1.0 - hcomp[1, i])
        # Question (see the page): the oxygen floor.
        hcomp[9, i] = max(hcomp[9, i], 0.99e-3 * (hcomp[3, i] - zenvm))


_mixcz_find_zones_nb = accel.njit(mixcz_find_zones)
_mixcz_zones_mean_nb = accel.njit(mixcz_zones_mean)
_mixcz_clean_nb = accel.njit(mixcz_clean)


def mixcz(hcomp: np.ndarray, hs2: np.ndarray, lcz: np.ndarray, m: int) -> None:
    """Mix each convection zone to its mass-weighted mean composition
    (species 1..11, or 1..15 with LEXCOM), then at every shell floor X at
    zero, cap Z at 1 - X and floor O16 (row 9) at 0.99e-3 (Z - ZENVM).

    Translates: mixcz.f#MIXCZ (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The model's abundances, set in place.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    lcz : np.ndarray, shape: `(JSON + 2,)`, dtype: ``bool``
        The convective flags; lcz[m + 1] is set False (the sentinel).
    m : int
        The number of shells.

    """
    numba = accel.USE_NUMBA

    # The standard convection zones (Fortran lines 62–85).
    (_mixcz_find_zones_nb if numba else mixcz_find_zones)(lcz, m, mxzone)

    # label 12. The species mixed (Fortran lines 86–87).
    iend = IEND_STANDARD
    if nmlpar_mod.lexcom:
        iend = IEND_EXCOM

    # Mix all convective zones (Fortran lines 88–116).
    (_mixcz_zones_mean_nb if numba else mixcz_zones_mean)(hcomp, hs2, mxzone, m, iend, xsum)

    # label 110: renormalize the composition if necessary (Fortran lines 117–122).
    (_mixcz_clean_nb if numba else mixcz_clean)(hcomp, m, comp_mod.zenvm)

    # The convective turnover time is not computed here: it comes from
    # OVRTRN_MOD (G. Somers 3/17) (Fortran lines 124–245, commented out).
