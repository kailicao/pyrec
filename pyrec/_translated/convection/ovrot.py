"""Python version of ovrot.f (YREC 7be4133): convection flags for rotation
and mixing, overshoot included.

Functions
---------
ovrot : The mixed and radiative zones with overshoot, and the flags lcz.

Variables
---------
mxzon0, jcore, jenv, nzone0 : CONVEC's outputs kept between calls (SAVE).

"""

import numpy as np

from pyrec._translated.convection.convec import convec

# Locals kept between calls (SAVE).
mxzon0 = np.zeros((13, 3), dtype=int)  # MXZON0(12,2), index 0 unused
jcore = 0
jenv = 0
nzone0 = 0


def ovrot(hcomp: np.ndarray, hd: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, ht: np.ndarray,
          lc: np.ndarray, m: int, lcz: np.ndarray, mrzone: np.ndarray, mxzone: np.ndarray, nrzone: int,
          nzone: int) -> tuple[int, int]:
    """Call CONVEC for the mixed zones with overshoot, then mark every
    shell of a radiative zone not convective and every shell of a mixed
    zone convective in lcz.

    Translates: ovrot.f#OVROT (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition at each shell.
    hd, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, log P, log r, the mass coordinate, and log T.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The Schwarzschild flags.
    m : int
        The number of shells.
    lcz : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        Set in place: convective (mixed) or not, overshoot included.
    mrzone : np.ndarray, shape: `(14, 3)`, dtype: ``int``
        Set in place by CONVEC: the radiative zones' first and last shells.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        Set in place by CONVEC: the mixed zones' first and last shells.
    nrzone, nzone : int
        Passed in with any value (set by CONVEC).

    Returns
    -------
    nrzone, nzone : int
        The numbers of radiative and mixed zones.

    """

    global jcore, jenv, nzone0

    # The convective regions with overshoot (Fortran lines 21–23).
    jcore, jenv, nrzone, nzone, nzone0 = convec(
        hcomp, hd, hp, hr, hs, ht, lc, m, mrzone, mxzone, mxzon0,
        jcore, jenv, nrzone, nzone, nzone0)

    # The radiative zones (Fortran lines 24–29). The guard i > 0 cannot
    # fail; an upper bound beyond m (CONVEC's suspected bug, see its page)
    # is not caught.
    for j in range(1, nrzone + 1):
        for i in range(mrzone[j, 1], mrzone[j, 2] + 1):
            if i > 0:
                lcz[i] = False

    # The mixed zones (Fortran lines 30–34).
    for j in range(1, nzone + 1):
        for i in range(mxzone[j, 1], mxzone[j, 2] + 1):
            lcz[i] = True

    return nrzone, nzone
