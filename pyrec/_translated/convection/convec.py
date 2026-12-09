"""Python version of convec.f (YREC 7be4133 with its pull requests' fixes): the convection zones (without
and with overshoot), the radiative regions, JCORE and JENV.

Functions
---------
convec : The zones, JCORE, and JENV (plain Python: it writes text, and runs about once a model).

Constants
---------
NZONE_MAX : The rows of MXZONE: at most NZONE_MAX - 1 zones are kept.

"""

import numpy as np

from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.convection.oversh import oversh

NZONE_MAX = 12  # MXZONE(12,2): zone J is kept while J < 12 (Fortran lines 46 and 104).


def convec(hcomp: np.ndarray, hd: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, ht: np.ndarray,
           lc: np.ndarray, m: int, mrzone: np.ndarray, mxzone: np.ndarray, mxzon0: np.ndarray, jcore: int, jenv: int,
           nrzone: int, nzone: int, nzone0: int) -> tuple[int, int, int, int, int]:
    """Find the convection zones, without overshoot (mxzon0, nzone0) and
    with it (mxzone, nzone, merging zones that overlap), the radiative
    regions between them (mrzone, nrzone), the edge of the convective
    core jcore and the base of the convective envelope jenv (both before
    overshoot). Overshoot is overmixing: the overshoot shells are mixed
    with the zone but keep the radiative gradient.

    Translates: convec.f#CONVEC (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition (used only by oversh).
    hd, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, log P, log r, the mass coordinate, and log T (used only by oversh).
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        lc[1..m], convective or not; lc[m+1] is set to False here.
    m : int
        The number of shells.
    mrzone : np.ndarray, shape: `(14, 3)`, dtype: ``int``
        Changed in place: the radiative regions' first and last shells, mrzone[k, 1..2].
    mxzone, mxzon0 : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        Changed in place: the convection zones' edges with and without overshoot, [k, 1..2].
    jcore, jenv, nrzone, nzone, nzone0 : int
        Passed in with any value.

    Returns
    -------
    jcore, jenv : int
        The edge of the convective core and the base of the convective envelope, before overshoot.
    nrzone, nzone, nzone0 : int
        The numbers of radiative regions, of convection zones with overshoot, and without.

    """
    n = nmlpar_mod

    # The standard convection zones; a run of a single shell is ignored
    # (Fortran lines 83–109).
    # Question (see the page): one-shell zones treated as radiative.
    j = 1
    lcc = False
    lc[m + 1] = False
    for i in range(1, m + 2):
        if lc[i]:
            if not lcc:
                # The start of a convection zone.
                lcc = True
                i1 = i
            continue
        # label 10
        if not lcc:
            continue
        # The end of a convection zone.
        lcc = False
        if i1 != i - 1:
            mxzone[j, 1] = i1
            mxzone[j, 2] = i - 1
            j = j + 1
        if j < NZONE_MAX:
            continue
        iounits_mod.write(iounits_mod.ishort, ' -----TOO MANY MIX ZONES')
        break  # GOTO 12
    # label 12

    # No convection zone (MHP 5/91) (Fortran lines 111–122).
    if j == 1:
        jcore = 1
        jenv = m
        nzone0 = 0
        nzone = 0
        nrzone = 1
        mrzone[1, 1] = 1
        mrzone[1, 2] = m
        return jcore, jenv, nrzone, nzone, nzone0  # GOTO 9999

    # The zones without overshoot (Fortran lines 123–128).
    nzone = j - 1
    for i in range(1, nzone + 1):
        mxzon0[i, 1] = mxzone[i, 1]
        mxzon0[i, 2] = mxzone[i, 2]
    nzone0 = nzone

    # The outer edge of the convective core (JCORE) and the inner edge of
    # the convective envelope (JENV), before overshoot (Fortran lines
    # 129–150).
    if mxzone[1, 1] == 1:
        if mxzone[1, 2] == m:
            # A fully convective star (MRZONE is left as it was).
            jcore = 1
            jenv = 1
            nrzone = 0
            return jcore, jenv, nrzone, nzone, nzone0  # GOTO 9999
        else:
            jcore = mxzone[1, 2]
    else:
        jcore = 1
    if mxzone[nzone, 2] == m:
        jenv = mxzone[nzone, 1]
    else:
        jenv = m

    # Overshoot, if any switch is on: oversh moves the edges in mxzone;
    # then merge zones whose edges now meet (Fortran lines 151–185).
    if n.lovstc or n.lovste or n.lovstm:
        oversh(hcomp, hd, hp, hr, hs, ht, m, mxzone, mxzon0, nzone)
        if nzone != 1:
            j = 1
            while True:  # label 85
                if mxzone[j, 2] >= mxzone[j + 1, 1]:
                    # Two convection zones have merged.
                    iounits_mod.write(
                        iounits_mod.ishort,
                        '  CONVECTION ZONES MERGED DUE TO OVERSHOOT\n'
                        f'  OLD[{iounits_mod.iw(mxzone[j, 1], 3)}-{iounits_mod.iw(mxzone[j, 2], 3)}]'
                        f'[{iounits_mod.iw(mxzone[j + 1, 1], 3)}-{iounits_mod.iw(mxzone[j + 1, 2], 3)}]'
                        f' NEW[{iounits_mod.iw(mxzone[j, 1], 3)}-{iounits_mod.iw(mxzone[j + 1, 2], 3)}]')
                    mxzone[j + 1, 1] = mxzone[j, 1]
                    # The higher of the two tops (YREC's fix of convec.f bug 2: the upper zone's was kept).
                    mxzone[j + 1, 2] = max(mxzone[j, 2], mxzone[j + 1, 2])
                    for k in range(j, nzone):
                        for j2 in range(1, 3):
                            mxzone[k, j2] = mxzone[k + 1, j2]
                    nzone = nzone - 1
                    if j <= nzone - 1:
                        continue  # GOTO 85
                    break  # GOTO 100
                j = j + 1
                if j <= nzone - 1:
                    continue  # GOTO 85
                break

    # label 100: the radiative regions (Fortran lines 186–208).
    # Below the first convection zone.
    if mxzone[1, 1] > 1:
        nrzone = 1
        mrzone[1, 1] = 1
        mrzone[1, 2] = mxzone[1, 1] - 1
    else:
        nrzone = 0
    # Between convection zones.
    if nzone > 1:
        for i in range(1, nzone):
            nrzone = nrzone + 1
            mrzone[nrzone, 1] = mxzone[i, 2] + 1
            mrzone[nrzone, 2] = mxzone[i + 1, 1] - 1
    # Above the last convection zone.
    if mxzone[nzone, 2] < m:
        nrzone = nrzone + 1
        mrzone[nrzone, 1] = mxzone[nzone, 2] + 1
        # Suspected bug (see the page): MRZONE(1,2), not MRZONE(NRZONE,2).
        mrzone[1, 2] = m

    # label 9999
    return jcore, jenv, nrzone, nzone, nzone0
