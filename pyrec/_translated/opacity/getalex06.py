"""Python version of getalex06.f (YREC 7be4133): the Ferguson-Alexander
2006 low-temperature opacity.

Functions
---------
getalex06_stencil : The first of the four grid points bracketing a value, searched from the last (Fortran lines
    37–59 in log T, 66–88 in log R).
getalex06 : The routine (its Numba kernel when accel.USE_NUMBA, after ALEX06TAB when X or Z changed).
_getalex06_nb : The kernel; getopac's kernel calls it directly.

Constants
---------
NUMT, NUMD : The table's temperatures and densities.
XZ_TOL : The change of X or Z that rebuilds the table.
NWK : The rows of the kernel's work array (its seven local arrays, each of 5).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.opacity import alot06_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.opacity import galot06_mod
from pyrec._translated.opacity.alex06tab import alex06tab
from pyrec._translated.utilities.interp import _interp_nb, interp

NUMT = 85  # the table's temperatures and densities: PARAMETERs (Fortran lines 19–20)
NUMD = 19
XZ_TOL = 1.0e-8  # The table is rebuilt when X or Z moves by more (1.0D-8, Fortran line 29).
_ga = np.zeros(2, dtype=np.int64)      # the kernel's copy of alot06_mod's IT and ID, reused at each call
NWK = 7  # the kernel's work array's rows (QR, FXT, FXTD, FXR, FXRD, OP, QOPR)
_wk = np.zeros((NWK, 5))               # the kernel's work array, for this routine's own call


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def getalex06_stencil(grid: np.ndarray, n: int, v: float, i0: int) -> int:
    """The first of the four grid points used around v, searched down or up from the last call's (Fortran lines
    37–59 for log T, with IT and NUMT; 66–88 for log R, with ID and NUMD).

    Parameters
    ----------
    grid : np.ndarray, shape: `(n + 1,)`, dtype: ``float64``
        The grid, increasing (galot06_mod's TGR06 or R0GR06; index 0 unused).
    n : int
        The grid's length (NUMT or NUMD).
    v : float
        The value (log T, or log R).
    i0 : int
        The last call's index (alot06_mod's IT or ID), the search's start.

    Returns
    -------
    int
        The new index, in 1..n-3 (no check below or above the grid: Question, see the page).

    """
    i_st = i0
    if i_st < 1:
        i_st = 1
    if i_st + 2 > n:
        i_st = n - 2
    if v < grid[i_st + 2]:
        found = False
        for i in range(i_st + 1, 1, -1):
            if v > grid[i]:
                i_st = i - 1
                found = True
                break  # GOTO 10 (30)
        if not found:
            i_st = 1
    else:
        found = False
        for i in range(i_st + 3, n + 1):
            if v < grid[i]:
                i_st = i - 2
                i_st = min(n - 3, i_st)
                found = True
                break  # GOTO 20 (40)
        if not found:
            i_st = n - 3
    return i_st


_getalex06_stencil_nb = accel.njit(getalex06_stencil, _nrt=False)


def getalex06(dl: float, tl: float, x: float, z: float, o: float, ol: float, qod: float, qot: float) -> tuple[float,
              float, float, float]:
    """Interpolate the Ferguson-Alexander 2006 opacity in log T and
    log R = log rho - 3 (log T - 6), with four-point Lagrange weights,
    from the table for the current X, Z (rebuilt by ALEX06TAB when they
    change); extrapolate linearly above the largest log R, and convert
    the temperature derivative to fixed rho.

    Translates: getalex06.f#GETALEX06 (7be4133)

    Parameters
    ----------
    dl, tl : float
        log10 rho (g/cm^3) and log10 T (K).
    x, z : float
        The hydrogen and metal mass fractions.
    o, ol, qod, qot : float
        Output only (passed in with any value).

    Returns
    -------
    o, ol, qod, qot : float
        kappa, log10 kappa, dlog kappa/dlog rho at fixed T, and
        dlog kappa/dlog T at fixed rho.

    """

    a = alot06_mod
    g = galot06_mod
    qr = np.zeros(4 + 1)
    fxt = np.zeros(4 + 1)
    fxtd = np.zeros(4 + 1)
    fxr = np.zeros(4 + 1)
    fxrd = np.zeros(4 + 1)
    op = np.zeros(4 + 1)
    qopr = np.zeros(4 + 1)

    # Ensure that the table has the point's X, Z (Fortran lines 26–33).
    # Question (see the page): the table is rebuilt at every change of
    # composition.
    difz = abs(z - a.ze)
    difx = abs(x - a.xe)
    if difz > XZ_TOL or difx > XZ_TOL:
        a.ze = z
        a.xe = x
        alex06tab()

    # The Numba kernel (accel.py), with the table, the grids, and IT, ID passed in (ga, changed in place).
    if accel.USE_NUMBA:
        ga = _ga
        ga[0] = a.it
        ga[1] = a.id
        o, ol, qod, qot = _getalex06_nb(dl, tl, a.capalex06, g.tgr06, g.r0gr06, constants_mod.cln, ga, _wk)
        a.it, a.id = ga.tolist()
        return o, ol, qod, qot

    # R for the grid point (Fortran line 35).
    r = dl - 3.0 * (tl - 6.0)

    # The 4-point stencil in log T, searched from the last one (Fortran
    # lines 36–59).
    # Question (see the page): no check below or above the table.
    a.it = getalex06_stencil(g.tgr06, NUMT, tl, a.it)

    # Interpolation factors in log T (Fortran lines 60–64).
    for i in range(1, 4 + 1):
        qr[i] = g.tgr06[a.it + i - 1]
    interp(qr, fxt, fxtd, tl)

    # The same in log R (Fortran lines 65–88).
    a.id = getalex06_stencil(g.r0gr06, NUMD, r, a.id)

    # Above the table's largest log R: interpolate at the edge, then
    # extrapolate linearly (Fortran lines 89–100).
    if r > g.r0gr06[NUMD]:
        linear = True
        rr = r
        r = g.r0gr06[NUMD]
    else:
        linear = False
    for i in range(1, 4 + 1):
        qr[i] = g.r0gr06[a.id + i - 1]
    interp(qr, fxr, fxrd, r)

    # Interpolate in log R at fixed T (Fortran lines 101–112).
    cap = a.capalex06
    idd = a.id
    for i in range(1, 4 + 1):
        ii = a.it + i - 1
        op[i] = (fxr[1] * cap[ii, idd] + fxr[2] * cap[ii, idd + 1]
                 + fxr[3] * cap[ii, idd + 2] + fxr[4] * cap[ii, idd + 3])
        qopr[i] = (fxrd[1] * cap[ii, idd] + fxrd[2] * cap[ii, idd + 1]
                   + fxrd[3] * cap[ii, idd + 2] + fxrd[4] * cap[ii, idd + 3])

    # The linear extrapolation in log R (Fortran lines 113–120).
    if linear:
        # Suspected bug (see the page): qopr, and so qod, is not
        # extrapolated.
        for i in range(1, 4 + 1):
            ii = a.it + i - 1
            op[i] = op[i] + (rr - r) * (cap[ii, NUMD] - cap[ii, NUMD - 1]) / (
                g.r0gr06[NUMD] - g.r0gr06[NUMD - 1])
        r = rr

    # Interpolate in T (Fortran lines 121–122).
    ol = fxt[1] * op[1] + fxt[2] * op[2] + fxt[3] * op[3] + fxt[4] * op[4]

    # dlog kappa/dlog T at fixed R, then at fixed rho (Fortran lines
    # 123–130).
    qot = (fxtd[1] * op[1] + fxtd[2] * op[2] + fxtd[3] * op[3]
           + fxtd[4] * op[4])
    qod = (fxt[1] * qopr[1] + fxt[2] * qopr[2] + fxt[3] * qopr[3]
           + fxt[4] * qopr[4])
    qot = qot - 3.0 * qod
    o = math.exp(constants_mod.cln * ol)
    return o, ol, qod, qot


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
# The statements above after ALEX06TAB (which the routine calls first, in Python, when X or Z changed); alot06_mod's
# IT and ID in ga (changed in place). getopac's kernel calls it directly.

@accel.njit(_nrt=False)
def _getalex06_nb(dl: float, tl: float, cap: np.ndarray, tgr06: np.ndarray, r0gr06: np.ndarray, cln: float,
                  ga: np.ndarray, wk: np.ndarray) -> tuple[float, float, float, float]:
    """getalex06's kernel after ALEX06TAB (Fortran lines 35–131).

    Parameters
    ----------
    dl, tl : float
        log10 rho and log10 T.
    cap : np.ndarray, shape: `(NUMT + 1, NUMD + 1)`, dtype: ``float64``
        alot06_mod's CAPALEX06, the table at the current X, Z.
    tgr06, r0gr06 : np.ndarray, shape: `(NUMT + 1,)` and `(NUMD + 1,)`, dtype: ``float64``
        galot06_mod's grids in log T and log R.
    cln : float
        constants_mod's CLN, ln 10.
    ga : np.ndarray, shape: `(2,)`, dtype: ``int64``
        alot06_mod's IT and ID, changed in place.
    wk : np.ndarray, shape: `(NWK, 5)` or more rows, dtype: ``float64``
        The work array: its rows are the local arrays QR, FXT, FXTD, FXR, FXRD, OP, QOPR (passed in, so that the
        kernel allocates nothing: it runs without reference counting in the chains).

    Returns
    -------
    o, ol, qod, qot : float
        As getalex06's.

    """
    qr = wk[0]
    fxt = wk[1]
    fxtd = wk[2]
    fxr = wk[3]
    fxrd = wk[4]
    op = wk[5]
    qopr = wk[6]
    r = dl - 3.0 * (tl - 6.0)
    it = _getalex06_stencil_nb(tgr06, NUMT, tl, ga[0])
    ga[0] = it
    for i in range(1, 4 + 1):
        qr[i] = tgr06[it + i - 1]
    _interp_nb(qr, fxt, fxtd, tl)
    id_ = _getalex06_stencil_nb(r0gr06, NUMD, r, ga[1])
    ga[1] = id_
    rr = 0.0
    if r > r0gr06[NUMD]:
        linear = True
        rr = r
        r = r0gr06[NUMD]
    else:
        linear = False
    for i in range(1, 4 + 1):
        qr[i] = r0gr06[id_ + i - 1]
    _interp_nb(qr, fxr, fxrd, r)
    for i in range(1, 4 + 1):
        ii = it + i - 1
        op[i] = (fxr[1] * cap[ii, id_] + fxr[2] * cap[ii, id_ + 1]
                 + fxr[3] * cap[ii, id_ + 2] + fxr[4] * cap[ii, id_ + 3])
        qopr[i] = (fxrd[1] * cap[ii, id_] + fxrd[2] * cap[ii, id_ + 1]
                   + fxrd[3] * cap[ii, id_ + 2] + fxrd[4] * cap[ii, id_ + 3])
    if linear:
        for i in range(1, 4 + 1):
            ii = it + i - 1
            op[i] = op[i] + (rr - r) * (cap[ii, NUMD] - cap[ii, NUMD - 1]) / (
                r0gr06[NUMD] - r0gr06[NUMD - 1])
        r = rr
    ol = fxt[1] * op[1] + fxt[2] * op[2] + fxt[3] * op[3] + fxt[4] * op[4]
    qot = (fxtd[1] * op[1] + fxtd[2] * op[2] + fxtd[3] * op[3]
           + fxtd[4] * op[4])
    qod = (fxt[1] * qopr[1] + fxt[2] * qopr[2] + fxt[3] * qopr[3]
           + fxt[4] * qopr[4])
    qot = qot - 3.0 * qod
    o = math.exp(cln * ol)
    return o, ol, qod, qot
