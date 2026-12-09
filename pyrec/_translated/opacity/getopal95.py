"""Python version of getopal95.f (YREC 7be4133 with its pull requests' fixes): the driver for
the OPAL 1995 opacity tables.

Functions
---------
getopal95_stencil : The first of the four grid points around a value, searched from the last call's (Fortran lines
    113–131 in log T, 154–172 in log R).
getopal95 : The routine (its Numba kernel when accel.USE_NUMBA and fast_path).
fast_path : Whether the kernel's paths (2D, 3D, and 4D) serve a call.
kernel_args : The module arrays the kernel takes, in its order (the work array last).
state_in, state_out : The module scalars and SAVE'd locals to and from the kernel's arrays.
kernel : The kernel's call, the scalars written back.
_x_stencil : The X stencil and its weights at one Z (written twice in the Fortran).
_getopal95_nb, _getopal95_stencil_nb, _x_stencil_nb : The kernels; getopac's calls _getopal95_nb directly.

Constants
---------
WK_STENCIL, WK_OP95, NWK : The first rows of the kernel's work array for _x_stencil's and op953d's (op952d's,
    op954d's) arrays, and its rows (the kernels allocate nothing: they run without reference counting in the chains).

The empty cells of the tables hold 9.9 or more (the literal 9.9D0 of Fortran lines 188–210, kept where written).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.opacity import llot95_mod
from pyrec._translated.opacity import llot95a_mod
from pyrec._translated.opacity import llot95e_mod
from pyrec._translated.opacity import op95interp_mod
from pyrec._translated.utilities.interp import _interp_nb, interp
from pyrec._translated.utilities.intrp2 import _intrp2_nb, intrp2
from pyrec._translated.opacity.op952d import _op952d_nb, op952d
from pyrec._translated.opacity.op953d import _op953d_nb, op953d
from pyrec._translated.opacity.op954d import _op954d_nb, op954d

NUMT = 70
NUMD = 19
NUMX = 10
NUMZ = 13
ZTAB_TOL = 1.0e-4  # Relative distance of Z from the table's ZTAB served by the 2D/3D paths (1.0D-4, line 266).
ZTAB_MIN = 1.0e-6  # The floor of the relative distance's denominator (1.0D-6, line 266).
XOP95_TOL = 1.0e-4  # Distance of X from the surface table's XOP95 served by the 2D path (1.0D-4, line 267).
# The kernels' work array: rows 0-2 for A, B, C, rows 3-4 for _x_stencil's A, B, rows 5- for op953d's (or op952d's)
# local arrays (op954d's eight, C ... CZD, on the 4D path); getalex06's kernel, called before getopal95's by
# getopac's, uses rows 0-6.
WK_STENCIL = 3
WK_OP95 = 5
NWK = WK_OP95 + 8

# GETOPAL95 has SAVE: its locals keep their values between calls. Only
# LSHIFT is read before it is set (a suspected bug, see the page); the work arrays A, B, C are
# kept here as well, as in the Fortran.
a = np.zeros(5)
b = np.zeros(5)
c = np.zeros(5)
lshift = False
lchk = False


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def getopal95_stencil(grid: np.ndarray, n: int, v: float, i0: int) -> int:
    """The first of the four grid points used around v, searched up or down from the last call's (Fortran lines
    113–131 for log T, with JT and NUMT; 154–172 for log R, with JD(1) and NUMD).

    Parameters
    ----------
    grid : np.ndarray, shape: `(n + 1,)`, dtype: ``float64``
        The grid, increasing (llot95a_mod's TGR or R0GR; index 0 unused).
    n : int
        The grid's length (NUMT or NUMD).
    v : float
        The value (log T, or log R).
    i0 : int
        The last call's index (op95interp_mod's JT or JD(1)), the search's start.

    Returns
    -------
    int
        The new index: the search up stops at n-1 (I = I0+3, N-1), giving n-3 when it finds nothing.

    """
    i_st = i0
    if v >= grid[i_st + 2]:
        found = False
        for i in range(i_st + 3, n):
            if v < grid[i]:
                i_st = i - 2
                found = True
                break  # label 10 (30)
        if not found:
            i_st = n - 3
    else:
        found = False
        for i in range(i_st + 1, 1, -1):
            if v > grid[i]:
                i_st = i - 1
                found = True
                break  # label 20 (40)
        if not found:
            i_st = 1
    return i_st


_getopal95_stencil_nb = accel.njit(getopal95_stencil, _nrt=False)


def _x_stencil(k: int, x: float, zz: float) -> None:
    """The X stencil JX(K,1..4) and its weights BX(K,1..4) at the Z value zz.

    The same block appears twice in the Fortran: for the 3D path (K = 1,
    with ZZ = ZTAB, labels 70 and 80) and for each Z node of the 4D path
    (labels 75 and 85). It is one helper here; the statements are those of
    the Fortran.

    Parameters
    ----------
    k : int
        The Z node (1 on the 3D path, 1-4 on the 4D path).
    x : float
        The hydrogen mass fraction.
    zz : float
        The Z of the node's tables.

    """

    jx = op95interp_mod.jx
    xxg = llot95a_mod.xxg
    if accel.USE_NUMBA:     # the same statements compiled (the 4D path's plain calls, 4 a point)
        _x_stencil_nb(k, x, zz, jx, xxg, op95interp_mod.bx, _wk[WK_STENCIL:])
        return

    # Stencil in X (Fortran lines 274–292, 377–395).
    if x > xxg[jx[k, 1] + 2]:
        for i in range(jx[k, 1] + 3, NUMX):         # I = JX(K,1)+3, NUMX-1
            if x < xxg[i]:
                jx[k, 1] = i - 2
                break
        else:
            jx[k, 1] = NUMX - 3
    else:
        for i in range(jx[k, 1] + 1, 1, -1):        # I = JX(K,1)+1, 2, -1
            if x >= xxg[i]:
                jx[k, 1] = i - 1
                break
        else:
            jx[k, 1] = 1

    # Check for absent tables at high X (Fortran lines 294–320, 397–423).
    if zz >= 0.04 and x >= 0.8:
        if zz < 0.1:
            # No table 9 (X = 0.95).
            jx[k, 4] = NUMX
            jx[k, 3] = NUMX - 2
            jx[k, 2] = NUMX - 3
            jx[k, 1] = NUMX - 4
        else:
            # No table 9 or table 10.
            jx[k, 4] = NUMX - 2
            jx[k, 3] = NUMX - 3
            jx[k, 2] = NUMX - 4
            jx[k, 1] = NUMX - 5
    else:
        jxx = jx[k, 1] - 1
        for i in range(1, 5):
            jx[k, i] = jxx + i

    # X interpolation factors (Fortran lines 322–333, 425–436).
    for i in range(1, 5):
        a[i] = xxg[jx[k, i]]
    if jx[k, 4] == NUMX:
        a[4] = 1.0 - zz
    intrp2(a, b, x)
    for j in range(1, 5):
        op95interp_mod.bx[k, j] = b[j]


def getopal95(dl: float, tl: float, x: float, z: float, o: float, ol: float, qod: float, qot: float) -> tuple[float,
              float, float, float]:
    """Opacity from the OPAL 1995 tables, given rho, T, X and Z.

    Finds the interpolation stencils and weights in T, R = rho/T6**3, X and
    Z, handles the tables' empty high-density corner, and calls the 2D, 3D
    or 4D interpolator.

    Translates: getopal95.f#GETOPAL95 (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    dl, tl : float
        log10 density and log10 temperature.
    x, z : float
        Hydrogen and metal mass fractions.
    o, ol, qod, qot : float
        Set here (passed in with any value).

    Returns
    -------
    o, ol, qod, qot
        The opacity, its log10, and dlog(kappa)/dlog(rho) and
        dlog(kappa)/dlog(T), as from the interpolators.

    """

    global lshift, lchk
    im = op95interp_mod
    tgr = llot95a_mod.tgr
    r0gr = llot95a_mod.r0gr
    zzg = llot95a_mod.zzg
    cappa = llot95_mod.cappa
    cappa2 = llot95a_mod.cappa2
    jd = im.jd
    jx = im.jx

    # The Numba kernel (accel.py), for the 2D, 3D, and 4D paths; the stop for a T outside the table, and the 4D path
    # forced for the acoustic-depth output, stay in plain Python, below.
    if accel.USE_NUMBA and fast_path(tl, z):
        return kernel(dl, tl, x, z)

    # log R = log rho - 3 (log T - 6), and the check of T (Fortran lines 88–96).
    im.rho_t63l = dl - 3.0 * (tl - 6.0)
    if tl < tgr[1] or tl > tgr[NUMT]:
        text = f" LOG T OF{tl:11.6f}OUT OF OPAL 95 TABLE RANGE"   # format 5
        print(text)
        iounits_mod.write(iounits_mod.ishort, text)
        raise SystemExit(1)    # STOP 1, the run-time error code

    # Extrapolation below the first density of the table? (Fortran lines 99–103.)
    im.lextl = im.rho_t63l < r0gr[1]

    # Stencil in T, starting from the last one (Fortran lines 113–142). It is kept within the rows that hold data:
    # the recent OP tables leave their last rows empty (9.999 at every density), so above the last full row the
    # opacity is extrapolated in T from the four rows below (YREC's fix of getopal95.f bug 2: it was interpolated
    # from 9.999). Only in the high-T corner that LL95TBL reads short, its last 13 rows.
    jt = getopal95_stencil(tgr, NUMT, tl, im.jt)
    while jt + 3 > NUMT - 13 and cappa[jx[1, 1], jt + 3, 1] >= 9.9:
        jt = jt - 1
    im.jt = jt

    # T interpolation factors (Fortran lines 144–152).
    for i in range(1, 5):
        a[i] = tgr[jt + i - 1]
    interp(a, b, c, tl)
    for i in range(1, 5):
        im.bt[i] = b[i]
        im.btt[i] = c[i]

    # Stencil in R (for the first temperature) (Fortran lines 154–172).
    jd[1] = getopal95_stencil(r0gr, NUMD, im.rho_t63l, jd[1])

    # The empty corner (Fortran lines 178–222). At low X and low T the check is
    # postponed (and never made): GOTO 60 skips the reset of LSHIFT and LEXTH.
    if x < 0.2 and jt <= 5:
        # Suspected bug (see the page): LSHIFT and LEXTH keep their values
        # from the last call on this path; LCHK is never used.
        lchk = True
    else:
        lchk = False
        lshift = False
        im.lexth = False
        if cappa[jx[1, 1], jt + 3, jd[1] + 3] >= 9.9:
            lshift = True
            for k in range(1, 5):
                if cappa[jx[1, 1], jt + k - 1, jd[1] + 1] >= 9.9:
                    im.lexth = True
                    im.lexh[k] = True
                else:
                    im.lexh[k] = False
            # The four nearest densities with data at each temperature.
            ixx = jx[1, 1]
            idd = jd[1]
            for i in range(1, 5):
                itt = jt + i - 1
                if cappa[ixx, itt, idd + 3] > 9.9:
                    for j in range(idd + 2, 0, -1):
                        # Suspected bug (see the page): CAPPA2 here, CAPPA above.
                        if cappa2[ixx, itt, j] <= 9.9:
                            jd[i] = j - 3
                            idd = j - 3
                            break                       # label 50
                else:
                    jd[i] = idd
    # label 60

    # Weights in R for each of the four temperatures (Fortran lines 225–261).
    if not lshift:
        for i in range(1, 5):
            a[i] = r0gr[jd[1] + i - 1]
        if not im.lextl:
            interp(a, b, c, im.rho_t63l)
        else:
            im.rho_t63ll = r0gr[1]
            interp(a, b, c, im.rho_t63ll)
        for j in range(1, 5):
            jd[j] = jd[1]
            for i in range(1, 5):
                im.bd[j, i] = b[i]
                im.bdd[j, i] = c[i]
    else:
        for j in range(1, 5):
            for i in range(1, 5):
                a[i] = r0gr[jd[j] + i - 1]
            # Outside the data: weights at the edge, linear extrapolation
            # later.
            if not im.lexh[j]:
                interp(a, b, c, im.rho_t63l)
            else:
                rr = r0gr[jd[j] + 3]
                interp(a, b, c, rr)
                im.rlh[j] = rr
            for i in range(1, 5):
                im.bd[j, i] = b[i]
                im.bdd[j, i] = c[i]

    # 2D, 3D or 4D? The 4D path is forced for acoustic-depth output (JVS 04/11)
    # (Fortran lines 265–337).
    if not (acdpth_mod.ladon and acdpth_mod.lacout):
        ztab = llot95_mod.ztab
        if abs(z - ztab) / max(ztab, ZTAB_MIN) <= ZTAB_TOL:
            if abs(x - llot95e_mod.xop95) <= XOP95_TOL:
                # 2D in the surface table.
                o, ol, qod, qot = op952d(o, ol, qod, qot)
                return o, ol, qod, qot
            # 3D in the table at fixed Z (X, T, rho).
            _x_stencil(1, x, ztab)
            o, ol, qod, qot = op953d(o, ol, qod, qot)
            return o, ol, qod, qot

    # label 153: 4D in Z, X, T, rho. Nearest tables in Z (Fortran lines 341–372).
    if z > zzg[im.jz + 2]:
        for i in range(im.jz + 3, NUMZ):  # up to NUMZ, a typo fixed (mhp 7/12)
            if z < zzg[i]:
                im.jz = i - 2
                break                                   # label 110
        else:
            im.jz = NUMZ - 3
    else:
        for i in range(im.jz + 1, 1, -1):
            if z >= zzg[i]:
                im.jz = i - 1
                break                                   # label 120
        else:
            im.jz = 1
    im.jz = min(im.jz, NUMZ - 3)  # failsafe: four Z points (mhp 7/12)
    for i in range(1, 5):
        a[i] = zzg[im.jz + i - 1]
    intrp2(a, b, z)
    for i in range(1, 5):
        im.bz[i] = b[i]

    # Nearest tables in X at each value of Z, then the 4D interpolation
    # (Fortran lines 374–438).
    for k in range(1, 5):
        _x_stencil(k, x, zzg[im.jz + k - 1])
    o, ol, qod, qot = op954d(o, ol, qod, qot)
    return o, ol, qod, qot


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
#
# The statements above, for the 2D (OP952D) and 3D (OP953D) paths: op95interp_mod's arrays passed in (changed in
# place), its scalars and this file's SAVE'd LSHIFT and LCHK in ist (JT, LEXTL, LEXTH, LSHIFT, LCHK) and fst
# (RHO_T63L, RHO_T63LL), written back by kernel(). getopac's kernel calls _getopal95_nb directly.

def fast_path(tl: float, z: float) -> bool:
    """True when the kernel's paths serve the call: T within the table, and the 4D path not forced for the
    acoustic-depth output (Fortran lines 92 and 265).

    Parameters
    ----------
    tl, z : float
        log10 T (K) and Z.

    Returns
    -------
    bool
        False for the stop (T outside the table) and the forced 4D path.

    """
    tgr = llot95a_mod.tgr
    return not (tl < tgr[1] or tl > tgr[NUMT]) and not (acdpth_mod.ladon and acdpth_mod.lacout)


def kernel_args() -> tuple:
    """op95interp_mod's and the tables' arrays, as _getopal95_nb takes them after (dl, tl, x, z), then the kernels'
    work array (_wk, shape `(NWK, 5)`)."""
    im = op95interp_mod
    return (im.jx, im.jd, im.bt, im.btt, im.bd, im.bdd, im.bx, im.rlh, im.lexh, llot95a_mod.tgr, llot95a_mod.r0gr,
            llot95a_mod.xxg, llot95_mod.cappa, llot95a_mod.cappa2, llot95e_mod.cappae, llot95_mod.ztab,
            llot95e_mod.xop95, llot95a_mod.zzg, llot95a_mod.nz, im.bz, _wk)


_ist = np.zeros(6, dtype=np.int64)    # reused at each call (building new arrays costs more than the kernel's work)
_fst = np.zeros(2)
_wk = np.zeros((NWK, 5))    # the kernels' work array (kernel_args)


def state_in() -> tuple:
    """The module scalars the kernel reads and sets.

    Returns
    -------
    ist : np.ndarray, shape: `(6,)`, dtype: ``int64``
        JT, LEXTL, LEXTH (op95interp_mod), LSHIFT, LCHK (this file's SAVE'd locals), JZ (op95interp_mod).
    fst : np.ndarray, shape: `(2,)`, dtype: ``float64``
        RHO_T63L, RHO_T63LL (op95interp_mod).

    """
    im = op95interp_mod
    ist, fst = _ist, _fst
    ist[0] = im.jt
    ist[1] = im.lextl
    ist[2] = im.lexth
    ist[3] = lshift
    ist[4] = lchk
    ist[5] = im.jz
    fst[0] = im.rho_t63l
    fst[1] = im.rho_t63ll
    return ist, fst


def state_out(ist: np.ndarray, fst: np.ndarray) -> None:
    """Write the kernel's ist and fst (as state_in's) back to op95interp_mod and this file's LSHIFT, LCHK."""
    global lshift, lchk
    im = op95interp_mod
    jt, lextl, lexth, lsh, lch, jz = ist.tolist()
    im.jt, im.jz = jt, jz
    im.lextl, im.lexth, lshift, lchk = lextl != 0, lexth != 0, lsh != 0, lch != 0
    im.rho_t63l, im.rho_t63ll = fst.tolist()


def kernel(dl: float, tl: float, x: float, z: float) -> tuple[float, float, float, float]:
    """The kernel's call on getopal95's (dl, tl, x, z), the module scalars written back: (o, ol, qod, qot)."""
    ist, fst = state_in()
    r = _getopal95_nb(dl, tl, x, z, *kernel_args(), ist, fst)
    state_out(ist, fst)
    return r


@accel.njit(_nrt=False)
def _x_stencil_nb(k: int, x: float, zz: float, jx: np.ndarray, xxg: np.ndarray, bx: np.ndarray,
                  wk: np.ndarray) -> None:
    """_x_stencil's kernel (Fortran lines 274–333), with op95interp_mod's JX, BX and llot95a_mod's XXG passed in; its
    local A, B are rows 0 and 1 of wk (shape `(2, 5)` or more, ``float64``)."""
    a = wk[0]
    b = wk[1]
    if x > xxg[jx[k, 1] + 2]:
        found = False
        for i in range(jx[k, 1] + 3, NUMX):
            if x < xxg[i]:
                jx[k, 1] = i - 2
                found = True
                break
        if not found:
            jx[k, 1] = NUMX - 3
    else:
        found = False
        for i in range(jx[k, 1] + 1, 1, -1):
            if x >= xxg[i]:
                jx[k, 1] = i - 1
                found = True
                break
        if not found:
            jx[k, 1] = 1
    if zz >= 0.04 and x >= 0.8:
        if zz < 0.1:
            jx[k, 4] = NUMX
            jx[k, 3] = NUMX - 2
            jx[k, 2] = NUMX - 3
            jx[k, 1] = NUMX - 4
        else:
            jx[k, 4] = NUMX - 2
            jx[k, 3] = NUMX - 3
            jx[k, 2] = NUMX - 4
            jx[k, 1] = NUMX - 5
    else:
        jxx = jx[k, 1] - 1
        for i in range(1, 5):
            jx[k, i] = jxx + i
    for i in range(1, 5):
        a[i] = xxg[jx[k, i]]
    if jx[k, 4] == NUMX:
        a[4] = 1.0 - zz
    _intrp2_nb(a, b, x)
    for j in range(1, 5):
        bx[k, j] = b[j]


@accel.njit(_nrt=False)
def _getopal95_nb(dl: float, tl: float, x: float, z: float, jx: np.ndarray, jd: np.ndarray, bt: np.ndarray,
                  btt: np.ndarray, bd: np.ndarray, bdd: np.ndarray, bx: np.ndarray, rlh: np.ndarray,
                  lexh: np.ndarray, tgr: np.ndarray, r0gr: np.ndarray, xxg: np.ndarray, cappa: np.ndarray,
                  cappa2: np.ndarray, cappae: np.ndarray, ztab: float, xop95: float, zzg: np.ndarray, nz: np.ndarray,
                  bz: np.ndarray, wk: np.ndarray, ist: np.ndarray,
                  fst: np.ndarray) -> tuple[float, float, float, float]:
    """getopal95's kernel on the 2D, 3D, and 4D paths (Fortran lines 88–103, 113–438): the module arrays as
    kernel_args() gives them (changed in place; wk the work array, shape `(NWK, 5)`), the scalars in ist and fst as
    state_in() gives them; returns (o, ol, qod, qot). The caller checked that T is within the table and that the 4D
    path is not forced (fast_path)."""
    a = wk[0]
    b = wk[1]
    c = wk[2]
    jt = ist[0]
    lexth = ist[2] != 0
    lshift = ist[3] != 0
    rho_t63l = dl - 3.0 * (tl - 6.0)
    rho_t63ll = fst[1]
    lextl = rho_t63l < r0gr[1]
    jt = _getopal95_stencil_nb(tgr, NUMT, tl, jt)
    while jt + 3 > NUMT - 13 and cappa[jx[1, 1], jt + 3, 1] >= 9.9:  # YREC's fix of getopal95.f bug 2, as above
        jt = jt - 1
    for i in range(1, 5):
        a[i] = tgr[jt + i - 1]
    _interp_nb(a, b, c, tl)
    for i in range(1, 5):
        bt[i] = b[i]
        btt[i] = c[i]
    jd[1] = _getopal95_stencil_nb(r0gr, NUMD, rho_t63l, jd[1])
    if x < 0.2 and jt <= 5:
        lchk = True
    else:
        lchk = False
        lshift = False
        lexth = False
        if cappa[jx[1, 1], jt + 3, jd[1] + 3] >= 9.9:
            lshift = True
            for k in range(1, 5):
                if cappa[jx[1, 1], jt + k - 1, jd[1] + 1] >= 9.9:
                    lexth = True
                    lexh[k] = True
                else:
                    lexh[k] = False
            ixx = jx[1, 1]
            idd = jd[1]
            for i in range(1, 5):
                itt = jt + i - 1
                if cappa[ixx, itt, idd + 3] > 9.9:
                    for j in range(idd + 2, 0, -1):
                        if cappa2[ixx, itt, j] <= 9.9:
                            jd[i] = j - 3
                            idd = j - 3
                            break
                else:
                    jd[i] = idd
    if not lshift:
        for i in range(1, 5):
            a[i] = r0gr[jd[1] + i - 1]
        if not lextl:
            _interp_nb(a, b, c, rho_t63l)
        else:
            rho_t63ll = r0gr[1]
            _interp_nb(a, b, c, rho_t63ll)
        for j in range(1, 5):
            jd[j] = jd[1]
            for i in range(1, 5):
                bd[j, i] = b[i]
                bdd[j, i] = c[i]
    else:
        for j in range(1, 5):
            for i in range(1, 5):
                a[i] = r0gr[jd[j] + i - 1]
            if not lexh[j]:
                _interp_nb(a, b, c, rho_t63l)
            else:
                rr = r0gr[jd[j] + 3]
                _interp_nb(a, b, c, rr)
                rlh[j] = rr
            for i in range(1, 5):
                bd[j, i] = b[i]
                bdd[j, i] = c[i]
    ist[0] = jt
    ist[1] = lextl
    ist[2] = lexth
    ist[3] = lshift
    ist[4] = lchk
    fst[0] = rho_t63l
    fst[1] = rho_t63ll
    # 2D, 3D, or 4D (Fortran lines 265–337; fast_path left out the 4D path forced for the acoustic-depth output).
    if abs(z - ztab) / max(ztab, ZTAB_MIN) <= ZTAB_TOL:
        if abs(x - xop95) <= XOP95_TOL:
            return _op952d_nb(jx, jt, jd, bd, bdd, bt, btt, bx, lextl, lexth, lexh, rho_t63l, rho_t63ll, rlh, cappae,
                              wk[WK_OP95:])
        _x_stencil_nb(1, x, ztab, jx, xxg, bx, wk[WK_STENCIL:])
        return _op953d_nb(jx, jt, jd, bd, bdd, bt, btt, bx, lextl, lexth, lexh, rho_t63l, rho_t63ll, rlh, cappa,
                          wk[WK_OP95:])
    # label 153: 4D in Z, X, T, rho; the nearest tables in Z (Fortran lines 341–372), as the plain code.
    jz = ist[5]
    if z > zzg[jz + 2]:
        found = False
        for i in range(jz + 3, NUMZ):
            if z < zzg[i]:
                jz = i - 2
                found = True
                break
        if not found:
            jz = NUMZ - 3
    else:
        found = False
        for i in range(jz + 1, 1, -1):
            if z >= zzg[i]:
                jz = i - 1
                found = True
                break
        if not found:
            jz = 1
    jz = min(jz, NUMZ - 3)
    ist[5] = jz
    for i in range(1, 5):
        a[i] = zzg[jz + i - 1]
    _intrp2_nb(a, b, z)
    for i in range(1, 5):
        bz[i] = b[i]
    # The nearest tables in X at each Z, then the 4D interpolation (Fortran lines 374–438).
    for k in range(1, 5):
        _x_stencil_nb(k, x, zzg[jz + k - 1], jx, xxg, bx, wk[WK_STENCIL:])
    w = wk[WK_OP95:]
    return _op954d_nb(nz, jz, jx, jt, jd, bd, bdd, bt, btt, bx, bz, lextl, lexth, lexh, rho_t63l, rho_t63ll, rlh,
                      cappa2, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])
