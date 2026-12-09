"""Python version of gtpurz.f (YREC development, 7be4133): the opacity of
pure metals (Z = 1) from the Livermore table."""

import collections

import numpy as np

from pyrec.support import accel
from pyrec._translated.utilities import cspline as cspline_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.opacity import zlaol_mod
from pyrec._translated.opacity import zslaol_mod
from pyrec._translated.utilities.cspline import cspline
from pyrec._translated.utilities.locate import locate
from pyrec._translated.utilities.splint import splint
from pyrec._translated.utilities.xrng4 import xrng4

# GTPURZ has SAVE: its work arrays are module-level.
top = np.zeros(105)
tr = np.zeros(105)
tdor = np.zeros(105)
dodr = np.zeros(53)
top1 = np.zeros(53)
tt = np.zeros(53)
tdot = np.zeros(53)


def gtpurz(dl: float, tl: float, o: float, ol: float, qod: float, qot: float) -> tuple[float, float, float, float]:
    """Opacity of a pure-metal mixture, with its derivatives.

    A spline in log rho at each of four temperatures (with linear
    extrapolation within the margin ln TOLLAOL), then a natural spline in
    log T; chord slopes for the derivatives; log kappa capped at 35.

    Translates: gtpurz.f#GTPURZ (7be4133)

    Parameters
    ----------
    dl, tl : float
        log10 density and log10 temperature.
    o, ol, qod, qot : float
        Set here (passed in with any value).

    Returns
    -------
    o, ol, qod, qot
        The opacity, its log10, dlog(kappa)/dlog(rho), dlog(kappa)/dlog(T).

    """

    zl = zlaol_mod
    zs = zslaol_mod

    # The margin for extrapolation in density (Fortran lines 66–68).
    # Question (see the page): a natural log, as in GTLAOL.
    tollog = np.log(nmlpar_mod.tollaol)

    # The kernel: the same statements compiled; on a stop (status 1) the plain code below runs from the
    # start and writes the message.
    if accel.USE_NUMBA:
        r = _gtpurz_nb(dl, tl, float(tollog), zl.zot, int(zl.numtz), zs.numrsz, zs.zslaoll, zs.zsrhol, zs.zsdorl, top,
                       tr, tdor, dodr, top1, tt, tdot, cspline_mod.u)
        if r[4] == 0:
            return r[0], r[1], r[2], r[3]
    rtl = tl
    rdl = dl

    # The four temperatures around T (Fortran lines 69–72).
    jt = locate(zl.zot, zl.numtz, rtl, 0)
    numts = 0
    jt1, jt2 = xrng4(jt, zl.numtz, 0, 0)

    # A spline in density at each of the four temperatures (Fortran lines 73–113).
    for it in range(jt1, jt2 + 1):
        nums = zs.numrsz[it]
        if nums >= 4:
            # This temperature's splines (Fortran lines 76–80).
            for ir in range(1, nums + 1):
                top[ir] = zs.zslaoll[ir, it]
                tr[ir] = zs.zsrhol[ir, it]
                tdor[ir] = zs.zsdorl[ir, it]

            # Inside the table: the spline (Fortran lines 81–86).
            if tr[1] < rdl < tr[nums]:
                rol, klo, khi = splint(tr, top, nums, tdor, rdl, 0.0, 0, 0)
                numts = numts + 1
                top1[numts] = rol
                tt[numts] = zl.zot[it]
                dodr[numts] = (top[khi] - top[klo]) / (tr[khi] - tr[klo])
            elif tr[1] - tollog < rdl <= tr[1]:
                # Linear extrapolation below the first density (Fortran lines 87–94).
                slope = (top[2] - top[1]) / (tr[2] - tr[1])
                rol = top[1] + slope * (rdl - tr[1])
                numts = numts + 1
                top1[numts] = rol
                tt[numts] = zl.zot[it]
                dodr[numts] = slope
            elif tr[nums] <= rdl < tr[nums] + tollog:
                # Linear extrapolation above the last density (Fortran lines 95–104).
                slope = (top[nums - 1] - top[nums]) / (tr[nums - 1] - tr[nums])
                rol = top[nums] + slope * (rdl - tr[nums])
                numts = numts + 1
                top1[numts] = rol
                tt[numts] = zl.zot[it]
                dodr[numts] = slope
        else:
            # Fewer than four entries at this temperature: stop (Fortran lines 106–111).
            iounits_mod.write(iounits_mod.ishort,
                              f" OUTSIDE Z OPACITY TABLE, IN DENSITY.  "
                              f"LOG(RHO)={dl:12.3E} LOG(T)={tl:12.3E}")  # format 120
            raise SystemExit(1)    # STOP 1, the run-time error code

    # A natural spline in temperature, or a stop (Fortran lines 114–126).
    if numts >= 4:
        cspline(tt, top1, numts, 1.0e30, 1.0e30, tdot)
        rol, klo, khi = splint(tt, top1, numts, tdot, rtl, 0.0, 0, 0)
        slope = (dodr[khi] - dodr[klo]) / (tt[khi] - tt[klo])
        qod = dodr[klo] + slope * (rtl - tt[klo])
        qot = (top1[khi] - top1[klo]) / (tt[khi] - tt[klo])
    else:
        iounits_mod.write(iounits_mod.ishort,
                          f" OUTSIDE Z OPACITY TABLE, IN TEMPERATURE.  "
                          f"LOG(RHO)={dl:12.3E} LOG(T)={tl:12.3E}")      # format 121
        raise SystemExit(1)    # STOP 1, the run-time error code

    # The opacity, its log capped at 35 (Fortran lines 127–133).
    if rol > 35:
        o = 1.0e35
        ol = 35.0
    else:
        o = 10.0 ** rol
        ol = rol
    return o, ol, qod, qot


# --- The Numba kernel (gtpurz took most of the helium-burning core's time in plain Python) -------------------------
#
# gtpurz's statements with LOCATE, XRNG4, SPLINT, and CSPLINE written in (their plain bodies, in their order; CSPLINE's
# SAVE'd U passed in as the module's array, so that the plain code and the kernel share it), the tables and this
# file's SAVE'd work arrays passed in and changed in place, as the plain code changes them.


@accel.njit(inline="always", _nrt=False)
def _splint_k(xa: np.ndarray, ya: np.ndarray, n: int, y2a: np.ndarray, x: float) -> tuple:
    """SPLINT's statements (splint.py): (y, klo, khi, status), status 1 where SPLINT stops (two abscissas coincide)."""
    klo = 1
    khi = n
    while khi - klo > 1:
        k = (khi + klo) // 2
        if xa[k] > x:
            khi = k
        else:
            klo = k
    h = xa[khi] - xa[klo]
    if h == 0.0:
        return 0.0, klo, khi, 1
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = (a * ya[klo] + b * ya[khi]
         + (((a * a) * a - a) * y2a[klo] + ((b * b) * b - b) * y2a[khi]) * (h * h) / 6.0)
    return y, klo, khi, 0


@accel.njit(_nrt=False)
def _gtpurz_nb(dl: float, tl: float, tollog: float, zot: np.ndarray, numtz: int, numrsz: np.ndarray,
               zslaoll: np.ndarray, zsrhol: np.ndarray, zsdorl: np.ndarray, top: np.ndarray, tr: np.ndarray,
               tdor: np.ndarray, dodr: np.ndarray, top1: np.ndarray, tt: np.ndarray, tdot: np.ndarray,
               u: np.ndarray) -> tuple:
    """gtpurz's kernel (Fortran lines 69–133): (o, ol, qod, qot, status), status 1 where the plain code stops or
    SPLINT does (the plain code then runs and writes the message)."""
    rtl = tl
    rdl = dl
    # LOCATE (locate.py) of rtl in ZOT.
    n = numtz
    jl = 0
    ju = n + 1
    while ju - jl > 1:
        jm = (ju + jl) // 2
        if (zot[n] > zot[1]) == (rtl > zot[jm]):
            jl = jm
        else:
            ju = jm
    jt = jl
    if jt == 0 and rtl > 0.99 * zot[1]:
        jt = 1
    if jt == n and rtl < 1.01 * zot[n]:
        jt = n - 1
    # XRNG4 (xrng4.py).
    if jt <= 2:
        jt1 = 1
        jt2 = 4
    elif jt >= numtz - 2:
        jt1 = numtz - 3
        jt2 = numtz
    else:
        jt1 = jt - 1
        jt2 = jt + 2
    numts = 0
    for it in range(jt1, jt2 + 1):
        nums = numrsz[it]
        if nums < 4:
            return 0.0, 0.0, 0.0, 0.0, 1
        for ir in range(1, nums + 1):
            top[ir] = zslaoll[ir, it]
            tr[ir] = zsrhol[ir, it]
            tdor[ir] = zsdorl[ir, it]
        if tr[1] < rdl < tr[nums]:
            rol, klo, khi, st = _splint_k(tr, top, nums, tdor, rdl)
            if st != 0:
                return 0.0, 0.0, 0.0, 0.0, 1
            numts = numts + 1
            top1[numts] = rol
            tt[numts] = zot[it]
            dodr[numts] = (top[khi] - top[klo]) / (tr[khi] - tr[klo])
        elif tr[1] - tollog < rdl <= tr[1]:
            slope = (top[2] - top[1]) / (tr[2] - tr[1])
            rol = top[1] + slope * (rdl - tr[1])
            numts = numts + 1
            top1[numts] = rol
            tt[numts] = zot[it]
            dodr[numts] = slope
        elif tr[nums] <= rdl < tr[nums] + tollog:
            slope = (top[nums - 1] - top[nums]) / (tr[nums - 1] - tr[nums])
            rol = top[nums] + slope * (rdl - tr[nums])
            numts = numts + 1
            top1[numts] = rol
            tt[numts] = zot[it]
            dodr[numts] = slope
    if numts < 4:
        return 0.0, 0.0, 0.0, 0.0, 1
    # CSPLINE (cspline.py) with both end slopes 1e30: natural at both ends.
    x = tt
    y = top1
    y2 = tdot
    n = numts
    y2[1] = 0.0
    u[1] = 0.0
    for i in range(2, n):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i])
                       - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    qn = 0.0
    un = 0.0
    y2[n] = (un - qn * u[n - 1]) / (qn * y2[n - 1] + 1.0)
    for k in range(n - 1, 0, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
    rol, klo, khi, st = _splint_k(tt, top1, numts, tdot, rtl)
    if st != 0:
        return 0.0, 0.0, 0.0, 0.0, 1
    slope = (dodr[khi] - dodr[klo]) / (tt[khi] - tt[klo])
    qod = dodr[klo] + slope * (rtl - tt[klo])
    qot = (top1[khi] - top1[klo]) / (tt[khi] - tt[klo])
    if rol > 35:
        return 1.0e35, 35.0, qod, qot, 0
    return 10.0 ** rol, rol, qod, qot, 0


# The helium-burning path's data for getopac's kernel, as one named tuple: nmlpar_mod's LPUREZ, the
# margin ln TOLLAOL as gtpurz computes it, zlaol_mod's and zslaol_mod's tables, this file's work arrays, and
# CSPLINE's U, in _gtpurz_nb's order after (dl, tl).
PUREZ_FIELDS = ("lpurez", "tollog", "zot", "numtz", "numrsz", "zslaoll", "zsrhol", "zsdorl", "top", "tr", "tdor",
                "dodr", "top1", "tt", "tdot", "u")
PurezData = collections.namedtuple("PurezData", PUREZ_FIELDS)


def data_in() -> PurezData:
    """PurezData from the modules (no scalar state to write back: the arrays are the modules' own)."""
    zl = zlaol_mod
    zs = zslaol_mod
    return PurezData(bool(nmlpar_mod.lpurez), float(np.log(nmlpar_mod.tollaol)), zl.zot, int(zl.numtz), zs.numrsz,
                     zs.zslaoll, zs.zsrhol, zs.zsdorl, top, tr, tdor, dodr, top1, tt, tdot, cspline_mod.u)
