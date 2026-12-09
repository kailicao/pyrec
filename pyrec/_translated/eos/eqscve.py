"""Python version of eqscve.f (YREC development, 7be4133): the SCV equation of state at the envelope composition.

Functions
---------
eqscve : The Saumon-Chabrier-Van Horn equation of state from its table for the envelope composition (the routine;
    its Numba kernel when accel.USE_NUMBA); other compositions go to eqscvg.

`_stencil_spline` is the interpolation block the Fortran writes out four times (and `_stencil_spline_nb` its
kernel's copy, on work arrays); the routine's kernel is `_eqscve_nb`, which eqstat2's kernel calls directly.

Its kernels are compiled without Numba's reference counting (`_nrt=False`; esac06.py), like the block's other
kernels; kspline's kernel, which they call, takes its work array from row 25 of `_ew`, since a kernel compiled
without the count compiles its callees without it, and they may not allocate.

Module variables
----------------
_ew : The kernel's work arrays.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import scveos_mod
from pyrec._translated.eos import eqscvg as eqscvg_mod
from pyrec._translated.eos.eqscvg import _eqscvg_nb, eqscvg
from pyrec._translated.utilities.interp import _interp_nb, interp
from pyrec._translated.utilities.kspline import _kspline_nb, kspline
from pyrec._translated.utilities.ksplint import _ksplint_nb, ksplint

NTS = 63                  # temperatures in the SCV tables
TOLSP = 0.08              # smoothing zone in log P (DATA)
TOLST = 0.032             # smoothing zone in log T (DATA; Fortran line 43)


def _stencil_spline(ismt: int, ismp: int, pp: float, tl: float) -> np.ndarray:
    """The interpolation block the Fortran writes out four times (Fortran lines 162–190, 194–222, 236–264, 278–306).

    For the 4x4 stencil shifted by ismt rows in T and ismp columns in P: a natural spline in log Pgas at each of
    the 4 temperatures, then one in log T, for columns 2-6 of TABLENV. The pressure abscissae always come from the
    row idtscv (unshifted), as in the Fortran.

    Parameters
    ----------
    ismt, ismp : int
        The stencil's shift in T and in P (-1, 0, or 1).
    pp : float
        log10 Pgas.
    tl : float
        log10 T.

    Returns
    -------
    np.ndarray, shape: `(6,)`, dtype: ``float64``
        tempt[1..5]: log rho, Q_rhoT, Q_rhoP, c_P, dU/dT.

    """

    scv = scveos_mod
    idt = scv.idtscv
    idp = scv.idp
    qr = np.zeros(5)
    ytab = np.zeros(5)
    y2 = np.zeros(5)
    temp = np.zeros((5, 6))
    tempt = np.zeros(6)

    # Interpolate in pressure at 4 different temperature points (Fortran
    # lines 162–178, and 194–210, 236–252, 278–294 for the shifted
    # stencils).
    for i in range(1, 5):
        ii = idt + i - 1 + ismt
        for k in range(1, 5):
            # Question (see the page): row idt's pressures for all 4 rows.
            qr[k] = scv.tablenv[idt, idp + k - 1 + ismp, 1]
        for j in range(1, 6):
            for k in range(1, 5):
                ytab[k] = scv.tablenv[ii, idp + k - 1 + ismp, j + 1]
            kspline(qr, ytab, y2)
            temp[i, j] = ksplint(qr, ytab, y2, pp, 0.0)

    # Interpolate in temperature (Fortran lines 180–190, and 212–222,
    # 254–264, 296–306).
    for k in range(1, 5):
        qr[k] = scv.tlogx[k + idt - 1 + ismt]
    for j in range(1, 6):
        for k in range(1, 5):
            ytab[k] = temp[k, j]
        kspline(qr, ytab, y2)
        tempt[j] = ksplint(qr, ytab, y2, tl, 0.0)
    return tempt


def eqscve(tl: float, t: float, p: float, dl: float, d: float, x: float, z: float, beta: float, fxion: np.ndarray,
           qdt: float, qdp: float, qcp: float, dela: float, lcalc: bool) -> tuple[float, float, float, float, float,
           float, bool]:
    """Interpolate the Saumon-Chabrier-Van Horn equation of state in its table for the envelope composition (2D
    splines, smoothed where the stencil changes), add radiation, and get the H and He ionization fractions; any
    other composition goes to eqscvg.

    Translates: eqscve.f#EQSCVE (7be4133)

    Parameters
    ----------
    tl, t : float
        log10 T and T.
    p : float
        The total pressure.
    x, z : float
        The mass fractions of hydrogen and of the metals.
    beta : float
        Pgas/P.
    dl, d, qdt, qdp, qcp, dela, lcalc : float or bool
        Set only.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Changed in place: the H+, He+, He++ fractions (index 0 unused).

    Returns
    -------
    dl, d, qdt, qdp, qcp, dela, lcalc : float or bool
        log rho and rho, d ln rho/d ln T, d ln rho/d ln P, c_P, nabla_ad, and whether the point was in the table
        (outside it, lcalc is False and the others are returned as passed in).

    """

    c = constants_mod
    scv = scveos_mod
    if accel.USE_NUMBA:
        g = eqscvg_mod
        r = _eqscve_nb(tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc, c.cln, comp_mod.xenv,
                       comp_mod.zenv, scv.tlogx, scv.nptsx, scv.tablenv, scv.tablex, scv.tabley, scv.tablez, scv.smix,
                       scv.idtscv, scv.idp, g.qr, g.ft, g.ftd, g.fp, g.fpd, g.temp, _ew)
        if r[9] == 0:                              # else ksplint's stop: the plain code below writes and stops
            scv.idtscv, scv.idp = r[7], r[8]
            return r[:7]

    # Other compositions go to eqscvg (Fortran lines 45–50).
    if (abs(x - comp_mod.xenv) > 1.0e-5
            or abs(z - comp_mod.zenv) > 1.0e-5):
        dl, d, qdt, qdp, qcp, dela, lcalc = eqscvg(
            tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc)
        return dl, d, qdt, qdp, qcp, dela, lcalc

    # The gas pressure is the tabulated quantity (Fortran lines 52–58).
    betm1 = 1.0 - beta
    pp = math.log10(beta * p)
    # Is the point within the table?
    if tl < scv.tlogx[1] or tl > scv.tlogx[NTS] or pp < 4.0:
        lcalc = False
        return dl, d, qdt, qdp, qcp, dela, lcalc

    # Nearest 4 points in temperature, searching from the last stencil
    # (Fortran lines 60–82).
    if tl < scv.tlogx[scv.idtscv + 1]:
        for i in range(scv.idtscv, 0, -1):
            if tl > scv.tlogx[i]:
                ii = i - 1
                break                              # go to 10
        else:
            ii = 1
    else:
        for i in range(scv.idtscv + 2, NTS + 1):
            if tl < scv.tlogx[i]:
                ii = i - 2
                break                              # go to 20
        else:
            ii = NTS - 3
    scv.idtscv = max(1, ii)
    scv.idtscv = min(NTS - 3, scv.idtscv)
    idt = scv.idtscv

    # Smoothing in T near the edges of the middle interval (Fortran lines
    # 83–100).
    lsmt = False
    ismt = 0
    fst = 0.0
    if idt == ii:
        dtabove = tl - scv.tlogx[idt + 1]
        dtbelow = scv.tlogx[idt + 2] - tl
        if dtabove < TOLST:
            if idt > 1:
                lsmt = True
                ismt = -1
                fst = (dtabove + TOLST) / (2.0 * TOLST)
        elif dtbelow < TOLST:
            if idt < NTS - 3:
                lsmt = True
                ismt = 1
                fst = 0.5 * dtbelow / TOLST

    # Nearest 4 points in pressure, searched in the row idt (the lowest
    # temperature of the stencil, with the smallest range in P; Fortran
    # lines 102–130).
    nptsx = scv.nptsx[idt]
    jjj = min(nptsx - 3, scv.idp)
    if pp < scv.tablenv[idt, jjj + 1, 1]:
        for j in range(jjj, 0, -1):
            if pp > scv.tablenv[idt, j, 1]:
                jj = j - 1
                break                              # go to 30
        else:
            jj = 1
        scv.idp = max(1, jj)
        scv.idp = min(nptsx - 3, scv.idp)
    else:
        for j in range(jjj + 2, nptsx + 1):
            if pp < scv.tablenv[idt, j, 1]:
                jj = j - 2
                break                              # go to 40
        else:
            # The point is above the table: return.
            lcalc = False
            return dl, d, qdt, qdp, qcp, dela, lcalc
        scv.idp = min(nptsx - 3, jj)               # label 40
    idp = scv.idp
    lcalc = True

    # Smoothing in P near the edges of the middle interval (Fortran lines
    # 131–148).
    lsmp = False
    ismp = 0
    fsp = 0.0
    if idp == jj:
        dpabove = pp - scv.tablenv[idt, idp + 1, 1]
        dpbelow = scv.tablenv[idt, idp + 2, 1] - pp
        if dpabove < TOLSP:
            if idp > 1:
                lsmp = True
                ismp = -1
                fsp = (dpabove + TOLSP) / (2.0 * TOLSP)
        elif dpbelow < TOLSP:
            if idp < nptsx - 3:
                lsmp = True
                ismp = 1
                fsp = 0.5 * dpbelow / TOLSP

    # Radiation pressure (Fortran lines 157–160).
    y = 1.0 - x - z  # noqa: F841  (unused in the Fortran too)
    prad = betm1 * p
    pgas = beta * p  # noqa: F841  (unused in the Fortran too)

    # Columns 2-6 of TABLENV: log rho, Q_rhoT, Q_rhoP, cP, dU/dT, on the
    # stencil and, near its edges, on the shifted ones (Fortran lines
    # 162–307).
    tempt = _stencil_spline(0, 0, pp, tl)
    tempt1t = np.zeros(6)
    tempt2p = np.zeros(6)
    if lsmt:
        # Interpolate at the stencil shifted in T.
        tempt1 = _stencil_spline(ismt, 0, pp, tl)
        if ismt == -1:
            tempt1t[1:] = tempt1[1:] + fst * (tempt[1:] - tempt1[1:])
        else:
            tempt1t[1:] = tempt[1:] + fst * (tempt1[1:] - tempt[1:])
    if lsmp:
        # Interpolate at the stencil shifted in P.
        tempt2 = _stencil_spline(0, ismp, pp, tl)
        if ismp == -1:
            tempt2p[1:] = tempt2[1:] + fsp * (tempt[1:] - tempt2[1:])
        else:
            tempt2p[1:] = tempt[1:] + fsp * (tempt2[1:] - tempt[1:])
    if lsmp and lsmt:
        # Interpolate at the stencil shifted in both.
        tempt3 = _stencil_spline(ismt, ismp, pp, tl)

    # Blend the shifted stencils' results (Fortran lines 308–358).
    if lsmt:
        if lsmp:
            # Blend in T at both pressures, then in P.
            for j in range(1, 6):
                if ismt == -1:
                    chgt1 = tempt1[j] + fst * (tempt[j] - tempt1[j])
                    chgt2 = tempt3[j] + fst * (tempt2[j] - tempt3[j])
                else:
                    chgt1 = tempt[j] + fst * (tempt1[j] - tempt[j])
                    chgt2 = tempt2[j] + fst * (tempt3[j] - tempt2[j])
                if ismp == -1:
                    tempt[j] = chgt2 + fsp * (chgt1 - chgt2)
                else:
                    tempt[j] = chgt1 + fsp * (chgt2 - chgt1)
        else:
            tempt[1:] = tempt1t[1:]
    elif lsmp:
        tempt[1:] = tempt2p[1:]

    # Density (Fortran lines 364–365).
    dl = tempt[1]
    d = math.exp(c.cln * dl)
    # Q_rhoP: radiation adds pressure but no density, so divide by beta;
    # then Q_rhoT, c_P and nabla_ad with radiation (Fortran lines
    # 369–394).
    qdp0 = tempt[3]
    qdp = qdp0 / beta
    # Q_rhoT = -chi_T Q_rhoP, with chi_T (qpt) corrected for radiation.
    qdt0 = tempt[2]
    qpt0 = -qdt0 / qdp0
    qpt = qpt0 * beta + 4.0 * betm1
    qdt = -qpt * qdp
    qcp0 = tempt[4]  # noqa: F841  (unused in the Fortran too)
    # dU/dT from the table, corrected for radiation.
    qut = tempt[5]
    ur = 3.0 * prad / d
    qut = qut + 4.0 * ur / t
    # cP corrected for radiation pressure, and the adiabatic gradient.
    qcp = qut - p * qdt * qpt / d / t
    dela = -p * qdt / d / t / qcp

    # Ionization: particle fractions from the pure-H (TABLEX) and pure-He
    # (TABLEY) tables, by 4-point Lagrange interpolation on the same stencil
    # (Fortran lines 403–445).
    # Question (see the page): Lagrange here, splines above.
    qr = np.zeros(5)
    ft = np.zeros(5)
    ftd = np.zeros(5)
    fp = np.zeros(5)
    fpd = np.zeros(5)
    temp = np.zeros((5, 3))
    for k in range(1, 5):
        qr[k] = scv.tlogx[k + idt - 1]
    interp(qr, ft, ftd, tl)
    for k in range(1, 5):
        # Question (see the page): TABLENV's pressures for TABLEX, TABLEY.
        qr[k] = scv.tablenv[idt, idp + k - 1, 1]
    interp(qr, fp, fpd, pp)

    def lagrange(col):
        """Columns col of TABLEX and TABLEY at (tl, pp)."""
        for i in range(1, 5):
            ii = idt + i - 1
            temp[i, 1] = sum(fp[k] * scv.tablex[ii, idp + k - 1, col]
                             for k in range(1, 5))
            temp[i, 2] = sum(fp[k] * scv.tabley[ii, idp + k - 1, col]
                             for k in range(1, 5))
        return (sum(ft[k] * temp[k, 1] for k in range(1, 5)),
                sum(ft[k] * temp[k, 2] for k in range(1, 5)))

    # Column 2: fractions of all particles that are H2, and neutral He.
    xtf_h2, xtf_he = lagrange(2)
    # Column 3: fractions that are neutral H atoms, and He+.
    xtf_h1, xtf_hep = lagrange(3)

    # Particle and charge conservation give the rest (Fortran lines
    # 455–458).
    xtf_h_e = 0.5 * (1.0 - xtf_h2 - xtf_h1)
    xtf_hp = xtf_h_e
    xtf_he_e = (1.0 / 3.0) * (2.0 - 2.0 * xtf_he - xtf_hep)
    xtf_hepp = 1.0 - xtf_he - xtf_hep - xtf_he_e

    # Fractions of H and He nuclei in each stage (Fortran lines 463–470).
    # Suspected bug (see the page): H2 counted once in the denominator.
    xhp = xtf_hp / (xtf_h2 + xtf_h1 + xtf_hp)
    xhep = xtf_hep / (xtf_he + xtf_hep + xtf_hepp)
    xhepp = xtf_hepp / (xtf_he + xtf_hep + xtf_hepp)
    fxion[1] = xhp
    fxion[2] = xhep
    fxion[3] = xhepp
    return dl, d, qdt, qdp, qcp, dela, lcalc


# The kernel's work arrays (rows of ew: tempt and its shifted variants 0-5, the Lagrange weights 6-10, the particle
# fractions 11, their rows 12-16, and _stencil_spline_nb's 17-24); each element is read only after this call set it.
_ew = np.zeros((26, 6))


@accel.njit(_nrt=False)
def _stencil_spline_nb(ismt: int, ismp: int, pp: float, tl: float, idt: int, idp: int, tablenv: np.ndarray,
                       tlogx: np.ndarray, tempt: np.ndarray, ew: np.ndarray) -> int:
    """_stencil_spline into tempt[1..5], its work arrays in rows 17-25 of ew (each element read only after it is
    set); returns 1 if ksplint would stop, else 0. idt, idp are scveos_mod's stencil, tablenv and tlogx its table."""
    qr = ew[17, :5]
    ytab = ew[18, :5]
    y2 = ew[19, :5]
    temp = ew[20:25, :]
    u = ew[25, :5]
    for i in range(1, 5):
        ii = idt + i - 1 + ismt
        for k in range(1, 5):
            qr[k] = tablenv[idt, idp + k - 1 + ismp, 1]
        for j in range(1, 6):
            for k in range(1, 5):
                ytab[k] = tablenv[ii, idp + k - 1 + ismp, j + 1]
            _kspline_nb(qr, ytab, y2, u)
            v, stop = _ksplint_nb(qr, ytab, y2, pp)
            if stop:
                return 1
            temp[i, j] = v
    for k in range(1, 5):
        qr[k] = tlogx[k + idt - 1 + ismt]
    for j in range(1, 6):
        for k in range(1, 5):
            ytab[k] = temp[k, j]
        _kspline_nb(qr, ytab, y2, u)
        v, stop = _ksplint_nb(qr, ytab, y2, tl)
        if stop:
            return 1
        tempt[j] = v
    return 0


@accel.njit(_nrt=False)
def _eqscve_nb(tl: float, t: float, p: float, dl: float, d: float, x: float, z: float, beta: float, fxion: np.ndarray,
               qdt: float, qdp: float, qcp: float, dela: float, lcalc: bool, cln: float, xenv: float, zenv: float,
               tlogx: np.ndarray, nptsx_: np.ndarray, tablenv: np.ndarray, tablex: np.ndarray, tabley: np.ndarray,
               tablez: np.ndarray, smix: np.ndarray, idtscv: int, idp: int, qr_g: np.ndarray, ft_g: np.ndarray,
               ftd_g: np.ndarray, fp_g: np.ndarray, fpd_g: np.ndarray, temp_g: np.ndarray, ew: np.ndarray) -> tuple:
    """The Numba kernel of eqscve: the plain code's operations, with comp_mod's and scveos_mod's variables and
    eqscvg's SAVE'd work arrays (the _g arrays) passed in.

    Parameters
    ----------
    tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc
        As for eqscve.
    cln : float
        constants_mod.cln.
    xenv, zenv : float
        comp_mod's envelope composition.
    tlogx, nptsx_, tablenv, tablex, tabley, tablez, smix : np.ndarray
        scveos_mod's tables.
    idtscv, idp : int
        scveos_mod's stencil (returned updated).
    qr_g, ft_g, ftd_g, fp_g, fpd_g, temp_g : np.ndarray
        eqscvg's SAVE'd work arrays.
    ew : np.ndarray, shape: `(26, 6)`, dtype: ``float64``
        This file's work arrays (_ew).

    Returns
    -------
    tuple
        (dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, stop): stop is 1 where ksplint would stop (nothing else
        then changed).

    """

    # Other compositions go to eqscvg (Fortran lines 45–50).
    if abs(x - xenv) > 1.0e-5 or abs(z - zenv) > 1.0e-5:
        dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp = _eqscvg_nb(
            tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc, cln, tlogx, nptsx_, tablenv, tablex,
            tabley, tablez, smix, idtscv, idp, qr_g, ft_g, ftd_g, fp_g, fpd_g, temp_g)
        return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 0
    # The gas pressure is the tabulated quantity; is the point within the table? (Fortran lines 52–58.)
    betm1 = 1.0 - beta
    pp = math.log10(beta * p)
    if tl < tlogx[1] or tl > tlogx[NTS] or pp < 4.0:
        lcalc = False
        return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 0
    # Nearest 4 points in temperature, searching from the last stencil (Fortran lines 60–82).
    ii = 0
    if tl < tlogx[idtscv + 1]:
        found = False
        for i in range(idtscv, 0, -1):
            if tl > tlogx[i]:
                ii = i - 1
                found = True
                break
        if not found:
            ii = 1
    else:
        found = False
        for i in range(idtscv + 2, NTS + 1):
            if tl < tlogx[i]:
                ii = i - 2
                found = True
                break
        if not found:
            ii = NTS - 3
    idtscv = max(1, ii)
    idtscv = min(NTS - 3, idtscv)
    idt = idtscv
    # Smoothing in T near the edges of the middle interval (Fortran lines 83–100).
    lsmt = False
    ismt = 0
    fst = 0.0
    if idt == ii:
        dtabove = tl - tlogx[idt + 1]
        dtbelow = tlogx[idt + 2] - tl
        if dtabove < TOLST:
            if idt > 1:
                lsmt = True
                ismt = -1
                fst = (dtabove + TOLST) / (2.0 * TOLST)
        elif dtbelow < TOLST:
            if idt < NTS - 3:
                lsmt = True
                ismt = 1
                fst = 0.5 * dtbelow / TOLST
    # Nearest 4 points in pressure, searched in the row idt (Fortran lines 102–130).
    nptsx = nptsx_[idt]
    jjj = min(nptsx - 3, idp)
    jj = 0
    if pp < tablenv[idt, jjj + 1, 1]:
        found = False
        for j in range(jjj, 0, -1):
            if pp > tablenv[idt, j, 1]:
                jj = j - 1
                found = True
                break
        if not found:
            jj = 1
        idp = max(1, jj)
        idp = min(nptsx - 3, idp)
    else:
        found = False
        for j in range(jjj + 2, nptsx + 1):
            if pp < tablenv[idt, j, 1]:
                jj = j - 2
                found = True
                break
        if not found:
            lcalc = False
            return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 0
        idp = min(nptsx - 3, jj)
    # Smoothing in P near the edges of the middle interval (Fortran lines 131–148).
    lcalc = True
    lsmp = False
    ismp = 0
    fsp = 0.0
    if idp == jj:
        dpabove = pp - tablenv[idt, idp + 1, 1]
        dpbelow = tablenv[idt, idp + 2, 1] - pp
        if dpabove < TOLSP:
            if idp > 1:
                lsmp = True
                ismp = -1
                fsp = (dpabove + TOLSP) / (2.0 * TOLSP)
        elif dpbelow < TOLSP:
            if idp < nptsx - 3:
                lsmp = True
                ismp = 1
                fsp = 0.5 * dpbelow / TOLSP
    # Radiation pressure (Fortran lines 157–160).
    prad = betm1 * p
    # Columns 2-6 of TABLENV on the stencil and, near its edges, on the shifted ones (Fortran lines 162–307).
    tempt = ew[0]
    tempt[:] = 0.0
    if _stencil_spline_nb(0, 0, pp, tl, idt, idp, tablenv, tlogx, tempt, ew):
        return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 1
    tempt1 = ew[1]
    tempt2 = ew[2]
    tempt3 = ew[3]
    tempt1t = ew[4]
    tempt2p = ew[5]
    if lsmt:
        if _stencil_spline_nb(ismt, 0, pp, tl, idt, idp, tablenv, tlogx, tempt1, ew):
            return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 1
        for j in range(1, 6):
            if ismt == -1:
                tempt1t[j] = tempt1[j] + fst * (tempt[j] - tempt1[j])
            else:
                tempt1t[j] = tempt[j] + fst * (tempt1[j] - tempt[j])
    if lsmp:
        if _stencil_spline_nb(0, ismp, pp, tl, idt, idp, tablenv, tlogx, tempt2, ew):
            return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 1
        for j in range(1, 6):
            if ismp == -1:
                tempt2p[j] = tempt2[j] + fsp * (tempt[j] - tempt2[j])
            else:
                tempt2p[j] = tempt[j] + fsp * (tempt2[j] - tempt[j])
    if lsmp and lsmt:
        if _stencil_spline_nb(ismt, ismp, pp, tl, idt, idp, tablenv, tlogx, tempt3, ew):
            return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 1
    # Blend the shifted stencils' results (Fortran lines 308–358).
    if lsmt:
        if lsmp:
            for j in range(1, 6):
                if ismt == -1:
                    chgt1 = tempt1[j] + fst * (tempt[j] - tempt1[j])
                    chgt2 = tempt3[j] + fst * (tempt2[j] - tempt3[j])
                else:
                    chgt1 = tempt[j] + fst * (tempt1[j] - tempt[j])
                    chgt2 = tempt2[j] + fst * (tempt3[j] - tempt2[j])
                if ismp == -1:
                    tempt[j] = chgt2 + fsp * (chgt1 - chgt2)
                else:
                    tempt[j] = chgt1 + fsp * (chgt2 - chgt1)
        else:
            for j in range(1, 6):
                tempt[j] = tempt1t[j]
    elif lsmp:
        for j in range(1, 6):
            tempt[j] = tempt2p[j]
    # Density, then Q_rhoP, Q_rhoT, c_P, and nabla_ad with radiation (Fortran lines 364–394).
    dl = tempt[1]
    d = math.exp(cln * dl)
    qdp0 = tempt[3]
    qdp = qdp0 / beta
    qdt0 = tempt[2]
    qpt0 = -qdt0 / qdp0
    qpt = qpt0 * beta + 4.0 * betm1
    qdt = -qpt * qdp
    qut = tempt[5]
    ur = 3.0 * prad / d
    qut = qut + 4.0 * ur / t
    qcp = qut - p * qdt * qpt / d / t
    dela = -p * qdt / d / t / qcp
    # Ionization: particle fractions from the pure-H and pure-He tables, by 4-point Lagrange interpolation
    # (Fortran lines 403–458).
    qr = ew[6, :5]
    ft = ew[7, :5]
    ftd = ew[8, :5]
    fp = ew[9, :5]
    fpd = ew[10, :5]
    for k in range(1, 5):
        qr[k] = tlogx[k + idt - 1]
    _interp_nb(qr, ft, ftd, tl)
    for k in range(1, 5):
        qr[k] = tablenv[idt, idp + k - 1, 1]
    _interp_nb(qr, fp, fpd, pp)
    xtf = ew[11, :5]                               # xtf_h2, xtf_he, xtf_h1, xtf_hep (columns 2 and 3)
    temp = ew[12:17, :3]
    for m in range(2):
        col = 2 + m
        for i in range(1, 5):
            ii = idt + i - 1
            acc = 0.0
            for k in range(1, 5):
                acc = acc + fp[k] * tablex[ii, idp + k - 1, col]
            temp[i, 1] = acc
            acc = 0.0
            for k in range(1, 5):
                acc = acc + fp[k] * tabley[ii, idp + k - 1, col]
            temp[i, 2] = acc
        acc = 0.0
        for k in range(1, 5):
            acc = acc + ft[k] * temp[k, 1]
        xtf[2 * m + 1] = acc
        acc = 0.0
        for k in range(1, 5):
            acc = acc + ft[k] * temp[k, 2]
        xtf[2 * m + 2] = acc
    xtf_h2, xtf_he, xtf_h1, xtf_hep = xtf[1], xtf[2], xtf[3], xtf[4]
    xtf_h_e = 0.5 * (1.0 - xtf_h2 - xtf_h1)
    xtf_hp = xtf_h_e
    xtf_he_e = (1.0 / 3.0) * (2.0 - 2.0 * xtf_he - xtf_hep)
    xtf_hepp = 1.0 - xtf_he - xtf_hep - xtf_he_e
    # Fractions of H and He nuclei in each stage (Fortran lines 463–470).
    xhp = xtf_hp / (xtf_h2 + xtf_h1 + xtf_hp)
    xhep = xtf_hep / (xtf_he + xtf_hep + xtf_hepp)
    xhepp = xtf_hepp / (xtf_he + xtf_hep + xtf_hepp)
    fxion[1] = xhp
    fxion[2] = xhep
    fxion[3] = xhepp
    return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp, 0
