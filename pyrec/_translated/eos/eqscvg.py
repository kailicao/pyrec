"""Python version of eqscvg.f (YREC 7be4133 with its pull requests' fixes): the SCV equation of state for a general
composition, from the pure-H, pure-He, and metal tables.

Functions
---------
eqscvg : The SCV equation of state for any X, Z (the routine; its Numba kernel when accel.USE_NUMBA).

`_rows` and `_in_t` are the Lagrange interpolations the Fortran writes out for each quantity (in log Pgas at the
stencil's 4 temperatures, then in log T); `_rows_nb` and `_in_t_nb` are the kernel's copies, on work arrays. The
routine's kernel is `_eqscvg_nb`, which eqscve's kernel calls directly.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

Module variables
----------------
qr, ft, ftd, fp, fpd, temp : SAVE'd locals: the abscissae, the Lagrange weights and their derivatives, and the
    values at the stencil's rows.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import scveos_mod
from pyrec._translated.utilities.interp import _interp_nb, interp

NTS = 63                  # temperatures in the SCV tables

# Locals kept between calls (SAVE).
qr = np.zeros(5)
ft = np.zeros(5)
ftd = np.zeros(5)
fp = np.zeros(5)
fpd = np.zeros(5)
temp = np.zeros((5, 4))


def _rows(table: np.ndarray, col: int, ncol: int = 3) -> np.ndarray:
    """The block the Fortran writes out for each quantity: Lagrange interpolation in log Pgas (weights fp) of column
    col of a table, at the 4 temperatures of the stencil.

    Parameters
    ----------
    table : np.ndarray, dtype: ``float64``
        A scveos_mod table, (T, P, column), or (T, P) for SMIX.
    col : int
        The column.
    ncol : int, optional
        2 for a table with no column index (SMIX), else 3.

    Returns
    -------
    np.ndarray, shape: `(5,)`, dtype: ``float64``
        The values at rows 1-4 (index 0 is 0).

    """

    scv = scveos_mod
    out = np.zeros(5)
    for i in range(1, 5):
        ii = scv.idtscv + i - 1
        idp = scv.idp
        if ncol == 2:
            out[i] = sum(fp[k] * table[ii, idp + k - 1] for k in range(1, 5))
        else:
            out[i] = sum(fp[k] * table[ii, idp + k - 1, col]
                         for k in range(1, 5))
    return out


def _in_t(vals: np.ndarray, w: np.ndarray = None) -> float:
    """Interpolate in temperature: the sum of the weights ft (or w) times the values at the 4 temperatures
    (vals[1..4])."""

    w = ft if w is None else w
    return w[1] * vals[1] + w[2] * vals[2] + w[3] * vals[3] + w[4] * vals[4]


def eqscvg(tl: float, t: float, p: float, dl: float, d: float, x: float, z: float, beta: float, fxion: np.ndarray,
           qdt: float, qdp: float, qcp: float, dela: float, lcalc: bool) -> tuple[float, float, float, float, float,
           float, bool]:
    """The SCV equation of state for any X, Z: density by additive volumes of the H, He, and metal tables,
    derivatives as volume-weighted means, c_P from the tabulated entropies, then radiation and the H and He
    ionization fractions (equations on the page). Called by eqscve.

    Translates: eqscvg.f#EQSCVG (7be4133 with its pull requests' fixes)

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
        As eqscve's; outside the table, lcalc is False and the others are returned as passed in.

    """

    c = constants_mod
    scv = scveos_mod
    if accel.USE_NUMBA:
        dl, d, qdt, qdp, qcp, dela, lcalc, scv.idtscv, scv.idp = _eqscvg_nb(
            tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc, c.cln, scv.tlogx, scv.nptsx,
            scv.tablenv, scv.tablex, scv.tabley, scv.tablez, scv.smix, scv.idtscv, scv.idp, qr, ft, ftd, fp, fpd,
            temp)
        return dl, d, qdt, qdp, qcp, dela, lcalc

    # The gas pressure is the tabulated quantity (Fortran lines 41–47).
    betm1 = 1.0 - beta
    pp = math.log10(beta * p)
    # Is the point within the table?
    if tl < scv.tlogx[1] or tl > scv.tlogx[NTS] or pp < 4.0:
        lcalc = False
        return dl, d, qdt, qdp, qcp, dela, lcalc

    # Nearest 4 points in temperature, searching from the last stencil
    # (left by this routine or eqscve; Fortran lines 49–73).
    # Question (see the page): no smoothing when the stencil changes.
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

    # Nearest 4 points in pressure, searched in the row idt (the lowest
    # temperature of the stencil, with the smallest range in P; Fortran
    # lines 75–104).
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

    # Lagrange weights in log T and log Pgas (Fortran lines 105–112).
    for k in range(1, 5):
        qr[k] = scv.tlogx[k + idt - 1]
    interp(qr, ft, ftd, tl)
    for k in range(1, 5):
        # Question (see the page): row idt's pressures for all 4 rows.
        qr[k] = scv.tablenv[idt, idp + k - 1, 1]
    interp(qr, fp, fpd, pp)

    # Radiation pressure (Fortran lines 113–116).
    y = 1.0 - x - z
    prad = betm1 * p
    pgas = beta * p

    # Densities for X=1, Y=1, Z=1 (column 4; log10 in the tables; Fortran
    # lines 119–140).
    denxl = _in_t(_rows(scv.tablex, 4))
    denx = math.exp(c.cln * denxl)
    denyl = _in_t(_rows(scv.tabley, 4))
    deny = math.exp(c.cln * denyl)
    denzl = _in_t(_rows(scv.tablez, 4))
    denz = math.exp(c.cln * denzl)

    # Density by additive volumes, and the volume weights (Fortran lines
    # 142–146).
    d = 1.0 / (x / denx + y / deny + z / denz)
    dl = math.log10(d)
    ddx = x * d / denx
    ddy = y * d / deny
    ddz = z * d / denz

    # d ln rho / d ln P (gas): columns 8, 8 and 13 (Fortran lines
    # 151–171).
    qdpx = _in_t(_rows(scv.tablex, 8))
    qdpy = _in_t(_rows(scv.tabley, 8))
    qdpz = _in_t(_rows(scv.tablez, 13))
    qdp0 = qdpx * ddx + qdpy * ddy + qdpz * ddz
    qdp = qdp0 / beta

    # d ln rho / d ln T (gas): columns 7, 7 and 10; then radiation
    # (Fortran lines 177–199).
    qdtx = _in_t(_rows(scv.tablex, 7))
    qdty = _in_t(_rows(scv.tabley, 7))
    qdtz = _in_t(_rows(scv.tablez, 10))
    qdt0 = qdtx * ddx + qdty * ddy + qdtz * ddz
    qpt0 = -qdt0 / qdp0
    qpt = qpt0 * beta + 4.0 * betm1
    qdt = -qpt * qdp

    # Entropies (column 5, log10) and the entropy of mixing (Fortran lines
    # 210–234).
    # Question (see the page): SMIX is the envelope's.
    temp[:, 1] = _rows(scv.tablex, 5)
    temp[:, 2] = _rows(scv.tabley, 5)
    temp[:, 3] = _rows(scv.smix, None, ncol=2)
    sxl = _in_t(temp[:, 1])
    sx = math.exp(c.cln * sxl)
    syl = _in_t(temp[:, 2])
    sy = math.exp(c.cln * syl)
    sm = _in_t(temp[:, 3])
    # Suspected bug (see the page): log10 of SMIX fails if it is <= 0.
    qsmt = (ftd[1] * math.log10(temp[1, 3]) + ftd[2] * math.log10(temp[2, 3])
            + ftd[3] * math.log10(temp[3, 3])
            + ftd[4] * math.log10(temp[4, 3]))
    s0 = x * sx + y * sy + sm  # noqa: F841  (unused in the Fortran too)

    # d ln S / d ln T for X and Y (column 9), dU/dT for Z (column 7,
    # log10; Fortran lines 237–258).
    qstx = _in_t(_rows(scv.tablex, 9))
    qsty = _in_t(_rows(scv.tabley, 9))
    qutzl = _in_t(_rows(scv.tablez, 7))
    qutz = math.exp(c.cln * qutzl)
    qst0 = x * sx * qstx + y * sy * qsty + sm * qsmt
    qcp0 = qst0 + z * (qutz + pgas * (qdtz * qdtz) / qdpz / denz / t)

    # dU/dT for the gas, then corrected for radiation (Fortran lines
    # 260–263).
    qut = qcp0 - pgas * (qdt0 * qdt0) / qdp0 / d / t
    ur = 3.0 * prad / d
    qut = qut + 4.0 * ur / t
    # c_P with radiation pressure, and the adiabatic gradient (Fortran
    # lines 265–267).
    qcp = qut + p * (qdt * qdt) / qdp / d / t
    dela = -p * qdt / d / t / qcp

    # Fractions of all particles (electrons included): neutral H2 and
    # neutral He (column 2), neutral H atoms and He+ (column 3; Fortran
    # lines 275–309).
    xtf_h2 = _in_t(_rows(scv.tablex, 2))
    xtf_he = _in_t(_rows(scv.tabley, 2))
    xtf_h1 = _in_t(_rows(scv.tablex, 3))
    xtf_hep = _in_t(_rows(scv.tabley, 3))

    # The rest from conservation of particles and of charge (Fortran lines
    # 318–321).
    xtf_h_e = 0.5 * (1.0 - xtf_h2 - xtf_h1)
    xtf_hp = xtf_h_e
    xtf_he_e = (1.0 / 3.0) * (2.0 - 2.0 * xtf_he - xtf_hep)
    xtf_hepp = 1.0 - xtf_he - xtf_hep - xtf_he_e

    # Fractions of H nuclei singly ionized, of He nuclei singly and doubly
    # (Fortran lines 326–336), with the two hydrogen nuclei of each H2 molecule counted (YREC's fix of eqscvg.f
    # bug 1: H2 was counted once).
    xhp = xtf_hp / (2.0 * xtf_h2 + xtf_h1 + xtf_hp)
    xhep = xtf_hep / (xtf_he + xtf_hep + xtf_hepp)
    xhepp = xtf_hepp / (xtf_he + xtf_hep + xtf_hepp)
    fxion[1] = xhp
    fxion[2] = xhep
    fxion[3] = xhepp
    return dl, d, qdt, qdp, qcp, dela, lcalc


@accel.njit(_nrt=False)
def _in_t_nb(table: np.ndarray, col: int, idt: int, idp: int, fp: np.ndarray, ft: np.ndarray) -> float:
    """_in_t(_rows(table, col)): Lagrange in log Pgas at the 4 rows, then in log T, summed in the plain code's
    order (each row's sum from 0, as Python's sum); no array allocated."""
    r1 = 0.0
    r2 = 0.0
    r3 = 0.0
    r4 = 0.0
    for k in range(1, 5):
        r1 = r1 + fp[k] * table[idt, idp + k - 1, col]
    for k in range(1, 5):
        r2 = r2 + fp[k] * table[idt + 1, idp + k - 1, col]
    for k in range(1, 5):
        r3 = r3 + fp[k] * table[idt + 2, idp + k - 1, col]
    for k in range(1, 5):
        r4 = r4 + fp[k] * table[idt + 3, idp + k - 1, col]
    return ft[1] * r1 + ft[2] * r2 + ft[3] * r3 + ft[4] * r4


@accel.njit(_nrt=False)
def _rows_nb(table: np.ndarray, col: int, idt: int, idp: int, fp: np.ndarray, out: np.ndarray) -> None:
    """_rows(table, col) into out[1..4]."""
    for i in range(1, 5):
        ii = idt + i - 1
        acc = 0.0
        for k in range(1, 5):
            acc = acc + fp[k] * table[ii, idp + k - 1, col]
        out[i] = acc


@accel.njit(_nrt=False)
def _eqscvg_nb(tl: float, t: float, p: float, dl: float, d: float, x: float, z: float, beta: float, fxion: np.ndarray,
               qdt: float, qdp: float, qcp: float, dela: float, lcalc: bool, cln: float, tlogx: np.ndarray,
               nptsx_: np.ndarray, tablenv: np.ndarray, tablex: np.ndarray, tabley: np.ndarray, tablez: np.ndarray,
               smix: np.ndarray, idtscv: int, idp: int, qr: np.ndarray, ft: np.ndarray, ftd: np.ndarray, fp: np.ndarray,
               fpd: np.ndarray, temp: np.ndarray) -> tuple:
    """The Numba kernel of eqscvg: the plain code's operations, with scveos_mod's variables and the SAVE'd work
    arrays passed in.

    Parameters
    ----------
    tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, lcalc
        As for eqscvg.
    cln : float
        constants_mod.cln.
    tlogx, nptsx_, tablenv, tablex, tabley, tablez, smix : np.ndarray
        scveos_mod's tables.
    idtscv, idp : int
        scveos_mod's stencil.
    qr, ft, ftd, fp, fpd, temp : np.ndarray
        This file's SAVE'd work arrays, changed in place.

    Returns
    -------
    tuple
        (dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp), the last two for scveos_mod.

    """

    # The gas pressure is the tabulated quantity; is the point within the table? (Fortran lines 41–47.)
    betm1 = 1.0 - beta
    pp = math.log10(beta * p)
    if tl < tlogx[1] or tl > tlogx[NTS] or pp < 4.0:
        lcalc = False
        return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp
    # Nearest 4 points in temperature, searching from the last stencil (Fortran lines 49–73).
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
    # Nearest 4 points in pressure, searched in the row idt (Fortran lines 75–104).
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
            return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp
        idp = min(nptsx - 3, jj)
    lcalc = True
    # Lagrange weights in log T and log Pgas (Fortran lines 105–112).
    for k in range(1, 5):
        qr[k] = tlogx[k + idt - 1]
    _interp_nb(qr, ft, ftd, tl)
    for k in range(1, 5):
        qr[k] = tablenv[idt, idp + k - 1, 1]
    _interp_nb(qr, fp, fpd, pp)
    # Radiation pressure (Fortran lines 113–116).
    y = 1.0 - x - z
    prad = betm1 * p
    pgas = beta * p
    # Densities for X=1, Y=1, Z=1 (column 4), and by additive volumes (Fortran lines 119–146).
    denxl = _in_t_nb(tablex, 4, idt, idp, fp, ft)
    denx = math.exp(cln * denxl)
    denyl = _in_t_nb(tabley, 4, idt, idp, fp, ft)
    deny = math.exp(cln * denyl)
    denzl = _in_t_nb(tablez, 4, idt, idp, fp, ft)
    denz = math.exp(cln * denzl)
    d = 1.0 / (x / denx + y / deny + z / denz)
    dl = math.log10(d)
    ddx = x * d / denx
    ddy = y * d / deny
    ddz = z * d / denz
    # d ln rho/d ln P (gas): columns 8, 8, and 13 (Fortran lines 151–171).
    qdpx = _in_t_nb(tablex, 8, idt, idp, fp, ft)
    qdpy = _in_t_nb(tabley, 8, idt, idp, fp, ft)
    qdpz = _in_t_nb(tablez, 13, idt, idp, fp, ft)
    qdp0 = qdpx * ddx + qdpy * ddy + qdpz * ddz
    qdp = qdp0 / beta
    # d ln rho/d ln T (gas): columns 7, 7, and 10; then radiation (Fortran lines 177–199).
    qdtx = _in_t_nb(tablex, 7, idt, idp, fp, ft)
    qdty = _in_t_nb(tabley, 7, idt, idp, fp, ft)
    qdtz = _in_t_nb(tablez, 10, idt, idp, fp, ft)
    qdt0 = qdtx * ddx + qdty * ddy + qdtz * ddz
    qpt0 = -qdt0 / qdp0
    qpt = qpt0 * beta + 4.0 * betm1
    qdt = -qpt * qdp
    # Entropies (column 5, log10) and the entropy of mixing (Fortran lines 210–234).
    temp[0, 1] = 0.0                               # as _rows' out[0]
    temp[0, 2] = 0.0
    _rows_nb(tablex, 5, idt, idp, fp, temp[:, 1])
    _rows_nb(tabley, 5, idt, idp, fp, temp[:, 2])
    for i in range(1, 5):
        ii = idt + i - 1
        acc = 0.0
        for k in range(1, 5):
            acc = acc + fp[k] * smix[ii, idp + k - 1]
        temp[i, 3] = acc
    temp[0, 3] = 0.0
    sxl = ft[1] * temp[1, 1] + ft[2] * temp[2, 1] + ft[3] * temp[3, 1] + ft[4] * temp[4, 1]
    sx = math.exp(cln * sxl)
    syl = ft[1] * temp[1, 2] + ft[2] * temp[2, 2] + ft[3] * temp[3, 2] + ft[4] * temp[4, 2]
    sy = math.exp(cln * syl)
    sm = ft[1] * temp[1, 3] + ft[2] * temp[2, 3] + ft[3] * temp[3, 3] + ft[4] * temp[4, 3]
    qsmt = (ftd[1] * math.log10(temp[1, 3]) + ftd[2] * math.log10(temp[2, 3])
            + ftd[3] * math.log10(temp[3, 3])
            + ftd[4] * math.log10(temp[4, 3]))
    # d ln S/d ln T for X and Y (column 9), dU/dT for Z (column 7; Fortran lines 237–258).
    qstx = _in_t_nb(tablex, 9, idt, idp, fp, ft)
    qsty = _in_t_nb(tabley, 9, idt, idp, fp, ft)
    qutzl = _in_t_nb(tablez, 7, idt, idp, fp, ft)
    qutz = math.exp(cln * qutzl)
    qst0 = x * sx * qstx + y * sy * qsty + sm * qsmt
    qcp0 = qst0 + z * (qutz + pgas * (qdtz * qdtz) / qdpz / denz / t)
    # dU/dT for the gas, corrected for radiation; c_P and the adiabatic gradient (Fortran lines 260–267).
    qut = qcp0 - pgas * (qdt0 * qdt0) / qdp0 / d / t
    ur = 3.0 * prad / d
    qut = qut + 4.0 * ur / t
    qcp = qut + p * (qdt * qdt) / qdp / d / t
    dela = -p * qdt / d / t / qcp
    # Fractions of all particles: H2 and neutral He (column 2), H atoms and He+ (column 3), the rest from
    # conservation (Fortran lines 275–321).
    xtf_h2 = _in_t_nb(tablex, 2, idt, idp, fp, ft)
    xtf_he = _in_t_nb(tabley, 2, idt, idp, fp, ft)
    xtf_h1 = _in_t_nb(tablex, 3, idt, idp, fp, ft)
    xtf_hep = _in_t_nb(tabley, 3, idt, idp, fp, ft)
    xtf_h_e = 0.5 * (1.0 - xtf_h2 - xtf_h1)
    xtf_hp = xtf_h_e
    xtf_he_e = (1.0 / 3.0) * (2.0 - 2.0 * xtf_he - xtf_hep)
    xtf_hepp = 1.0 - xtf_he - xtf_hep - xtf_he_e
    # Fractions of H and He nuclei in each stage (Fortran lines 326–336; YREC's fix of eqscvg.f bug 1, as above).
    xhp = xtf_hp / (2.0 * xtf_h2 + xtf_h1 + xtf_hp)
    xhep = xtf_hep / (xtf_he + xtf_hep + xtf_hepp)
    xhepp = xtf_hepp / (xtf_he + xtf_hep + xtf_hepp)
    fxion[1] = xhp
    fxion[2] = xhep
    fxion[3] = xhepp
    return dl, d, qdt, qdp, qcp, dela, lcalc, idtscv, idp
