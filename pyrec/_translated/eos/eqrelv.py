"""Python version of eqrelv.f (YREC 7be4133): the equation of state for fully ionized gas with partially degenerate,
possibly relativistic electrons.

Functions
---------
eqrelv_tcolumns : The three columns in log T of the Fermi table and the Newton interpolation's coefficients.
eqrelv : The density at which ions, electrons, and radiation give the pressure, and the derivatives (the routine;
    its Numba kernel when accel.USE_NUMBA).

The utility's kernel is `_eqrelv_tcolumns_nb`; the routine's kernel is `_eqrelv_nb`, which eqstat2's kernel calls
directly; `_failure` writes its message when the iteration did not converge.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

Module variables
----------------
_wk, _fail : The kernel's work arrays and its failure flag.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import ccr_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod

JT_MAX = 18  # The highest first column in log T: the table's columns end at JT_MAX + 2 (Fortran line 102).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def eqrelv_tcolumns(tl: float) -> tuple[int, int, int, float, float, float]:
    """The three columns in log T of the Fermi table, from jt1, and the Newton interpolation's coefficients
    (Fortran lines 101–107; TL8 = TL, line 91).

    The table's columns are log T = 5 + 0.2 j; jt1 is forced into the table, which extrapolates silently.

    Parameters
    ----------
    tl : float
        log10 T.

    Returns
    -------
    jt1, jt2, jt3, ttud, ttcu, ttdcu : int, int, int, float, float, float
        The columns; u = 5 (log T - log T(jt1)), u (u - 1)/2, and u - 1/2.

    """
    jt1 = int(5.0 * (tl - 5.0))
    jt1 = max(1, min(jt1, JT_MAX))
    jt2 = jt1 + 1
    jt3 = jt1 + 2
    ttud = 5.0 * (tl - (5.0 + 0.20 * float(jt1)))
    ttcu = 0.50 * ttud * (ttud - 1.0)
    ttdcu = ttud - 0.50
    return jt1, jt2, jt3, ttud, ttcu, ttdcu


_eqrelv_tcolumns_nb = accel.njit(eqrelv_tcolumns, _nrt=False)


def eqrelv(tl: float, t: float, pl: float, p: float, dl: float, d: float, beta: float, amu: float, emu: float,
           eta: float, qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float,
           qap: float, qcpt: float, qcpp: float) -> tuple[float, float, float, float, float, float, float, float, float,
           float, float, float, float]:
    """Find the density at which ions, electrons (from the Fermi table) and radiation, plus an optional
    Debye-Hueckel term, give the pressure p, then the thermodynamic derivatives the structure equations need.

    Translates: eqrelv.f#EQRELV (7be4133)

    Parameters
    ----------
    tl, t : float
        log10 T and T.
    pl, p : float
        log10 P and P.
    dl : float
        The starting guess of log10 rho.
    d : float
        Set only.
    beta : float
        P_gas/P.
    amu, emu : float
        The ions and electrons per unit mass, in units of 1/m_H.
    eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp : float
        Set only.

    Returns
    -------
    dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp : float
        The density and its log, the electron degeneracy, d ln rho/d ln T and /d ln P, c_P, nabla_ad, and their
        logarithmic derivatives. If the iteration does not converge, a message is written and the arguments come
        back as they were passed (eta possibly set).

    """

    c = constants_mod
    dval = ccr_mod.dval
    etat8 = ccr_mod.etat8
    dtable = ccr_mod.dtable
    iden = ccr_mod.iden
    ldh = nmlpar_mod.ldh
    etadh0 = nmlpar_mod.etadh0
    etadh1 = nmlpar_mod.etadh1
    if accel.USE_NUMBA:
        r = _eqrelv_nb(tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
                       qcpp, c.cgas, c.cln, c.clni, dval, etat8, dtable, iden, ldh, etadh0, etadh1, debhu_mod.cdh,
                       debhu_mod.dhnue, debhu_mod.zdh, debhu_mod.xxdh, debhu_mod.yydh, debhu_mod.zzdh, _wk, _fail)
        if _fail[0] != 0.0:
            _failure(tl, pl)
        return r
    df1 = np.zeros((5 + 1, 3 + 1))
    df2 = np.zeros((5 + 1, 3 + 1))
    ff = np.zeros((5 + 1, 3 + 1))
    ffe = np.zeros(5 + 1)

    # Fortran lines 89–97.
    pinv = 1.0 / p
    beta1 = 1.0 - beta
    tl8 = tl
    pl8 = pl
    pr = beta1 * p
    ramu = c.cgas * amu
    ramut = ramu * t
    emul = math.log10(emu)
    emul8 = emul

    # Newton interpolation in log T: three columns from jt1 (Fortran lines 101–110).
    # Question (see the page): forced into the table, extrapolating silently.
    jt1, jt2, jt3, ttud, ttcu, ttdcu = eqrelv_tcolumns(tl8)
    dml = dl + emul
    nden = 1
    id1p = -100

    # Debye-Hueckel composition terms (Fortran lines 112–119).
    if ldh:
        almix = 0.0
        for ii in range(1, 19):
            almix = almix + debhu_mod.dhnue[ii] * debhu_mod.zdh[ii]
        cmfdh0 = (2.0 * debhu_mod.xxdh + 1.5 * debhu_mod.yydh
                  + 0.5 * (debhu_mod.zzdh + almix))
        cmfdh1 = debhu_mod.xxdh + debhu_mod.yydh + 0.5 * almix

    # Newton iteration on log rho for the pressure balance (Fortran lines
    # 120–220).
    while True:  # label 10
        # The three table rows around x (Fortran lines 123–148).
        xx = dml - 1.50 * tl8
        pr6 = 20.0 * (xx - dval[1]) + 1.0
        kk = int(pr6)
        kk = min(261, max(1, kk))
        id1 = iden[kk]
        if id1 != id1p:  # else GO TO 30: same three table rows
            id1p = id1
            id2 = id1 + 1
            id3 = id1 + 2
            pr9 = 1.0 / (dval[id3] - dval[id2])
            pr8 = 1.0 / (dval[id2] - dval[id1])
            pr7 = 1.0 / (dval[id1] - dval[id3])
            cden1 = -pr7 * pr8
            cden2 = -pr8 * pr9
            cden3 = -pr9 * pr7
            for nn in range(1, 4):  # label 20
                id_ = id1 + nn - 1
                df1[1, nn] = dtable[1, id_, jt2] - dtable[1, id_, jt1]
                df2[1, nn] = dtable[1, id_, jt3] - dtable[1, id_, jt2] - df1[1, nn]
                ff[1, nn] = dtable[1, id_, jt1] + ttud * df1[1, nn] + ttcu * df2[1, nn]
            dpel2 = 2.0 * (ff[1, 1] * cden1 + ff[1, 2] * cden2 + ff[1, 3] * cden3)

        # label 30: Lagrange interpolation in x (Fortran lines 149–171).
        dx1 = xx - dval[id1]
        dx2 = xx - dval[id2]
        dx3 = xx - dval[id3]
        cl1 = dx2 * dx3 * cden1
        cl2 = dx3 * dx1 * cden2
        cl3 = dx1 * dx2 * cden3
        dcl1 = (dx2 + dx3) * cden1
        dcl2 = (dx3 + dx1) * cden2
        dcl3 = (dx1 + dx2) * cden3
        if ldh:
            # Debye-Hueckel composition factor, ramped in eta.
            eta = cl1 * etat8[id1] + cl2 * etat8[id2] + cl3 * etat8[id3]
            if eta < etadh0:
                cmfdh = cmfdh0 * math.sqrt(cmfdh0)
            elif eta > etadh1:
                cmfdh = cmfdh0 * math.sqrt(cmfdh1)
            else:
                t0 = cmfdh0 * math.sqrt(cmfdh0)
                t1 = cmfdh0 * math.sqrt(cmfdh1)
                slope = (t1 - t0) / (etadh1 - etadh0)
                cmfdh = t0 + (eta - etadh0) * slope

        # The total pressure and its derivatives in log rho (Fortran lines
        # 173–196).
        pel = cl1 * ff[1, 1] + cl2 * ff[1, 2] + cl3 * ff[1, 3]
        dpel1 = dcl1 * ff[1, 1] + dcl2 * ff[1, 2] + dcl3 * ff[1, 3]
        dl8 = dml - emul8
        d8 = math.exp(c.cln * dl8)
        pa = ramut * d8
        pe = math.exp(c.cln * pel)
        if ldh:
            pdh = debhu_mod.cdh * cmfdh * math.sqrt(d8 / t) * d8
        pt = pa + pe + pr
        if ldh:
            pt = pt + pdh
            pdhp = pdh / pt
        ptl = math.log10(pt)
        pr7 = (pa + pe * dpel1) / pt
        if ldh:
            pr7 = pr7 + 1.5 * pdhp
        pr8 = (ptl - pl8) / pr7
        pr9 = c.cln * ((pa + pe * ((dpel1 * dpel1) + dpel2 / c.cln)) / (pt * pr7) - pr7)
        if ldh:
            pr9 = pr9 + 2.25 * pdhp / pr7

        # Second-order correction 0.5*pr9*pr8**2, formed through logs
        # (Fortran lines 199–220).
        factor = abs(pr8)
        if factor < 1e-15:
            factor = 1e-15
        pr8l = math.log10(factor)
        pr9l = math.log10(abs(pr9))
        factl = math.log10(0.5) + pr9l + 2.0 * pr8l
        fact = math.exp(c.cln * factl)
        fact = math.copysign(fact, pr9)
        corr = -pr8 - fact
        if corr > 4.0:
            corr = 4.0
        if corr < -4.0:
            corr = -4.0
        if abs(corr) >= 1.0e-08:
            dml = dml + corr
            nden = nden + 1
            if nden <= 20:
                continue
            # Question (see the page): returns unconverged, with dl, d and
            # the derivatives as the caller passed them.
            iounits_mod.write(
                iounits_mod.ishort,
                f"EQRELV: Did not Converge: T,P,Pcalc,Dcalc,CORR"
                f"{tl:10.6f}{pl:10.6f}{ptl:10.6f}{dml:10.6f}{corr:20.12f}")
            return (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                    qcpt, qcpp)
        break

    dl = dl8
    d = d8

    # The other table columns: log U_e, and the derivatives (Fortran lines
    # 221–231).
    for kk in range(2, 6):  # label 60
        for nn in range(1, 4):  # label 50
            id_ = id1 + nn - 1
            df1[kk, nn] = dtable[kk, id_, jt2] - dtable[kk, id_, jt1]
            df2[kk, nn] = (dtable[kk, id_, jt3] - dtable[kk, id_, jt2]) - df1[kk, nn]
            ff[kk, nn] = dtable[kk, id_, jt1] + ttud * df1[kk, nn] + ttcu * df2[kk, nn]
        ffe[kk] = cl1 * ff[kk, 1] + cl2 * ff[kk, 2] + cl3 * ff[kk, 3]

    # Pressure derivatives (Fortran lines 233–262).
    peq = math.exp(c.cln * ffe[3])
    qped = ffe[4]
    qqpedd = (dcl1 * ff[4, 1] + dcl2 * ff[4, 2] + dcl3 * ff[4, 3]) * c.clni
    pr1 = df1[3, 1] + ttdcu * df2[3, 1]
    pr2 = df1[3, 2] + ttdcu * df2[3, 2]
    pr3 = df1[3, 3] + ttdcu * df2[3, 3]
    pr4 = dcl1 * ff[3, 1] + dcl2 * ff[3, 2] + dcl3 * ff[3, 3]
    pr5 = 5.0 * (cl1 * pr1 + cl2 * pr2 + cl3 * pr3)
    qpeqd = peq * pr4
    qpeqt = peq * (pr5 - 1.50 * pr4)
    qpt = (pa + peq) * pinv + 4.0 * beta1
    if ldh:
        qpt = qpt - 0.5 * pdhp
    qpd = (pa + pe * qped) * pinv
    if ldh:
        qpd = qpd + 1.5 * pdhp
    qqptt = (pa + qpeqt) * pinv + 16.0 * beta1 - (qpt * qpt)
    if ldh:
        qqptt = qqptt + (0.5 * qpt + 0.25) * pdhp
    qqpdt = (pa + qpeqd) * pinv - qpt * qpd
    if ldh:
        qqpdt = qqpdt + (0.5 * qpt - 0.75) * pdhp
    qqpdd = (pa + pe * ((qped * qped) + qqpedd)) * pinv - (qpd * qpd)
    if ldh:
        qqpdd = qqpdd + (-1.5 * qpd + 2.25) * pdhp

    # Density derivatives, by inversion (Fortran lines 264–269).
    qdp = 1.0 / qpd
    qdt = -qpt * qdp
    pr1 = (qdp * qdp)
    qdpp = -qqpdd * qdp * pr1
    qdtp = -qpt * qdpp - qqpdt * pr1
    qdtt = -qpt * qdtp - qdp * (qqptt + qdt * qqpdt)

    # Internal energy and its derivatives (Fortran lines 271–309).
    ue = math.exp(c.cln * (ffe[2] + emul))
    ueq = math.exp(c.cln * (ffe[5] + emul))
    pr1 = df1[5, 1] + ttdcu * df2[5, 1]
    pr2 = df1[5, 2] + ttdcu * df2[5, 2]
    pr3 = df1[5, 3] + ttdcu * df2[5, 3]
    pr4 = dcl1 * ff[5, 1] + dcl2 * ff[5, 2] + dcl3 * ff[5, 3]
    pr5 = 5.0 * (cl1 * pr1 + cl2 * pr2 + cl3 * pr3)
    queqt = ueq * (pr5 - 1.50 * pr4)
    pd = p / d
    pdt = pd / t
    ua = 1.50 * ramut
    ur = 3.0 * beta1 * pd
    if ldh:
        udh = 3.0 * pdh / d8
    u = ua + ue + ur
    if ldh:
        u = u + udh
        udhu = udh / u
    ui = 1.0 / u
    pdu = pd * ui
    qutd = (ua + ueq + 4.0 * ur) * ui
    if ldh:
        qutd = qutd - 0.5 * udhu
    qudt = pdu * (1.0 - qpt)
    if ldh:
        qudt = qudt + 0.5 * udhu
    qutp = qutd + qdt * qudt
    qqutt = (ua + queqt + 16.0 * ur) * ui - (qutd * qutd)
    if ldh:
        qqutt = qqutt + (0.5 * qutd + 0.25) * udhu
    qqudt = qudt * (qpt - qutd) - pdu * qqptt
    if ldh:
        qqudt = qqudt + (0.5 * qudt - 0.25) * udhu

    # c_P, nabla_ad and their derivatives (Fortran lines 311–328).
    pr1 = -pdt * qdt
    pr2 = u / t
    pr3 = -(1.0 + qdt) + qdtt / qdt
    pr4 = (1.0 - qdp) + qdtp / qdt
    acp = pr1 * qpt
    bcp = pr2 * qutd
    qcp = acp + bcp
    qcpi = 1.0 / qcp
    qcpt = (acp * pr3 + pr1 * (qqptt + qdt * qqpdt)
            + bcp * (qutp - 1.0) + pr2 * (qqutt + qdt * qqudt))
    qcpp = acp * pr4 + qdp * (pr1 * qqpdt + bcp * qudt + pr2 * qqudt)
    qcpt = qcpt * qcpi
    qcpp = qcpp * qcpi
    dela = pr1 * qcpi
    qat = pr3 - qcpt
    qap = pr4 - qcpp
    eta = cl1 * etat8[id1] + cl2 * etat8[id2] + cl3 * etat8[id3]

    return (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
            qcpp)


def _failure(tl: float, pl: float) -> None:
    """The kernel's message when the iteration did not converge, as the plain code writes it."""
    ptl, dml, corr = _fail[1:4].tolist()
    iounits_mod.write(iounits_mod.ishort, f"EQRELV: Did not Converge: T,P,Pcalc,Dcalc,CORR"
                      f"{tl:10.6f}{pl:10.6f}{ptl:10.6f}{dml:10.6f}{corr:20.12f}")


# The kernel's work arrays (df1, df2, ff, and ffe in wk[3, :, 0]; each element read only after this call set it), and
# its failure flag with PTL, DML, and CORR for the message.
_wk = np.zeros((4, 5 + 1, 3 + 1))
_fail = np.zeros(4)


@accel.njit(_nrt=False)
def _eqrelv_nb(tl: float, t: float, pl: float, p: float, dl: float, d: float, beta: float, amu: float, emu: float,
               eta: float, qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float,
               qap: float, qcpt: float, qcpp: float, cgas: float, cln: float, clni: float, dval: np.ndarray,
               etat8: np.ndarray, dtable: np.ndarray, iden: np.ndarray, ldh: bool, etadh0: float, etadh1: float,
               cdh: float, dhnue: np.ndarray, zdh: np.ndarray, xxdh: float, yydh: float, zzdh: float, wk: np.ndarray,
               fail: np.ndarray) -> tuple:
    """The Numba kernel of eqrelv: the plain code's operations, with the module variables and the work arrays passed
    in; a failure to converge is left in fail for the routine to write.

    Parameters
    ----------
    tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt, ..., qcpp : float
        As for eqrelv.
    cgas, cln, clni : float
        constants_mod's.
    dval, etat8, dtable, iden : np.ndarray
        ccr_mod's Fermi table (iden: int).
    ldh, etadh0, etadh1 : bool, float, float
        nmlpar_mod's Debye-Hueckel settings (run-time settings, passed in).
    cdh, dhnue, zdh, xxdh, yydh, zzdh : float or np.ndarray
        debhu_mod's.
    wk : np.ndarray, shape: `(4, 6, 4)`, dtype: ``float64``
        Work arrays (this file's _wk).
    fail : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Filled: the failure flag, and PTL, DML, and CORR for the message.

    Returns
    -------
    tuple
        What eqrelv returns.

    """

    df1 = wk[0]
    df2 = wk[1]
    ff = wk[2]
    ffe = wk[3, :, 0]
    fail[0] = 0.0
    # Set only with ldh, and read only then (typed here for Numba).
    cmfdh0 = cmfdh1 = cmfdh = pdh = pdhp = udh = udhu = 0.0
    id2 = id3 = 0
    cden1 = cden2 = cden3 = dpel2 = 0.0

    # Fortran lines 89–97.
    pinv = 1.0 / p
    beta1 = 1.0 - beta
    tl8 = tl
    pl8 = pl
    pr = beta1 * p
    ramu = cgas * amu
    ramut = ramu * t
    emul = math.log10(emu)
    emul8 = emul

    # Newton interpolation in log T: three columns from jt1 (Fortran lines 101–110).
    # Question (see the page): forced into the table, extrapolating silently.
    jt1, jt2, jt3, ttud, ttcu, ttdcu = _eqrelv_tcolumns_nb(tl8)
    dml = dl + emul
    nden = 1
    id1p = -100

    # Debye-Hueckel composition terms (Fortran lines 112–119).
    if ldh:
        almix = 0.0
        for ii in range(1, 19):
            almix = almix + dhnue[ii] * zdh[ii]
        cmfdh0 = (2.0 * xxdh + 1.5 * yydh
                  + 0.5 * (zzdh + almix))
        cmfdh1 = xxdh + yydh + 0.5 * almix

    # Newton iteration on log rho for the pressure balance (Fortran lines
    # 120–220).
    while True:  # label 10
        # The three table rows around x (Fortran lines 123–148).
        xx = dml - 1.50 * tl8
        pr6 = 20.0 * (xx - dval[1]) + 1.0
        kk = int(pr6)
        kk = min(261, max(1, kk))
        id1 = iden[kk]
        if id1 != id1p:  # else GO TO 30: same three table rows
            id1p = id1
            id2 = id1 + 1
            id3 = id1 + 2
            pr9 = 1.0 / (dval[id3] - dval[id2])
            pr8 = 1.0 / (dval[id2] - dval[id1])
            pr7 = 1.0 / (dval[id1] - dval[id3])
            cden1 = -pr7 * pr8
            cden2 = -pr8 * pr9
            cden3 = -pr9 * pr7
            for nn in range(1, 4):  # label 20
                id_ = id1 + nn - 1
                df1[1, nn] = dtable[1, id_, jt2] - dtable[1, id_, jt1]
                df2[1, nn] = dtable[1, id_, jt3] - dtable[1, id_, jt2] - df1[1, nn]
                ff[1, nn] = dtable[1, id_, jt1] + ttud * df1[1, nn] + ttcu * df2[1, nn]
            dpel2 = 2.0 * (ff[1, 1] * cden1 + ff[1, 2] * cden2 + ff[1, 3] * cden3)

        # label 30: Lagrange interpolation in x (Fortran lines 149–171).
        dx1 = xx - dval[id1]
        dx2 = xx - dval[id2]
        dx3 = xx - dval[id3]
        cl1 = dx2 * dx3 * cden1
        cl2 = dx3 * dx1 * cden2
        cl3 = dx1 * dx2 * cden3
        dcl1 = (dx2 + dx3) * cden1
        dcl2 = (dx3 + dx1) * cden2
        dcl3 = (dx1 + dx2) * cden3
        if ldh:
            # Debye-Hueckel composition factor, ramped in eta.
            eta = cl1 * etat8[id1] + cl2 * etat8[id2] + cl3 * etat8[id3]
            if eta < etadh0:
                cmfdh = cmfdh0 * math.sqrt(cmfdh0)
            elif eta > etadh1:
                cmfdh = cmfdh0 * math.sqrt(cmfdh1)
            else:
                t0 = cmfdh0 * math.sqrt(cmfdh0)
                t1 = cmfdh0 * math.sqrt(cmfdh1)
                slope = (t1 - t0) / (etadh1 - etadh0)
                cmfdh = t0 + (eta - etadh0) * slope

        # The total pressure and its derivatives in log rho (Fortran lines
        # 173–196).
        pel = cl1 * ff[1, 1] + cl2 * ff[1, 2] + cl3 * ff[1, 3]
        dpel1 = dcl1 * ff[1, 1] + dcl2 * ff[1, 2] + dcl3 * ff[1, 3]
        dl8 = dml - emul8
        d8 = math.exp(cln * dl8)
        pa = ramut * d8
        pe = math.exp(cln * pel)
        if ldh:
            pdh = cdh * cmfdh * math.sqrt(d8 / t) * d8
        pt = pa + pe + pr
        if ldh:
            pt = pt + pdh
            pdhp = pdh / pt
        ptl = math.log10(pt)
        pr7 = (pa + pe * dpel1) / pt
        if ldh:
            pr7 = pr7 + 1.5 * pdhp
        pr8 = (ptl - pl8) / pr7
        pr9 = cln * ((pa + pe * ((dpel1 * dpel1) + dpel2 / cln)) / (pt * pr7) - pr7)
        if ldh:
            pr9 = pr9 + 2.25 * pdhp / pr7

        # Second-order correction 0.5*pr9*pr8**2, formed through logs
        # (Fortran lines 199–220).
        factor = abs(pr8)
        if factor < 1e-15:
            factor = 1e-15
        pr8l = math.log10(factor)
        pr9l = math.log10(abs(pr9))
        factl = math.log10(0.5) + pr9l + 2.0 * pr8l
        fact = math.exp(cln * factl)
        fact = math.copysign(fact, pr9)
        corr = -pr8 - fact
        if corr > 4.0:
            corr = 4.0
        if corr < -4.0:
            corr = -4.0
        if abs(corr) >= 1.0e-08:
            dml = dml + corr
            nden = nden + 1
            if nden <= 20:
                continue
            # Question (see the page): returns unconverged, with dl, d and
            # the derivatives as the caller passed them.
            fail[0] = 1.0
            fail[1] = ptl
            fail[2] = dml
            fail[3] = corr
            return (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                    qcpt, qcpp)
        break

    dl = dl8
    d = d8

    # The other table columns: log U_e, and the derivatives (Fortran lines
    # 221–231).
    for kk in range(2, 6):  # label 60
        for nn in range(1, 4):  # label 50
            id_ = id1 + nn - 1
            df1[kk, nn] = dtable[kk, id_, jt2] - dtable[kk, id_, jt1]
            df2[kk, nn] = (dtable[kk, id_, jt3] - dtable[kk, id_, jt2]) - df1[kk, nn]
            ff[kk, nn] = dtable[kk, id_, jt1] + ttud * df1[kk, nn] + ttcu * df2[kk, nn]
        ffe[kk] = cl1 * ff[kk, 1] + cl2 * ff[kk, 2] + cl3 * ff[kk, 3]

    # Pressure derivatives (Fortran lines 233–262).
    peq = math.exp(cln * ffe[3])
    qped = ffe[4]
    qqpedd = (dcl1 * ff[4, 1] + dcl2 * ff[4, 2] + dcl3 * ff[4, 3]) * clni
    pr1 = df1[3, 1] + ttdcu * df2[3, 1]
    pr2 = df1[3, 2] + ttdcu * df2[3, 2]
    pr3 = df1[3, 3] + ttdcu * df2[3, 3]
    pr4 = dcl1 * ff[3, 1] + dcl2 * ff[3, 2] + dcl3 * ff[3, 3]
    pr5 = 5.0 * (cl1 * pr1 + cl2 * pr2 + cl3 * pr3)
    qpeqd = peq * pr4
    qpeqt = peq * (pr5 - 1.50 * pr4)
    qpt = (pa + peq) * pinv + 4.0 * beta1
    if ldh:
        qpt = qpt - 0.5 * pdhp
    qpd = (pa + pe * qped) * pinv
    if ldh:
        qpd = qpd + 1.5 * pdhp
    qqptt = (pa + qpeqt) * pinv + 16.0 * beta1 - (qpt * qpt)
    if ldh:
        qqptt = qqptt + (0.5 * qpt + 0.25) * pdhp
    qqpdt = (pa + qpeqd) * pinv - qpt * qpd
    if ldh:
        qqpdt = qqpdt + (0.5 * qpt - 0.75) * pdhp
    qqpdd = (pa + pe * ((qped * qped) + qqpedd)) * pinv - (qpd * qpd)
    if ldh:
        qqpdd = qqpdd + (-1.5 * qpd + 2.25) * pdhp

    # Density derivatives, by inversion (Fortran lines 264–269).
    qdp = 1.0 / qpd
    qdt = -qpt * qdp
    pr1 = (qdp * qdp)
    qdpp = -qqpdd * qdp * pr1
    qdtp = -qpt * qdpp - qqpdt * pr1
    qdtt = -qpt * qdtp - qdp * (qqptt + qdt * qqpdt)

    # Internal energy and its derivatives (Fortran lines 271–309).
    ue = math.exp(cln * (ffe[2] + emul))
    ueq = math.exp(cln * (ffe[5] + emul))
    pr1 = df1[5, 1] + ttdcu * df2[5, 1]
    pr2 = df1[5, 2] + ttdcu * df2[5, 2]
    pr3 = df1[5, 3] + ttdcu * df2[5, 3]
    pr4 = dcl1 * ff[5, 1] + dcl2 * ff[5, 2] + dcl3 * ff[5, 3]
    pr5 = 5.0 * (cl1 * pr1 + cl2 * pr2 + cl3 * pr3)
    queqt = ueq * (pr5 - 1.50 * pr4)
    pd = p / d
    pdt = pd / t
    ua = 1.50 * ramut
    ur = 3.0 * beta1 * pd
    if ldh:
        udh = 3.0 * pdh / d8
    u = ua + ue + ur
    if ldh:
        u = u + udh
        udhu = udh / u
    ui = 1.0 / u
    pdu = pd * ui
    qutd = (ua + ueq + 4.0 * ur) * ui
    if ldh:
        qutd = qutd - 0.5 * udhu
    qudt = pdu * (1.0 - qpt)
    if ldh:
        qudt = qudt + 0.5 * udhu
    qutp = qutd + qdt * qudt
    qqutt = (ua + queqt + 16.0 * ur) * ui - (qutd * qutd)
    if ldh:
        qqutt = qqutt + (0.5 * qutd + 0.25) * udhu
    qqudt = qudt * (qpt - qutd) - pdu * qqptt
    if ldh:
        qqudt = qqudt + (0.5 * qudt - 0.25) * udhu

    # c_P, nabla_ad and their derivatives (Fortran lines 311–328).
    pr1 = -pdt * qdt
    pr2 = u / t
    pr3 = -(1.0 + qdt) + qdtt / qdt
    pr4 = (1.0 - qdp) + qdtp / qdt
    acp = pr1 * qpt
    bcp = pr2 * qutd
    qcp = acp + bcp
    qcpi = 1.0 / qcp
    qcpt = (acp * pr3 + pr1 * (qqptt + qdt * qqpdt)
            + bcp * (qutp - 1.0) + pr2 * (qqutt + qdt * qqudt))
    qcpp = acp * pr4 + qdp * (pr1 * qqpdt + bcp * qudt + pr2 * qqudt)
    qcpt = qcpt * qcpi
    qcpp = qcpp * qcpi
    dela = pr1 * qcpi
    qat = pr3 - qcpt
    qap = pr4 - qcpp
    eta = cl1 * etat8[id1] + cl2 * etat8[id2] + cl3 * etat8[id3]

    return (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
            qcpp)
