"""Python version of eqsaha.f (YREC development, 7be4133): the Saha equation of state for partially ionized gas.

Functions
---------
eqsaha_saha_k : The Saha constants K of the 11 species (loop 11), and how many count (NZ0, NZ1).
eqsaha_helium_k : The Saha constants of He and He+, and whether helium is neutral or not doubly ionized.
eqsaha : The Saha solution: density, ionization fractions, and derivatives (the routine; its Numba kernel when
    accel.USE_NUMBA).

The utilities' kernels are `_<name>_nb`; the routine's kernel is `_eqsaha_nb`, which eqstat2's kernel calls
directly; `_failure` writes its message when the iterations did not converge.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

Module variables
----------------
sv : The SAVE'd [E, SAHEX1, SAHEX2], the next call's starting guess.
_wk, _fail : The kernel's work arrays and its failure flag.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import iounits_mod

# DATA: ionization temperatures chi/k (K) of the 11 species, in the order
# Na, Al, Mg, Fe, Si, C, H, O, N, Ar, Ne (index 0 unused), and of He, He+
# (Fortran lines 47–54).
SAHAT = np.array([0.0, 59630., 69450., 88710., 91330., 94570., 130630.,
                  157800., 158000., 168630., 183080., 250200.])
SAHET0 = 285270.
SAHET1 = 631370.
# DATA SAHAU: the constant u_i of each Saha equation (13 values: the 11
# species, then He and He+), in double precision.
# Question (see the page): the source of the constants u_i.
SAHAU = np.array([0.0, -.01, -.47, .60, .49, .08, .11, .0, -.04, .64, .99,
                  1.03, .6, .0])
NZ = 11                 # The species of SAHAT (DATA).
MAXS = 20               # The Newton iterations at most (DATA).
STOL = 4.0e1            # The bound on |ln K| beyond which a species is neutral or fully ionized (DATA).
STOLEE = 1.0e-09        # The convergence tolerance on E (DATA).
K_FULL = 1.0e16         # K of a fully ionized species (Fortran line 72).
FXHE_MIN = 1.0e-10      # Below this helium number fraction, helium is neutral (Fortran line 80).
UNDERFLOW_LOG = -38.0   # log10 of the old underflow guard's bound (Fortran lines 140–177).
E_MIN = 1.0e-11         # The lower bound on E (Fortran line 187).

# DATA E,SAHEX1,SAHEX2 and SAVE: the electrons per atom and the He+ and
# He++ fractions, kept between calls as the next starting guess.
# Question (see the page): the result can depend on the order of calls.
# Held in one array, sv = [E, SAHEX1, SAHEX2], so that the Numba kernel
# reads and sets the same state as the plain code.
sv = np.array([0.1, 0.0, 0.0])


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def eqsaha_saha_k(tl: float, pl: float, ti: float, betai: float, cln: float, cmkh: float, sahatt: np.ndarray,
                  sahak: np.ndarray) -> tuple[float, int, int]:
    """The Saha K's of the 11 species (loop 11, Fortran lines 63–77), in the order of increasing ionization
    temperature.

    The first species with an exponent below -STOL ends the list: it and all later ones count as neutral. Above
    +STOL, the species is fully ionized (K = K_FULL) and left out of the derivative sums (NZ1).

    Parameters
    ----------
    tl, pl : float
        log10 T and log10 P.
    ti : float
        1/T.
    betai : float
        1/beta.
    cln, cmkh : float
        constants_mod's ln 10 and its Saha constant (module variables, passed in).
    sahatt, sahak : np.ndarray, shape: `(NZ + 1,)`, dtype: ``float64``
        Filled in place up to the first neutral species: chi/kT and K.

    Returns
    -------
    stemp, nz0, nz1 : float, int, int
        2.5 log T - log P + CMKH; the last species not neutral; the first not fully ionized (at most NZ).

    """
    stemp = 2.50 * tl - pl + cmkh
    nz1 = 1
    for i in range(1, NZ + 1):
        sahatt[i] = SAHAT[i] * ti
        sahak[i] = cln * (SAHAU[i] + stemp) - sahatt[i]
        if sahak[i] < -STOL:
            break                                  # go to 12
        if sahak[i] > +STOL:
            sahak[i] = K_FULL                      # label 10
            nz1 = i + 1
            continue
        sahak[i] = betai * math.exp(sahak[i])
    else:
        i = NZ + 1
    nz0 = i - 1                                    # label 12
    nz1 = min(NZ, nz1)
    return stemp, nz0, nz1


def eqsaha_helium_k(fxhe: float, stemp: float, t: float, betai: float, cln: float, sahek0: float, sahek1: float,
                    sahex1: float, sahex2: float) -> tuple[bool, bool, float, float, float, float]:
    """The Saha K's of He and He+ (Fortran lines 78–92).

    Parameters
    ----------
    fxhe : float
        The helium number fraction FX(12).
    stemp : float
        From eqsaha_saha_k.
    t, betai : float
        T and 1/beta.
    cln : float
        constants_mod.cln.
    sahek0, sahek1 : float
        Their values before (returned unchanged where the Fortran does not set them).
    sahex1, sahex2 : float
        The He+ and He++ fractions before (the starting guess).

    Returns
    -------
    lnohe, lnohe2, sahek0, sahek1, sahex1, sahex2 : bool, bool, float, float, float, float
        Whether helium is neutral, and whether it has no He++; the two K's; the fractions, set to 0 where helium
        is neutral (both) or not doubly ionized (sahex2).

    """
    lnohe = True
    lnohe2 = True
    if fxhe < FXHE_MIN:
        sahex1 = 0.0                               # label 13
        sahex2 = 0.0                               # label 14
    else:
        sahek0 = cln * (SAHAU[12] + stemp) - SAHET0 / t
        if sahek0 < -STOL:
            sahex1 = 0.0
            sahex2 = 0.0
        else:
            lnohe = False
            sahek0 = betai * math.exp(sahek0)
            sahek1 = cln * (SAHAU[13] + stemp) - SAHET1 / t
            if sahek1 < -STOL:
                sahex2 = 0.0
            else:
                lnohe2 = False
                sahek1 = betai * math.exp(sahek1)
    return lnohe, lnohe2, sahek0, sahek1, sahex1, sahex2


_eqsaha_saha_k_nb = accel.njit(eqsaha_saha_k, _nrt=False)
_eqsaha_helium_k_nb = accel.njit(eqsaha_helium_k, _nrt=False)


def eqsaha(fx: np.ndarray, tl: float, t: float, pl: float, p: float, dl: float, d: float, beta: float, betai: float,
           beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, lderiv: bool, latmo: bool, qdt: float,
           qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float, qcpt: float,
           qcpp: float, ksaha: int) -> tuple[float, float, float, float, float, float, float, float, float, float,
           float, float, float, float, int]:
    """Solve the Saha equations for hydrogen, helium (two stages), and ten metals by Newton iteration on the
    electrons per atom, and return the density, the ionization fractions, and the thermodynamic derivatives.

    Translates: eqsaha.f#EQSAHA (7be4133)

    Parameters
    ----------
    fx : np.ndarray, shape: `(13,)`, dtype: ``float64``
        The number fractions of the 12 species (index 0 unused).
    tl, t, pl, p : float
        log10 T, T, log10 P, and P.
    dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp : float
        Set (passed in with any value).
    beta, betai, beta14 : float
        P_gas/P, 1/beta, and eqstat2's 4 (1 - beta)/beta.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Changed in place: the H+, He+, He++ fractions (index 0 unused).
    amu : float
        The ions' term.
    lderiv : bool
        Also the second derivatives.
    latmo : bool
        Skip the derivatives.
    ksaha : int
        The caller's iteration counter.

    Returns
    -------
    tuple
        (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha). With latmo, qdt ... qcpp
        are returned as passed in; without lderiv, qdtt ... qcpp are.

    """

    c = constants_mod
    if accel.USE_NUMBA:
        r = _eqsaha_nb(fx, tl, t, pl, p, dl, d, beta, betai, beta14, fxion, rmu, amu, emu, lderiv, latmo, qdt, qdp,
                       qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha, sv, c.cgas, c.cln, c.cmkh, _wk, _fail)
        if _fail[0] != 0.0:
            _failure(tl, pl)
        return r
    e, sahex1, sahex2 = float(sv[0]), float(sv[1]), float(sv[2])
    sahatt = np.zeros(NZ + 1)
    sahak = np.zeros(NZ + 1)
    sahax = np.zeros(NZ + 1)
    fxs = np.zeros(NZ + 1)
    fxt = np.zeros(NZ + 1)

    # Fortran lines 58–60.
    fxhe = fx[12]
    emax = 1.0 + fxhe
    ti = 1.0 / t

    # The Saha K's of the 11 species (Fortran lines 63–77).
    stemp, nz0, nz1 = eqsaha_saha_k(tl, pl, ti, betai, c.cln, c.cmkh, sahatt, sahak)

    # Helium: neutral (lnohe), or no He++ (lnohe2) (Fortran lines 78–92).
    lnohe, lnohe2, sahek0, sahek1, sahex1, sahex2 = eqsaha_helium_k(fxhe, stemp, t, betai, c.cln, 0.0, 0.0, sahex1,
                                                                    sahex2)

    # Newton iterations for e, sahex1, sahex2 (the 3x3 system reduced by
    # hand; Fortran lines 94–192).
    cr12 = cr13 = cr23 = 0.0
    c11 = c12 = c13 = c22 = c23 = 0.0
    r1 = r2 = 0.0
    for isaha in range(1, MAXS + 1):
        ksaha = ksaha + 1
        ep1 = 1.0 / (1.0 + e)
        ep1e = ep1 / e
        ep12 = ep1 * ep1
        eep1 = e * ep1
        c33 = -e * (1.0 + e)
        r3 = e
        for i in range(1, nz0 + 1):
            div = 1.0 / (sahak[i] + eep1)
            temp8 = sahak[i] * div
            sahax[i] = temp8
            temp8 = temp8 * fx[i]
            r3 = r3 - temp8
            temp8 = temp8 * eep1 * div
            c33 = c33 - temp8
            fxs[i] = temp8
        c33 = c33 * ep1e                           # label 22
        r3 = r3 - fxhe * (sahex1 + sahex2 + sahex2)
        lfin = abs(r3) < STOLEE
        if not lnohe:
            c22 = sahek0 + eep1
            c23 = sahex1 * ep12
            c32 = fxhe
            r2 = sahek0 * (1.0 - sahex1 - sahex2) - sahex1 * eep1
            if not lnohe2:
                c11 = eep1
                c12 = -sahek1
                c13 = sahex2 * ep12
                c21 = sahek0
                c31 = 2.0 * fxhe
                r1 = sahex1 * sahek1 - sahex2 * eep1
                # Reduction of the Saha matrix to diagonal form.
                cr12 = -c21 / c11
                cr13 = -c31 / c11
                c22 = c22 + cr12 * c12
                c32 = c32 + cr13 * c12
                c23 = c23 + cr12 * c13
                c33 = c33 + cr13 * c13
                # Products below 1e-38 are skipped (an old underflow guard).
                if r1 != 0.0:
                    r1l = math.log10(abs(r1))
                    if cr12 != 0.0:
                        fact = math.log10(abs(cr12)) + r1l
                        if not fact < UNDERFLOW_LOG:
                            r2 = r2 + cr12 * r1
                    if cr13 != 0.0:                # label 200
                        fact = math.log10(abs(cr13)) + r1l
                        if not fact < UNDERFLOW_LOG:
                            r3 = r3 + cr13 * r1
            # label 23: entry for no fully ionized helium
            cr23 = -c32 / c22
            c33 = c33 + cr23 * c23
            r3 = r3 + cr23 * r2
        # label 25: entry for neutral helium
        delte = r3 / c33
        if not lnohe:
            deltx1 = (r2 - c23 * delte) / c22
            sahex1 = sahex1 + deltx1
            sahex1 = max(0.0, min(1.0, sahex1))
            if not lnohe2:
                # Products below 1e-38 are replaced by +-1e-38 ("statement
                # recalculated for DEC-20 system").
                fact1 = c12 * deltx1               # label 100
                if c12 != 0.0 and deltx1 != 0.0:
                    if math.log10(abs(c12)) + math.log10(abs(deltx1)) < UNDERFLOW_LOG:
                        fact1 = (math.exp(c.cln * UNDERFLOW_LOG)
                                 * math.copysign(1.0, c12)
                                 * math.copysign(1.0, deltx1))
                fact2 = c13 * delte                # label 110
                if c13 != 0.0 and delte != 0.0:
                    if math.log10(abs(c13)) + math.log10(abs(delte)) < UNDERFLOW_LOG:
                        fact2 = (math.exp(c.cln * UNDERFLOW_LOG)
                                 * math.copysign(1.0, c13)
                                 * math.copysign(1.0, delte))
                deltx2 = (r1 - fact1 - fact2) / c11
                sahex2 = sahex2 + deltx2
                sahex2 = max(0.0, min(1.0, sahex2))
        e = e + delte                              # label 26
        e = max(E_MIN, min(emax, e))
        lfin = lfin and abs(delte) < STOLEE
        if lfin:
            break                                  # go to 29
    else:
        # Question (see the page): the run goes on with the unconverged e.
        iounits_mod.write(iounits_mod.ishort,
                          f" -----SAHA FAILURE (TL,PL)={tl:10.6f}{pl:10.6f}"
                          f"  (E,DE)={e:20.12f}{delte:20.12f}")  # format 99

    sv[0], sv[1], sv[2] = e, sahex1, sahex2

    # label 29: the system has been solved for e (Fortran lines 194–202).
    emu = e * amu
    rmu = c.cgas * (emu + amu)
    d = beta * p / (rmu * t)
    dl = math.log10(d)
    fxion[1] = 0.0
    if nz0 >= 7:
        fxion[1] = sahax[7]                        # hydrogen is species 7
    fxion[2] = sahex1
    fxion[3] = sahex2
    if latmo:
        return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                qcpt, qcpp, ksaha)                 # go to 60

    # First derivatives: d ln E / d ln T (sqet) and d ln P (sqep)
    # (Fortran lines 204–235).
    rmub = rmu * betai  # noqa: F841  (unused in the Fortran too)
    r3t = 0.0
    r3p = 0.0
    if nz0 > 0:
        for i in range(nz1, nz0 + 1):
            r3p = r3p - fxs[i]
            r3t = r3t - fxs[i] * (2.5 + beta14 + sahatt[i])
        r3p = -betai * r3p
    r1t = r1p = r2t = r2p = 0.0
    sahex0 = sk0qt = sk1qt = 0.0
    if not lnohe:                                  # label 31
        sahex0 = 1.0 - sahex1 - sahex2
        sk0qt = 2.5 + beta14 + SAHET0 * ti
        temp = sahek0 * sahex0
        r2t = temp * sk0qt
        r2p = -temp * betai
        if not lnohe2:
            sk1qt = 2.5 + beta14 + SAHET1 * ti
            temp = sahek1 * sahex1
            r1t = temp * sk1qt
            r1p = -temp * betai
            r2t = r2t + cr12 * r1t
            r2p = r2p + cr12 * r1p
            r3t = r3t + cr13 * r1t
            r3p = r3p + cr13 * r1p
        r3t = r3t + cr23 * r2t                     # label 32
        r3p = r3p + cr23 * r2p
    sqet = r3t / c33                               # label 33
    sqep = r3p / c33
    qdt = -1.0 - beta14 - ep1 * sqet
    qdp = betai - ep1 * sqep

    # Internal energy temperature derivative (qut; Fortran lines 237–260).
    usum = 0.0
    sx0qt = sx0qp = sx1qt = sx1qp = sx2qt = sx2qp = 0.0
    if not lnohe:
        sx1qt = (r2t - c23 * sqet) / c22
        sx1qp = (r2p - c23 * sqep) / c22
        sx2qt = 0.0
        sx2qp = 0.0
        if not lnohe2:
            sx2qt = (r1t - c12 * sx1qt - c13 * sqet) / c11
            sx2qp = (r1p - c12 * sx1qp - c13 * sqep) / c11
        sx0qt = -(sx1qt + sx2qt)                   # label 34
        sx0qp = -(sx1qp + sx2qp)
        usum = fxhe * (sx1qt * SAHET0 + sx2qt * (SAHET0 + SAHET1))
    if nz0 > 0:                                    # label 35
        stemp = 2.50 + beta14 - ep1e * sqet
        for i in range(nz1, nz0 + 1):
            fxt[i] = fxs[i] * (stemp + sahatt[i])
            usum = usum + fxt[i] * SAHAT[i]
    betaut = 0.75 * (2.0 + beta14)                 # label 37
    ramu = c.cgas * amu
    qut = ramu * ((1.0 + e) * (betaut + 3.0 * betai * beta14)
                  + betaut * sqet + usum * ti)

    # Specific heat (qcp) and adiabatic gradient (dela; Fortran lines
    # 262–267).
    pdt = p / (d * t)
    pdtq = pdt * qdt
    qcp = qut - pdtq
    qcpi = 1.0 / qcp
    dela = -pdtq * qcpi
    if not lderiv:
        return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                qcpt, qcpp, ksaha)                 # go to 60

    # Derivatives of qdt, qcp and dela: the second derivatives of E
    # (Fortran lines 269–311).
    beta16 = 4.0 * betai * beta14
    r3t = 0.0
    r3p = 0.0
    utsum = 0.0
    upsum = 0.0
    if nz0 > 0:
        etemp = (1.0 + e + e) / ((e * (1.0 + e)) * (e * (1.0 + e)))
        stemp1 = 2.5 + beta14 - sqet * ep1e
        stemp2 = -betai - sqep * ep1e
        stemp3 = etemp * sqep * sqet - betai * beta14
        stemp4 = etemp * (sqet * sqet) + beta16
        for i in range(nz1, nz0 + 1):
            stemp5 = (stemp1 + sahatt[i]) * (1.0 - 2.0 * sahax[i])
            stemp6 = fxs[i] * (stemp4 - sahatt[i]) + fxt[i] * stemp5
            r3t = r3t - stemp6
            utsum = utsum + SAHAT[i] * (stemp6 - fxt[i])
            stemp7 = fxs[i] * (stemp3 + stemp2 * stemp5)
            r3p = r3p - stemp7
            upsum = upsum + SAHAT[i] * stemp7
    if not lnohe:                                  # label 42
        stemp = 2.0 * sahex1 * ep1 * sqet
        r2t = (sahek0 * (sahex0 * (beta16 - SAHET0 * ti + (sk0qt * sk0qt))
                         + 2.0 * sx0qt * sk0qt)
               + ep12 * (stemp * sqet - 2.0 * sx1qt * sqet))
        r2p = (sahek0 * (sahex0 * betai * (-beta14 - sk0qt) + sx0qp * sk0qt
                         - betai * sx0qt)
               + ep12 * (stemp * sqep - sx1qp * sqet - sx1qt * sqep))
        if not lnohe2:
            stemp = 2.0 * sahex2 * ep1 * sqet
            r1t = (sahek1 * (sahex1 * (beta16 - SAHET1 * ti + (sk1qt * sk1qt))
                             + 2.0 * sx1qt * sk1qt)
                   + ep12 * (stemp * sqet - 2.0 * sx2qt * sqet))
            r1p = (sahek1 * (sahex1 * betai * (-beta14 - sk1qt)
                             + sx1qp * sk1qt - betai * sx1qt)
                   + ep12 * (stemp * sqep - sx2qp * sqet - sx2qt * sqep))
            r2t = r2t + cr12 * r1t
            r2p = r2p + cr12 * r1p
            r3p = r3p + cr13 * r1p
            r3t = r3t + cr13 * r1t
        r3p = r3p + cr23 * r2p                     # label 43
        r3t = r3t + cr23 * r2t
    sqett = r3t / c33                              # label 44
    sqetp = r3p / c33

    # Fortran lines 312–343.
    qdtt = -beta16 + ((ep1 * sqet) * (ep1 * sqet)) - ep1 * sqett
    qdtp = betai * beta14 + ep12 * sqet * sqep - ep1 * sqetp
    if nz0 > 0:
        stemp = ep1e * sqett
        stemp1 = ep1e * sqetp
        for i in range(nz1, nz0 + 1):
            utsum = utsum - fxs[i] * SAHAT[i] * stemp
            upsum = upsum - fxs[i] * SAHAT[i] * stemp1
    if not lnohe:                                  # label 46
        sx1qtt = (r2t - c23 * sqett) / c22
        sx1qtp = (r2p - c23 * sqetp) / c22
        if not lnohe2:
            sx2qtt = (r1t - c12 * sx1qtt - c13 * sqett) / c11
            sx2qtp = (r1p - c12 * sx1qtp - c13 * sqetp) / c11
            utsum = utsum + fxhe * (SAHET0 + SAHET1) * (sx2qtt - sx2qt)
            upsum = upsum + fxhe * (SAHET0 + SAHET1) * sx2qtp
        utsum = utsum + fxhe * SAHET0 * (sx1qtt - sx1qt)   # label 47
        upsum = upsum + fxhe * SAHET0 * sx1qtp
    btemp = (1.0 + e) * beta14 * betai * (24.0 * betai - 9.0)   # label 48
    qqutt = ramu * (btemp + 0.75 * (2.0 + beta14 * (8.0 * betai + 1.0)) * sqet
                    + betaut * sqett + utsum * ti)
    qqutp = ramu * (-0.25 * btemp
                    + 0.75 * ((2.0 + beta14 * (4.0 * betai + 1.0)) * sqep
                              - beta14 * betai * sqet)
                    + betaut * sqetp + upsum * ti)
    qcpt = qcpi * (qqutt + pdtq * (1.0 + qdt) - pdt * qdtt)
    qcpp = qcpi * (qqutp - pdtq * (1.0 - qdp) - pdt * qdtp)
    qat = -1.0 - qdt - qcpt + qdtt / qdt
    qap = 1.0 - qdp - qcpp + qdtp / qdt
    return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
            qcpt, qcpp, ksaha)                     # label 60


def _failure(tl: float, pl: float) -> None:
    """The kernel's message when the iterations did not converge (format 99), as the plain code writes it."""
    e, delte = float(_fail[1]), float(_fail[2])
    iounits_mod.write(iounits_mod.ishort, f" -----SAHA FAILURE (TL,PL)={tl:10.6f}{pl:10.6f}"
                      f"  (E,DE)={e:20.12f}{delte:20.12f}")  # format 99


# The kernel's work arrays (sahatt, sahak, sahax, fxs, fxt; each element read only after this call set it) and its
# failure flag with E and DELTE for the message.
_wk = np.zeros((5, NZ + 1))
_fail = np.zeros(3)


@accel.njit(_nrt=False)
def _eqsaha_nb(fx: np.ndarray, tl: float, t: float, pl: float, p: float, dl: float, d: float, beta: float, betai: float,
               beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, lderiv: bool, latmo: bool,
               qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float,
               qcpt: float, qcpp: float, ksaha: int, sv: np.ndarray, cgas: float, cln: float, cmkh: float,
               wk: np.ndarray, fail: np.ndarray) -> tuple:
    """The Numba kernel of eqsaha: the plain code's operations, with the constants, the SAVE'd state sv, and the
    work arrays passed in; a failure to converge is left in fail for the routine to write.

    Parameters
    ----------
    fx, tl, ..., ksaha
        As for eqsaha.
    sv : np.ndarray, shape: `(3,)`, dtype: ``float64``
        The SAVE'd [E, SAHEX1, SAHEX2], changed in place.
    cgas, cln, cmkh : float
        constants_mod's.
    wk : np.ndarray, shape: `(5, NZ + 1)`, dtype: ``float64``
        Work arrays (this file's _wk).
    fail : np.ndarray, shape: `(3,)`, dtype: ``float64``
        Filled: the failure flag, and E and DELTE for the message.

    Returns
    -------
    tuple
        What eqsaha returns.

    """
    sahatt = wk[0]
    sahak = wk[1]
    sahax = wk[2]
    fxs = wk[3]
    fxt = wk[4]
    e, sahex1, sahex2 = sv[0], sv[1], sv[2]
    fail[0] = 0.0

    # Fortran lines 58–60.
    fxhe = fx[12]
    emax = 1.0 + fxhe
    ti = 1.0 / t

    # The Saha K's of the 11 species (Fortran lines 63–77).
    stemp, nz0, nz1 = _eqsaha_saha_k_nb(tl, pl, ti, betai, cln, cmkh, sahatt, sahak)

    # Helium: neutral (lnohe), or no He++ (lnohe2) (Fortran lines 78–92).
    lnohe, lnohe2, sahek0, sahek1, sahex1, sahex2 = _eqsaha_helium_k_nb(fxhe, stemp, t, betai, cln, 0.0, 0.0,
                                                                        sahex1, sahex2)

    # Newton iterations for e, sahex1, sahex2 (the 3x3 system reduced by
    # hand; Fortran lines 94–192).
    cr12 = cr13 = cr23 = 0.0
    c11 = c12 = c13 = c22 = c23 = 0.0
    r1 = r2 = 0.0
    for isaha in range(1, MAXS + 1):
        ksaha = ksaha + 1
        ep1 = 1.0 / (1.0 + e)
        ep1e = ep1 / e
        ep12 = ep1 * ep1
        eep1 = e * ep1
        c33 = -e * (1.0 + e)
        r3 = e
        for i in range(1, nz0 + 1):
            div = 1.0 / (sahak[i] + eep1)
            temp8 = sahak[i] * div
            sahax[i] = temp8
            temp8 = temp8 * fx[i]
            r3 = r3 - temp8
            temp8 = temp8 * eep1 * div
            c33 = c33 - temp8
            fxs[i] = temp8
        c33 = c33 * ep1e                           # label 22
        r3 = r3 - fxhe * (sahex1 + sahex2 + sahex2)
        lfin = abs(r3) < STOLEE
        if not lnohe:
            c22 = sahek0 + eep1
            c23 = sahex1 * ep12
            c32 = fxhe
            r2 = sahek0 * (1.0 - sahex1 - sahex2) - sahex1 * eep1
            if not lnohe2:
                c11 = eep1
                c12 = -sahek1
                c13 = sahex2 * ep12
                c21 = sahek0
                c31 = 2.0 * fxhe
                r1 = sahex1 * sahek1 - sahex2 * eep1
                # Reduction of the Saha matrix to diagonal form.
                cr12 = -c21 / c11
                cr13 = -c31 / c11
                c22 = c22 + cr12 * c12
                c32 = c32 + cr13 * c12
                c23 = c23 + cr12 * c13
                c33 = c33 + cr13 * c13
                # Products below 1e-38 are skipped (an old underflow guard).
                if r1 != 0.0:
                    r1l = math.log10(abs(r1))
                    if cr12 != 0.0:
                        fact = math.log10(abs(cr12)) + r1l
                        if not fact < UNDERFLOW_LOG:
                            r2 = r2 + cr12 * r1
                    if cr13 != 0.0:                # label 200
                        fact = math.log10(abs(cr13)) + r1l
                        if not fact < UNDERFLOW_LOG:
                            r3 = r3 + cr13 * r1
            # label 23: entry for no fully ionized helium
            cr23 = -c32 / c22
            c33 = c33 + cr23 * c23
            r3 = r3 + cr23 * r2
        # label 25: entry for neutral helium
        delte = r3 / c33
        if not lnohe:
            deltx1 = (r2 - c23 * delte) / c22
            sahex1 = sahex1 + deltx1
            sahex1 = max(0.0, min(1.0, sahex1))
            if not lnohe2:
                # Products below 1e-38 are replaced by +-1e-38 ("statement
                # recalculated for DEC-20 system").
                fact1 = c12 * deltx1               # label 100
                if c12 != 0.0 and deltx1 != 0.0:
                    if math.log10(abs(c12)) + math.log10(abs(deltx1)) < UNDERFLOW_LOG:
                        fact1 = (math.exp(cln * UNDERFLOW_LOG)
                                 * math.copysign(1.0, c12)
                                 * math.copysign(1.0, deltx1))
                fact2 = c13 * delte                # label 110
                if c13 != 0.0 and delte != 0.0:
                    if math.log10(abs(c13)) + math.log10(abs(delte)) < UNDERFLOW_LOG:
                        fact2 = (math.exp(cln * UNDERFLOW_LOG)
                                 * math.copysign(1.0, c13)
                                 * math.copysign(1.0, delte))
                deltx2 = (r1 - fact1 - fact2) / c11
                sahex2 = sahex2 + deltx2
                sahex2 = max(0.0, min(1.0, sahex2))
        e = e + delte                              # label 26
        e = max(E_MIN, min(emax, e))
        lfin = lfin and abs(delte) < STOLEE
        if lfin:
            break                                  # go to 29
    else:
        # Question (see the page): the run goes on with the unconverged e.
        fail[0] = 1.0
        fail[1] = e
        fail[2] = delte

    sv[0], sv[1], sv[2] = e, sahex1, sahex2

    # label 29: the system has been solved for e (Fortran lines 194–202).
    emu = e * amu
    rmu = cgas * (emu + amu)
    d = beta * p / (rmu * t)
    dl = math.log10(d)
    fxion[1] = 0.0
    if nz0 >= 7:
        fxion[1] = sahax[7]                        # hydrogen is species 7
    fxion[2] = sahex1
    fxion[3] = sahex2
    if latmo:
        return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                qcpt, qcpp, ksaha)                 # go to 60

    # First derivatives: d ln E / d ln T (sqet) and d ln P (sqep)
    # (Fortran lines 204–235).
    rmub = rmu * betai  # noqa: F841  (unused in the Fortran too)
    r3t = 0.0
    r3p = 0.0
    if nz0 > 0:
        for i in range(nz1, nz0 + 1):
            r3p = r3p - fxs[i]
            r3t = r3t - fxs[i] * (2.5 + beta14 + sahatt[i])
        r3p = -betai * r3p
    r1t = r1p = r2t = r2p = 0.0
    sahex0 = sk0qt = sk1qt = 0.0
    if not lnohe:                                  # label 31
        sahex0 = 1.0 - sahex1 - sahex2
        sk0qt = 2.5 + beta14 + SAHET0 * ti
        temp = sahek0 * sahex0
        r2t = temp * sk0qt
        r2p = -temp * betai
        if not lnohe2:
            sk1qt = 2.5 + beta14 + SAHET1 * ti
            temp = sahek1 * sahex1
            r1t = temp * sk1qt
            r1p = -temp * betai
            r2t = r2t + cr12 * r1t
            r2p = r2p + cr12 * r1p
            r3t = r3t + cr13 * r1t
            r3p = r3p + cr13 * r1p
        r3t = r3t + cr23 * r2t                     # label 32
        r3p = r3p + cr23 * r2p
    sqet = r3t / c33                               # label 33
    sqep = r3p / c33
    qdt = -1.0 - beta14 - ep1 * sqet
    qdp = betai - ep1 * sqep

    # Internal energy temperature derivative (qut; Fortran lines 237–260).
    usum = 0.0
    sx0qt = sx0qp = sx1qt = sx1qp = sx2qt = sx2qp = 0.0
    if not lnohe:
        sx1qt = (r2t - c23 * sqet) / c22
        sx1qp = (r2p - c23 * sqep) / c22
        sx2qt = 0.0
        sx2qp = 0.0
        if not lnohe2:
            sx2qt = (r1t - c12 * sx1qt - c13 * sqet) / c11
            sx2qp = (r1p - c12 * sx1qp - c13 * sqep) / c11
        sx0qt = -(sx1qt + sx2qt)                   # label 34
        sx0qp = -(sx1qp + sx2qp)
        usum = fxhe * (sx1qt * SAHET0 + sx2qt * (SAHET0 + SAHET1))
    if nz0 > 0:                                    # label 35
        stemp = 2.50 + beta14 - ep1e * sqet
        for i in range(nz1, nz0 + 1):
            fxt[i] = fxs[i] * (stemp + sahatt[i])
            usum = usum + fxt[i] * SAHAT[i]
    betaut = 0.75 * (2.0 + beta14)                 # label 37
    ramu = cgas * amu
    qut = ramu * ((1.0 + e) * (betaut + 3.0 * betai * beta14)
                  + betaut * sqet + usum * ti)

    # Specific heat (qcp) and adiabatic gradient (dela; Fortran lines
    # 262–267).
    pdt = p / (d * t)
    pdtq = pdt * qdt
    qcp = qut - pdtq
    qcpi = 1.0 / qcp
    dela = -pdtq * qcpi
    if not lderiv:
        return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
                qcpt, qcpp, ksaha)                 # go to 60

    # Derivatives of qdt, qcp and dela: the second derivatives of E
    # (Fortran lines 269–311).
    beta16 = 4.0 * betai * beta14
    r3t = 0.0
    r3p = 0.0
    utsum = 0.0
    upsum = 0.0
    if nz0 > 0:
        etemp = (1.0 + e + e) / ((e * (1.0 + e)) * (e * (1.0 + e)))
        stemp1 = 2.5 + beta14 - sqet * ep1e
        stemp2 = -betai - sqep * ep1e
        stemp3 = etemp * sqep * sqet - betai * beta14
        stemp4 = etemp * (sqet * sqet) + beta16
        for i in range(nz1, nz0 + 1):
            stemp5 = (stemp1 + sahatt[i]) * (1.0 - 2.0 * sahax[i])
            stemp6 = fxs[i] * (stemp4 - sahatt[i]) + fxt[i] * stemp5
            r3t = r3t - stemp6
            utsum = utsum + SAHAT[i] * (stemp6 - fxt[i])
            stemp7 = fxs[i] * (stemp3 + stemp2 * stemp5)
            r3p = r3p - stemp7
            upsum = upsum + SAHAT[i] * stemp7
    if not lnohe:                                  # label 42
        stemp = 2.0 * sahex1 * ep1 * sqet
        r2t = (sahek0 * (sahex0 * (beta16 - SAHET0 * ti + (sk0qt * sk0qt))
                         + 2.0 * sx0qt * sk0qt)
               + ep12 * (stemp * sqet - 2.0 * sx1qt * sqet))
        r2p = (sahek0 * (sahex0 * betai * (-beta14 - sk0qt) + sx0qp * sk0qt
                         - betai * sx0qt)
               + ep12 * (stemp * sqep - sx1qp * sqet - sx1qt * sqep))
        if not lnohe2:
            stemp = 2.0 * sahex2 * ep1 * sqet
            r1t = (sahek1 * (sahex1 * (beta16 - SAHET1 * ti + (sk1qt * sk1qt))
                             + 2.0 * sx1qt * sk1qt)
                   + ep12 * (stemp * sqet - 2.0 * sx2qt * sqet))
            r1p = (sahek1 * (sahex1 * betai * (-beta14 - sk1qt)
                             + sx1qp * sk1qt - betai * sx1qt)
                   + ep12 * (stemp * sqep - sx2qp * sqet - sx2qt * sqep))
            r2t = r2t + cr12 * r1t
            r2p = r2p + cr12 * r1p
            r3p = r3p + cr13 * r1p
            r3t = r3t + cr13 * r1t
        r3p = r3p + cr23 * r2p                     # label 43
        r3t = r3t + cr23 * r2t
    sqett = r3t / c33                              # label 44
    sqetp = r3p / c33

    # Fortran lines 312–343.
    qdtt = -beta16 + ((ep1 * sqet) * (ep1 * sqet)) - ep1 * sqett
    qdtp = betai * beta14 + ep12 * sqet * sqep - ep1 * sqetp
    if nz0 > 0:
        stemp = ep1e * sqett
        stemp1 = ep1e * sqetp
        for i in range(nz1, nz0 + 1):
            utsum = utsum - fxs[i] * SAHAT[i] * stemp
            upsum = upsum - fxs[i] * SAHAT[i] * stemp1
    if not lnohe:                                  # label 46
        sx1qtt = (r2t - c23 * sqett) / c22
        sx1qtp = (r2p - c23 * sqetp) / c22
        if not lnohe2:
            sx2qtt = (r1t - c12 * sx1qtt - c13 * sqett) / c11
            sx2qtp = (r1p - c12 * sx1qtp - c13 * sqetp) / c11
            utsum = utsum + fxhe * (SAHET0 + SAHET1) * (sx2qtt - sx2qt)
            upsum = upsum + fxhe * (SAHET0 + SAHET1) * sx2qtp
        utsum = utsum + fxhe * SAHET0 * (sx1qtt - sx1qt)   # label 47
        upsum = upsum + fxhe * SAHET0 * sx1qtp
    btemp = (1.0 + e) * beta14 * betai * (24.0 * betai - 9.0)   # label 48
    qqutt = ramu * (btemp + 0.75 * (2.0 + beta14 * (8.0 * betai + 1.0)) * sqet
                    + betaut * sqett + utsum * ti)
    qqutp = ramu * (-0.25 * btemp
                    + 0.75 * ((2.0 + beta14 * (4.0 * betai + 1.0)) * sqep
                              - beta14 * betai * sqet)
                    + betaut * sqetp + upsum * ti)
    qcpt = qcpi * (qqutt + pdtq * (1.0 + qdt) - pdt * qdtt)
    qcpp = qcpi * (qqutp - pdtq * (1.0 - qdp) - pdt * qdtp)
    qat = -1.0 - qdt - qcpt + qdtt / qdt
    qap = 1.0 - qdp - qcpp + qdtp / qdt
    return (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
            qcpt, qcpp, ksaha)                     # label 60
