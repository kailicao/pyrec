"""Python version of tpgrad.f (YREC 7be4133 with its pull requests' fixes): the Schwarzschild test, the
temperature gradient and the convective velocity at a point.

Functions
---------
tpgrad_cubic : The mixing-length cubic solved by Newton's method (Fortran lines 169–180).
tpgrad_derivs : The convective gradient's logarithmic derivatives (Fortran lines 206–235).
tpgrad : The routine (its Numba kernel when accel.USE_NUMBA).
_tpgrad_nb : The kernel; the structure's and the envelope's kernels call it directly.
ConvectionData, data_in, _tpgrad_point : The kernel's settings as one named tuple, and the translated routine's own
    binding of the chains' `convection_point` (pyrec/support/hook.py).

The utilities' kernels are `_<name>_nb`, compiled from the same source.

"""

import collections
import math

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.convection import dpmix_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.convection import pualpha_mod

VTOL = 1.0e-10  # DATA VTOL: the cubic's tolerance
DELDEL_MIN = 1.0e-6  # The Schwarzschild test's margin: radiative up to this excess (1.0D-6, line 83; Question).
VEL_ADIABATIC = 1.0e-11  # The velocity set where the MLT is skipped (cm/s; 1.0D-11, lines 99 and 186).
A3_BIG = 1.0e3  # Above this A3, the cubic's first guess is A3**(-1/3) (1.0D+3, line 172).
N_NEWTON = 25  # The cubic's Newton iterations at most (DO 10 ITER = 1,25, line 173).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def tpgrad_cubic(a1: float, phi2: float, phiphi: float, cc13: float) -> tuple[float, float, float, bool]:
    """Solve the cubic A3 V^3 + V^2 + A1 V - 1 = 0 by Newton's method (Fortran lines 169–180).

    Parameters
    ----------
    a1 : float
        The cubic's A1 (line 156).
    phi2, phiphi : float
        PHI^2 and 1/(1 + CMIXL2 PHI^2), PHI the element's optical thickness.
    cc13 : float
        constants_mod's CC13, 1/3.

    Returns
    -------
    v : float
        The root (the last iterate without convergence).
    a3 : float
        The cubic's A3.
    vp : float
        The last Newton step's denominator, A1 + V (2 + 3 A3 V) at the last iterate but one.
    converged : bool
        Whether a step fell under VTOL within N_NEWTON iterations (GOTO 30).

    """
    v = 1.0 / a1
    a3 = 0.75 * phi2 * phiphi / a1
    a3p = 3.0 * a3
    if a3 > A3_BIG:
        v = a3**(-cc13)
    converged = False
    vp = 0.0
    for _it in range(N_NEWTON):  # loop 10
        v = min(v, 1.0)
        vp = a1 + v * (2.0 + v * a3p)
        vd = (-1.0 + v * (a1 + v * (1.0 + v * a3))) / vp
        vd = vd * (1.0 + vd * (1.0 + v * a3p) / vp)
        v = v - vd
        if abs(vd) < VTOL:
            converged = True
            break  # to label 30
    return v, a3, vp, converged


def tpgrad_derivs(qat: float, qap: float, dela: float, qod: float, qdt: float, qot: float, qdp: float, delr: float,
                  deldel: float, cmixl2: float, phi2: float, phiphi: float, qcpt: float, qcpp: float, qdtt: float,
                  qdtp: float, a1: float, a3: float, v: float, vp: float, ddel: float,
                  dele: float, spfac: float, dspft: float) -> tuple[float, float, float]:
    """The convective gradient's logarithmic derivatives in T, P, and r (Fortran lines 206–235).

    Parameters
    ----------
    qat, qap, dela, qod, qdt, qot, qdp, qcpt, qcpp, qdtt, qdtp : float
        tpgrad's arguments of the same names (the equation of state's and the opacity's derivatives).
    delr, deldel : float
        The radiative gradient and its excess over the adiabatic one.
    cmixl2 : float
        constants_mod's CMIXL2.
    phi2, phiphi : float
        As tpgrad_cubic's.
    a1, a3, v, vp : float
        The cubic's A1, A3, root, and last denominator (tpgrad_cubic).
    ddel, dele : float
        The superadiabatic excess V (V + A1) DELDEL and the gradient DELA + DDEL.
    spfac, dspft : float
        The spot factor S that divides DELR in DELDEL, and d ln S/d ln T (1 and 0 without spots).

    Returns
    -------
    qact, qacp, qacr : float
        dlog del/dlog T, dlog del/dlog P, and dlog del/dlog r.

    """
    qdelat = qat * dela
    qdelap = qap * dela
    tempot = qod * qdt + qot
    tempop = qod * qdp
    # The derivatives of the spotted DELR/S that DELDEL holds (YREC's fix of tpgrad.f bug 2: of DELR).
    qddelt = ((-4.0 + tempot - dspft) * delr / spfac - qdelat) / deldel
    qddelp = ((+1.0 + tempop) * delr / spfac - qdelap) / deldel
    temp1 = 2.0 * cmixl2 * phi2 * phiphi
    qa1t = (tempot * (1.0 - temp1) - qcpt
            - 0.5 * (qdt + qddelt + qdtt / qdt) + 3.0)
    qa1p = (tempop * (1.0 - temp1) - temp1 - qcpp
            - 0.5 * (qdp + qddelp + qdtp / qdt) + 0.5)
    qa1r = -2.0 * temp1 + 2.0
    qa3t = 2.0 * phiphi * tempot - qa1t
    qa3p = 2.0 * phiphi * (1.0 + tempop) - qa1p
    qa3r = 4.0 * phiphi - qa1r
    temp1 = a1 * v
    temp2 = a3 * v * v * v
    temp3 = 1.0 / vp
    qvt = -(temp1 * qa1t + temp2 * qa3t) * temp3
    qvp = -(temp1 * qa1p + temp2 * qa3p) * temp3
    qvr = -(temp1 * qa1r + temp2 * qa3r) * temp3
    temp1 = deldel * (a1 + v + v)
    temp2 = deldel * a1 * v
    deli = 1.0 / dele
    qact = (qdelat + qddelt * ddel + temp1 * qvt + temp2 * qa1t) * deli
    qacp = (qdelap + qddelp * ddel + temp1 * qvp + temp2 * qa1p) * deli
    qacr = (temp1 * qvr + temp2 * qa1r) * deli
    return qact, qacp, qacr


_tpgrad_cubic_nb = accel.njit(tpgrad_cubic, _nrt=False)
_tpgrad_derivs_nb = accel.njit(tpgrad_derivs, _nrt=False)


def tpgrad(tl: float, t: float, pl: float, p: float, d: float, rl: float, sl: float, b: float, o: float, qdt: float,
           qdp: float, qot: float, qod: float, qcp: float, dele: float, delr: float, dela: float, qdtt: float,
           qdtp: float, qat: float, qap: float, qact: float, qacp: float, qacr: float, qcpt: float, qcpp: float,
           vel: float, lderiv: bool, lconv: bool, fpl: float, ftl: float, teffl: float, cmixl: float) -> tuple[float,
           float, float, float, float, float, bool]:
    """Decide whether a point is convective and give its temperature
    gradient: the radiative gradient, the Schwarzschild test against the
    adiabatic one, and in convective regions the mixing-length cubic for
    the actual gradient and the convective velocity; with lderiv, the
    gradient's logarithmic derivatives for the Henyey solution.

    Translates: tpgrad.f#TPGRAD (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    tl, t, pl, p, d, rl, sl : float
        log T, T (K), log P, P (cgs), rho (g/cm^3), log r, and log m.
    b : float
        L/Lsun.
    o : float
        The opacity.
    qdt, qdp, qot, qod, qcp : float
        -delta and dlog rho/dlog P, the opacity's derivatives, c_P.
    dele, delr : float
        Output only (dele is the Fortran's DEL).
    dela : float
        nabla_ad.
    qdtt, qdtp, qat, qap, qcpt, qcpp : float
        The derivatives of qdt, dela, and qcp in log T and log P.
    qact, qacp, qacr : float
        The gradient's derivatives, kept where the Fortran does not set them.
    vel : float
        Output only.
    lderiv : bool
        Whether the derivatives are wanted (the Henyey solution).
    lconv : bool
        Output only.
    fpl, ftl : float
        The rotation factors.
    teffl : float
        log Teff (the spots' correction).
    cmixl : float
        The mixing length in pressure scale heights.

    Returns
    -------
    dele, delr, qact, qacp, qacr, vel : float
        The gradient, the radiative gradient, the derivatives, and the convective velocity (cm/s).
    lconv : bool
        Whether the point is convective.

    """

    c = constants_mod
    nml = nmlpar_mod

    if accel.USE_NUMBA:
        pualpha_mod.alfmlt = 0.0
        pualpha_mod.phmlt = 0.0
        pualpha_mod.cmxmlt = 0.0
        r = _tpgrad_nb(tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, dela, qdtt, qdtp, qat, qap, qact,
                       qacp, qacr, qcpt, qcpp, lderiv, fpl, ftl, cmixl, c.cln, c.clsunl, c.cgl, c.cdelrl, c.cmixl2,
                       c.cmixl3, c.cc13, nml.ladov, dpmix_mod.iovim, dpmix_mod.iov1, dpmix_mod.iov2, nml.tgcut,
                       teffl, nml.spotf, nml.spotx, nml.lsdepth)
        if r[7] == 0:
            return r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        # status 1: a stop or the cubic's non-convergence, whose messages the plain code writes

    # The pulsation output's MLT values, always zero (Fortran lines 77–79).
    pualpha_mod.alfmlt = 0.0
    pualpha_mod.phmlt = 0.0
    pualpha_mod.cmxmlt = 0.0

    # The radiative gradient and the Schwarzschild test (Fortran lines
    # 80–83).
    # Question (see the page): the margin 1e-6.
    delr = o * b * math.exp(c.cln * (pl - sl - 4.0 * tl + c.clsunl - c.cgl
                                     + c.cdelrl)) * ftl / fpl
    deldel = delr - dela
    if deldel <= DELDEL_MIN:
        # Radiative (adiabatic inside an adiabatic overshoot region)
        # (Fortran lines 84–92).
        lconv = False
        dele = delr
        vel = 0.0
        if (nml.ladov and dpmix_mod.iovim >= dpmix_mod.iov1
                and dpmix_mod.iovim <= dpmix_mod.iov2
                and dpmix_mod.iovim != -1):
            dele = dela
        return dele, delr, qact, qacp, qacr, vel, lconv  # label 200

    # Convective (Fortran lines 94–96).
    lconv = True
    dele = dela

    # Cores: no mixing-length theory (Fortran lines 97–107).
    # Question (see the page): skipping MLT in cores.
    if tl > nml.tgcut:
        vel = VEL_ADIABATIC
        if lderiv:
            qact = qat
            qacp = qap
            qacr = 0.0
        return dele, delr, qact, qacp, qacr, vel, lconv

    # Spots reduce the radiative flux in convective regions (G Somers 9/14)
    # (Fortran lines 108–145).
    # Question (see the page): delr itself and its derivatives are left
    # uncorrected.
    # Suspected bug (see the page): the radiative/convective test is made
    # without the correction, and a deldel the correction makes negative
    # stops the run below.
    if nml.spotf != 0.00:
        if nml.lsdepth:
            ateffl = teffl - 0.25 * math.log10(
                nml.spotf * nml.spotx**4.0 + 1.0 - nml.spotf)
            deepx = 1.0 - (1.0 - nml.spotx) * (10.0**ateffl) / (10.0**tl)
        else:
            deepx = nml.spotx
        deldel = delr / (nml.spotf * deepx**4.0 + 1.0 - nml.spotf) - dela
    # The spot factor S and d ln S/d ln T (with LSDEPTH, X depends on T), for the derivatives of DELDEL (YREC's fix of
    # tpgrad.f bug 2).
    spfac = 1.0
    dspft = 0.0
    if nml.spotf != 0.00:
        spfac = nml.spotf * deepx**4.0 + 1.0 - nml.spotf
        if nml.lsdepth:
            dspft = 4.0 * nml.spotf * (deepx * deepx * deepx) * (1.0 - deepx) / spfac

    # Gravity, the scale height and the element's optical thickness (Fortran
    # lines 146–150).
    # Question (see the page): which variant of the theory.
    g = math.exp(c.cln * (c.cgl + sl - rl - rl))
    presht = p / (d * g)
    phi = cmixl * d * o * presht
    phi2 = phi * phi
    phiphi = 1.0 / (1.0 + c.cmixl2 * phi2)

    # Solve the cubic a3 v^3 + v^2 + a1 v - 1 = 0: a1, or a stop on a
    # negative square root (Fortran lines 151–168).
    test = deldel * g * (-qdt) / presht
    if test > 0.0:
        a1 = c.cmixl3 * phiphi * ((t * t) * t) * o / (qcp * math.sqrt(test))   # T**3 as gfortran: (T*T)*T
    else:
        print(f"***WARNING***\nTPGRAD TRIED TO TAKE SQUARE ROOT"
              f" OF NEGATIVE NUMBER - RUN ENDED\n"
              f" DELDEL {deldel:12.3E} QDT {qdt:12.3E} DISC. {test:12.3E}")
        print("".join(f"{v:12.3E}" for v in
                      (o, b, pl, sl, tl, ftl, fpl, delr, dela, rl)))
        raise SystemExit(912)

    # The Newton iteration (Fortran lines 169–180).
    v, a3, vp, converged = tpgrad_cubic(a1, phi2, phiphi, c.cc13)

    # No convergence: assume adiabatic convection (Fortran lines 181–193).
    if not converged:
        iounits_mod.write(iounits_mod.ishort,
                          f" -----CUBIC NON-CONVERGENCE(PL,TL,CAPPA,CP,QDT)="
                          f"{pl:10.6f}{tl:10.6f}\n"
                          f"{o:12.6E}{qcp:12.6E}{qdt:12.6E}")  # format 20
        # Assume adiabatic convection.
        vel = 1.0e-11
        if lderiv:
            qact = qat
            qacp = qap
            qacr = 0.0
        return dele, delr, qact, qacp, qacr, vel, lconv

    # label 30: the gradient (Fortran lines 194–195).
    ddel = deldel * v * (v + a1)
    dele = dela + ddel

    # The convective velocity; its radicand is positive, since a
    # non-positive test above stopped (MHP 10/30/26) (Fortran lines
    # 196–203).
    vel = v * math.sqrt(g * (-qdt) * (cmixl * cmixl) * presht * deldel / 8.0)
    delpm = dele - v * v * deldel  # noqa: F841  (unused in the Fortran too)
    rrr = 10.0**rl  # noqa: F841  (unused in the Fortran too)

    # Derivatives of the convective gradient (Fortran lines 204–236).
    if lderiv:
        qact, qacp, qacr = tpgrad_derivs(qat, qap, dela, qod, qdt, qot, qdp, delr, deldel, c.cmixl2, phi2, phiphi,
                                         qcpt, qcpp, qdtt, qdtp, a1, a3, v, vp, ddel, dele, spfac, dspft)

    return dele, delr, qact, qacp, qacr, vel, lconv  # label 200


@accel.njit(_nrt=False)
def _tpgrad_nb(tl: float, t: float, pl: float, p: float, d: float, rl: float, sl: float, b: float, o: float,
               qdt: float, qdp: float, qot: float, qod: float, qcp: float, dela: float, qdtt: float, qdtp: float,
               qat: float, qap: float, qact: float, qacp: float, qacr: float, qcpt: float, qcpp: float, lderiv: bool,
               fpl: float, ftl: float, cmixl: float, cln: float, clsunl: float, cgl: float, cdelrl: float,
               cmixl2: float, cmixl3: float, cc13: float, ladov: bool, iovim: int, iov1: int, iov2: int,
               tgcut: float, teffl: float, spotf: float, spotx: float, lsdepth: bool) -> tuple:
    """tpgrad's kernel (Fortran lines 80–235), the spots' correction included (lines 108–145; teffl and nmlpar_mod's
    SPOTF, SPOTX, LSDEPTH passed in), its module scalars passed in (docs/conventions.md, Numba), callable from other
    kernels. Returns (dele, delr, qact, qacp, qacr, vel, lconv, status): status 1 where the plain code must run
    instead (the negative square root's stop, the cubic's non-convergence)."""
    delr = o * b * math.exp(cln * (pl - sl - 4.0 * tl + clsunl - cgl + cdelrl)) * ftl / fpl
    deldel = delr - dela
    if deldel <= DELDEL_MIN:
        dele = delr
        if ladov and iovim >= iov1 and iovim <= iov2 and iovim != -1:
            dele = dela
        return dele, delr, qact, qacp, qacr, 0.0, False, 0
    dele = dela
    if tl > tgcut:
        if lderiv:
            qact = qat
            qacp = qap
            qacr = 0.0
        return dele, delr, qact, qacp, qacr, VEL_ADIABATIC, True, 0
    if spotf != 0.0:  # the spots (Fortran lines 127–135), as the plain code: scalar pow and log10, as gfortran calls
        if lsdepth:
            ateffl = teffl - 0.25 * math.log10(spotf * spotx**4.0 + 1.0 - spotf)
            deepx = 1.0 - (1.0 - spotx) * (10.0**ateffl) / (10.0**tl)
        else:
            deepx = spotx
        deldel = delr / (spotf * deepx**4.0 + 1.0 - spotf) - dela
    spfac = 1.0  # the spot factor and d ln S/d ln T (YREC's fix of tpgrad.f bug 2, as the plain code)
    dspft = 0.0
    if spotf != 0.0:
        spfac = spotf * deepx**4.0 + 1.0 - spotf
        if lsdepth:
            dspft = 4.0 * spotf * (deepx * deepx * deepx) * (1.0 - deepx) / spfac
    g = math.exp(cln * (cgl + sl - rl - rl))
    presht = p / (d * g)
    phi = cmixl * d * o * presht
    phi2 = phi * phi
    phiphi = 1.0 / (1.0 + cmixl2 * phi2)
    test = deldel * g * (-qdt) / presht
    if not test > 0.0:
        return dele, delr, qact, qacp, qacr, 0.0, True, 1
    a1 = cmixl3 * phiphi * ((t * t) * t) * o / (qcp * math.sqrt(test))
    v, a3, vp, converged = _tpgrad_cubic_nb(a1, phi2, phiphi, cc13)
    if not converged:
        return dele, delr, qact, qacp, qacr, 0.0, True, 1
    ddel = deldel * v * (v + a1)
    dele = dela + ddel
    vel = v * math.sqrt(g * (-qdt) * (cmixl * cmixl) * presht * deldel / 8.0)
    if lderiv:
        qact, qacp, qacr = _tpgrad_derivs_nb(qat, qap, dela, qod, qdt, qot, qdp, delr, deldel, cmixl2, phi2, phiphi,
                                             qcpt, qcpp, qdtt, qdtp, a1, a3, v, vp, ddel, dele, spfac, dspft)
    return dele, delr, qact, qacp, qacr, vel, True, 0


# --- The kernel's settings as one named tuple, for the chains ----------------------------------------------------
#
# The compiled chains (coefft's loop, qenv's kernel) call the gradient as `convection_point(tl, ..., qcpt, qcpp,
# lderiv, fpl, ftl, cmixl, iovim, data)`: the translated routine's own binding is _tpgrad_point below; the convection
# family binds its own static method instead (hook.py, the generated chains). `data` holds the settings _tpgrad_nb
# takes after IOVIM: constants_mod's CLN, CLSUNL, CGL, CDELRL, CMIXL2, CMIXL3, CC13; nmlpar_mod's LADOV, TGCUT, SPOTF,
# SPOTX, LSDEPTH (the spots); dpmix_mod's IOV1, IOV2; and TEFFL, the chain's log Teff, which the spots read
# (set by families.convection_args from the chain's caller; a 31st argument of `convection_point` would make CPython
# compile its calls with *args, which Numba cannot inline). No saved state.

CONVECTION_FIELDS = ("cln", "clsunl", "cgl", "cdelrl", "cmixl2", "cmixl3", "cc13", "ladov", "iov1", "iov2", "tgcut",
                     "spotf", "spotx", "lsdepth", "teffl")
ConvectionData = collections.namedtuple("ConvectionData", CONVECTION_FIELDS)


def data_in(teffl: float = 0.0) -> ConvectionData:
    """_tpgrad_nb's settings after IOVIM, from the modules (no saved state: nothing to write back), and teffl, log Teff
    as the chain's caller passes it (read only with spots; families.convection_args sets it)."""
    c = constants_mod
    nml = nmlpar_mod
    return ConvectionData(float(c.cln), float(c.clsunl), float(c.cgl), float(c.cdelrl), float(c.cmixl2),
                          float(c.cmixl3), float(c.cc13), bool(nml.ladov), int(dpmix_mod.iov1), int(dpmix_mod.iov2),
                          float(nml.tgcut), float(nml.spotf), float(nml.spotx), bool(nml.lsdepth), float(teffl))


@accel.njit(inline="always", _nrt=False)
def _tpgrad_point(tl: float, t: float, pl: float, p: float, d: float, rl: float, sl: float, b: float, o: float,
                  qdt: float, qdp: float, qot: float, qod: float, qcp: float, dela: float, qdtt: float, qdtp: float,
                  qat: float, qap: float, qact: float, qacp: float, qacr: float, qcpt: float, qcpp: float,
                  lderiv: bool, fpl: float, ftl: float, cmixl: float, iovim: int, cd: ConvectionData) -> tuple:
    """tpgrad's kernel on data_in()'s tuple: (dele, delr, qact, qacp, qacr, vel, lconv, status), as _tpgrad_nb."""
    return _tpgrad_nb(tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, dela, qdtt, qdtp, qat, qap, qact, qacp,
                      qacr, qcpt, qcpp, lderiv, fpl, ftl, cmixl, cd.cln, cd.clsunl, cd.cgl, cd.cdelrl, cd.cmixl2,
                      cd.cmixl3, cd.cc13, cd.ladov, iovim, cd.iov1, cd.iov2, cd.tgcut, cd.teffl, cd.spotf, cd.spotx,
                      cd.lsdepth)
