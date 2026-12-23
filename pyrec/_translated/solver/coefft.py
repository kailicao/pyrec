"""Python version of coefft.f (YREC 7be4133 with its pull requests' fixes): the structure equations and
their derivatives at every point, for the Henyey solution.

Functions
---------
coefft : The equations at every point (the routine; its loop over the points in one kernel when
    accel.USE_NUMBA and kernel_ok()).
_point : One point of the loop, the plain code (from a stage, where the kernel stopped).
kernel_ok : Whether the kernel serves the run's settings.
_kernel : The kernel from a point, the module state passed in and written back.
_eos_tail : eqstat2's wrapper's work after its kernel, for a point the kernel stopped at.
_eos_to_buf : eqstat2's 22 values into the shared buffer (compiled).
_coefft_nb : The kernel: _point's operations over the points, compiled.

Constants
---------
JSON : The arrays' declared size (dimensions_mod).
NCS : The values carried from one point to the next (cs).
YEAR_S, YEAR_S_INV : The year in seconds and its inverse, as the Fortran writes them.

Variables
---------
eg, qed, qet : The Fortran's SAVE'd locals.
hr1-hr13, hf1, hf2 : ENGEB's per-point rates (local arrays in the Fortran).
_buf, _ist, _fst, _ga, _guess : The kernel's state and result buffers, reused at each call.
test_stop : For the tests, (point, stage) where the kernel stops as if a callee had sent the point back.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec._translated.opacity import alot06_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.opacity import condopacp as condopacp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.convection import dpmix_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import eqrelv as eqrelv_mod
from pyrec._translated.eos import eqsaha as eqsaha_mod
from pyrec._translated.eos import eqstat as eqstat_mod
from pyrec._translated.eos import eqstat2 as eqstat2_mod
from pyrec._translated.eos import esac06 as esac06_mod
from pyrec._translated.network import fluxes_mod
from pyrec._translated.opacity import getopal95 as getopal95_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.opacity import llot95_mod
from pyrec._translated.opacity import llot95a_mod
from pyrec._translated.mass_loss import masschg2_mod
from pyrec._translated.opacity import newopac_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.convection import pualpha_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.io import pulse2_mod
from pyrec._translated.solver import reduce as reduce_mod
from pyrec._translated.rotation import rotder_mod
from pyrec._translated.rotation import roten_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.eos import scveos_mod
from pyrec._translated.io import sound_mod
from pyrec._translated.eos.eqscve import eqscve
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec._translated.eos.eqstat2 import _eos_point as eos_point  # the chains' EOS (hook.py)
from pyrec.support import hook as families
# the chains' opacity (hook.py)
from pyrec._translated.opacity.getopac import _getopac_point as opacity_point
from pyrec._translated.network.engeb import _engeb_point as network_point  # the chains' energy generation
from pyrec._translated.network.engeb import _engeb_serves as network_serves  # its fast-path test
from pyrec._translated.solver.reduce import _reduce_nb, reduce
# the chains' gradient
from pyrec._translated.convection.tpgrad import _tpgrad_point as convection_point

JSON = dimensions_mod.json

# COEFFT has SAVE (Fortran lines 138–146). The nuclear terms EG are set
# only at points above TCUT(1), but read at every point not below it (SEG
# with HT = TCUT(1) exactly), where they keep the values of the last point
# that set them, in this call or an earlier one. Suspected bug (see the
# page). QED and QET are zeroed at each point below the cutoff (since
# 7be4133).
eg = np.zeros(7)
qed = 0.0
qet = 0.0
# ENGEB's per-point rates (local arrays in the Fortran, filled at IU).
hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, \
    hf1, hf2 = (np.zeros(JSON + 1) for _ in range(15))

# The loop's values carried from one point to the next (the previous
# point's equations QP0 ... QLT0, then QDT and QDP, which EQSTAT reads as
# starting values, then D, QCP, DELA, and the second derivatives QDTT ... QCPP,
# which EQRELV leaves as COEFFT passes them when it does not converge), in one
# array that the plain code and the kernel share.
NCS = 26
_cs = np.zeros(NCS)  # SAVE'd in the Fortran (coefft.f line 146), so kept from call to call; zero before the first
YEAR_S = 3.1558e7  # s: the one-year floor of the time step (Fortran line 168).
YEAR_S_INV = 3.1688e-8  # 1/s: the year's inverse, as written (Fortran line 169).


def coefft(delts: float, m: int, hd: np.ndarray, hha: np.ndarray, hhb: np.ndarray, hhc: np.ndarray, hl: np.ndarray,
           hmax: np.ndarray, hp: np.ndarray, hpp: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs1: np.ndarray,
           hs2: np.ndarray, ht: np.ndarray, htt: np.ndarray, hcomp: np.ndarray, lc: np.ndarray, tlumx: np.ndarray,
           latmo: bool, lderiv: bool, lmix: bool, locond: bool, ksaha: int, fp: np.ndarray, ft: np.ndarray,
           hkerot: np.ndarray, hkeroto: np.ndarray, jenv: int, teffl: float, cmixl: float,
           ieosnan: int) -> tuple[bool, bool, bool, bool, int, int]:
    """For each point: the equation of state, opacity, temperature gradient
    and nuclear energy; the structure equations and their derivatives,
    passed to REDUCE (the central conditions at point 1); the luminosity by
    source; and per-point physics stored for output and other routines.

    Translates: coefft.f#COEFFT (7be4133 with its pull requests' fixes)

    Arrays have index 0 unused and are changed in place.

    Parameters
    ----------
    delts : float
        The time step (s).
    m : int
        The number of points.
    hd, hl, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, L/L_sun, log P, log r, log m, and log T.
    hha : np.ndarray, shape: `(5, 3, JSON + 1)`, dtype: ``float64``
        The eliminated coefficients (REDUCE).
    hhb : np.ndarray, shape: `(5, JSON + 1)`, dtype: ``float64``
        The right-hand sides (REDUCE).
    hhc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The gravothermal energy.
    hmax : np.ndarray, shape: `(5,)`, dtype: ``float64``
        The largest residuals (REDUCE).
    hpp, hs1, hs2, htt : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The change of log P over the step, the mass at each point and in each shell, and the change of log T.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition, hcomp[species, point].
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        Set: convective or not.
    tlumx : np.ndarray, shape: `(9,)`, dtype: ``float64``
        Set: the luminosity by source, tlumx[1..8].
    latmo, lderiv, lmix, locond : bool
        Set here (passed in with any value).
    ksaha : int
        The EOS's KSAHA.
    fp, ft : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotational factors.
    hkerot, hkeroto : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotational kinetic energies.
    jenv : int
        The base of the convective envelope.
    teffl, cmixl : float
        log Teff; the mixing length.
    ieosnan : int
        Set here (passed in with any value).

    Returns
    -------
    latmo, lderiv, lmix, locond : bool
        The flags set here.
    ksaha : int
        The EOS's KSAHA.
    ieosnan : int
        The first shell where the equation of state gave a NaN density or adiabatic gradient, where the loop ended;
        0 if none; minus the shell where a network or opacity family of the user's could not evaluate the point.

    With Numba (accel.USE_NUMBA), the loop over the points runs in one
    kernel (_coefft_nb) where the case allows it (kernel_ok); a point the
    kernel does not cover (a path outside its callees' kernels, a message
    to write) is done here, by _point, and the kernel resumes at the next.

    """

    nml = nmlpar_mod
    fxion = np.zeros(4)
    # The previous point's equations, for REDUCE (set at point 1 first), and
    # EQSTAT's results that a failed EQRELV leaves as they were: at point 1,
    # the last point's of the call before (COEFFT's locals are SAVE'd).
    cs = _cs

    # Zero the solar neutrino fluxes (Fortran lines 148–155).
    if nml.lsnu:
        for j in range(1, 11):
            fluxes_mod.fluxtot[j] = 0.0

    # The flags, and the time step's inverse (Fortran lines 156–170).
    locond = True
    lderiv = True
    latmo = False
    lmix = False
    lntrpy = delts > 0.0
    deltsi = time = timei = 0.0
    if lntrpy:
        deltsi = 1.0 / delts
        time = YEAR_S
        timei = YEAR_S_INV

    # Fortran lines 171–173.
    for j in range(1, 9):
        tlumx[j] = 0.0

    args = (delts, hd, hha, hhb, hhc, hl, hmax, hp, hpp, hr, hs, hs1, hs2, ht, htt, hcomp, lc, tlumx, lderiv, latmo,
            locond, fp, ft, hkerot, hkeroto, jenv, teffl, cmixl, lntrpy, deltsi, time, timei, fxion, cs)
    if accel.USE_NUMBA and kernel_ok():
        im = 1
        while im <= m:
            stage, im, ksaha = _kernel(im, m, ksaha, args)
            if stage == 0:
                break
            ksaha, failed = _point(im, ksaha, args, stage)
            if failed:
                return latmo, lderiv, lmix, locond, ksaha, failed * im
            im += 1
    else:
        for im in range(1, m + 1):  # label 30
            ksaha, failed = _point(im, ksaha, args)
            if failed:
                return latmo, lderiv, lmix, locond, ksaha, failed * im
    return latmo, lderiv, lmix, locond, ksaha, 0


def _point(im: int, ksaha: int, args: tuple, stage: int = 1) -> tuple[int, int]:
    """One point of COEFFT's loop (Fortran lines 176–514), the plain code;
    from `stage` on when the kernel did the first part (2: the EOS, with a
    message or a status to handle here; 3: the EOS, normally, and the
    opacity's kernel stopped; 4: the EOS and the opacity, and TPGRAD's
    kernel, or the network family's, sent it to the plain code), the kernel's results in _buf.
    Returns KSAHA, and 0, or where the point ended early: 1 after an equation of state that gave a NaN, -1 at a point
    that a network family (families.PointFailure) or an opacity family (NaN) of the user's could not evaluate.

    """

    global qed, qet
    (delts, hd, hha, hhb, hhc, hl, hmax, hp, hpp, hr, hs, hs1, hs2, ht, htt, hcomp, lc, tlumx, lderiv, latmo, locond,
     fp, ft, hkerot, hkeroto, jenv, teffl, cmixl, lntrpy, deltsi, time, timei, fxion, cs) = args
    c = constants_mod
    nml = nmlpar_mod
    s = scrtch_mod
    (qp0, qpr0, qpp0, qt0, qtr0, qtl0, qtp0, qtt0, qr0, qrr0, qrp0, qrt0, ql0, qlp0, qlt0, qdt, qdp, d, qcp, dela, qdtt,
     qdtp, qat, qap, qcpt, qcpp) = cs.tolist()

    # Local variables for the physics routines (Fortran lines 176–205).
    thl = 0.0
    sl = hs[im]
    tl = ht[im]
    pl = hp[im]
    rl = hr[im]
    b = hl[im]
    x = hcomp[1, im]
    z = hcomp[3, im]
    iu = im
    dl = hd[im]
    fpl = fp[im]
    ftl = ft[im]

    if stage <= 1:
        # Debye-Hueckel composition (Fortran lines 206–215).
        if nml.ldh:
            debhu_mod.xxdh = hcomp[1, im]
            debhu_mod.yydh = hcomp[2, im] + hcomp[4, im]
            debhu_mod.zzdh = hcomp[3, im]
            debhu_mod.zdh[1] = hcomp[5, im] + hcomp[6, im]
            debhu_mod.zdh[2] = hcomp[7, im] + hcomp[8, im]
            debhu_mod.zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]

        # The equation of state, the opacity and the gradient (Fortran lines
        # 216–235). D, QCP, DELA, and the second derivatives go in as the
        # previous point left them, COEFFT's variables in the Fortran: EQRELV
        # returns them unchanged when it does not converge (and eqstat's
        # numerical derivatives start from D).
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
         qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
            tl, 0.0, pl, 0.0, dl, d, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
            0.0, 0.0, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp,
            lderiv, latmo, ksaha)
    else:
        if stage == 2:
            _eos_tail(tl, pl, x, z, fxion)
            fl = int(_buf[24])
            if fl & 32:
                # EQRELV failed in the fully ionized branch: COEFFT's second derivatives stay, and D unless OPAL
                # 2006 then set it (the kernel's flags 32 and 64; QCP and DELA went in, as the kernel's comment says).
                if not fl & 64:
                    _buf[3] = d
                _buf[15:21] = (qdtt, qdtp, qat, qap, qcpt, qcpp)
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
         qcpp) = _buf[:21].tolist()
        ksaha = int(_buf[21])
    # An iterate the equation of state cannot evaluate (a shell with no gas pressure, for one) gives a NaN density
    # or adiabatic gradient: the loop ends here and COEFFT returns the shell in IEOSNAN, so that CRRECT ends the
    # iteration as failed and MAIN retries the step (the step retry; the NaN used to reach TPGRAD, which stops the
    # run).
    if not (dl == dl and dela == dela):
        cs[15:] = (qdt, qdp, d, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp)    # SAVE'd: the next call's point 1
        return ksaha, 1
    if stage <= 3:
        if stage == 3:
            # The opacity's kernel stopped (condopacp): the plain code, as getopac itself does.
            accel.USE_NUMBA = False
            try:
                o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, np.ascontiguousarray(hcomp[:, im]), fxion)
            finally:
                accel.USE_NUMBA = accel.HAVE_NUMBA
        else:
            # The installed opacity family's plain code (the default's: the translated getopac).
            o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, np.ascontiguousarray(hcomp[:, im]), fxion)
    else:
        o, ol, qod, qot = _buf[28:32].tolist()
    if o != o and families.opacity_everywhere():      # never YREC's opacity: a family of the user's failed here
        return ksaha, -1
    dpmix_mod.iovim = im
    (dele, delr, qact, qacp, qacr, vel, lconv) = families.convection().plain(  # the convection family's
        tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, 0.0,
        0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
        0.0, lderiv, False, fpl, ftl, teffl, cmixl)
    hd[im] = dl

    # The structure equations (d/d ln m) and their derivatives (Fortran
    # lines 236–282).
    qtemp = c.c4pil + rl + rl + rl
    qr = math.exp(c.cln * (sl - dl - qtemp))
    qrr = -qr - qr - qr
    qrp = -qr * qdp
    qrt = -qr * qdt
    # Question (see the page): f_P and f_T held constant in the
    # derivatives (QFPR, QFTR omitted); f_T enters through TPGRAD.
    qp = -math.exp(c.cln * (c.cgl + sl + sl - pl - qtemp - rl)) * fp[im]
    qpr = -qp - qp - qp - qp
    qpp = -qp
    lc[im] = lconv
    qt = dele * qp
    qtr = -qt - qt - qt - qt
    if not lconv:
        qtl = c.clni * qt / b
        qtp = qt * qod * qdp
        qtt = qt * (-4.0 + qot + qod * qdt)
    else:
        qtl = 0.0
        qtp = qt * (-1.0 + qacp)
        qtt = qt * qact
        qtr = qtr + qt * qacr
    # QP, QT and QTL are members of PULSE2_MOD in the Fortran, so COEFFT
    # overwrites the envelope's values there (see pulse2_mod's page).
    pulse2_mod.qp = qp
    pulse2_mod.qt = qt
    pulse2_mod.qtl = qtl

    # The luminosity equation, and the epsilon derivatives zero below the
    # burning cutoff (Fortran lines 283–291).
    ql = 0.0
    qlt = 0.0
    qlp = 0.0
    qed = 0.0
    qet = 0.0

    # Nuclear energy above TCUT(1) (Fortran lines 292–331).
    if tl > nml.tcut[1]:
        try:
            (egg11, egg22, egg33, egg44, egg55, qed, qet, sum1, be7mfloc,
             ealpca, enu) = families.network().plain(    # the installed network family's plain code
                dl, tl, hcomp, iu, (hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2))
        except families.PointFailure:                    # never YREC's network: the step is retried, as for a NaN above
            return ksaha, -1
        e = sum1
        eg[1] = egg11
        eg[2] = egg22
        eg[3] = egg33
        eg[4] = egg44
        eg[5] = egg55
        eg[6] = enu
        eca = ealpca
        if nml.lsnu:
            for j in range(1, 11):
                fluxes_mod.fluxtot[j] += fluxes_mod.flux[j] * hs2[im]
        for j in range(1, 7):  # label 20
            tlumx[j] = tlumx[j] + (hs2[im] / c.clsun) * eg[j]
            thl = thl + (hs2[im] / c.clsun) * eg[j]
        tlumx[8] = tlumx[8] + (hs2[im] / c.clsun) * eca
        thl = thl + (hs2[im] / c.clsun) * eca
        ql = e
        qlt = qlt + qet + qed * qdt
        qlp = qlp + qed * qdp

    # Gravothermal energy (Fortran lines 332–379).
    if lntrpy:
        dt = deltsi
        # Accretion: points at and above JENV add DLOGT, DLOGP.
        # Question (see the page): accretion entropy.
        if nml.lmdot and nml.dmdt0 > 0.0:
            if im >= jenv:
                httt = htt[im] + masschg2_mod.dlogt
                hppp = hpp[im] + masschg2_mod.dlogp
            else:
                httt = htt[im]
                hppp = hpp[im]
        else:
            httt = htt[im]
            hppp = hpp[im]
        # Question (see the page): a one-year floor, hard-coded.
        if hcomp[1, im] > 0.01 and delts < time:
            dt = timei
        entr1 = p * qdt / d
        entr2 = entr1 / dela
        entr = (entr2 * httt - entr1 * hppp) * c.cln
        entr3 = entr2 * c.cln * httt
        egrav = dt * entr
        hhc[im] = egrav
        tlumx[7] = tlumx[7] + (hs2[im] / c.clsun) * egrav
        ql = ql + egrav
        # ENTR carries the factor QDT, so its log partials need
        # QDTP/QDT and QDTT/QDT (since 7be4133).
        qlp = qlp + dt * (entr * (1.0 - qdp + qdtp / qdt) - entr1
                          - entr3 * qap)
        qlt = qlt + dt * (entr * (-qdt + qdtt / qdt) + entr2
                          - entr3 * qat)
        if nml.lrot:
            roten_mod.derot[im] = (dt * (hkerot[im] - hkeroto[im])
                                   / hs2[im])
            ql = ql - roten_mod.derot[im]

    # Fortran lines 380–383.
    cccql = c.clnsun * hs1[im]
    ql = cccql * ql
    qlp = cccql * qlp
    qlt = cccql * qlt

    # REDUCE for each pair of points; the central conditions at 1
    # (Fortran lines 384–398).
    if im > 1:
        im1 = im
        reduce(im1, hha, hhb, hl, hmax, hp, hr, hs, ht, qp0, qp, qpr0,
               qpr, qpp0, qpp, qt0, qt, qtr0, qtr, qtl0, qtl, qtp0, qtp,
               qtt0, qtt, qr0, qr, qrr0, qrr, qrp0, qrp, qrt0, qrt, ql0,
               ql, qlp0, qlp, qlt0, qlt)
    else:
        hha[3, 1, 1] = c.cc13 * qdp
        hha[3, 2, 1] = c.cc13 * qdt
        hhb[3, 1] = -c.cc13 * (c.c4pi3l + dl - sl) - rl
        hha[4, 1, 1] = -qlp
        hha[4, 2, 1] = -qlt
        hhb[4, 1] = c.clni * ql - b

    # This point's equations, for the next (Fortran lines 399–413).
    cs[:] = (qp, qpr, qpp, qt, qtr, qtl, qtp, qtt, qr, qrr, qrp, qrt, ql, qlp, qlt, qdt, qdp, d, qcp, dela, qdtt, qdtp,
             qat, qap, qcpt, qcpp)

    # Per-point physics for output and other routines (Fortran lines
    # 414–464).
    s.svel[im] = vel
    # Suspected bug (see the page): EG is stale at HT = TCUT(1) exactly.
    if ht[im] < nml.tcut[1]:
        s.sesum[im] = 0.0
        s.seg[7, im] = hhc[im]
        for j in range(1, 7):
            s.seg[j, im] = 0.0
    else:
        s.sesum[im] = eg[1] + eg[2] + eg[3] + eg[4] + eg[5]
        s.seg[6, im] = eg[6]
        s.seg[7, im] = hhc[im]
        if s.sesum[im] > 1.0e-22:
            esumi = 1.0 / s.sesum[im]
        else:
            esumi = 0.0
        for j in range(1, 6):
            s.seg[j, im] = eg[j] * esumi
    s.sbeta[im] = beta
    s.seta[im] = eta
    s.locons[im] = locond
    s.so[im] = o
    s.sdel[1, im] = delr
    s.sdel[2, im] = dele
    s.sdel[3, im] = dela
    for j in range(1, 4):
        s.sfxion[j, im] = fxion[j]
    s.svel[im] = vel
    s.scp[im] = qcp

    # Gamma_1, always (for the sound speed and pulsation output) (JVS
    # 01/11) (Fortran lines 465–482).
    chrh = 1.0 / qdp
    cht = -chrh * qdt
    cv = qcp - math.exp(c.cln * (hp[im] - hd[im] - ht[im])) * (cht * cht) / chrh
    sound_mod.gam1[im] = chrh * qcp / cv
    pulse1_mod.pqdp[im] = qdp
    pulse1_mod.pqdt[im] = qdt

    # With rotation (Fortran lines 485–499).
    if nml.lrot:
        rotder_mod.sqot[im] = qot
        if s.sesum[im] > 0.0:
            etot = s.sesum[im]
            egneut = s.seg[6, im] + s.seg[7, im]
            rotder_mod.fracnuc[im] = (etot - egneut) / etot
        else:
            rotder_mod.fracnuc[im] = 0.0
        rotder_mod.sqet[im] = qet

    # For the pulsation output (Fortran lines 500–514).
    if nml.lpulse:
        p1 = pulse1_mod
        p1.pqdp[im] = qdp
        p1.pqed[im] = qed
        p1.pqet[im] = qet
        p1.pqod[im] = qod
        p1.pqot[im] = qot
        p1.pqcp[im] = qcp
        p1.prmu[im] = rmu
        p1.pemu[im] = emu
        p1.pqdt[im] = qdt
    return ksaha, 0


# --- The Numba kernel: the loop over the points ----------------------------------------------------------------------
#
# _coefft_nb runs _point's operations for points start to m, calling the kernels of eqstat2 (the EOS compiled end to
# end), getopac, tpgrad, engeb, and reduce directly, so that a call of coefft costs one call of the kernel from
# Python. It covers the case of the solar run, with or without the pulsation output's per-point values (kernel_ok: no
# numerical EOS derivatives or rotation; spots and the neutrino losses above TCUT(5) included); at a point
# it does not cover it stops and returns the point and a stage, with what it has done of that point in _buf: 1 before
# the point (getopac's or the network's kernel would not serve it: getopac's fast_path); 2 after the EOS, when
# eqstat2's kernel has a message to write or a status to handle; 3 after the EOS, when getopac's kernel stopped; 4
# after the EOS and the opacity, when tpgrad's kernel sent the call to the plain code, or the network family's kernel
# reported that it does not serve the point (YREC's always does). _point then does the rest of
# the point in plain Python, and the kernel resumes at the next point. On every return the module scalars the kernel
# kept are written back (_kernel), so that the plain code sees them.

_buf = np.zeros(32)                      # a stopped point's results so far (stages 2-4)
_comp = np.zeros(16)                     # the point's composition (HCOMP's column), for eos_point
_ist = np.zeros(8, dtype=np.int64)       # integer state: idtscv, idp, k3, l2, iovim, and st[13:16]'s flags
_fst = np.zeros(8)                       # float state: xxdh, yydh, zzdh, qed, qet, pulse2's qp, qt, qtl
_ga = np.zeros(2, dtype=np.int64)        # getopac: alot06_mod's IT and ID
_guess = np.zeros(3, dtype=np.int64)     # getopac: condopacp's guesses
# For the tests: (point, stage) where the kernel stops as if its callees had sent the point to the plain code, so
# that the plain code's resumption is checked on the recorded calls; (-1, 0) otherwise.
test_stop = (-1, 0)


def kernel_ok() -> bool:
    """Whether the kernel serves this call: the installed EOS's and convection's `serves` (families.chains_serve: no
    numerical EOS derivatives for the defaults); the pulsation output's per-point values (LPULSE) and the rotation
    terms (LROT: DEROT in the luminosity equation, and SQOT, FRACNUC, SQET) are the kernel's."""
    return families.chains_serve()


def _kernel(start: int, m: int, ksaha: int, args: tuple) -> tuple[int, int, int]:
    """The kernel from point `start`, the module state passed in and written back: (stage, point, ksaha)."""
    global qed, qet
    (delts, hd, hha, hhb, hhc, hl, hmax, hp, hpp, hr, hs, hs1, hs2, ht, htt, hcomp, lc, tlumx, lderiv, latmo, locond,
     fp, ft, hkerot, hkeroto, jenv, teffl, cmixl, lntrpy, deltsi, time, timei, fxion, cs) = args
    c = constants_mod
    nml = nmlpar_mod
    dh = debhu_mod
    scv = scveos_mod
    m6 = eos06misc_mod
    cmp = comp_mod
    s = scrtch_mod
    ist, fst = _ist, _fst
    ist[:] = (scv.idtscv, scv.idp, m6.k3, m6.l2, dpmix_mod.iovim, 0, 0, 0)
    fst[:] = (dh.xxdh, dh.yydh, dh.zzdh, qed, qet, pulse2_mod.qp, pulse2_mod.qt, pulse2_mod.qtl)
    # getopac's state, as getopac.kernel passes it: the installed opacity family's data (hook.py).
    a = alot06_mod
    cm = condopacp_mod
    fam = families.opacity()
    gop = fam.kernel_args()
    # getopac.fast_path's tests that do not depend on the point.
    tgr = llot95a_mod.tgr
    opac = (nml.tmolmin, nml.tmolmax, nml.lalex06, a.ze, a.xe, cmp.zenv, nml.optol, newopac_mod.l2z, nml.lopal95,
            tgr[1], tgr[getopal95_mod.NUMT], acdpth_mod.ladon and acdpth_mod.lacout, llot95_mod.ztab,
            nml.lcondopacp, nml.lcondopacp and cm.krun != 12345, nml.lpurez, families.opacity_everywhere())
    netf = families.network()                     # the installed network family's data
    eng = netf.kernel_args()
    stage, im, ksaha, kssahax = families.chains()._coefft_nb(     # the installed families' chain
        start, m, ksaha, delts, hd, hha, hhb, hhc, hl, hmax, hp, hpp, hr, hs, hs1, hs2, ht, htt, hcomp, lc, tlumx,
        locond, fp, ft, jenv, teffl, cmixl, lntrpy, deltsi, time, timei, fxion, cs, eg,
        (hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2),
        (s.svel, s.sesum, s.seg, s.sbeta, s.seta, s.locons, s.so, s.sdel, s.sfxion, s.scp, sound_mod.gam1,
         pulse1_mod.pqdp, pulse1_mod.pqdt, fluxes_mod.fluxtot, fluxes_mod.flux),
        (nml.lpulse, pulse1_mod.pqed, pulse1_mod.pqet, pulse1_mod.pqod, pulse1_mod.pqot, pulse1_mod.pqcp,
         pulse1_mod.prmu, pulse1_mod.pemu, nml.lrot, hkerot, hkeroto, roten_mod.derot, rotder_mod.sqot,
         rotder_mod.fracnuc, rotder_mod.sqet),
        (c.cln, c.ca3, c.cgas, c.cmkh, c.clni, c.clsunl, c.cgl, c.cdelrl, c.cmixl2, c.cmixl3, c.cc13, c.c4pil, c.clsun,
         c.clnsun, c.c4pi3l, c.cc23, c.cavog),
        (nml.tscut, nml.ldifz, nml.lscv, nml.lopale06, nml.ldh, nml.etadh0, nml.etadh1, cmp.xenv, cmp.zenv,
         cmp.amuenv, dh.cdh),
        families.convection_args(teffl),          # the installed convection family's data
        (nml.tcut, nml.lsnu, nml.lmdot and nml.dmdt0 > 0.0, masschg2_mod.dlogt, masschg2_mod.dlogp),
        opac, gop, eng,
        reduce_mod.q, ist, fst, _buf, esac06_mod.eos_tuple(), eqstat2_mod.eq2_tuple(), test_stop[0], test_stop[1],
        families.eos().kernel_args(), families.saha_guess(), _comp)   # the EOS family's data, the Saha
                                                                      # guess, the composition's work array

    # Write back what the kernel kept: the module scalars of the points it did.
    netf.kernel_args_out(eng)                     # engeb's SAVE'd scalars, by the family
    fam.kernel_args_out(gop)                      # getopac's module scalars, by the family
    idtscv, idp, k3, l2, iovim, f13, f14, f15 = ist.tolist()
    scv.idtscv, scv.idp = idtscv, idp
    dpmix_mod.iovim = iovim
    dh.xxdh, dh.yydh, dh.zzdh, qed, qet, pulse2_mod.qp, pulse2_mod.qt, pulse2_mod.qtl = fst.tolist()
    if kssahax >= 0:
        eqstat_mod.kssahax = kssahax
    if im > start or stage >= 2:                  # tpgrad's kernel ran: its wrapper's zeros
        pualpha_mod.alfmlt = 0.0
        pualpha_mod.phmlt = 0.0
        pualpha_mod.cmxmlt = 0.0
    if f13 or f14 or f15:
        # esac06's module scalars, as the last call to set each left them (no messages: a call with any stopped
        # the kernel before its flags were merged here).
        st = esac06_mod.st
        st[12] = 0
        st[13] = f13
        st[14] = f14
        st[15] = f15
        esac06_mod.finish(0, 0.0, 0.0, 0.0)
    return stage, im, ksaha


def _eos_tail(tl: float, pl: float, x: float, z: float, fxion: np.ndarray) -> None:
    """What eqstat2's wrapper does after its kernel, for a point the coefft kernel stopped at (stage 2): the
    messages, scveos_mod's stencil, and esac06.finish, from the kernel's results in _buf (eqstat2._eqstat2_fast's
    lines, in its order). eqstat2's 22 values are left in _buf; the module scalars of the earlier points were
    written back by _kernel, and their esac06 flags merged into st."""
    r = _buf
    scv = scveos_mod
    flags = int(r[24])
    status, rlast, t6 = int(r[25]), float(r[26]), float(r[27])
    if flags & 1:
        fo = eqstat2_mod.fo
        # list-directed (eqstat2.f lines 159-162)
        iounits_mod.write(iounits_mod.ishort, " EQSTAT2: BETA is negative: TL,PL,BETA,1-BETA"
                                              + "".join(iounits_mod.list_real(v) for v in
                                                        (tl, pl, float(fo[0]), 1.0 - float(fo[0]))))
    if flags & 2:
        eqsaha_mod._failure(tl, pl)
    if flags & 4:
        eqrelv_mod._failure(tl, pl)
    if flags & 16:
        eqscve(tl, r[0], r[1], r[2], r[3], x, z, r[4], fxion, r[11], r[12], r[13], r[14], False)
        raise RuntimeError("eqstat2's kernel: eqscve stopped, the plain code did not")
    scv.idtscv, scv.idp = int(r[22]), int(r[23])
    st = esac06_mod.st
    if rlast != 0.0:
        esac06_mod.finish(status, x, t6, rlast)
    elif st[13] or st[14] or st[15]:              # only the earlier points' flags, merged by the kernel
        esac06_mod.finish(0, 0.0, 0.0, 0.0)
    if flags & 8:
        iounits_mod.write(iounits_mod.ishort, " WARNNING... OPAL TBL FAIL")


@accel.njit(_nrt=False)
def _eos_to_buf(buf, r):
    """eqstat2's 22 values, from its kernel's result r (a tuple of mixed types), into buf[0:22]."""
    buf[0] = r[0]
    buf[1] = r[1]
    buf[2] = r[2]
    buf[3] = r[3]
    buf[4] = r[4]
    buf[5] = r[5]
    buf[6] = r[6]
    buf[7] = r[7]
    buf[8] = r[8]
    buf[9] = r[9]
    buf[10] = r[10]
    buf[11] = r[11]
    buf[12] = r[12]
    buf[13] = r[13]
    buf[14] = r[14]
    buf[15] = r[15]
    buf[16] = r[16]
    buf[17] = r[17]
    buf[18] = r[18]
    buf[19] = r[19]
    buf[20] = r[20]
    buf[21] = r[21]


@accel.njit(_nrt=False)
def _coefft_nb(start: int, m: int, ksaha: int, delts: float, hd: np.ndarray, hha: np.ndarray, hhb: np.ndarray,
               hhc: np.ndarray, hl: np.ndarray, hmax: np.ndarray, hp: np.ndarray, hpp: np.ndarray, hr: np.ndarray,
               hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, ht: np.ndarray, htt: np.ndarray, hcomp: np.ndarray,
               lc: np.ndarray, tlumx: np.ndarray, locond: bool, fp: np.ndarray, ft: np.ndarray, jenv: int, teffl: float,
               cmixl: float, lntrpy: bool, deltsi: float, time: float, timei: float, fxion: np.ndarray, cs: np.ndarray,
               eg: np.ndarray, hrs: tuple, outs: tuple, pul: tuple, cons: tuple, eos: tuple, tpg: tuple, nuc: tuple,
               opac: tuple, gop: tuple, eng: tuple, q: np.ndarray, ist: np.ndarray, fst: np.ndarray, buf: np.ndarray,
               es: tuple, gs: tuple, stop_at: int, stop_stage: int, eosd: tuple, saha_guess: np.ndarray,
               comp: np.ndarray) -> tuple[int, int, int, int]:
    """coefft's loop over the points, from `start`: _point's operations, compiled. Returns (stage, point, ksaha,
    kssahax): stage 0 when the loop is done (point m + 1), else the point where it stopped and why (see above);
    kssahax, eqstat's KSSAHAX (the last call's KSAHA), or -1 if no EOS call was made.

    The arguments: coefft's own, then the arrays and module values _kernel gathers, by group (tuples unpacked below):
    hrs (ENGEB's per-point rates), outs (the per-point outputs), pul (LPULSE and pulse1_mod's arrays for the pulsation
    output; LROT, HKEROT, HKEROTO, roten_mod's DEROT, and rotder_mod's SQOT, FRACNUC, SQET for rotation), cons
    (constants_mod), eos, tpg, nuc (the settings of the EOS, TPGRAD, and the nuclear terms), opac and
    gop (getopac's tests and state), eng (engeb's kernel's arrays and settings), q (REDUCE's work matrix), ist, fst,
    buf (the state and result buffers), es and gs (esac06's and eqstat2's arrays, as the named tuples
    esac06.eos_tuple() and eqstat2.eq2_tuple(): read without reference counting, which the structures would need), and
    stop_at, stop_stage (test_stop). eosd, the EOS family's data (eqstat.eos_args() for the default), and
    saha_guess, eqsaha's starting guess (State's), which the EOS call (`eos_point`) takes, and comp, the point's
    composition (HCOMP's column) for it.

    """
    (cln, ca3, cgas, cmkh, clni, clsunl, cgl, cdelrl, cmixl2, cmixl3, cc13, c4pil, clsun, clnsun, c4pi3l, cc23,
     cavog) = cons
    tscut, ldifz, lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh = eos
    # tpg is the convection family's data (hook.py), read by convection_point.
    tcut, lsnu, lmdot, dlogt, dlogp = nuc
    (tmolmin, tmolmax, lalex06, ze, xe, zenvo, optol, l2z, lopal95, tgr1, tgrn, ladonacout, ztab, lcondopacp,
     nocond, lpurez, op_everywhere) = opac
    (svel, sesum, seg, sbeta, seta, locons, so, sdel, sfxion, scp, gam1, pqdp, pqdt, fluxtot, flux) = outs
    (hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2) = hrs
    lpulse, pqed, pqet, pqod, pqot, pqcp, prmu, pemu, lrot, hkerot, hkeroto, derot, sqot, fracnuc, sqet = pul
    idtscv = ist[0]
    idp = ist[1]
    k3 = ist[2]
    l2 = ist[3]
    iovim = ist[4]
    xxdh = fst[0]
    yydh = fst[1]
    zzdh = fst[2]
    qed = fst[3]
    qet = fst[4]
    pqp = fst[5]
    pqt = fst[6]
    pqtl = fst[7]
    st = es.sti
    f13 = 0
    f14 = 0
    f15 = 0
    kssahax = -1
    zdh = gs.zdh
    qp0 = cs[0]
    qpr0 = cs[1]
    qpp0 = cs[2]
    qt0 = cs[3]
    qtr0 = cs[4]
    qtl0 = cs[5]
    qtp0 = cs[6]
    qtt0 = cs[7]
    qr0 = cs[8]
    qrr0 = cs[9]
    qrp0 = cs[10]
    qrt0 = cs[11]
    ql0 = cs[12]
    qlp0 = cs[13]
    qlt0 = cs[14]
    qdt = cs[15]
    qdp = cs[16]
    d = cs[17]
    qcp = cs[18]
    dela = cs[19]
    qdtt = cs[20]
    qdtp = cs[21]
    qat = cs[22]
    qap = cs[23]
    qcpt = cs[24]
    qcpp = cs[25]
    stage = 0
    im = start
    while im <= m:  # label 30
        # Local variables for the physics routines (Fortran lines 176–205).
        thl = 0.0
        sl = hs[im]
        tl = ht[im]
        pl = hp[im]
        rl = hr[im]
        b = hl[im]
        x = hcomp[1, im]
        z = hcomp[3, im]
        iu = im
        dl = hd[im]
        fpl = fp[im]
        ftl = ft[im]

        # The paths of getopac's and engeb's kernels (getopac.fast_path, which does not depend on DL; engeb's
        # neutrino losses): else the point is the plain code's (stage 1).
        ok = True
        lgotatm = tl <= tmolmax
        if lgotatm and (not lalex06 or abs(z - ze) > 1.0e-8 or abs(x - xe) > 1.0e-8):
            ok = False
        if not (tl < tmolmin and lgotatm):
            if z > 0.1 and tl > 7.0:
                if not lpurez:              # the helium-burning path is in getopac's kernel
                    ok = False
            elif z > 0.12 or (abs(z - zenvo) > optol and not l2z and not lopal95):
                ok = False
            if not lopal95:
                ok = False
            elif tl < tgr1 or tl > tgrn or ladonacout:     # the 4D path (Z off ztab) is in the kernel
                ok = False
        if nocond:
            ok = False
        if op_everywhere:                   # an opacity family that is not YREC's: its kernel takes every point
            ok = True
        if tl > tcut[1] and not network_serves(tl, eng):     # the network family's fast-path test
            ok = False
        if not ok or (im == stop_at and stop_stage == 1):
            stage = 1
            break

        # Debye-Hueckel composition (Fortran lines 206–215).
        if ldh:
            xxdh = hcomp[1, im]
            yydh = hcomp[2, im] + hcomp[4, im]
            zzdh = hcomp[3, im]
            zdh[1] = hcomp[5, im] + hcomp[6, im]
            zdh[2] = hcomp[7, im] + hcomp[8, im]
            zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]

        # The equation of state, the opacity, and the gradient (Fortran lines 216–235).
        # The equation of state: eqstat (no numerical derivatives) calls eqstat2 once, LDERIV true.
        kssahax = ksaha
        # Through `eos_point` (eqstat2._eos_point, or the installed family's kernel in the generated chain).
        for k in range(comp.shape[0]):
            comp[k] = hcomp[k, im]
        # QCP and DELA in as the previous point left them (COEFFT's variables in the Fortran): EQSAHA and a converged
        # EQRELV set them before anything reads them; a failed EQRELV returns them, and OPAL 2006's ramp starts from
        # them. D and the second derivatives cannot go in (eos_point's interface): see the flags below.
        r = eos_point(tl, pl, dl, x, z, comp, fxion, qdt, qdp, qcp, dela, True, False, ksaha, xxdh, yydh, zzdh, idtscv,
                      idp, k3, l2, saha_guess, eosd)
        t = r[0]
        p = r[1]
        dl = r[2]
        beta = r[4]
        rmu = r[7]
        emu = r[9]
        eta = r[10]
        qdt = r[11]
        qdp = r[12]
        ksaha = r[21]
        flags = r[24]
        # EQRELV failed in the fully ionized branch (32): there the Fortran's EQRELV returns COEFFT's D and second
        # derivatives unchanged, so they stay the previous point's (D only if OPAL 2006 did not then set it: 64). In
        # the Saha blend EQRELV fails holding EQSAHA's values, which the kernel blends as the Fortran does.
        qcp = r[13]
        dela = r[14]
        if int(flags) & 96 != 32:
            d = r[3]
        if int(flags) & 32 == 0:
            qdtt = r[15]
            qdtp = r[16]
            qat = r[17]
            qap = r[18]
            qcpt = r[19]
            qcpp = r[20]
        status = r[25]
        if (flags != 0 or status != 0 or st[12] != 0 or (im == stop_at and stop_stage == 2)
                or not (dl == dl and dela == dela)):  # a NaN: the plain code ends the loop (the step retry)
            # A message or a status: the plain code handles them (stage 2), with esac06's flags of the earlier
            # points merged into this call's.
            _eos_to_buf(buf, r)
            buf[22] = r[22]
            buf[23] = r[23]
            buf[24] = flags
            buf[25] = status
            buf[26] = r[26]
            buf[27] = r[27]
            st[13] = st[13] | f13
            st[14] = st[14] | f14
            st[15] = st[15] | f15
            f13 = 0
            f14 = 0
            f15 = 0
            stage = 2
            break
        idtscv = r[22]
        idp = r[23]
        if st[13] != 0:
            f13 = 1
            k3 = st[8]
            l2 = st[3]
        if st[14] != 0:
            f14 = 1
        if st[15] != 0:
            f15 = 1

        # The opacity.
        # Through `opacity_point` (getopac._getopac_point, the translated routine's own binding, or the installed
        # family's kernel in the generated chain, hook.py), gop its data (it holds TMOLMIN, TMOLMAX, LCONDOPACP, and
        # CLN).
        o, ol, qod, qot, gstat = opacity_point(dl, tl, x, z, comp, fxion, gop)
        if gstat != 0 or (im == stop_at and stop_stage == 3):
            _eos_to_buf(buf, r)
            stage = 3
            break

        # The gradient.
        iovim = im
        g = convection_point(tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, dela, qdtt, qdtp, qat, qap,
                             0.0, 0.0, 0.0, qcpt, qcpp, True, fpl, ftl, cmixl, iovim, tpg)
        if g[7] != 0 or (im == stop_at and stop_stage == 4):
            _eos_to_buf(buf, r)
            buf[28] = o
            buf[29] = ol
            buf[30] = qod
            buf[31] = qot
            stage = 4
            break
        dele = g[0]
        delr = g[1]
        qact = g[2]
        qacp = g[3]
        qacr = g[4]
        vel = g[5]
        lconv = g[6]
        hd[im] = dl

        # The structure equations (d/d ln m) and their derivatives (Fortran lines 236–282).
        qtemp = c4pil + rl + rl + rl
        qr = math.exp(cln * (sl - dl - qtemp))
        qrr = -qr - qr - qr
        qrp = -qr * qdp
        qrt = -qr * qdt
        qp = -math.exp(cln * (cgl + sl + sl - pl - qtemp - rl)) * fp[im]
        qpr = -qp - qp - qp - qp
        qpp = -qp
        lc[im] = lconv
        qt = dele * qp
        qtr = -qt - qt - qt - qt
        if not lconv:
            qtl = clni * qt / b
            qtp = qt * qod * qdp
            qtt = qt * (-4.0 + qot + qod * qdt)
        else:
            qtl = 0.0
            qtp = qt * (-1.0 + qacp)
            qtt = qt * qact
            qtr = qtr + qt * qacr
        pqp = qp
        pqt = qt
        pqtl = qtl

        # The luminosity equation, the epsilon derivatives zero below the burning cutoff (Fortran lines 283–291).
        ql = 0.0
        qlt = 0.0
        qlp = 0.0
        qed = 0.0
        qet = 0.0

        # Nuclear energy above TCUT(1) (Fortran lines 292–331).
        if tl > tcut[1]:
            # Through `network_point` (engeb._engeb_point, the translated routine's own binding, or the installed
            # family's kernel).
            n = network_point(dl, tl, hcomp, iu, hrs, eng)
            if n[11] != 0:          # the family's kernel does not serve the point: its plain code does, or reports
                _eos_to_buf(buf, r)
                buf[28] = o
                buf[29] = ol
                buf[30] = qod
                buf[31] = qot
                stage = 4
                break
            qed = n[5]
            qet = n[6]
            e = n[7]
            eg[1] = n[0]
            eg[2] = n[1]
            eg[3] = n[2]
            eg[4] = n[3]
            eg[5] = n[4]
            eg[6] = n[10]
            eca = n[9]
            if lsnu:
                for j in range(1, 11):
                    fluxtot[j] += flux[j] * hs2[im]
            for j in range(1, 7):
                tlumx[j] = tlumx[j] + (hs2[im] / clsun) * eg[j]
                thl = thl + (hs2[im] / clsun) * eg[j]
            tlumx[8] = tlumx[8] + (hs2[im] / clsun) * eca
            thl = thl + (hs2[im] / clsun) * eca
            ql = e
            qlt = qlt + qet + qed * qdt
            qlp = qlp + qed * qdp

        # Gravothermal energy, no rotation here (Fortran lines 332–379).
        if lntrpy:
            dt = deltsi
            if lmdot:
                if im >= jenv:
                    httt = htt[im] + dlogt
                    hppp = hpp[im] + dlogp
                else:
                    httt = htt[im]
                    hppp = hpp[im]
            else:
                httt = htt[im]
                hppp = hpp[im]
            if hcomp[1, im] > 0.01 and delts < time:
                dt = timei
            entr1 = p * qdt / d
            entr2 = entr1 / dela
            entr = (entr2 * httt - entr1 * hppp) * cln
            entr3 = entr2 * cln * httt
            egrav = dt * entr
            hhc[im] = egrav
            tlumx[7] = tlumx[7] + (hs2[im] / clsun) * egrav
            ql = ql + egrav
            qlp = qlp + dt * (entr * (1.0 - qdp + qdtp / qdt) - entr1
                              - entr3 * qap)
            qlt = qlt + dt * (entr * (-qdt + qdtt / qdt) + entr2
                              - entr3 * qat)
            if lrot:
                derot[im] = (dt * (hkerot[im] - hkeroto[im])
                             / hs2[im])
                ql = ql - derot[im]

        # Fortran lines 380–383.
        cccql = clnsun * hs1[im]
        ql = cccql * ql
        qlp = cccql * qlp
        qlt = cccql * qlt

        # REDUCE for each pair of points; the central conditions at 1 (Fortran lines 384–398).
        if im > 1:
            _reduce_nb(im, hha, hhb, hl, hmax, hp, hr, hs, ht, qp0, qp, qpr0, qpr, qpp0, qpp, qt0, qt, qtr0, qtr, qtl0,
                       qtl, qtp0, qtp, qtt0, qtt, qr0, qr, qrr0, qrr, qrp0, qrp, qrt0, qrt, ql0, ql, qlp0, qlp, qlt0,
                       qlt, cln, q)
        else:
            hha[3, 1, 1] = cc13 * qdp
            hha[3, 2, 1] = cc13 * qdt
            hhb[3, 1] = -cc13 * (c4pi3l + dl - sl) - rl
            hha[4, 1, 1] = -qlp
            hha[4, 2, 1] = -qlt
            hhb[4, 1] = clni * ql - b

        # This point's equations, for the next (Fortran lines 399–413).
        qp0 = qp
        qpr0 = qpr
        qpp0 = qpp
        qt0 = qt
        qtr0 = qtr
        qtl0 = qtl
        qtp0 = qtp
        qtt0 = qtt
        qr0 = qr
        qrr0 = qrr
        qrp0 = qrp
        qrt0 = qrt
        ql0 = ql
        qlp0 = qlp
        qlt0 = qlt

        # Per-point physics for output and other routines; EG stale at HT = TCUT(1) exactly, as in the Fortran
        # (Fortran lines 414–464).
        svel[im] = vel
        if ht[im] < tcut[1]:
            sesum[im] = 0.0
            seg[7, im] = hhc[im]
            for j in range(1, 7):
                seg[j, im] = 0.0
        else:
            sesum[im] = eg[1] + eg[2] + eg[3] + eg[4] + eg[5]
            seg[6, im] = eg[6]
            seg[7, im] = hhc[im]
            if sesum[im] > 1.0e-22:
                esumi = 1.0 / sesum[im]
            else:
                esumi = 0.0
            for j in range(1, 6):
                seg[j, im] = eg[j] * esumi
        sbeta[im] = beta
        seta[im] = eta
        locons[im] = locond
        so[im] = o
        sdel[1, im] = delr
        sdel[2, im] = dele
        sdel[3, im] = dela
        for j in range(1, 4):
            sfxion[j, im] = fxion[j]
        svel[im] = vel
        scp[im] = qcp

        # Gamma_1, always (Fortran lines 465–482).
        chrh = 1.0 / qdp
        cht = -chrh * qdt
        cv = qcp - math.exp(cln * (hp[im] - hd[im] - ht[im])) * (cht * cht) / chrh
        gam1[im] = chrh * qcp / cv
        pqdp[im] = qdp
        pqdt[im] = qdt

        # With rotation (Fortran lines 485–499).
        if lrot:
            sqot[im] = qot
            if sesum[im] > 0.0:
                etot = sesum[im]
                egneut = seg[6, im] + seg[7, im]
                fracnuc[im] = (etot - egneut) / etot
            else:
                fracnuc[im] = 0.0
            sqet[im] = qet

        # For the pulsation output (Fortran lines 500–514; PQDP and PQDT again, as above).
        if lpulse:
            pqed[im] = qed
            pqet[im] = qet
            pqod[im] = qod
            pqot[im] = qot
            pqcp[im] = qcp
            prmu[im] = rmu
            pemu[im] = emu
        im += 1

    cs[0] = qp0
    cs[1] = qpr0
    cs[2] = qpp0
    cs[3] = qt0
    cs[4] = qtr0
    cs[5] = qtl0
    cs[6] = qtp0
    cs[7] = qtt0
    cs[8] = qr0
    cs[9] = qrr0
    cs[10] = qrp0
    cs[11] = qrt0
    cs[12] = ql0
    cs[13] = qlp0
    cs[14] = qlt0
    cs[15] = qdt
    cs[16] = qdp
    cs[17] = d
    cs[18] = qcp
    cs[19] = dela
    cs[20] = qdtt
    cs[21] = qdtp
    cs[22] = qat
    cs[23] = qap
    cs[24] = qcpt
    cs[25] = qcpp
    ist[0] = idtscv
    ist[1] = idp
    ist[4] = iovim
    ist[5] = f13
    ist[6] = f14
    ist[7] = f15
    fst[0] = xxdh
    fst[1] = yydh
    fst[2] = zzdh
    fst[3] = qed
    fst[4] = qet
    fst[5] = pqp
    fst[6] = pqt
    fst[7] = pqtl
    return stage, im, ksaha, kssahax
