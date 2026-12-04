"""Python version of physic.f (YREC development, 7be4133): the auxiliary
physics at every shell, and the shear-stability limit on dOmega/dln r.

Functions
---------
physic : The physics at every shell and the limit.
_mean_mu, _shear_limit : The mean molecular weight's loop and the limit's, each with its kernel (`_nb`).
chain : The EOS, opacity, and gradients at every shell from a shell on, through `_physic_nb` (Nov 20, 2026), the
    module state passed in and written back.
_physic_nb : That loop compiled, calling the kernels of eqstat2, getopac, and tpgrad (`eos_point`, `opacity_point`,
    `convection_point`).

Constants
---------
ATOMWT : The DATA: atomic weights of H, He4, the metals (as C12), and He3.

Variables
---------
ksaha, fxion, hf, hold : The Fortran's locals kept between calls (SAVE).

"""

import math

import numpy as np

from pyrec import accel
from pyrec import acdpth_mod
from pyrec import alot06_mod
from pyrec import comp2_mod
from pyrec import comp_mod
from pyrec import condopacp as condopacp_mod
from pyrec import constants_mod
from pyrec import debhu_mod
from pyrec import dpmix_mod
from pyrec import dwmax_mod
from pyrec import eos06misc_mod
from pyrec import eqstat as eqstat_mod
from pyrec import eqstat2 as eqstat2_mod
from pyrec import esac06 as esac06_mod
from pyrec import eqsaha as eqsaha_mod
from pyrec import getopac as getopac_mod
from pyrec import getopal95 as getopal95_mod
from pyrec import llot95_mod
from pyrec import llot95a_mod
from pyrec import newopac_mod
from pyrec import nmlpar_mod
from pyrec import pualpha_mod
from pyrec import scrtch_mod
from pyrec import scveos_mod
from pyrec import temp_mod
from pyrec import tpgrad as tpgrad_mod
from pyrec.coefft import _eos_to_buf
from pyrec.eqstat2 import _eos_point as eos_point  # the chain's EOS
from pyrec.getopac import _getopac_point as opacity_point  # the chain's opacity
from pyrec.tpgrad import _tpgrad_point as convection_point  # the chain's gradient
from pyrec.eqstat import eqstat
from pyrec.tpgrad import tpgrad
from pyrec.getopac import getopac
from pyrec.intrp2 import _intrp2_nb, intrp2
from pyrec.viscos import viscos

# DATA ATOMWT: atomic weights of H, He4, the metals (as C12) and He3.
ATOMWT = np.array([0.0, 1.007825, 4.002603, 12.0, 3.01603])

# PHYSIC has SAVE: its locals are kept between calls. KSAHA, which EQSTAT
# updates, is never initialized or read here (unused?, see the page).
ksaha = 0
fxion = np.zeros(4)
hf = np.zeros(5)
hold = np.zeros(5)


def physic(fp: np.ndarray, ft: np.ndarray, hcomp: np.ndarray, hd: np.ndarray, hg: np.ndarray, hl: np.ndarray,
           hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, ht: np.ndarray, lc: np.ndarray, m: int, teffl: float,
           cmixl: float) -> None:
    """Recompute, at every shell, the equation of state, opacity,
    temperature gradients and convective velocity, and the mean molecular
    weight; then the thermal diffusivity and viscosity (VISCOS), and the
    largest dOmega/dln r stable against the shear instability.

    Translates: physic.f#PHYSIC (7be4133)

    Sets, in the modules, SDEL, SO, SVEL (scrtch_mod), CP, HAMU, SQDT (temp_mod; THDIF and VISC through VISCOS),
    QWRMAX (dwmax_mod), and IOVIM (dpmix_mod).

    Parameters
    ----------
    fp, ft : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotational distortion factors.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition, hcomp[species, shell] (index 0 unused).
    hd, hg, hl, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, gravity, L, log P, log r, the mass coordinate, and log T.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        Changed in place: the convection flags.
    m : int
        The number of shells.
    teffl : float
        log Teff.
    cmixl : float
        The mixing length.

    """

    global ksaha
    c = constants_mod
    sdel = scrtch_mod.sdel

    # Actual and adiabatic temperature gradients, opacity and mean
    # molecular weight for all shells (Fortran lines 81–97; the Fortran
    # comment says "radiative shells": Question, see the page).
    # Not in the Fortran: with Numba, the shells go through _physic_nb
    # (chain, below), which stops at a shell its kernels do not cover; that
    # shell is finished here from the stage where the chain stopped, and the
    # chain resumes at the next.
    lderiv = False
    locond = False  # noqa: F841  (unused in the Fortran too)
    latmo = False
    fast = accel.USE_NUMBA and not nmlpar_mod.lnumderiv
    im = 1
    while im <= m:
        stage = 1
        if fast:
            stage, im, ksaha = chain(im, m, ksaha, hs, ht, hp, hr, hl, hcomp, hd, fp, ft, teffl, cmixl, lc, sdel,
                                     scrtch_mod.so, temp_mod.cp, temp_mod.sqdt, scrtch_mod.svel, fxion)
            if stage == 0:
                break
        sl = hs[im]
        tl = ht[im]
        pl = hp[im]
        rl = hr[im]
        b = hl[im]
        x = hcomp[1, im]
        z = hcomp[3, im]
        dl = hd[im]
        fpl = fp[im]
        ftl = ft[im]

        # The Debye-Hueckel correction, if chosen; the MHD equation of state is
        # removed (9/22/26 MHP via Claude) (Fortran lines 98–107).
        if stage <= 1 and nmlpar_mod.ldh:
            debhu_mod.xxdh = hcomp[1, im]
            debhu_mod.yydh = hcomp[2, im] + hcomp[4, im]
            debhu_mod.zzdh = hcomp[3, im]
            debhu_mod.zdh[1] = hcomp[5, im] + hcomp[6, im]
            debhu_mod.zdh[2] = hcomp[7, im] + hcomp[8, im]
            debhu_mod.zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]

        # The equation of state, the opacity and the gradients (Fortran
        # lines 108–119); from the chain's results so far when it stopped at
        # this shell (stage 2: after the EOS, its messages and esac06's finish
        # still to do; 3: after the EOS, the opacity's kernel stopped; 4:
        # after the EOS and the opacity).
        if stage <= 1:
            (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
             qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
                tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                lderiv, latmo, ksaha)
        else:
            if stage == 2:
                eqstat_mod.eos_tail(_buf, tl, pl, x, z, fxion)
            (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela) = _buf[:15].tolist()
            qdtt = qdtp = qat = qap = qcpt = qcpp = 0.0
            ksaha = int(_buf[21])
        if stage <= 2:
            o, ol, qod, qot = getopac(dl, tl, x, z, 0.0, 0.0, 0.0, 0.0, fxion)
        elif stage == 3:
            # The opacity's kernel stopped (condopacp): the plain code, as
            # getopac itself does.
            accel.USE_NUMBA = False
            try:
                o, ol, qod, qot = getopac(dl, tl, x, z, 0.0, 0.0, 0.0, 0.0, fxion)
            finally:
                accel.USE_NUMBA = accel.HAVE_NUMBA
        else:
            o, ol, qod, qot = _buf[28:32].tolist()
        dpmix_mod.iovim = im
        (dele, delr, qact, qacp, qacr, vel, lconv) = tpgrad(
            tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, 0.0,
            0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
            0.0, lderiv, False, fpl, ftl, teffl, cmixl)
        lc[im] = lconv
        sdel[1, im] = delr
        sdel[2, im] = dele
        sdel[3, im] = dela

        # The opacity, c_P, dlnrho/dlnT and the convective velocity, stored
        # (Fortran lines 133–142); SVEL is always kept (JVS 10/13).
        scrtch_mod.so[im] = o
        temp_mod.cp[im] = qcp
        temp_mod.sqdt[im] = qdt
        scrtch_mod.svel[im] = vel
        im += 1
    # label 30; the loop leaves IOVIM at the last shell.
    dpmix_mod.iovim = m

    # Mean molecular weight of a fully ionized gas. AMUENV is 1/(mean
    # molecular weight per ion) of the surface mixture (Fortran lines
    # 120–132, inside the loop above in the Fortran; independent of it).
    (_mean_mu_nb if accel.USE_NUMBA else _mean_mu)(
        hcomp, m, comp_mod.xenv, comp2_mod.yenv, comp_mod.zenv, comp2_mod.y3env, comp_mod.amuenv, temp_mod.hamu)

    # Thermometric diffusivity and kinematic viscosity (Fortran lines
    # 144–146).
    viscos(hcomp, hd, ht, m)

    # The largest stable dOmega/dln r at each interface (Endal & Sofia
    # 1978), from quantities interpolated to the midpoint in HS (Fortran
    # lines 147–188).
    (_shear_limit_nb if accel.USE_NUMBA else _shear_limit)(hs, hp, hd, hg, lc, sdel, m, dwmax_mod.qwrmax, c.cln,
                                                          hold, hf)


def _mean_mu(hcomp: np.ndarray, m: int, xenv: float, yenv: float, zenv: float, y3env: float, amuenv: float,
             hamu: np.ndarray) -> None:
    """The mean molecular weight of a fully ionized gas at every shell (Fortran lines 120–132), into `hamu`;
    compiled as `_mean_mu_nb` (Dec 3, 2026)."""
    for im in range(1, m + 1):
        dfx1 = hcomp[1, im] - xenv
        dfx2 = hcomp[2, im] - yenv
        dfx3 = hcomp[3, im] - zenv
        dfx4 = hcomp[4, im] - y3env
        temp = (amuenv + dfx1 / ATOMWT[1] + dfx2 / ATOMWT[2]
                + dfx3 / ATOMWT[3] + dfx4 / ATOMWT[4])
        amu2 = 1.0 / temp
        temp = (hcomp[1, im] / ATOMWT[1]
                + 2.0 * (hcomp[4, im] / ATOMWT[4] + hcomp[2, im] / ATOMWT[2])
                + 0.5 * hcomp[3, im])
        emu2 = 1.0 / temp
        hamu[im] = amu2 * emu2 / (amu2 + emu2)


_mean_mu_nb = accel.njit(_mean_mu)


def _shear_limit(hs: np.ndarray, hp: np.ndarray, hd: np.ndarray, hg: np.ndarray, lc: np.ndarray, sdel: np.ndarray,
                 m: int, qwrmax: np.ndarray, cln: float, hold: np.ndarray, hf: np.ndarray) -> None:
    """The largest stable dOmega/dln r at each interface (Fortran lines 147–188), into `qwrmax`, with physic's SAVE'd
    work arrays `hold` and `hf` (the four points and their weights); compiled as `_shear_limit_nb`, with intrp2's
    kernel (Dec 3, 2026)."""
    for im in range(2, m + 1):
        # Skip convective regions.
        if lc[im] and lc[im - 1]:
            qwrmax[im] = 0.0
            continue  # label 100

        # The four points for the interpolation (Fortran lines 158–170).
        if im <= 2:
            k = 1
        elif im == m:
            k = m - 3
        else:
            k = im - 2
        for i in range(1, 5):
            hold[i] = hs[i + k - 1]

        # Interpolated to the interface, and the limit (Fortran lines
        # 171–187).
        hsmid = 0.5 * (hs[im] + hs[im - 1])
        intrp2(hold, hf, hsmid)
        pmid = (hp[k] * hf[1] + hp[k + 1] * hf[2] + hp[k + 2] * hf[3]
                + hp[k + 3] * hf[4])
        dmid = (hd[k] * hf[1] + hd[k + 1] * hf[2] + hd[k + 2] * hf[3]
                + hd[k + 3] * hf[4])
        delmid = (sdel[2, k] * hf[1] + sdel[2, k + 1] * hf[2]
                  + sdel[2, k + 2] * hf[3] + sdel[2, k + 3] * hf[4])
        delamd = (sdel[3, k] * hf[1] + sdel[3, k + 1] * hf[2]
                  + sdel[3, k + 2] * hf[3] + sdel[3, k + 3] * hf[4])
        gmid = (hg[k] * hf[1] + hg[k + 1] * hf[2] + hg[k + 2] * hf[3]
                + hg[k + 3] * hf[4])
        temp = math.exp(cln * (dmid - pmid)) * (delamd - delmid) * (gmid * gmid)
        if temp > 0.0:
            qwrmax[im] = 2.0 * math.sqrt(temp)
        else:
            qwrmax[im] = 0.0


_shear_limit_nb = accel.njit_as(_shear_limit, intrp2=_intrp2_nb)


# --- The shells' loop as a chain (Nov 20, 2026) ---------------------------------------------------------------------
# The loop of physic (called by HPOINT and GETW with rotation) evaluated the EOS, the opacity, and the gradients shell
# by shell in plain code: about a quarter of a rotating 3 Msun giant's run. _physic_nb runs that loop from `start`,
# calling the kernels of eqstat2, getopac, and tpgrad with the plain calls' arguments (EQSTAT
# without derivatives, LDERIV and LATMO false; GETOPAC; TPGRAD without derivatives, the shell as the overshoot point),
# as coefft's chain does with derivatives; at a shell it does not cover it stops and returns the shell and a stage,
# with what it has done of that shell in buf: 1 before the shell (getopac's kernel would not serve it: getopac's
# fast_path, as coefft's chain tests it); 2 after the EOS, when eqstat2's kernel has a message to write or a status to
# handle; 3 after the EOS, when getopac's kernel stopped; 4 after the EOS and the opacity, when tpgrad's kernel sent
# the call to the plain code. physic then does the rest of that shell in plain Python, and the chain resumes at the
# next. On every return the module state the chain kept is written back (chain).

_buf = np.zeros(32)                      # a stopped shell's results so far (stages 2-4)
_comp = np.zeros(16)                     # the shell's composition (HCOMP's column), for eos_point
_ist = np.zeros(8, dtype=np.int64)       # integer state: idtscv, idp, k3, l2, esac06's flags st[13:16]
_fst = np.zeros(3)                       # float state: xxdh, yydh, zzdh


def chain(start: int, m: int, ksaha: int, hs: np.ndarray, ht: np.ndarray, hp: np.ndarray, hr: np.ndarray,
          hl: np.ndarray, hcomp: np.ndarray, hd: np.ndarray, fp: np.ndarray, ft: np.ndarray, teffl: float,
          cmixl: float, lc: np.ndarray, sdel: np.ndarray, so: np.ndarray, cp: np.ndarray, sqdt: np.ndarray,
          svel: np.ndarray, fxion: np.ndarray) -> tuple[int, int, int]:
    """physic's shells' loop from shell `start` through `_physic_nb`, the module state passed in and written back,
    as coefft's _kernel does: (stage, shell, ksaha), stage 0 when every shell is done, else the shell where it
    stopped and why (see above), its results so far in _buf.

    Arguments: the shells' log m, log T, log P, log r, L, composition, log rho (the EOS's starting guess, not set),
    f_P, f_T; log Teff and the mixing length; the outputs (the convection flags lc; SDEL's rows 1-3, the opacity so,
    c_P, dlnrho/dlnT, and the convective velocity, set in place); the ionization fractions fxion (physic's SAVE'd
    FXION, read and set by the EOS and the opacity).

    """
    nml = nmlpar_mod
    dh = debhu_mod
    scv = scveos_mod
    m6 = eos06misc_mod
    cmp = comp_mod
    ist, fst = _ist, _fst
    ist[:] = (scv.idtscv, scv.idp, m6.k3, m6.l2, 0, 0, 0, 0)
    fst[:] = (dh.xxdh, dh.yydh, dh.zzdh)
    gop = getopac_mod.kernel_args()
    tgr = llot95a_mod.tgr
    a = alot06_mod
    cm = condopacp_mod
    opac = (nml.tmolmin, nml.tmolmax, nml.lalex06, a.ze, a.xe, cmp.zenv, nml.optol, newopac_mod.l2z, nml.lopal95,
            tgr[1], tgr[getopal95_mod.NUMT], acdpth_mod.ladon and acdpth_mod.lacout, llot95_mod.ztab,
            nml.lcondopacp, nml.lcondopacp and cm.krun != 12345, nml.lpurez)
    stage, im, ksaha, kssahax = _physic_nb(
        start, m, ksaha, hs, ht, hp, hr, hl, hcomp, hd, fp, ft, cmixl, lc, sdel, so, cp, sqdt, svel, fxion, opac,
        nml.ldh, ist, fst, _buf, esac06_mod.eos_tuple(), eqstat2_mod.eq2_tuple(), eqstat_mod.eos_args(),
        eqsaha_mod.sv, _comp, gop, tpgrad_mod.data_in(teffl))

    # Write back what the chain kept: the module scalars of the shells it did.
    getopac_mod.data_out(gop)
    idtscv, idp, _, _, f13, f14, f15, _ = ist.tolist()
    scv.idtscv, scv.idp = idtscv, idp
    dh.xxdh, dh.yydh, dh.zzdh = fst.tolist()
    if kssahax >= 0:
        eqstat_mod.kssahax = kssahax
    if im > start or stage >= 2:                  # tpgrad's wrapper's zeros (always zero)
        pualpha_mod.alfmlt = 0.0
        pualpha_mod.phmlt = 0.0
        pualpha_mod.cmxmlt = 0.0
    if f13 or f14 or f15:
        # esac06's module scalars, as the last call to set each left them (no messages: a call with any stopped
        # the chain before its flags were merged here).
        st = esac06_mod.st
        st[12] = 0
        st[13] = f13
        st[14] = f14
        st[15] = f15
        esac06_mod.finish(0, 0.0, 0.0, 0.0)
    return stage, im, ksaha


@accel.njit(_nrt=False)
def _physic_nb(start: int, m: int, ksaha: int, hs: np.ndarray, ht: np.ndarray, hp: np.ndarray, hr: np.ndarray,
               hl: np.ndarray, hcomp: np.ndarray, hd: np.ndarray, fp: np.ndarray, ft: np.ndarray, cmixl: float,
               lc: np.ndarray, sdel: np.ndarray, so: np.ndarray, cp: np.ndarray, sqdt: np.ndarray, svel: np.ndarray,
               fxion: np.ndarray, opac: tuple, ldh: bool, ist: np.ndarray, fst: np.ndarray, buf: np.ndarray, es: tuple,
               gs: tuple, eosd: tuple, saha_guess: np.ndarray, comp: np.ndarray, gop: tuple,
               tpg: tuple) -> tuple[int, int, int, int]:
    """physic's shells' loop from `start`, compiled (see above). Returns (stage, shell, ksaha, kssahax): stage 0
    when the loop is done (shell m + 1), else the shell where it stopped and why; kssahax, eqstat's KSSAHAX (the last
    call's KSAHA in), or -1 if no EOS call was made.

    The arguments: chain's, then opac (getopac.fast_path's tests that do not depend on the shell, as coefft's), LDH,
    ist and fst (the state: idtscv, idp, k3, l2, esac06's merged flags; xxdh, yydh, zzdh), buf, es and gs (esac06's and
    eqstat2's arrays, as named tuples), eosd (eqstat2's kernel's data, eqstat.eos_args()), saha_guess (eqsaha's
    starting guess), comp (the work array of the shell's composition), gop (getopac's data, getopac.kernel_args()),
    tpg (tpgrad's settings, tpgrad.data_in()).

    """
    (tmolmin, tmolmax, lalex06, ze, xe, zenvo, optol, l2z, lopal95, tgr1, tgrn, ladonacout, ztab, lcondopacp,
     nocond, lpurez) = opac
    idtscv = ist[0]
    idp = ist[1]
    k3 = ist[2]
    l2 = ist[3]
    xxdh = fst[0]
    yydh = fst[1]
    zzdh = fst[2]
    st = es.sti
    f13 = 0
    f14 = 0
    f15 = 0
    kssahax = -1
    zdh = gs.zdh
    stage = 0
    im = start
    while im <= m:
        sl = hs[im]
        tl = ht[im]
        pl = hp[im]
        rl = hr[im]
        b = hl[im]
        x = hcomp[1, im]
        z = hcomp[3, im]
        dl = hd[im]
        fpl = fp[im]
        ftl = ft[im]

        # The paths of getopac's kernel (getopac.fast_path, which does not depend on DL; as coefft's chain tests
        # them): else the shell is the plain code's (stage 1).
        ok = True
        lgotatm = tl <= tmolmax
        if lgotatm and (not lalex06 or abs(z - ze) > 1.0e-8 or abs(x - xe) > 1.0e-8):
            ok = False
        if not (tl < tmolmin and lgotatm):
            if z > 0.1 and tl > 7.0:
                if not lpurez:
                    ok = False
            elif z > 0.12 or (abs(z - zenvo) > optol and not l2z and not lopal95):
                ok = False
            if not lopal95:
                ok = False
            elif tl < tgr1 or tl > tgrn or ladonacout:
                ok = False
        if nocond:
            ok = False
        if not ok:
            stage = 1
            break

        # The Debye-Hueckel composition (physic.f lines 98-107).
        if ldh:
            xxdh = hcomp[1, im]
            yydh = hcomp[2, im] + hcomp[4, im]
            zzdh = hcomp[3, im]
            zdh[1] = hcomp[5, im] + hcomp[6, im]
            zdh[2] = hcomp[7, im] + hcomp[8, im]
            zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]

        # The equation of state: eqstat without derivatives calls eqstat2 once (QDT, QDP, QCP, DELA in as zero, as
        # the plain call passes them).
        kssahax = ksaha
        for k in range(comp.shape[0]):
            comp[k] = hcomp[k, im]
        r = eos_point(tl, pl, dl, x, z, comp, fxion, 0.0, 0.0, 0.0, 0.0, False, False, ksaha, xxdh, yydh, zzdh,
                      idtscv, idp, k3, l2, saha_guess, eosd)
        t = r[0]
        p = r[1]
        dl = r[2]
        d = r[3]
        qdt = r[11]
        qdp = r[12]
        qcp = r[13]
        dela = r[14]
        ksaha = r[21]
        flags = r[24]
        status = r[25]
        if flags != 0 or status != 0 or st[12] != 0:
            # A message or a status: the plain code handles them (stage 2), with esac06's flags of the earlier
            # shells merged into this call's.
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
        o, ol, qod, qot, gstat = opacity_point(dl, tl, x, z, fxion, gop)
        if gstat != 0:
            _eos_to_buf(buf, r)
            stage = 3
            break

        # The gradients, without derivatives (the EOS's second derivatives come back from eqstat as passed in,
        # zero), the shell as the overshoot point.
        g = convection_point(tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, dela, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, False, fpl, ftl, cmixl, im, tpg)
        if g[7] != 0:
            _eos_to_buf(buf, r)
            buf[28] = o
            buf[29] = ol
            buf[30] = qod
            buf[31] = qot
            stage = 4
            break
        lc[im] = g[6]
        sdel[1, im] = g[1]
        sdel[2, im] = g[0]
        sdel[3, im] = dela
        so[im] = o
        cp[im] = qcp
        sqdt[im] = qdt
        svel[im] = g[5]
        im += 1

    ist[0] = idtscv
    ist[1] = idp
    ist[2] = k3
    ist[3] = l2
    ist[4] = f13
    ist[5] = f14
    ist[6] = f15
    fst[0] = xxdh
    fst[1] = yydh
    fst[2] = zzdh
    return stage, im, ksaha, kssahax
