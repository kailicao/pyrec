"""Python version of physic.f (YREC development, 7be4133): the auxiliary
physics at every shell, and the shear-stability limit on dOmega/dln r.

Functions
---------
physic : The physics at every shell and the limit (plain Python: two calls in the run).

Constants
---------
ATOMWT : The DATA: atomic weights of H, He4, the metals (as C12), and He3.

Variables
---------
ksaha, fxion, hf, hold : The Fortran's locals kept between calls (SAVE).

"""

import math

import numpy as np

from pyrec import comp2_mod
from pyrec import comp_mod
from pyrec import constants_mod
from pyrec import debhu_mod
from pyrec import dpmix_mod
from pyrec import dwmax_mod
from pyrec import nmlpar_mod
from pyrec import scrtch_mod
from pyrec import temp_mod
from pyrec.families import eqstat  # OOP eos: the installed EOS family's plain code
from pyrec.getopac import getopac
from pyrec.intrp2 import intrp2
from pyrec import families  # OOP convection: the installed convection family (families.py)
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
    lderiv = False
    locond = False  # noqa: F841  (unused in the Fortran too)
    latmo = False
    for im in range(1, m + 1):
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
        if nmlpar_mod.ldh:
            debhu_mod.xxdh = hcomp[1, im]
            debhu_mod.yydh = hcomp[2, im] + hcomp[4, im]
            debhu_mod.zzdh = hcomp[3, im]
            debhu_mod.zdh[1] = hcomp[5, im] + hcomp[6, im]
            debhu_mod.zdh[2] = hcomp[7, im] + hcomp[8, im]
            debhu_mod.zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]

        # The equation of state, the opacity and the gradients (Fortran
        # lines 108–119).
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
         qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
            tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            lderiv, latmo, ksaha)
        o, ol, qod, qot = getopac(dl, tl, x, z, 0.0, 0.0, 0.0, 0.0, fxion)
        dpmix_mod.iovim = im
        (dele, delr, qact, qacp, qacr, vel, lconv) = families.convection().plain(  # OOP convection
            tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, 0.0,
            0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
            0.0, lderiv, False, fpl, ftl, teffl, cmixl)
        lc[im] = lconv
        sdel[1, im] = delr
        sdel[2, im] = dele
        sdel[3, im] = dela

        # Mean molecular weight of a fully ionized gas. AMUENV is 1/(mean
        # molecular weight per ion) of the surface mixture (Fortran lines
        # 120–132).
        dfx1 = hcomp[1, im] - comp_mod.xenv
        dfx2 = hcomp[2, im] - comp2_mod.yenv
        dfx3 = hcomp[3, im] - comp_mod.zenv
        dfx4 = hcomp[4, im] - comp2_mod.y3env
        temp = (comp_mod.amuenv + dfx1 / ATOMWT[1] + dfx2 / ATOMWT[2]
                + dfx3 / ATOMWT[3] + dfx4 / ATOMWT[4])
        amu2 = 1.0 / temp
        temp = (hcomp[1, im] / ATOMWT[1]
                + 2.0 * (hcomp[4, im] / ATOMWT[4] + hcomp[2, im] / ATOMWT[2])
                + 0.5 * hcomp[3, im])
        emu2 = 1.0 / temp
        temp_mod.hamu[im] = amu2 * emu2 / (amu2 + emu2)

        # The opacity, c_P, dlnrho/dlnT and the convective velocity, stored
        # (Fortran lines 133–142); SVEL is always kept (JVS 10/13).
        scrtch_mod.so[im] = o
        temp_mod.cp[im] = qcp
        temp_mod.sqdt[im] = qdt
        scrtch_mod.svel[im] = vel
    # label 30

    # Thermometric diffusivity and kinematic viscosity (Fortran lines
    # 144–146).
    viscos(hcomp, hd, ht, m)

    # The largest stable dOmega/dln r at each interface (Endal & Sofia
    # 1978), from quantities interpolated to the midpoint in HS (Fortran
    # lines 147–188).
    qwrmax = dwmax_mod.qwrmax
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
        temp = math.exp(c.cln * (dmid - pmid)) * (delamd - delmid) * (gmid * gmid)
        if temp > 0.0:
            qwrmax[im] = 2.0 * math.sqrt(temp)
        else:
            qwrmax[im] = 0.0
