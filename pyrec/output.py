"""The .store file's profile of a model: the output half of YREC's STITCH, whose other half, the envelope's and the
atmosphere's integration, is the atmosphere family's.

The lines are the translated stitch's (pyrec._translated.io.stitch's StitchLines and stitch_lines, formats 62, 63, 64),
so that the NPY path records the same blocks (npyio's "stitch_lines") and scripts/npz_to_text.py converts them. What
this module adds to them is the profiles derived for output: the local gravity, the envelope's masses, the rotation's
shape terms, and the atmosphere's radii. The envelope and atmosphere are integrated by the installed atmosphere family
(`envelope_profile`), which fills envstruct_mod's and atmstruct_mod's profiles read here.

Functions
---------
stitch : One model's profile written to the .store unit (pyrec._translated.io.stitch.stitch's arguments, its lines bit
for bit).

"""

from __future__ import annotations

import math

import numpy as np

from pyrec._translated.atmosphere import atmstruct_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.atmosphere import envstruct_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.rotation import roten_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.io import sound_mod
from pyrec._translated.rotation import temp2_mod
from pyrec._translated.io.stitch import StitchLines

JSON = dimensions_mod.json

# stitch.f's SAVE (Fortran line 87), kept here: b (L) is set only when the envelope is written but written by the
# atmosphere's lines, so an atmosphere without an envelope writes the value of an earlier call (suspected bug, on the
# map site's stitch.f page). It changes later output, not later results; with the output it is the output's (not
# State's).
b = 0.0
# Suspected bug (the map site's stitch.f page): LPULPT is never set in STITCH; False stands for the Fortran's undefined
# value.
lpulpt = False
envs1 = np.zeros(JSON + 1)       # the envelope's masses (g), a work array


def stitch(hcomp: np.ndarray, hr: np.ndarray, hp: np.ndarray, hd: np.ndarray, hs: np.ndarray, ht: np.ndarray,
           hl: np.ndarray, hs1: np.ndarray, omega: np.ndarray, eta2: np.ndarray, hi: np.ndarray, r0: np.ndarray,
           hjm: np.ndarray, fp: np.ndarray, ft: np.ndarray, teffl: float, hstot: float, bl: float, m: int,
           lc: np.ndarray, model: int, cmixl: float) -> None:
    """Write one model's full profile to the .store unit ISTOR, as pyrec._translated.io.stitch.stitch (its parameters):
    the interior shells; with LSTENV, the envelope integrated again by the installed atmosphere family at fixed output
    steps; with LSTATM, the atmosphere.

    Translates: stitch.f#STITCH (7be4133 with its pull requests' fixes), lines 108-137 and 191-243 (the integration,
    lines 140-189, is pyrec.physics.atmosphere.Atmosphere.envelope_profile).

    """

    global b
    from pyrec.support import hook as families
    c = constants_mod
    nml = nmlpar_mod
    sc = scrtch_mod
    es = envstruct_mod
    at = atmstruct_mod
    unit = iounits_mod.istor
    zeros11 = [0.0] * 11

    # The interior shells (Fortran lines 108–137): the local gravity, the rotation's shape terms.
    cg = math.exp(c.cln * c.cgl)
    sg = 0.0
    block = StitchLines(m)
    for i in range(1, m + 1):
        sg = math.exp(c.cln * (c.cgl - 2.0 * hr[i])) * hs1[i]
        k = i - 1
        block.set62(k, model, i, hs[i], hr[i], hl[i], hp[i], ht[i], hd[i],
                    omega[i], lc[i], True, False, False, hcomp[:, i])
        # Beta of an interior shell is the interior's SBETA (YREC's fix of stitch.f bug 2: it was read from the
        # envelope's EBETAS).
        block.f63[k] = [sc.so[i], sg, sc.sdel[1, i], sc.sdel[2, i],
                        sc.sdel[3, i], sc.svel[i], sound_mod.gam1[i],
                        sc.sfxion[1, i], sc.sfxion[2, i], sc.sfxion[3, i],
                        sc.sbeta[i], sc.seta[i], sc.seg[1, i], sc.seg[2, i],
                        sc.seg[3, i], sc.seg[4, i], sc.seg[5, i],
                        sc.sesum[i], sc.seg[6, i], sc.seg[7, i], sc.scp[i],
                        pulse1_mod.pqdt[i]]
        if nml.lrot:
            fm = math.exp(c.cln * hs[i])
            duma = c.cc13 * (omega[i] * omega[i]) / (cg * fm) * 5.0 / (2.0 + eta2[i])
            a = duma * ((r0[i] * r0[i]) * r0[i])
            rpoleq = (1.0 - a) / (1.0 + 0.5 * a)
            vtot = temp2_mod.ves[i] + temp2_mod.vgsf[i] + temp2_mod.vss[i]
            block.f64[k] = [a, rpoleq, fp[i], ft[i], hjm[i], hi[i],
                            roten_mod.derot[i], temp2_mod.ves[i],
                            temp2_mod.vgsf[i], temp2_mod.vss[i], vtot]
        else:
            block.f64[k] = zeros11
    block.write(unit)

    if nml.lstenv:
        # The envelope, integrated again by the atmosphere family (stitch.f lines 140–189).
        b = math.exp(c.cln * bl)
        families.atmosphere().envelope_profile(bl, teffl, hstot, fp[m], ft[m], hcomp[1, m], hcomp[3, m], hp[m],
                                               bool(lc[m]), cmixl, lpulpt)

        # The envelope's masses, then one line per point (Fortran lines 191–208).
        for i in range(1, es.numenv + 1):  # vectorized by gfortran -O3: libmvec's EXP (libmvec.py)
            vexp = libmvec.exp if libmvec.vector_loop(1, es.numenv, i) else math.exp
            envs1[i] = vexp(c.cln * (es.envs[i] + hstot))
        block = StitchLines(es.numenv)
        for i in range(m + 1, m + es.numenv + 1):
            k = i - m
            sg = math.exp(c.cln * (c.cgl - 2.0 * es.envr[k])) * envs1[k]
            block.set62(k - 1, model, i, es.envs[k] + hstot, es.envr[k],
                        es.envl[k], es.envp[k], es.envt[k], es.envd[k],
                        omega[m], es.lcenv[k], False, True, False,
                        hcomp[:, m])
            block.f63[k - 1] = ([es.envo[k], sg, es.edels[1, k], es.edels[2, k],
                                 es.edels[3, k], es.evels[k], es.egam1[k],
                                 es.efxions[1, k], es.efxions[2, k],
                                 es.efxions[3, k], es.ebetas[k]]
                                + [0.0] * 9 + [es.eqcp[k], es.eqdt[k]])
            block.f64[k - 1] = zeros11
        block.write(unit)

    if nml.lstatm:
        # The atmosphere (Fortran lines 213–243): the radii from the envelope's base. Question (stitch.f's page):
        # without LSTENV, numenv and envr are those of an earlier integration. Suspected bug (the page): b may be
        # from an earlier call. The base radius is the outer shell's when no envelope point is stored (MHP 10/30/26).
        if es.numenv > 0:
            rbase = es.envr[es.numenv]
        else:
            rbase = hr[m]
        block = StitchLines(at.numatm)
        for i in range(at.numatm, 0, -1):
            rad = math.log10(math.exp(c.cln * rbase) + at.atmor[i])
            # The gravity at each atmosphere point (YREC's fix of stitch.f bug 3: the last envelope point's was
            # written).
            sg = math.exp(c.cln * (c.cgl + hstot - 2.0 * rad))
            k = at.numatm - i
            block.set62(k, model, at.numatm - i + m + es.numenv, hstot, rad,
                        b, at.atmop[i], at.atmot[i], at.atmod[i], omega[m],
                        False, False, False, True, hcomp[:, m])
            block.f63[k] = ([at.atmoo[i], sg, at.adels[1, i], at.adels[2, i],
                             at.adels[3, i], 0.0, at.agam1[i],
                             at.afxions[1, i], at.afxions[2, i],
                             at.afxions[3, i], at.abetas[i]]
                            + [0.0] * 9 + [at.atmocp[i], at.aqdt[i]])
            block.f64[k] = zeros11
        block.write(unit)
