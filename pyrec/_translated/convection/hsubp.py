"""Python version of hsubp.f (YREC 7be4133): the pressure scale height at
the edge of a convective region, for the overshoot.

Functions
---------
hsubp : The scale height at one point (plain Python: the EOS through eqstat's dispatch; about 100 calls in the run).

Variables
---------
fxion : The ionization fractions from the equation of state (SAVE).

"""

import math

import numpy as np

from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.io import nmlpar_mod
from pyrec.support.hook import eqstat  # the installed EOS family's plain code

# SAVE: the ionization fractions from the equation of state.
fxion = np.zeros(3 + 1)


def hsubp(hcomp: np.ndarray, hd: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, ht: np.ndarray, jedge: int,
          pscahe: float) -> float:
    """Return the hydrostatic pressure scale height P r**2 / (rho G m) at
    point jedge, with rho from the equation of state at the point's P,
    T, X, Z (setting the Debye-Hueckel composition first, with
    nmlpar_mod.ldh).

    Translates: hsubp.f#HSUBP (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition.
    hd, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, log P, log r, log m, and log T.
    jedge : int
        The point.
    pscahe : float
        Set only.

    Returns
    -------
    float
        pscahe, the pressure scale height (cm).

    """
    c = constants_mod

    # The equation of state at the point (Fortran lines 51–70).
    lderiv = False
    latmo = True
    ksaha = 0
    x = hcomp[1, jedge]
    z = hcomp[3, jedge]
    pl = hp[jedge]
    tl = ht[jedge]
    dl = hd[jedge]
    if nmlpar_mod.ldh:
        # Question (see the page): overwrites the Debye-Hueckel
        # composition other EOS callers may rely on.
        debhu_mod.xxdh = hcomp[1, jedge]
        debhu_mod.yydh = hcomp[2, jedge] + hcomp[4, jedge]
        debhu_mod.zzdh = hcomp[3, jedge]
        debhu_mod.zdh[1] = hcomp[5, jedge] + hcomp[6, jedge]
        debhu_mod.zdh[2] = hcomp[7, jedge] + hcomp[8, jedge]
        debhu_mod.zdh[3] = hcomp[9, jedge] + hcomp[10, jedge] + hcomp[11, jedge]
    (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp,
     dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
        tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        lderiv, latmo, ksaha)

    # The pressure scale height (Fortran lines 71–75).
    # Question (see the page): the EOS density, not hd[jedge].
    sl = hs[jedge]
    rl = hr[jedge]
    pscap = rmu * math.exp(c.cln * (tl - c.cgl - sl + rl + rl))  # noqa: F841  (unused in the Fortran too)
    pscahe = math.exp(c.cln * (pl + 2.0 * rl - dl - c.cgl - sl))
    return pscahe
