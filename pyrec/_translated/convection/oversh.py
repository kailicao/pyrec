"""Python version of oversh.f (YREC 7be4133): convective overshoot at the
edges of each convection zone.

Functions
---------
_zone_lines : The zones' edges as format 110 writes them (gfortran's format reversion included).
oversh : The overshoot at each zone's edges (plain Python: it writes text, and runs about once a model).

"""

import math

import numpy as np

from pyrec._translated.io import constants_mod
from pyrec._translated.convection import dpmix_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.convection.hsubp import hsubp


def _zone_lines(label: str, mx: np.ndarray, nzone: int) -> str:
    """FORMAT(1X,label,4('[',I4,'-',I4,' ]')): four zones a line; further
    lines restart at the repeated group, without the label (Fortran's
    format reversion; Fortran lines 170–176).

    Parameters
    ----------
    label : str
        The text after the leading blank.
    mx : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The zones' edges, mx[i, 1..2].
    nzone : int
        The number of zones written.

    Returns
    -------
    str
        The lines, joined by newlines (no trailing newline).

    """
    groups = [f"[{mx[i, 1]:4d}-{mx[i, 2]:4d} ]" for i in range(1, nzone + 1)]
    lines = [" " + label + "".join(groups[:4])]
    for n in range(4, len(groups), 4):
        lines.append("".join(groups[n:n + 4]))
    # When the items run out inside a line, gfortran still writes the
    # group's '[' before the next I4: a format's processing stops only at a
    # data edit descriptor.
    if len(groups) % 4 or not groups:
        lines[-1] += "["
    return "\n".join(lines)


def oversh(hcomp: np.ndarray, hd: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, ht: np.ndarray, m: int,
           mxzone: np.ndarray, mxzon0: np.ndarray, nzone: int) -> None:
    """Extend each convection zone by overshoot: by alpha_c H_P above a
    core (with LOVMAX, at most beta_c r), alpha_e H_P below the envelope,
    alpha_m H_P both ways for an intermediate zone. H_P is the pressure
    scale height at the zone's formal edge (HSUBP). Also sets IOV1, IOV2
    in DPMIX_MOD for the last zone overshooting downward.

    Translates: oversh.f#OVERSH (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition (index 0 unused).
    hd, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log rho, log P, log r, the mass coordinate, and log T.
    m : int
        The number of shells.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        Changed in place: the zones' edges, mxzone[i, 1..2].
    mxzon0 : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The edges without overshoot.
    nzone : int
        The number of zones.

    """
    nml = nmlpar_mod
    cln = constants_mod.cln
    ishort = iounits_mod.ishort
    pscalu = 0.0
    pscald = 0.0

    # Fortran lines 61–62.
    # Question (see the page): IOV1, IOV2 keep only the last zone.
    dpmix_mod.iov1 = -1
    dpmix_mod.iov2 = -1

    for i in range(1, nzone + 1):
        # The zone's type and the overshoot distances (Fortran lines 64–119).
        if mxzone[i, 1] == 1:
            if mxzone[i, 2] == m:
                iounits_mod.write(ishort,
                                  " FULLY CONVECTIVE MODEL - NO OVERSHOOT")
                # Never reached: CONVEC returns before calling OVERSH for a
                # fully convective star (see the page).
                iounits_mod.write(ishort, _zone_lines(
                    "MIXED REGIONS WITHOUT OVERSHOOT", mxzon0, 1))
                return
            if not nml.lovstc:
                continue
            lflagu = True
            lflagd = False
            jedge = mxzone[i, 2]
            pscalu = hsubp(hcomp, hd, hp, hr, hs, ht, jedge, pscalu)
            if nml.lovmax:
                pscalu = min(pscalu * nml.alphac,
                             nml.betac * math.exp(cln * hr[jedge]))
            else:
                pscalu = pscalu * nml.alphac
        elif mxzone[i, 2] == m:
            if not nml.lovste:
                continue
            lflagu = False
            lflagd = True
            jedge = mxzone[i, 1]
            pscald = hsubp(hcomp, hd, hp, hr, hs, ht, jedge, pscald)
            pscald = pscald * nml.alphae
        else:
            if not nml.lovstm:
                continue
            lflagu = True
            lflagd = True
            jedge = mxzone[i, 1]
            pscald = hsubp(hcomp, hd, hp, hr, hs, ht, jedge, pscald)
            pscald = pscald * nml.alpham
            jedge = mxzone[i, 2]
            pscalu = hsubp(hcomp, hd, hp, hr, hs, ht, jedge, pscalu)
            pscalu = pscalu * nml.alpham

        # Downward: the innermost point with r >= r_edge - d (Fortran lines
        # 120–146).
        if lflagd:
            id_ = mxzone[i, 1]
            rcz = math.exp(cln * hr[id_])
            ros = rcz - pscald
            for j in range(id_ - 1, 0, -1):
                r = math.exp(cln * hr[j])
                if r < ros:
                    break       # goto 20
            else:
                j = 0
            # label 20
            mxzone[i, 1] = j + 1
            if nml.lrot and nml.linstb and mxzone[i, 1] == mxzon0[i, 1]:
                mxzone[i, 1] = mxzone[i, 1] - 1
            dpmix_mod.iov2 = id_
            dpmix_mod.iov1 = mxzone[i, 1]

        # Upward: the outermost point with r <= r_edge + d (Fortran lines
        # 147–168).
        if lflagu:
            id_ = mxzone[i, 2]
            rcz = math.exp(cln * hr[id_])
            ros = rcz + pscalu
            for j in range(id_ + 1, m + 1):
                r = math.exp(cln * hr[j])
                if r > ros:
                    break       # goto 40
            else:
                j = m + 1
            # label 40
            mxzone[i, 2] = j - 1
            if nml.lrot and nml.linstb and mxzone[i, 2] == mxzon0[i, 2]:
                mxzone[i, 2] = mxzone[i, 2] + 1

    # label 100 ends the loop. The zones without and with overshoot
    # (Fortran lines 170–176).
    iounits_mod.write(ishort, _zone_lines(
        "MIXED REGIONS WITHOUT OVERSHOOT", mxzon0, nzone))
    iounits_mod.write(ishort, _zone_lines(
        "MIXED REGIONS WITH OVERSHOOT   ", mxzone, nzone))
