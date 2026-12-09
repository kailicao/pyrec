"""Python version of microdiff_mte.f (YREC 7be4133): "model to equal",
the model interpolated onto an equally spaced grid in radius.

Functions
---------
microdiff_mte : The routine (MICRODIFF_MTE): microdiff_mte_core, compiled with Numba (accel.USE_NUMBA), plain
    otherwise.
microdiff_mte_core : Its arithmetic, SDEL, LDIFLI, and the routine's SAVE'd arrays as arguments; with Numba,
    compiled from the same source as `_microdiff_mte_nb`.
_lagrange, _lin, _find_k0 : Its repeated statements, and their kernels (`_nb`).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import dimensions_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.utilities.interp import _interp_nb, interp

JSON = dimensions_mod.json

# The Fortran's local arrays (SAVE).
facinterp = np.zeros(5)
facderiv = np.zeros(5)
tabler = np.zeros(5)


def _lagrange(fi, f, k0):
    # FACINTERP(1)*F(K0) + ... + FACINTERP(4)*F(K0+3), in the Fortran's
    # order (Fortran lines 152–187, 246–275); fi is FACINTERP.
    return (fi[1] * f[k0] + fi[2] * f[k0 + 1]
            + fi[3] * f[k0 + 2] + fi[4] * f[k0 + 3])


def _lin(f, iu, fx):
    # The first midpoint's linear interpolation (Fortran lines 106–114).
    return f[iu - 1] + fx * (f[iu] - f[iu - 1])


def _find_k0(r, jmin, iend, m, hru):
    # Labels 20/30 (and 80/90): the first model point J >= JMIN at or above
    # radius r gives the four interpolation points K0..K0+3, kept inside
    # 1..M; returns (k0, jmin) (Fortran lines 128–141, 222–235).
    for j in range(jmin, iend + 1):
        if hru[j] >= r:
            k0 = max(j - 2, 1)
            k0 = min(k0, m - 3)
            return k0, j
    return m - 3, m


def microdiff_mte(nlight: int, cslight: np.ndarray, hcomp: np.ndarray, hqpr: np.ndarray, hru: np.ndarray,
                  hs1: np.ndarray, ibegin: int, iend: int, m: int, dr: float, npt: int, oden: np.ndarray,
                  otem: np.ndarray, em: np.ndarray, er: np.ndarray, eden: np.ndarray, etem: np.ndarray,
                  ehqpr: np.ndarray, edelr: np.ndarray, ex: np.ndarray, ey: np.ndarray, ez: np.ndarray, eli: np.ndarray,
                  em_h: np.ndarray, er_h: np.ndarray, eden_h: np.ndarray, etem_h: np.ndarray, ehqpr_h: np.ndarray,
                  edelr_h: np.ndarray, ex_h: np.ndarray, ey_h: np.ndarray, ez_h: np.ndarray,
                  eli_h: np.ndarray) -> tuple[float, int]:
    """Interpolate the model between shells ibegin and iend onto an equally
    spaced grid in radius, at the grid points (e...) and the midpoints
    between them (e..._h), for MICRODIFF.

    Translates: microdiff_mte.f#MICRODIFF_MTE (7be4133)

    Arguments: nlight light elements, at the hcomp rows cslight[1..nlight];
    the model's hcomp[k, j], hqpr, radius hru (Rsun), mass hs1, density
    oden and temperature otem, with m shells; the gradient comes from
    scrtch_mod.sdel[2, j]. dr and npt are passed in with any value.
    Arrays have index 0 unused.

    Sets in place: em, er, eden, etem, ehqpr, edelr, ex, ey, ez, eli[kk, i]
    on the npt grid points, and the same with _h on the npt - 1 midpoints.

    Returns (dr, npt): the grid spacing and the number of grid points.

    """

    kernel = _microdiff_mte_nb if accel.USE_NUMBA else microdiff_mte_core
    return kernel(nlight, cslight, hcomp, hqpr, hru, hs1, ibegin, iend, m, dr, npt, oden, otem, em, er, eden, etem,
                  ehqpr, edelr, ex, ey, ez, eli, em_h, er_h, eden_h, etem_h, ehqpr_h, edelr_h, ex_h, ey_h, ez_h, eli_h,
                  scrtch_mod.sdel, nmlpar_mod.ldifli, facinterp, facderiv, tabler)


def microdiff_mte_core(nlight: int, cslight: np.ndarray, hcomp: np.ndarray, hqpr: np.ndarray, hru: np.ndarray,
                       hs1: np.ndarray, ibegin: int, iend: int, m: int, dr: float, npt: int, oden: np.ndarray,
                       otem: np.ndarray, em: np.ndarray, er: np.ndarray, eden: np.ndarray, etem: np.ndarray,
                       ehqpr: np.ndarray, edelr: np.ndarray, ex: np.ndarray, ey: np.ndarray, ez: np.ndarray,
                       eli: np.ndarray, em_h: np.ndarray, er_h: np.ndarray, eden_h: np.ndarray, etem_h: np.ndarray,
                       ehqpr_h: np.ndarray, edelr_h: np.ndarray, ex_h: np.ndarray, ey_h: np.ndarray,
                       ez_h: np.ndarray, eli_h: np.ndarray, sdel: np.ndarray, ldifli: bool, facinterp: np.ndarray,
                       facderiv: np.ndarray, tabler: np.ndarray) -> tuple[float, int]:
    """MICRODIFF_MTE's arithmetic, as microdiff_mte, with scrtch_mod's SDEL, the namelist's LDIFLI, and the
    routine's SAVE'd FACINTERP, FACDERIV, TABLER as arguments. Returns (dr, npt).

    Translates: microdiff_mte.f#MICRODIFF_MTE (7be4133)

    """

    # Find the minimum model point spacing in radius, in the 20 layers below
    # the surface convection zone (Fortran lines 53–60).
    # Question (see the page): only these 20 layers.
    drtot = hru[iend] - hru[ibegin]
    drmin = drtot
    istart = max(iend - 20, ibegin + 1)
    for i in range(istart, iend + 1):
        drmin = min(drmin, hru[i] - hru[i - 1])

    # The minimum number of equally spaced points such that DR <= DRMIN
    # (Fortran lines 61–64).
    # Question (see the page): NPT points make NPT - 1 intervals.
    npt = int(drtot / drmin)
    # MOD(DRTOT,DRMIN): the exact remainder, C's fmod; np.fmod, which Numba compiles (math.fmod it does not).
    if np.fmod(drtot, drmin) != 0.0:
        npt = npt + 1

    # At least 4 points, as the 4-point Lagrangian stencils read
    # ER(K0..K0+3), and at most JSON; the spacing (Fortran lines 65–83).
    npt = max(npt, 4)
    halfjson = JSON
    npt = min(npt, halfjson)
    dr = drtot / float(npt - 1)

    # Equally spaced radii at the zone midpoints (Fortran lines 84–94); the
    # NPT = 2 branch and the debug PRINT cannot run.
    er_h[1] = hru[ibegin] + 0.5 * dr
    if npt == 2:
        er_h[2] = er_h[1] + dr
    else:
        for i in range(2, npt):  # DO 10
            er_h[i] = er_h[i - 1] + dr

    # First midpoint: linear interpolation (Fortran lines 96–119).
    # Suspected bug (see the page): the search runs over model indices
    # 2..NPT, not IBEGIN+1..IEND.
    iu = npt
    for k in range(2, npt + 1):  # DO 15
        if hru[k] >= er_h[1]:
            iu = k
            break
    fx = (er_h[1] - hru[iu - 1]) / (hru[iu] - hru[iu - 1])


    em_h[1] = _lin(hs1, iu, fx)
    eden_h[1] = _lin(oden, iu, fx)
    etem_h[1] = _lin(otem, iu, fx)
    ehqpr_h[1] = _lin(hqpr, iu, fx)
    edelr_h[1] = sdel[2, iu - 1] + fx * (sdel[2, iu] - sdel[2, iu - 1])
    ex_h[1] = hcomp[1, iu - 1] + fx * (hcomp[1, iu] - hcomp[1, iu - 1])
    ey_h[1] = hcomp[2, iu - 1] + fx * (hcomp[2, iu] - hcomp[2, iu - 1])
    ez_h[1] = hcomp[3, iu - 1] + fx * (hcomp[3, iu] - hcomp[3, iu - 1])
    if ldifli:
        for kk in range(1, nlight + 1):
            ii = cslight[kk]
            eli_h[kk, 1] = (hcomp[ii, iu - 1]
                            + fx * (hcomp[ii, iu] - hcomp[ii, iu - 1]))

    # Other midpoints: 4-point Lagrange interpolation. JMIN is the uppermost
    # model point above the previous grid point (Fortran lines 121–188).
    # Question (see the page): the interpolated composition can overshoot.
    jmin = ibegin + 1
    for i in range(2, npt):  # DO 50
        k0, jmin = _find_k0(er_h[i], jmin, iend, m, hru)
        for k in range(1, 5):
            tabler[k] = hru[k0 + k - 1]
        interp(tabler, facinterp, facderiv, er_h[i])
        em_h[i] = _lagrange(facinterp, hs1, k0)
        eden_h[i] = _lagrange(facinterp, oden, k0)
        etem_h[i] = _lagrange(facinterp, otem, k0)
        ehqpr_h[i] = _lagrange(facinterp, hqpr, k0)
        edelr_h[i] = _lagrange(facinterp, sdel[2, :], k0)
        ex_h[i] = _lagrange(facinterp, hcomp[1, :], k0)
        ey_h[i] = _lagrange(facinterp, hcomp[2, :], k0)
        ez_h[i] = _lagrange(facinterp, hcomp[3, :], k0)
        if ldifli:
            for kk in range(1, nlight + 1):
                eli_h[kk, i] = _lagrange(facinterp, hcomp[cslight[kk], :], k0)

    # Equally spaced radii at the zone centers (Fortran lines 190–194).
    er[1] = hru[ibegin]
    for i in range(2, npt + 1):
        er[i] = er[i - 1] + dr

    # First point: by definition, at the starting point (Fortran lines
    # 199–214).
    em[1] = hs1[ibegin]
    eden[1] = oden[ibegin]
    etem[1] = otem[ibegin]
    ehqpr[1] = hqpr[ibegin]
    edelr[1] = sdel[2, ibegin]
    ex[1] = hcomp[1, ibegin]
    ey[1] = hcomp[2, ibegin]
    ez[1] = hcomp[3, ibegin]
    if ldifli:
        for kk in range(1, nlight + 1):
            eli[kk, 1] = hcomp[cslight[kk], ibegin]

    # Other points: 4-point Lagrange interpolation (Fortran lines 215–277).
    jmin = ibegin + 1
    for i in range(2, npt):  # DO 70
        k0, jmin = _find_k0(er[i], jmin, iend, m, hru)
        for k in range(1, 5):
            tabler[k] = hru[k0 + k - 1]
        interp(tabler, facinterp, facderiv, er[i])
        em[i] = _lagrange(facinterp, hs1, k0)
        eden[i] = _lagrange(facinterp, oden, k0)
        etem[i] = _lagrange(facinterp, otem, k0)
        ehqpr[i] = _lagrange(facinterp, hqpr, k0)
        edelr[i] = _lagrange(facinterp, sdel[2, :], k0)
        ex[i] = _lagrange(facinterp, hcomp[1, :], k0)
        ey[i] = _lagrange(facinterp, hcomp[2, :], k0)
        ez[i] = _lagrange(facinterp, hcomp[3, :], k0)
        if ldifli:
            for kk in range(1, nlight + 1):
                eli[kk, i] = _lagrange(facinterp, hcomp[cslight[kk], :], k0)

    # Last point: by definition, at the ending point (Fortran lines
    # 278–292).
    em[npt] = hs1[iend]
    eden[npt] = oden[iend]
    etem[npt] = otem[iend]
    ehqpr[npt] = hqpr[iend]
    edelr[npt] = sdel[2, iend]
    ex[npt] = hcomp[1, iend]
    ey[npt] = hcomp[2, iend]
    ez[npt] = hcomp[3, iend]
    if ldifli:
        for kk in range(1, nlight + 1):
            eli[kk, npt] = hcomp[cslight[kk], iend]

    return dr, npt


_lagrange_nb = accel.njit(_lagrange, _nrt=False)
_lin_nb = accel.njit(_lin, _nrt=False)
_find_k0_nb = accel.njit(_find_k0, _nrt=False)
_microdiff_mte_nb = accel.njit_as(microdiff_mte_core, interp=_interp_nb, _lagrange=_lagrange_nb, _lin=_lin_nb,
                                  _find_k0=_find_k0_nb)
