"""Python version of rhoofp06.f (YREC 7be4133): the density for a given X, T6, and pressure, from the OPAL 2006
equation of state.

Functions
---------
rhoofp06_prad : The radiation pressure 4/3 (sigma/c) T6^4 in Mb, T6^4 by squaring (line 46).
rhoofp06_xindex : The composition index MLO, by bisection in the tables' X (label 8).
rhoofp06_tindex : The temperature index KLO, by bisection in T6 from the top (label 11).
rhoofp06 : The density at (X, T6, P) (the routine; its Numba kernel when accel.USE_NUMBA).

The utilities' kernels are `_<name>_nb`; the routine's kernel is `_rhoofp06_nb`, which calls esac06's kernel and is
called by oeqos06's; `_rhoofp06_s` takes the module arrays from esac06's structure.
The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured). `_rhoofp06_s` too: It reads the arrays from esac06.eos_tuple().

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import aeos06_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import esac06 as esac06_mod
from pyrec._translated.eos.esac06 import _esac06_nb, esac06

# PARAMETER (mx=5, mv=10, nr=169, nt=197): the table's dimensions (Fortran line 22).
MX = 5
MV = 10
NR = 169
NT = 197
SIGMACC = 1.8914785e-3    # DATA: a/3 in the table's units (Mb per T6**4) (Fortran line 40)
XTOL = 1.0e-7             # The tolerance on X in the bisection (Fortran line 53).
PMAX_MARGIN = 1.25        # A pressure up to 1.25 times the table's largest at this T6 is accepted (line 81).
RHO_FLOOR = 1.0e-14       # The lowest first guess (Fortran line 97).
GUESS_DOWN = 0.2          # The first guess's factors, down and up (Fortran lines 96 and 102).
GUESS_UP = 5.0
PTOL = 1.0e-5             # The relative tolerance on the pressure (Fortran line 120; MR 2025-10-10).
MAXIT = 11                # The regula falsi's steps at most (Fortran lines 128 and 135).
FAIL = -999.0             # The value returned on failure (label 999).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def rhoofp06_prad(t6: float) -> float:
    """The radiation pressure in Mb (Fortran lines 44 and 46: RAT = SIGMACC; PR = 4/3 RAT T6**4).

    T6**4 is computed as gfortran computes an integer power, (x*x)*(x*x), not by pow() as Python's ** does.

    Parameters
    ----------
    t6 : float
        The temperature in 10^6 K.

    Returns
    -------
    float
        The radiation pressure, Mb.

    """
    t62 = t6 * t6
    return 4.0 / 3.0 * SIGMACC * (t62 * t62)


def rhoofp06_xindex(x: float, xa: np.ndarray) -> int:
    """The composition index MLO: bisection for X among the tables' X values (label 8, Fortran lines 49–60).

    Parameters
    ----------
    x : float
        The hydrogen mass fraction.
    xa : np.ndarray, shape: `(MX + 1,)`, dtype: ``float64``
        aeos06_mod.xa, the tables' X (index 0 unused).

    Returns
    -------
    int
        MLO, 2..MX-1.

    """
    ilo = 2
    ihi = MX
    while ihi - ilo > 1:
        imd = (ihi + ilo) // 2
        if x <= xa[imd] + XTOL:
            ihi = imd
        else:
            ilo = imd
    return ilo


def rhoofp06_tindex(t6: float, t6list: np.ndarray) -> int:
    """The temperature index KLO: bisection for T6 along T6LIST(1, .), from the top (label 11, Fortran lines 62–77).

    Parameters
    ----------
    t6 : float
        The temperature in 10^6 K.
    t6list : np.ndarray, shape: `(NR + 1, NT + 1)`, dtype: ``float64``
        aeos06_mod.t6list; row 1 is read, decreasing with its index.

    Returns
    -------
    int
        KLO (label 14).

    """
    ilo = NT
    ihi = 2
    while ilo - ihi > 1:
        imd = (ihi + ilo) // 2
        if t6 == t6list[1, imd]:
            ilo = imd
            break                                   # go to 14
        if t6 <= t6list[1, imd]:
            ihi = imd
        else:
            ilo = imd
    return ilo


_rhoofp06_prad_nb = accel.njit(rhoofp06_prad, _nrt=False)
_rhoofp06_xindex_nb = accel.njit(rhoofp06_xindex, _nrt=False)
_rhoofp06_tindex_nb = accel.njit(rhoofp06_tindex, _nrt=False)


def rhoofp06(x: float, t6: float, p: float, irad: int) -> float:
    """Invert the OPAL 2006 EOS: the density whose gas pressure matches p (less the radiation pressure when irad is
    1), by bisection in the table's X and T6 grids, then up to MAXIT steps of regula falsi on esac06 called without
    radiation.

    Translates: rhoofp06.f#RHOOFP06 (7be4133)

    Parameters
    ----------
    x : float
        The hydrogen mass fraction X.
    t6 : float
        The temperature in 10^6 K.
    p : float
        The pressure, Mb.
    irad : int
        1 if p includes radiation.

    Returns
    -------
    float
        The density, or FAIL (-999.0) out of the table, without convergence, or at esac06's alternate return.

    """
    if accel.USE_NUMBA:
        esac06_mod.st[12:16] = 0
        res, status, rlast = _rhoofp06_s(x, t6, p, irad, esac06_mod.eos_tuple())
        if rlast != 0.0:                            # esac06 was called (at rlast): its module scalars, messages
            esac06_mod.finish(status, x, t6, rlast)
        return res

    # The gas pressure (Fortran lines 44–47).
    a = aeos06_mod
    eos = eos06misc_mod.eos
    nra = eos06misc_mod.nra
    pr = 0.0
    if irad == 1:
        pr = rhoofp06_prad(t6)                      # Mb
    pnr = p - pr

    # Bisection for the composition index (label 8) (Fortran lines 49–60).
    mlo = rhoofp06_xindex(x, a.xa)

    # Bisection for the temperature index (label 11), from the top (Fortran lines 62–77).
    klo = rhoofp06_tindex(t6, a.t6list)             # label 14

    # The table's pressure range at this temperature (Fortran lines 79–87).
    pmax = a.xz[mlo, 1, klo, nra[klo]] * t6 * a.rho[nra[klo]]
    pmin = a.xz[mlo, 1, klo, 1] * t6 * a.rho[1]
    if pnr > PMAX_MARGIN * pmax or pnr < pmin:
        return FAIL                                 # go to 999

    # Two first guesses (Fortran lines 89–108).
    rhog1 = a.rho[nra[klo]] * pnr / pmax
    if esac06(x, t6, rhog1, 1, 0):
        return FAIL
    p1 = eos[1]
    if p1 > pnr:
        p2 = p1
        rhog2 = rhog1
        rhog1 = GUESS_DOWN * rhog1
        if rhog1 < RHO_FLOOR:
            rhog1 = RHO_FLOOR
        if esac06(x, t6, rhog1, 1, 0):
            return FAIL
        p1 = eos[1]
    else:
        rhog2 = GUESS_UP * rhog1
        if rhog2 > a.rho[nra[klo]]:
            rhog2 = a.rho[nra[klo]]
        if esac06(x, t6, rhog2, 1, 0):
            return FAIL
        p2 = eos[1]

    # Regula falsi (label 1), at most MAXIT steps (Fortran lines 110–139).
    icount = 0
    while True:
        icount = icount + 1
        rhog3 = rhog1 + (rhog2 - rhog1) * (pnr - p1) / (p2 - p1)
        if esac06(x, t6, rhog3, 1, 0):
            return FAIL
        p3 = eos[1]
        # Question (see the page): the tolerance 1e-5 (MR 2025-10-10).
        if abs((p3 - pnr) / pnr) < PTOL:
            return rhog3
        if p3 > pnr:
            rhog2 = rhog3
            p2 = p3
        else:
            rhog1 = rhog3
            p1 = p3
        if icount >= MAXIT:
            return FAIL                             # no convergence


@accel.njit(_nrt=False)
def _rhoofp06_nb(x: float, t6: float, p: float, irad: int, nra: np.ndarray, xz: np.ndarray, t6list: np.ndarray,
                 t6a: np.ndarray, rho: np.ndarray, dfs: np.ndarray, dfsr: np.ndarray, dfsx: np.ndarray, xa: np.ndarray,
                 esk: np.ndarray, esk2: np.ndarray, epl: np.ndarray, xx: np.ndarray, eos: np.ndarray, q: np.ndarray,
                 h: np.ndarray, zz: np.ndarray, iri: np.ndarray, xx12: np.ndarray, xx13: np.ndarray, xx23: np.ndarray,
                 xx1sq: np.ndarray, xx1pxx2: np.ndarray, frac: np.ndarray, eion: np.ndarray, anum: np.ndarray,
                 amas: np.ndarray, st: np.ndarray, fs: np.ndarray, log_i: np.ndarray, log_f: np.ndarray) -> tuple:
    """The Numba kernel of rhoofp06, calling esac06's kernel: the plain code's operations on the module arrays passed
    in (esac06.eos_arrays, after eos06misc_mod.nra).

    Parameters
    ----------
    x, t6, p, irad : float or int
        As for rhoofp06.
    nra : np.ndarray, shape: `(NT + 1,)`, dtype: ``int64``
        eos06misc_mod.nra, the number of densities at each temperature.
    xz, t6list, ..., log_i, log_f : np.ndarray
        The module arrays of esac06.eos_arrays(), in its order (see esac06._esac06_nb).

    Returns
    -------
    rho, status, rlast : float, int, float
        The density or FAIL; the status of the last esac06 call; the density it was called at, or 0.0 if it was not
        called, for esac06.finish to write back what the last call set. The messages of every call are kept in
        log_i and log_f.

    """
    # The gas pressure (Fortran lines 44–47).
    nlog = 0
    called = 0.0
    status = 0
    pr = 0.0
    if irad == 1:
        pr = _rhoofp06_prad_nb(t6)
    pnr = p - pr

    # The composition and temperature indices (Fortran lines 49–77).
    mlo = _rhoofp06_xindex_nb(x, xa)
    klo = _rhoofp06_tindex_nb(t6, t6list)

    # The table's pressure range at this temperature (Fortran lines 79–87).
    pmax = xz[mlo, 1, klo, nra[klo]] * t6 * rho[nra[klo]]
    pmin = xz[mlo, 1, klo, 1] * t6 * rho[1]
    if pnr > PMAX_MARGIN * pmax or pnr < pmin:
        return FAIL, status, called

    # Two first guesses (Fortran lines 89–108). Each esac06 call starts its messages at st[12] = 0; they are kept by
    # moving the count on (nlog, the true count: a slice past the rows is empty, and _log writes no row there)
    # before the next call.
    rhog1 = rho[nra[klo]] * pnr / pmax
    status = _esac06_nb(x, t6, rhog1, 1, 0, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2, epl, xx, eos, q,
                        h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum, amas, st, fs,
                        log_i[nlog:], log_f[nlog:])
    called = rhog1
    nlog = nlog + st[12]
    if status != 0:
        st[12] = nlog
        return FAIL, status, called
    p1 = eos[1]
    if p1 > pnr:
        p2 = p1
        rhog2 = rhog1
        rhog1 = GUESS_DOWN * rhog1
        if rhog1 < RHO_FLOOR:
            rhog1 = RHO_FLOOR
        status = _esac06_nb(x, t6, rhog1, 1, 0, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2, epl, xx, eos,
                            q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum, amas, st, fs,
                            log_i[nlog:], log_f[nlog:])
        called = rhog1
        nlog = nlog + st[12]
        if status != 0:
            st[12] = nlog
            return FAIL, status, called
        p1 = eos[1]
    else:
        rhog2 = GUESS_UP * rhog1
        if rhog2 > rho[nra[klo]]:
            rhog2 = rho[nra[klo]]
        status = _esac06_nb(x, t6, rhog2, 1, 0, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2, epl, xx, eos,
                            q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum, amas, st, fs,
                            log_i[nlog:], log_f[nlog:])
        called = rhog2
        nlog = nlog + st[12]
        if status != 0:
            st[12] = nlog
            return FAIL, status, called
        p2 = eos[1]
    # Regula falsi (label 1), at most MAXIT steps (Fortran lines 110–139).
    icount = 0
    while True:
        icount = icount + 1
        rhog3 = rhog1 + (rhog2 - rhog1) * (pnr - p1) / (p2 - p1)
        status = _esac06_nb(x, t6, rhog3, 1, 0, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2, epl, xx, eos,
                            q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum, amas, st, fs,
                            log_i[nlog:], log_f[nlog:])
        called = rhog3
        nlog = nlog + st[12]
        st[12] = nlog
        if status != 0:
            return FAIL, status, called
        p3 = eos[1]
        if abs((p3 - pnr) / pnr) < PTOL:
            return rhog3, status, called
        if p3 > pnr:
            rhog2 = rhog3
            p2 = p3
        else:
            rhog1 = rhog3
            p1 = p3
        if icount >= MAXIT:
            return FAIL, status, called


@accel.njit(_nrt=False)
def _rhoofp06_s(x: float, t6: float, p: float, irad: int, s) -> tuple:
    """_rhoofp06_nb with the module arrays taken from s (esac06.eos_tuple())."""
    return _rhoofp06_nb(x, t6, p, irad, s.nra, s.xz, s.t6list, s.t6a, s.rho, s.dfs, s.dfsr, s.dfsx, s.xa, s.esk,
                        s.esk2, s.epl, s.xx, s.eos, s.q, s.h, s.zz, s.iri, s.xx12, s.xx13, s.xx23, s.xx1sq,
                        s.xx1pxx2, s.frac, s.eion, s.anum, s.amas, s.sti, s.fs, s.log_i, s.log_f)
