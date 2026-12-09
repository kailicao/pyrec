"""Python version of t6rinteos06.f (YREC 7be4133): interpolation of one OPAL 2006 equation-of-state quantity in
temperature and density.

Functions
---------
t6rinteos06 : Interpolate one quantity on ESAC06's 4 x 4 stencil, by blending overlapping quadratics (the routine;
    its Numba kernel when accel.USE_NUMBA).

The routine's kernel is `_t6rinteos06_nb`, which esac06's kernel calls directly; `_stop` writes the message and stops
the run for a result out of range (also called by esac06.finish for its kernel's status 99).
The kernel is compiled without Numba's reference counting (`_nrt=False`): It allocates nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import aeos06_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.eos import quadeos06 as quadeos06_mod
from pyrec._translated.eos.quadeos06 import _quadeos06_nb, quadeos06

ESACT_MAX = 1.0e15  # A result above this stops the run (Fortran line 97).


def t6rinteos06(slr: float, slt: float) -> None:
    """Interpolate one EOS quantity at density slr and temperature slt on the 4 x 4 grid ESAC06 has chosen, by
    blending overlapping quadratics; the result goes to eos06misc_mod.esact.

    Translates: t6rinteos06.f#T6RINTEOS06 (7be4133)

    Parameters
    ----------
    slr : float
        The density, g/cc.
    slt : float
        The temperature T6, 10^6 K.

    Notes
    -----
    Reads the grid indices K1-K4, L1-L4 and the switches IP, IQ from eos06misc_mod, the values interpolated in X
    (esk) and the grids from aeos06_mod; uses eos06misc_mod.h and .q as work arrays, and quadeos06's cache. Sets
    eos06misc_mod.esact; stops the run if it exceeds ESACT_MAX. Returns nothing.

    """
    # The stencil, from eos06misc_mod (Fortran lines 46–48).
    a = aeos06_mod
    e = eos06misc_mod
    l1, l2, l3, l4 = e.l1, e.l2, e.l3, e.l4
    k1, k2, k3, k4 = e.k1, e.k2, e.k3, e.k4
    ip, iq = e.ip, e.iq
    if accel.USE_NUMBA:
        c = quadeos06_mod
        e.esact = _t6rinteos06_nb(slr, slt, a.esk, a.rho, a.t6a, a.dfs, a.dfsr, e.h, e.q, l1, l2, l3, l4, k1, k2,
                                  k3, k4, ip, iq, c.xx12, c.xx13, c.xx23, c.xx1sq, c.xx1pxx2)
        if e.esact > ESACT_MAX:
            _stop()
        return
    iu = 0
    is_ = 0

    # Quadratics in density at each temperature: h through rows l1-l3, and,
    # if IQ = 3, q through l2-l4 (Fortran lines 50–61).
    for kx in range(k1, k1 + ip + 1):
        iw = 1
        iu = iu + 1
        e.h[iu] = quadeos06(is_, iw, slr, a.esk[kx, l1], a.esk[kx, l2],
                            a.esk[kx, l3], a.rho[l1], a.rho[l2], a.rho[l3])
        if iq == 3:
            iw = 2
            e.q[iu] = quadeos06(is_, iw, slr, a.esk[kx, l2], a.esk[kx, l3],
                                a.esk[kx, l4], a.rho[l2], a.rho[l3],
                                a.rho[l4])
        is_ = 1

    # Quadratics in temperature, blended if IP = 3 (Fortran lines 63–88).
    is_ = 0
    iw = 1
    e.esact = quadeos06(is_, iw, slt, e.h[1], e.h[2], e.h[3], a.t6a[k1],
                        a.t6a[k2], a.t6a[k3])
    if iq == 3:
        esactq = quadeos06(is_, iw, slt, e.q[1], e.q[2], e.q[3], a.t6a[k1],
                           a.t6a[k2], a.t6a[k3])
    if ip == 3:
        esact2 = quadeos06(is_, iw, slt, e.h[2], e.h[3], e.h[4], a.t6a[k2],
                           a.t6a[k3], a.t6a[k4])
        dix = (a.t6a[k3] - slt) * a.dfs[k3]
        e.esact = e.esact * dix + esact2 * (1.0 - dix)
        if iq == 3:
            esactq2 = quadeos06(is_, iw, slt, e.q[2], e.q[3], e.q[4],
                                a.t6a[k2], a.t6a[k3], a.t6a[k4])
            esactq = esactq * dix + esactq2 * (1.0 - dix)

    # The blend in density (Fortran lines 90–96).
    if iq == 3:
        dix2 = (a.rho[l3] - slr) * a.dfsr[l3]
        if ip == 3:
            e.esact = e.esact * dix2 + esactq * (1 - dix2)

    # A result out of range stops the run (Fortran lines 97–101).
    if e.esact > ESACT_MAX:
        _stop()


def _stop() -> None:
    """The stop for a result out of range (Fortran lines 97–101)."""

    iounits_mod.write(iounits_mod.ishort,
                      "T6RINTEOS06: Interpolation indices out of "
                      "range;please report conditions.")
    raise SystemExit()


@accel.njit(_nrt=False, inline='always')
def _t6rinteos06_nb(slr: float, slt: float, esk: np.ndarray, rho: np.ndarray, t6a: np.ndarray, dfs: np.ndarray,
                    dfsr: np.ndarray, h: np.ndarray, q: np.ndarray, l1: int, l2: int, l3: int, l4: int, k1: int,
                    k2: int, k3: int, k4: int, ip: int, iq: int, xx12: np.ndarray, xx13: np.ndarray,
                    xx23: np.ndarray, xx1sq: np.ndarray, xx1pxx2: np.ndarray) -> float:
    """The Numba kernel of t6rinteos06: the same operations, with the module variables passed in.

    Parameters
    ----------
    slr, slt : float
        As for t6rinteos06.
    esk : np.ndarray, shape: `(NT + 1, NR + 1)`, dtype: ``float64``
        aeos06_mod.esk, the values interpolated in X.
    rho, t6a, dfs, dfsr : np.ndarray, shapes: `(NR + 1,)`, `(NT + 1,)`, `(NT + 1,)`, `(NR + 1,)`, dtype: ``float64``
        aeos06_mod's grids and inverse spacings.
    h, q : np.ndarray, shape: `(5,)`, dtype: ``float64``
        eos06misc_mod's work arrays, changed in place.
    l1, l2, l3, l4, k1, k2, k3, k4, ip, iq : int
        The stencil (eos06misc_mod's scalars).
    xx12, xx13, xx23, xx1sq, xx1pxx2 : np.ndarray, shape: `(31,)`, dtype: ``float64``
        quadeos06's cache, changed in place.

    Returns
    -------
    float
        esact; the caller stops if it exceeds ESACT_MAX.

    """
    # Quadratics in density at each temperature (Fortran lines 50–61).
    iu = 0
    is_ = 0
    for kx in range(k1, k1 + ip + 1):
        iw = 1
        iu = iu + 1
        h[iu] = _quadeos06_nb(is_, iw, slr, esk[kx, l1], esk[kx, l2], esk[kx, l3], rho[l1], rho[l2], rho[l3],
                              xx12, xx13, xx23, xx1sq, xx1pxx2)
        if iq == 3:
            iw = 2
            q[iu] = _quadeos06_nb(is_, iw, slr, esk[kx, l2], esk[kx, l3], esk[kx, l4], rho[l2], rho[l3], rho[l4],
                                  xx12, xx13, xx23, xx1sq, xx1pxx2)
        is_ = 1

    # Quadratics in temperature, blended if IP = 3 (Fortran lines 63–88).
    is_ = 0
    iw = 1
    esactq = 0.0
    esact = _quadeos06_nb(is_, iw, slt, h[1], h[2], h[3], t6a[k1], t6a[k2], t6a[k3],
                          xx12, xx13, xx23, xx1sq, xx1pxx2)
    if iq == 3:
        esactq = _quadeos06_nb(is_, iw, slt, q[1], q[2], q[3], t6a[k1], t6a[k2], t6a[k3],
                               xx12, xx13, xx23, xx1sq, xx1pxx2)
    if ip == 3:
        esact2 = _quadeos06_nb(is_, iw, slt, h[2], h[3], h[4], t6a[k2], t6a[k3], t6a[k4],
                               xx12, xx13, xx23, xx1sq, xx1pxx2)
        dix = (t6a[k3] - slt) * dfs[k3]
        esact = esact * dix + esact2 * (1.0 - dix)
        if iq == 3:
            esactq2 = _quadeos06_nb(is_, iw, slt, q[2], q[3], q[4], t6a[k2], t6a[k3], t6a[k4],
                                    xx12, xx13, xx23, xx1sq, xx1pxx2)
            esactq = esactq * dix + esactq2 * (1.0 - dix)

    # The blend in density (Fortran lines 90–96).
    if iq == 3:
        dix2 = (rho[l3] - slr) * dfsr[l3]
        if ip == 3:
            esact = esact * dix2 + esactq * (1 - dix2)
    return esact
