"""MESA's equation of state at a point (shim_eos.f90): eosDT_get (given rho and T) and eosPT_get (given Pgas and T),
with MESA's controls from an &eos inlist (MESA's defaults with none), on the mass fractions of pyrec.mesa.SPECIES.

The results are MESA's basic results, by name (`result_names`: lnPgas, lnE, lnS, grad_ad, chiRho, chiT, Cp, Cv, ...,
lnfree_e, eta, ...), with their derivatives in ln rho and ln T (natural logarithms, as MESA's). MESA's eos is set
up once per process, with the inlist of the first call to `init`; a later call with no inlist (as kap's setup makes,
and `result_names`) takes it as it is, and one with another inlist raises, since MESA's eos cannot take a second.

Functions
---------
init : MESA's eos set up, with an inlist or MESA's defaults (once per process).
result_names : The names of MESA's basic results, in their order.
eos_dt : The results at log10 rho, log10 T.
eos_pt : The density and the results at log10 Pgas, log10 T.

"""

from __future__ import annotations

import ctypes

import numpy as np

from pyrec.mesa import SPECIES, library, setup

_READY = False
_INLIST = ''                             # the inlist MESA's eos was set up with ('' for MESA's defaults)
_NAMES: list = []
_P = ctypes.POINTER(ctypes.c_double)


def init(inlist: str = '') -> None:
    """MESA's eos module set up, with a handle whose controls come from an inlist (once per process).

    Parameters
    ----------
    inlist : str
        An inlist file with MESA's &eos namelist; '' for MESA's defaults, or MESA's eos as it is once set up.

    Raises
    ------
    RuntimeError
        If MESA's eos is set up already with another inlist (or its defaults, where `inlist` names one).

    """
    global _READY, _INLIST
    if _READY:
        if inlist and inlist != _INLIST:
            raise RuntimeError(f"MESA's eos is set up already, with {_INLIST or 'its defaults'}, and cannot take the "
                               f"inlist {inlist} in this process (kap's setup, MesaOpacity's, sets up MESA's eos with "
                               "its defaults when it comes first)")
        return
    setup()
    b = inlist.encode()
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_eos_init(ctypes.c_char_p(b), ctypes.c_int(len(b)), ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's eos_init or its handle failed (ierr {ierr.value})")
    _READY = True
    _INLIST = inlist


def result_names() -> list:
    """The names of MESA's basic results, in their order (MESA's eosDT_result_names).

    Returns
    -------
    list of str
        The names.

    """
    if not _NAMES:
        init()
        lib = library()
        n = lib.pyrec_mesa_eos_nres()
        buf = ctypes.create_string_buffer(64)
        for i in range(1, n + 1):
            lib.pyrec_mesa_eos_name(ctypes.c_int(i), buf, ctypes.c_int(64))
            _NAMES.append(buf.raw.decode().strip('\x00 '))
    return _NAMES


def _arrays():
    n = len(result_names())
    return np.zeros(n), np.zeros(n), np.zeros(n)


def eos_dt(log_rho: float, log_t: float, xa) -> tuple:
    """MESA's eos at log10 rho, log10 T (eosDT_get).

    Parameters
    ----------
    log_rho, log_t : float
        log10 rho (g cm^-3) and log10 T (K).
    xa : array_like of float64, shape (8,)
        The mass fractions of pyrec.mesa.SPECIES.

    Returns
    -------
    tuple of numpy.ndarray
        The results, their derivatives in ln rho and in ln T, each in result_names' order.

    """
    init()
    x = np.ascontiguousarray(xa, dtype=np.float64)
    assert x.shape == (len(SPECIES),)
    res, dd, dt = _arrays()
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_eos_dt(ctypes.c_double(log_rho), ctypes.c_double(log_t), x.ctypes.data_as(_P),
                                res.ctypes.data_as(_P), dd.ctypes.data_as(_P), dt.ctypes.data_as(_P),
                                ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's eosDT_get failed at log rho {log_rho}, log T {log_t} (ierr {ierr.value})")
    return res, dd, dt


def eos_pt(log_pgas: float, log_t: float, xa) -> tuple:
    """MESA's eos at log10 Pgas, log10 T (eosPT_get).

    Parameters
    ----------
    log_pgas, log_t : float
        log10 Pgas (dyn cm^-2) and log10 T (K).
    xa : array_like of float64, shape (8,)
        The mass fractions of pyrec.mesa.SPECIES.

    Returns
    -------
    tuple
        log10 rho, d ln rho / d ln Pgas at constant T, d ln rho / d ln T at constant Pgas, and the results with
        their derivatives in ln rho and in ln T (as eos_dt).

    """
    init()
    x = np.ascontiguousarray(xa, dtype=np.float64)
    assert x.shape == (len(SPECIES),)
    res, dd, dt = _arrays()
    lr, a, b = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_eos_pt(ctypes.c_double(log_pgas), ctypes.c_double(log_t), x.ctypes.data_as(_P),
                                ctypes.byref(lr), ctypes.byref(a), ctypes.byref(b), res.ctypes.data_as(_P),
                                dd.ctypes.data_as(_P), dt.ctypes.data_as(_P), ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's eosPT_get failed at log Pgas {log_pgas}, log T {log_t} (ierr {ierr.value})")
    return lr.value, a.value, b.value, res, dd, dt
