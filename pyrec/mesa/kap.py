"""MESA's opacity at a point (shim_kap.f90): kap_get, with its controls from an &kap inlist that `init` writes, on
the mass fractions of pyrec.mesa.SPECIES; the free electrons and the degeneracy kap_get takes come from MESA's eos at
the same point (pyrec.mesa.eos, with its defaults unless it was set up first), as MESA's star takes them.

MESA's kap is set up once per process, with the settings of the first call to `init`. Type 2 opacities (C and O
enhanced, for helium burning) are off unless asked for, since they need Zbase, the model's base metallicity.

Functions
---------
init : MESA's kap set up with the given tables and settings (once per process).
kap : The opacity and its logarithmic derivatives at log10 rho, log10 T.

"""

from __future__ import annotations

import ctypes
import os
import tempfile

import numpy as np

from pyrec.mesa import SPECIES, eos, library

_READY = False
_SETTINGS: dict = {}
_P = ctypes.POINTER(ctypes.c_double)


def _inlist(settings: dict) -> str:
    """An &kap inlist with the settings given (MESA's defaults for the rest), written to a temporary file."""
    def value(v):
        if isinstance(v, bool):
            return '.true.' if v else '.false.'
        if isinstance(v, str):
            return f"'{v}'"
        return f'{float(v):.17e}'.replace('e', 'd')
    lines = ['&kap'] + [f'   {k} = {value(v)}' for k, v in settings.items()] + ['/', '']
    fd, path = tempfile.mkstemp(prefix='pyrec-kap-', suffix='.inlist')
    with os.fdopen(fd, 'w') as fh:
        fh.write('\n'.join(lines))
    return path


def init(kap_file_prefix: str | None = None, kap_lowT_prefix: str | None = None,
         aesopus_filename: str | None = None, zbase: float | None = None, use_type2: bool = False,
         **controls) -> dict:
    """MESA's kap module set up (once per process), with MESA's defaults for what is not given.

    Parameters
    ----------
    kap_file_prefix : str, optional
        The high-temperature tables (MESA's default 'gs98').
    kap_lowT_prefix : str, optional
        The low-temperature tables (MESA's default 'lowT_fa05_gs98'; 'AESOPUS' for an AESOPUS file).
    aesopus_filename : str, optional
        The AESOPUS file, with kap_lowT_prefix 'AESOPUS' (in MESA's kap_data, or a path).
    zbase : float, optional
        The base metallicity, which Type 2 opacities need.
    use_type2 : bool
        MESA's Type 2 opacities (default off here; MESA's own default is on, with Zbase given).
    **controls
        Other controls of MESA's &kap namelist, by their names.

    Returns
    -------
    dict
        The &kap settings MESA was given.

    """
    global _READY
    settings = {'use_Type2_opacities': bool(use_type2)}
    for k, v in (('kap_file_prefix', kap_file_prefix), ('kap_lowT_prefix', kap_lowT_prefix),
                 ('AESOPUS_filename', aesopus_filename), ('Zbase', zbase)):
        if v is not None:
            settings[k] = v
    settings.update(controls)
    if _READY:
        if settings != _SETTINGS:
            raise RuntimeError(f'MESA\'s kap is already set up with {_SETTINGS} in this process (one per process)')
        return dict(_SETTINGS)
    eos.init()
    path = _inlist(settings)
    try:
        b = path.encode()
        ierr = ctypes.c_int(0)
        library().pyrec_mesa_kap_init(ctypes.c_char_p(b), ctypes.c_int(len(b)), ctypes.byref(ierr))
    finally:
        os.unlink(path)
    if ierr.value != 0:
        raise RuntimeError(f"MESA's kap_init, its handle, or its tables failed (ierr {ierr.value}) with {settings}")
    _SETTINGS.update(settings)
    _READY = True
    return dict(_SETTINGS)


def kap(log_rho: float, log_t: float, xa) -> tuple:
    """MESA's opacity at log10 rho, log10 T (kap_get).

    Parameters
    ----------
    log_rho, log_t : float
        log10 rho (g cm^-3) and log10 T (K).
    xa : array_like of float64, shape (8,)
        The mass fractions of pyrec.mesa.SPECIES.

    Returns
    -------
    tuple of float
        kappa (cm^2 g^-1), d ln kappa / d ln rho, d ln kappa / d ln T.

    """
    if not _READY:
        init()
    x = np.ascontiguousarray(xa, dtype=np.float64)
    assert x.shape == (len(SPECIES),)
    k, kr, kt = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_kap_get(ctypes.c_double(log_rho), ctypes.c_double(log_t), x.ctypes.data_as(_P),
                                 ctypes.byref(k), ctypes.byref(kr), ctypes.byref(kt), ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's kap_get failed at log rho {log_rho}, log T {log_t} (ierr {ierr.value})")
    return k.value, kr.value, kt.value
