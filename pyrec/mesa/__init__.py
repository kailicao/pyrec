"""pyrec's wrappers of MESA's modules: MESA's own physics, called from pyrec, so that a run can take one ingredient
from MESA at a time (the design: docs/design.md, Room to grow).

A wrapper is a shim in Fortran (shim_<module>.f90 here), a few bind(C) routines around MESA's `*_lib` routines, built
by build.sh against a MESA installation whose modules are built as shared libraries (install.sh) into one library,
libpyrec_mesa.so, kept outside the repository and loaded here with ctypes. Nothing else in pyrec depends on it.

    PYREC_MESA_DIR   the MESA installation (its data are read from it; MESA_DIR is never read)
    PYREC_MESA_LIB   the folder of libpyrec_mesa.so (build.sh's OUT)

Modules
-------
rates : MESA's raw reaction rates, and the factors that TabulatedRates takes from them.
eos : MESA's equation of state at a point (eosDT_get, eosPT_get).
kap : MESA's opacity at a point (kap_get, with the free electrons and the degeneracy from MESA's eos).
families : MesaEOS, MesaOpacity, and MesaScreening, the families that put MESA's eos, kap, and screening in a run
    (the screening's wrapper, shim_screen.f90, has no module of its own: the family calls it).

Data
----
SPECIES : The species the wrappers hand to MESA (MESA's basic net's eight), in order.

Functions
---------
library : The loaded libpyrec_mesa.so.
mesa_dir : The MESA installation, from PYREC_MESA_DIR.
setup : MESA's const, math, and chem modules set up (once per process).
species_fractions : YREC's composition (HCOMP's layout) as the mass fractions of SPECIES.

"""

from __future__ import annotations

import ctypes
import os

import numpy as np

SPECIES = ('h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24')
_LIB = None
_READY = False


def mesa_dir() -> str:
    """The MESA installation, from PYREC_MESA_DIR.

    Returns
    -------
    str
        The installation's folder.

    """
    d = os.environ.get('PYREC_MESA_DIR', '')
    if not d or not os.path.isdir(os.path.join(d, 'data')):
        raise RuntimeError('PYREC_MESA_DIR must name a MESA installation (its data/ folder); MESA_DIR is not read')
    return d


def library() -> ctypes.CDLL:
    """The loaded libpyrec_mesa.so, from PYREC_MESA_LIB (loaded once per process).

    Returns
    -------
    ctypes.CDLL
        The library.

    """
    global _LIB
    if _LIB is None:
        path = os.path.join(os.environ.get('PYREC_MESA_LIB', ''), 'libpyrec_mesa.so')
        if not os.path.isfile(path):
            raise RuntimeError(f'{path} not found: build it with pyrec/mesa/build.sh OUT (PYREC_MESA_DIR and '
                               'PYREC_MESA_SDK set) and set PYREC_MESA_LIB to OUT')
        _LIB = ctypes.CDLL(path)
    return _LIB


def setup() -> None:
    """MESA's const, math, and chem modules set up from PYREC_MESA_DIR (once per process), before any module's."""
    global _READY
    if _READY:
        return
    d = mesa_dir().encode()
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_common_init(ctypes.c_char_p(d), ctypes.c_int(len(d)), ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's setup failed (const_init or chem_init, or a species unknown: ierr {ierr.value})")
    _READY = True


def species_fractions(composition) -> np.ndarray:
    """YREC's composition as the mass fractions of SPECIES, normalized to 1.

    X onto h1, Y (helium 4: YREC's X + Y + Z leaves out the helium 3) onto he4, helium 3 onto he3, carbon 12 and 13
    onto c12, nitrogen 14 and 15 onto n14, oxygen 16, 17, and 18 onto o16, and the rest of Z onto mg24 (ne20 none:
    a stated choice, which only MESA's Type 2 opacities, off by default here, would read).

    Parameters
    ----------
    composition : array_like of float64, shape (16,)
        The mass fractions in HCOMP's layout (index 0 unused: X, Y, Z, He3, C12, C13, N14, N15, O16, O17, O18, H2,
        Li6, Li7, Be9); where only X, Y, and Z are set, the CNO isotopes are zero and Z goes onto mg24 (the chains
        and MesaEOS.plain pass the surface's species too: hook.envelope_composition).

    Returns
    -------
    numpy.ndarray
        The eight mass fractions, in SPECIES' order.

    """
    c = np.asarray(composition, dtype=np.float64)
    xc, xn, xo = c[5] + c[6], c[7] + c[8], c[9] + c[10] + c[11]
    xa = np.array([c[1], c[4], c[2], xc, xn, xo, 0.0, max(c[3] - xc - xn - xo, 0.0)])
    return xa / xa.sum()
