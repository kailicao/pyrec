"""The opacity family's default: YREC's combination of opacities (OPAL 1995 or OP interior tables, the molecular tables
of Ferguson et al. 2005, Potekhin's conductive opacity), wrapping the translated kernels unchanged (the bit-for-bit
rule: docs/design.md, Bit for bit).

Names: the family's arguments map to YREC's (getopac.f) one to one: log_density DL, log_temperature TL, x X, z Z,
ionization FXION (composition, the point's HCOMP column, is not read: YREC's opacity takes X and Z); the
result kappa O, log_kappa OL, dlnkappa_dlnrho QOD, dlnkappa_dlnt QOT (NAMES below).

Classes
-------
Opacity : The default: the translated getopac (getalex06, getopal95, condopacpint, the ramp, Hubbard-Lampe).

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec.domain import Domain
from pyrec.support import accel
from pyrec._translated.opacity import getopac as _getopac
from pyrec._translated.opacity.getopac import _getopac_nb
from pyrec.family import needs_setup
from pyrec.physics import OpacityBase

# The family's names -> YREC's (getopac.f), for the glossary.
NAMES = {"log_density": "DL", "log_temperature": "TL", "x": "X", "z": "Z", "composition": "HCOMP(:, J)",
         "ionization": "FXION",
         "kappa": "O",
         "log_kappa": "OL", "dlnkappa_dlnrho": "QOD", "dlnkappa_dlnt": "QOT"}


class Opacity(OpacityBase):
    """YREC's opacity: the molecular tables of Ferguson et al. (2005, YREC's ALEX06) below TMOLMAX, OPAL's or OP's above
    TMOLMIN, a ramp between, a table for Z = 1 in helium-burning cores (LPUREZ), and conduction added as 1/kappa =
    1/kappa_rad + 1/kappa_cond. `point` serves the common paths (`serves`), and `plain`, the translated getopac, the
    rest.
    The site's page The families, section `opacity`, has its tables, settings, options, and known bugs."""

    # kernel_args() reads the tables and settings, which the translated setup fills (setupopac, surfopac), into
    # getopac.OpacityData, with the saved state (alot06_mod's IT, ID; getopal95's JT, LSHIFT, ...; condopacp's guesses)
    # in small arrays held here, written back by kernel_args_out(). `plain`'s paths: a new X or Z of the molecular
    # table, the helium-burning blend, condopacp's first call.

    # The translated routines (file.f:routine) each method wraps, for the generated tree and the site.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("getopac.f:getopac",), "plain": ("getopac.f:getopac",)}

    def __init__(self):
        self._ga = np.zeros(2, dtype=np.int64)       # alot06_mod's IT, ID
        self._guess = np.zeros(3, dtype=np.int64)    # condopacp's IZ, IT, IR

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        """getopac's kernel (pyrec._translated.opacity.getopac._getopac_nb, unchanged) on the family's data: (kappa,
        log_kappa, dlnkappa_dlnrho, dlnkappa_dlnt, status), status nonzero when condopacp stopped (then `plain`)."""
        d = data
        return _getopac_nb(log_density, log_temperature, x, z, ionization, d.tmolmin, d.tmolmax, d.lcondopacp,
                           d.capalex06, d.tgr06, d.r0gr06, d.cln, d.ga, d.jx, d.jd, d.bt, d.btt, d.bd, d.bdd, d.bx,
                           d.rlh, d.lexh, d.tgr, d.r0gr, d.xxg, d.cappa, d.cappa2, d.cappae, d.ztab, d.xop95, d.zzg,
                           d.nz, d.bz, d.wk, d.ist, d.fst, d.at, d.ar, d.az, d.akap, d.guess, d.purez)

    def domain(self) -> Domain:
        """The two tables' ranges as the run loaded them: the molecular one below TMOLMAX, and OPAL's (or OP's) above
        TMOLMIN, to Z = 0.12, or to any Z above log T = 7 with a pure-Z table. Outside their densities YREC
        extrapolates without a word. A 1 Msun star stays within them from the main sequence to helium ignition. The
        mixture is that of the files the user names, which YREC does not record."""
        from pyrec._translated.io import nmlpar_mod as nml
        from pyrec._translated.opacity import galot06_mod, llot95a_mod
        low, high = galot06_mod, llot95a_mod
        interior = {'log_temperature': (max(nml.tmolmin, high.tgr[1]), high.tgr[-1]),
                    'log_r': (high.r0gr[1], high.r0gr[-1]), 'z': (0.0, _getopac.Z_MAX)}
        ranges = [{'log_temperature': (low.tgr06[1], nml.tmolmax), 'log_r': (low.r0gr06[1], low.r0gr06[-1]),
                   'z': (0.0, low.zzg06[-1])}, interior]
        if nml.lpurez:
            ranges.append(interior | {'log_temperature': (_getopac.TL_HEBURN, high.tgr[-1]), 'z': (0.0, 1.0)})
        return Domain(tuple(ranges))

    def kernel_args(self):
        needs_setup(type(self).__name__)
        return _getopac.data_in(self._ga, self._guess)

    def kernel_args_out(self, data) -> None:
        _getopac.data_out(data)

    def serves(self, log_temperature: float, x: float, z: float) -> bool:
        return _getopac.fast_path(0.0, log_temperature, x, z)      # fast_path does not read DL

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        return _getopac.getopac(float(log_density), float(log_temperature), float(x), float(z), 0.0, 0.0, 0.0, 0.0,
                                ionization)
