"""The opacity family's default: YREC's combination of opacities (OPAL 1995 interior tables, Alexander 2006 molecular
tables, Potekhin's conductive opacity), wrapping the translated kernels unchanged (the bit-for-bit rule: docs/design.md,
Bit for bit).

Names: the family's arguments map to YREC's (getopac.f) one to one: log_density DL, log_temperature TL, x X, z Z,
ionization FXION; the result kappa O, log_kappa OL, dlnkappa_dlnrho QOD, dlnkappa_dlnt QOT (NAMES below).

Classes
-------
Opacity : The default: the translated getopac (getalex06, getopal95, condopacpint, the ramp, Hubbard-Lampe).

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec.support import accel
from pyrec._translated.opacity import getopac as _getopac
from pyrec._translated.opacity.getopac import _getopac_nb
from pyrec.physics import OpacityBase

# The family's names -> YREC's (getopac.f), for the glossary.
NAMES = {"log_density": "DL", "log_temperature": "TL", "x": "X", "z": "Z", "ionization": "FXION",
         "kappa": "O",
         "log_kappa": "OL", "dlnkappa_dlnrho": "QOD", "dlnkappa_dlnt": "QOT"}


class Opacity(OpacityBase):
    """YREC's default opacity (getopac.f): Alexander et al. 2006 molecular tables below TMOLMAX, OPAL 1995 above
    TMOLMIN, a linear ramp in log T between, then Potekhin's conductive opacity (or the Hubbard-Lampe fit) added
    as 1/kappa = 1/kappa_rad + 1/kappa_cond.

    Its tables and settings live in the translated modules, which the translated setup fills (setupopac, surfopac):
    kernel_args() reads them into getopac.OpacityData, with the saved state (alot06_mod's IT, ID; getopal95's JT,
    LSHIFT, ...; condopacp's guesses) in small arrays held here, written back by kernel_args_out(). `point` is getopac's
    kernel for the solar run's paths (getopac.fast_path: `serves`); the other paths (a new X or Z of the molecular
    table, the helium-burning blend, condopacp's first call) are the translated plain getopac (`plain`).

    """

    # The translated routines (file.f:routine) each method wraps, for the generated tree and the site.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("getopac.f:getopac",), "plain": ("getopac.f:getopac",)}

    def __init__(self):
        self._ga = np.zeros(2, dtype=np.int64)       # alot06_mod's IT, ID
        self._guess = np.zeros(3, dtype=np.int64)    # condopacp's IZ, IT, IR

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, ionization, data):
        """getopac's kernel (pyrec._translated.opacity.getopac._getopac_nb, unchanged) on the family's data: (kappa,
        log_kappa, dlnkappa_dlnrho, dlnkappa_dlnt, status), status nonzero when condopacp stopped (then `plain`)."""
        d = data
        return _getopac_nb(log_density, log_temperature, x, z, ionization, d.tmolmin, d.tmolmax, d.lcondopacp,
                           d.capalex06, d.tgr06, d.r0gr06, d.cln, d.ga, d.jx, d.jd, d.bt, d.btt, d.bd, d.bdd, d.bx,
                           d.rlh, d.lexh, d.tgr, d.r0gr, d.xxg, d.cappa, d.cappa2, d.cappae, d.ztab, d.xop95, d.zzg,
                           d.nz, d.bz, d.wk, d.ist, d.fst, d.at, d.ar, d.az, d.akap, d.guess, d.purez)

    def kernel_args(self):
        return _getopac.data_in(self._ga, self._guess)

    def kernel_args_out(self, data) -> None:
        _getopac.data_out(data)

    def serves(self, log_temperature: float, x: float, z: float) -> bool:
        return _getopac.fast_path(0.0, log_temperature, x, z)      # fast_path does not read DL

    def plain(self, log_density, log_temperature, x, z, ionization):
        return _getopac.getopac(float(log_density), float(log_temperature), float(x), float(z), 0.0, 0.0, 0.0, 0.0,
                                ionization)
