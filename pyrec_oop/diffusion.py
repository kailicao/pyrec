"""The diffusion family's default: YREC's gravitational settling (mix.f's IF (LDIFY) block, labels 130-170: MICRODIFF
or GRSETT in substeps), wrapping pyrec's routine unchanged (the bit-for-bit rule: README, The object-oriented version).

The solar ZAMS case has it switched off (LDIFY = LDIFZ = .FALSE. in its second namelist): the stage is not called there.

Classes
-------
Diffusion : The default: pyrec's mix._settle.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec import mix as _mix
from pyrec import nmlpar_mod
from pyrec_oop.physics import DiffusionBase

# The family's names -> YREC's (mix.f's settling block), for the glossary.
NAMES = {"timestep": "DELTS", "composition": "HCOMP", "log_density": "HD", "log_pressure": "HP", "log_radius": "HR",
         "log_mass": "HS", "shell_mass": "HS1", "log_total_mass": "HSTOT", "log_temperature": "HT",
         "convective": "LC", "n_shells": "M", "envelope_base_shell": "JENV"}


class Diffusion(DiffusionBase):
    """YREC's settling (Bahcall and Loeb; Thoul's MICRODIFF when LNEWDIF), in substeps limited by the helium settling
    time at the outer boundary; on only when LDIFY (it may switch LDIFY off below XMIN, as YREC does)."""

    # The pyrec routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree (Nov 18, 2026).
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("mix.f:mix",)}

    def __call__(self, state, start, timestep, mixing=None):
        """mix.f's settling (Fortran lines 405–465): pyrec's mix._settle when LDIFY, unchanged. It reads mix's
        convection flags for mixing (LCC), which the convection family's zones set in MIX. YREC's settling has no
        place for extra coefficients: `mixing` must be None."""
        if mixing is not None:
            raise NotImplementedError("Diffusion (YREC's settling): extra mixing coefficients are not supported")
        if not nmlpar_mod.ldify:
            return
        _mix._settle(timestep, state.composition, state.log_density, state.log_pressure, state.log_radius,
                     state.log_mass, state.shell_mass, state.log_total_mass, state.log_temperature, state.convective,
                     state.n_shells, state.envelope_base_shell)
