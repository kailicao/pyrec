"""The diffusion family's default: YREC's gravitational settling (mix.f's IF (LDIFY) block, labels 130-170: MICRODIFF or
GRSETT in substeps), wrapping the translated routine unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

The solar ZAMS case has it switched off (LDIFY = LDIFZ = .FALSE. in its second namelist): the stage is not called there.

Classes
-------
Diffusion : The default: the translated mix.mix_settle.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.convection import mix as _mix
from pyrec._translated.io import nmlpar_mod
from pyrec.physics import DiffusionBase

# The family's names -> YREC's (mix.f's settling block), for the glossary.
NAMES = {"timestep": "DELTS", "composition": "HCOMP", "log_density": "HD", "log_pressure": "HP", "log_radius": "HR",
         "log_mass": "HS", "shell_mass": "HS1", "log_total_mass": "HSTOT", "log_temperature": "HT",
         "convective": "LC", "n_shells": "M", "envelope_base_shell": "JENV"}


class Diffusion(DiffusionBase):
    """YREC's gravitational settling, on only with LDIFY: MICRODIFF with LNEWDIF (Thoul et al.'s coefficients), else
    GRSETT, in substeps limited by helium's settling time at the base of the surface convection zone. Hydrogen's
    equation is solved, and helium follows by closure. Below XMIN at the center it switches itself off for the rest of
    the run.
    The site's page The families, section `diffusion`, has its equation, settings, and known bugs."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("mix.f:mix",)}

    def __call__(self, state, start, timestep, mixing=None, flags=None, envelope_base_shell=None):
        """mix.f's settling (Fortran lines 405–465): the translated mix.mix_settle when state.settling_on (YREC's
        LDIFY), unchanged. Below XMIN it switches settling off for the rest of the run: state.settling_on and
        nmlpar_mod's LDIFY, which the routines read, both false.

        flags are the convection flags used for mixing (MIX's LCC, from the convection family's mixing_flags), which
        MICRODIFF and GRSETT read; None: mix's own LCC, as MIX left it. envelope_base_shell is the surface
        convection zone's base from MIX's first CONVEC (None: state.envelope_base_shell). YREC's settling has no
        place for extra coefficients: `mixing` must be None."""
        if mixing is not None:
            raise NotImplementedError("Diffusion (YREC's settling): extra mixing coefficients are not supported")
        if not state.settling_on:
            return
        nmlpar_mod.ldify = True        # the State's switch, where the translated routines read it
        _mix.mix_settle(timestep, state.composition, state.log_density, state.log_pressure, state.log_radius,
                        state.log_mass, state.shell_mass, state.log_total_mass, state.log_temperature,
                        state.convective, _mix.lcc if flags is None else flags, state.n_shells,
                        state.envelope_base_shell if envelope_base_shell is None else envelope_base_shell)
        state.settling_on = bool(nmlpar_mod.ldify)
