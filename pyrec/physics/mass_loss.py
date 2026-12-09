"""The mass-loss family's default: YREC's mass loss and accretion (massloss.f, with mdot, wind, mwind), wrapping
the translated routine unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

The solar ZAMS case has it switched off (LMDOT = .FALSE.): MASSLOSS returns at once, and the stage changes nothing.

Classes
-------
MassLoss : The default: the translated massloss.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.mass_loss.massloss import massloss
from pyrec.physics import MassLossBase

# The family's names -> YREC's (massloss.f's arguments), for the glossary.
NAMES = {"log_luminosity": "BL", "age": "DAGE", "timestep": "DELTS", "composition": "HCOMP", "log_density": "HD",
         "specific_angular_momentum": "HJM", "log_pressure": "HP", "log_radius": "HR", "log_mass": "HS",
         "shell_mass": "HS1", "mass_between_centers": "HS2", "log_total_mass": "HSTOT", "log_temperature": "HT",
         "envelope_base_shell": "JENV", "new_envelope": "LNEW", "n_shells": "M", "omega": "OMEGA", "mass": "SMASS",
         "log_teff": "TEFFL", "envelope_fit_mass_old": "SENVOLD", "new_fitting_point": "LNEWFIT"}


class MassLoss(MassLossBase):
    """YREC's mass loss (constant rate, scaled solar wind, Reimers) or accretion, when LMDOT."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("massloss.f:massloss",)}

    def __call__(self, state, timestep):
        """main.f's call of MASSLOSS (Fortran lines 771–775): the translated massloss, unchanged. Sets log_total_mass,
        new_envelope, mass, envelope_fit_mass_old, new_fitting_point (and the shells, in place); returns the time step
        (MASSLOSS may shorten it)."""
        s = state
        (timestep, s.log_total_mass, s.new_envelope, s.mass, s.envelope_fit_mass_old,
         s.new_fitting_point) = massloss(
            s.log_luminosity, s.age, timestep, s.composition, s.log_density, s.specific_angular_momentum,
            s.log_pressure, s.log_radius, s.log_mass, s.shell_mass, s.mass_between_centers, s.log_total_mass,
            s.log_temperature, s.envelope_base_shell, s.new_envelope, s.n_shells, s.omega, s.mass, s.log_teff,
            s.envelope_fit_mass_old, s.new_fitting_point)
        return timestep
