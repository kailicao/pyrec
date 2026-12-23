"""The mass-loss family's default: YREC's mass loss and accretion (massloss.f, with mdot), wrapping
the translated routine unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

The solar ZAMS case has it switched off (LMDOT = .FALSE.): MASSLOSS returns at once, and the stage changes nothing.

Classes
-------
MassLoss : The default: the translated massloss.
MassLossFromConvectionZone : The same, but no mass is lost in a step where the star has no surface convection zone to
    take it from, where YREC stops the run.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.io import constants_mod, nmlpar_mod
from pyrec._translated.mass_loss.massloss import massloss
from pyrec.physics import MassLossBase

# The family's names -> YREC's (massloss.f's arguments), for the glossary.
NAMES = {"log_luminosity": "BL", "age": "DAGE", "timestep": "DELTS", "composition": "HCOMP", "log_density": "HD",
         "specific_angular_momentum": "HJM", "log_pressure": "HP", "log_radius": "HR", "log_mass": "HS",
         "shell_mass": "HS1", "mass_between_centers": "HS2", "log_total_mass": "HSTOT", "log_temperature": "HT",
         "envelope_base_shell": "JENV", "new_envelope": "LNEW", "n_shells": "M", "omega": "OMEGA", "mass": "SMASS",
         "log_teff": "TEFFL", "envelope_fit_mass_old": "SENVOLD", "new_fitting_point": "LNEWFIT"}


class MassLoss(MassLossBase):
    """YREC's mass loss and accretion (MASSLOSS and MDOT): one signed rate, the constant one or Reimers' in its place,
    taken from or added to the surface convection zone on every step that ages the star, at any evolutionary stage. It
    may shorten the step, and stops the run where there is no surface convection zone (see MassLossFromConvectionZone).
    The site's page The families, section `mass_loss`, has its recipes, settings, and known bugs."""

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


class MassLossFromConvectionZone(MassLoss):
    """YREC's mass loss, left out of a step where the surface convection zone holds less than `least` of the mass.

    YREC takes the lost mass from the surface convection zone and stops the run (MDOT: NO SURFACE CONVECTION ZONE)
    where there is none, as on the main sequence of a star above about 1.2 solar masses, so a track with Reimers' wind
    from the pre-main sequence to the giant branch cannot pass there. This family leaves those steps without mass loss
    and gives the history the column `mass_not_lost`, what the wind's formula would have taken over the step (solar
    masses; 0 where mass was lost), for the run's reader to judge: its sum over the rows is the run's. Accretion is
    YREC's, unchanged.

    Parameters
    ----------
    least : float
        The smallest share of the star's mass in the surface convection zone for which mass is lost.

    Attributes
    ----------
    step_values : dict
        {'mass_not_lost': its value over the last step tried}; the Model puts it into the accepted step's history row.

    """

    def __init__(self, least: float = 1.0e-3) -> None:
        if not 0.0 <= least < 1.0:
            raise ValueError('MassLossFromConvectionZone: 0 <= least < 1')
        self.least = float(least)
        self.step_values = {'mass_not_lost': 0.0}

    def __call__(self, state, timestep):
        s = state
        self.step_values = {'mass_not_lost': 0.0}
        rate = self._rate(s) if nmlpar_mod.lmdot else 0.0              # solar masses a year; negative: a loss
        if not rate < 0.0:
            return super().__call__(state, timestep)
        base, m = s.envelope_base_shell, s.n_shells
        zone = float(s.mass_between_centers[base:m + 1].sum()) if base < m else 0.0
        if zone > 0.0 and zone >= self.least * 10.0 ** s.log_total_mass:
            return super().__call__(state, timestep)
        self.step_values = {'mass_not_lost': -rate * timestep / constants_mod.csecyr}
        s.new_fitting_point = False                      # as MASSLOSS leaves it without LMDOT; it changes nothing else
        return timestep

    @staticmethod
    def _rate(s) -> float:
        """MASSLOSS's rate (massloss.f, lines 80-107): DMDT0, or Reimers' formula with LREIMER."""

        c = constants_mod
        if not nmlpar_mod.lreimer:
            return nmlpar_mod.dmdt0
        radius = 10.0 ** (0.5 * (s.log_luminosity + c.clsunl - c.c4pil - c.csigl - 4.0 * s.log_teff)) / c.crsun
        return nmlpar_mod.creim * 10.0 ** s.log_luminosity * radius / s.mass
