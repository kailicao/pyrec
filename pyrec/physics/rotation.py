"""The rotation family's default: YREC's angular-momentum transport, wind loss, and rotational mixing (getw.f, with
seculr, rotmix, vcirc), then the distortion terms (fpft.f), wrapping the translated routines unchanged (the bit-for-bit
rule: docs/design.md, Bit for bit); and the shear-stability limit, which physic.f computed (a small module
rotation calls, pyrec.physics.shear).

The solar ZAMS case has rotation switched off (LROT = .FALSE.): main.f skips the rotation.

Classes
-------
Rotation : The default: the translated getw and fpft; shear_limit through pyrec.physics.shear.

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec._translated.io import nmlpar_mod
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rotation.getw import getw
from pyrec.physics import shear
from pyrec.physics import RotationBase

# The family's names -> YREC's (getw.f's and fpft.f's arguments), for the glossary.
NAMES = {"log_luminosity": "BL", "timestep": "DELTS", "max_omega_change": "DWMAX", "distortion_fp": "FP",
         "distortion_ft": "FT", "composition": "HCOMP", "log_density": "HD", "specific_angular_momentum": "HJM",
         "luminosity": "HL", "log_pressure": "HP", "log_radius": "HR", "log_mass": "HS", "shell_mass": "HS1",
         "mass_between_centers": "HS2", "log_total_mass": "HSTOT", "log_temperature": "HT", "convective": "LC",
         "n_shells": "M", "mass": "SMASS", "log_teff": "TEFFL", "radau_eta2": "ETA2", "mean_gravity": "HG",
         "moment_of_inertia": "HI", "omega": "OMEGA", "dinertia_domega": "QIW", "equivalent_radius": "R0",
         "envelope_base_shell_start": "JENV0", "mixing_length": "CMIXL", "rotation_summary": "LPRT0"}


class Rotation(RotationBase):
    """YREC's rotation (GETW, then FPFT): over a step, the angular momentum lost to a magnetized wind, its transport
    inside the star by circulation, shear, and the GSF instability, the mixing these cause, and the distortion terms of
    the structure equations. The wind's torque is part of this family, though its settings are in the YAML group
    mass_loss.
    The site's page The families, section `rotation`, has its order of work, settings, and known bugs."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("getw.f:getw", "fpft.f:fpft")}

    def __call__(self, state, start, timestep):
        """main.f's rotation (Fortran lines 1050–1060, inside the ITDIF1 loop): LJDOT from LJDOT0, the translated getw,
        then fpft, unchanged. Sets log_luminosity, max_omega_change, envelope_base_shell_start, and the rotation arrays
        in place."""
        s = state
        ljdot = nmlpar_mod.ljdot0
        s.log_luminosity, s.max_omega_change, ljdot, s.envelope_base_shell_start = getw(
            s.log_luminosity, timestep, s.max_omega_change, s.distortion_fp, s.distortion_ft, s.composition,
            s.log_density, s.specific_angular_momentum, s.luminosity, s.log_pressure, s.log_radius, s.log_mass,
            s.shell_mass, s.mass_between_centers, s.log_total_mass, s.log_temperature, s.convective, ljdot,
            s.n_shells, s.mass, s.log_teff, s.radau_eta2, s.mean_gravity, s.moment_of_inertia, s.omega,
            s.dinertia_domega, s.equivalent_radius, s.envelope_base_shell_start, s.mixing_length, s.rotation_summary)
        fpft(s.log_density, s.log_radius, s.log_mass, s.n_shells, s.omega, s.radau_eta2, s.distortion_fp,
             s.distortion_ft, s.mean_gravity, s.equivalent_radius)

    def shear_limit(self, state, nabla: np.ndarray, nabla_ad: np.ndarray) -> np.ndarray:
        """The largest dOmega/dln r stable against the shear instability at each interface (physic.f's limit), into
        state.shear_limit; nabla, nabla_ad the actual and adiabatic gradients by shell (the convection's and the
        EOS's, physic's SDEL(2, :), SDEL(3, :))."""
        return shear.stability_limit(state.log_mass, state.log_pressure, state.log_density, state.mean_gravity,
                                     state.convective, nabla, nabla_ad, state.n_shells, out=state.shear_limit)

    def diffusivity(self, state) -> None:
        """The thermal diffusivity and kinematic viscosity by shell (VISCOS), into state.thermal_diffusivity and
        state.viscosity."""
        shear.diffusivity_viscosity(state.composition, state.log_density, state.log_temperature, state.n_shells,
                                    thermal_diffusivity=state.thermal_diffusivity, viscosity=state.viscosity)
