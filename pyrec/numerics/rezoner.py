"""The rezoner's default, YREC's: hpoint's rezoning, findsh's zone edges, and getnewenv's fitting point, wrapping
the translated routines unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

Each method is main.f's code for its stage (the translated main.step(), the Fortran lines cited), on a State: the
State's module fields go into the translated modules first (bridge.load) and come back after (bridge.store).

Classes
-------
Rezoner : YREC's rezoner.
AccretingRezoner : The same, with the shells that accretion adds left out of the next time step's limit.

Constants
---------
NAMES : The State fields and settings each method reads or sets, by descriptive name, mapped to YREC's.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.network import deuter_mod
from pyrec._translated.io import nmlpar_mod as nml
from pyrec._translated.solver import oldmod_mod as old
from pyrec._translated.rezoner.findsh import findsh
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rezoner.getnewenv import getnewenv
from pyrec._translated.rezoner.hpoint import hpoint
from pyrec.support import bridge
from pyrec.numerics import RezonerBase
from pyrec.state import State

# Descriptive name -> YREC's (lower case, as in the translated routines): the State fields the methods set (beyond the
# arrays of the model, which hpoint moves to the new shells) and the settings they read. The rest of the State's names
# are in State's metadata (state.name_table()).
NAMES = {
    # __call__ (hpoint)
    'n_shells': 'm', 'reset': 'lreset', 'core_shell': 'jcore', 'envelope_base_shell': 'jenv',
    'total_angular_momentum': 'sjtot', 'total_rotational_energy': 'skerot', 'rotational_energy_old': 'hkeroto',
    'convective_zone_shell': 'jcz (deuter_mod; not in State)',
    'helium_flash': 'lkuthe (setting)', 'rotation': 'lrot (setting)',
    # locate_zones (findsh)
    'shell_begin': 'jxbeg', 'shell_middle': 'jxmid', 'shell_end': 'jxend', 'burning_shell': 'lshell',
    # restore_fitting_point (getnewenv, fpft)
    'new_fitting_point': 'lnewfit', 'envelope_fit_mass_old': 'senvold', 'new_envelope': 'lnew',
}


class Rezoner(RezonerBase):
    """YREC's rezoner: hpoint spaces the shells evenly in a sum of the changes of log m, L, and log P between fixed
    points (zone edges, jumps in X, Z, and omega) and interpolates the star and its start-of-step copies onto them;
    findsh finds the zones' edges; getnewenv restores the fitting point after accretion.
    The site's page The families, section `rezoner`, has its criteria, settings, and known bugs."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("hpoint.f:hpoint",),
             "locate_zones": ("findsh.f:findsh",),
             "restore_fitting_point": ("getnewenv.f:getnewenv", "fpft.f:fpft")}

    def __call__(self, state: State) -> None:
        """Rezone in place, and YREC's start-of-step copies on the new shells (main.f 813-846).

        hpoint for every run but the helium flash's (LKUTHE), which only copies the old model for PTIME;
        deuter_mod.jcz set to the envelope's base; with rotation, the start-of-step rotational energy.
        """
        bridge.load(state)
        st = state
        m = st.n_shells
        hp, ht, hr, hl, hd = st.log_pressure, st.log_temperature, st.log_radius, st.luminosity, st.log_density
        # Rezone, except for He-flash runs, which only keep the old model for PTIME (Fortran lines 813-840).
        if not nml.lkuthe:
            m, st.reset, st.core_shell, st.envelope_base_shell, st.total_angular_momentum, \
                st.total_rotational_energy = hpoint(
                    m, st.log_total_mass, st.log_mass, st.shell_mass, st.mass_between_centers, ht, hp, hr,
                    st.convective, hl, hd, st.composition, st.envelope_triangle_log_p, st.envelope_triangle_log_r,
                    st.stored_envelope_point, st.stored_envelope_corner, st.reset, st.shell_begin, st.model_number,
                    st.burning_shell, st.core_shell, st.envelope_base_shell, st.omega, st.radau_eta2,
                    st.equivalent_radius, st.moment_of_inertia, st.specific_angular_momentum,
                    st.rotational_energy, st.total_angular_momentum, st.total_rotational_energy, st.distortion_fp,
                    st.distortion_ft, st.mean_gravity, st.dinertia_domega, st.log_teff, st.mixing_length)
            st.n_shells = m
            deuter_mod.jcz = st.envelope_base_shell
        else:
            for i in range(1, m + 1):
                old.hpo[i] = hp[i]
                old.hto[i] = ht[i]
                old.hro[i] = hr[i]
                old.hlo[i] = hl[i]
                old.hdo[i] = hd[i]
            old.tefflo = st.log_teff
            old.hlsuro = hl[m]
        # Fortran lines 842-846.
        if nml.lrot:
            for i in range(1, m + 1):
                st.rotational_energy_old[i] = st.rotational_energy[i]
        bridge.store(state)

    def locate_zones(self, state: State) -> None:
        """findsh (main.f 1063-1064; also 586 and rscale.f 212): the convective core's outer edge, the surface
        convection zone's base, and, once the central X is at most ATIME(1), the hydrogen shell, in place."""
        st = state
        (st.core_shell, st.envelope_base_shell, st.shell_begin, st.shell_end, st.shell_middle,
         st.burning_shell) = findsh(st.composition, st.luminosity, st.convective, st.n_shells, st.core_shell,
                                    st.envelope_base_shell, st.shell_begin, st.shell_end, st.shell_middle,
                                    st.burning_shell)

    def restore_fitting_point(self, state: State) -> None:
        """After accretion (state.new_fitting_point), the envelope integrated from the surface and matched at the
        earlier fitting point, then the distortion terms (main.f 1089-1097)."""
        st = state
        if not st.new_fitting_point:
            return
        bridge.load(state)
        (st.envelope_fit_mass_old, st.total_angular_momentum, st.total_rotational_energy, st.n_shells,
         st.new_envelope) = getnewenv(
            st.envelope_fit_mass_old, st.composition, st.log_density, st.luminosity, st.log_pressure,
            st.log_radius, st.log_mass, st.shell_mass, st.mass_between_centers, st.log_total_mass,
            st.log_temperature, st.convective, st.radau_eta2, st.moment_of_inertia, st.specific_angular_momentum,
            st.dinertia_domega, st.equivalent_radius, st.rotational_energy, st.log_luminosity,
            st.total_angular_momentum, st.total_rotational_energy, st.log_teff, st.n_shells, st.new_envelope,
            st.mixing_length)
        fpft(st.log_density, st.log_radius, st.log_mass, st.n_shells, st.omega, st.radau_eta2, st.distortion_fp,
             st.distortion_ft, st.mean_gravity, st.equivalent_radius)
        st.new_fitting_point = False
        bridge.store(state)


class AccretingRezoner(Rezoner):
    """YREC's rezoner for a star that gains mass: The shells that accretion adds take their own values as their old
    ones, so that they set no limit on the next time step, which YREC's rezoner has cut at every model until the run
    dies. A star that gains no mass evolves as with `Rezoner`.
    The site's page The families, section `rezoner`, shows a run with it and the bug it avoids."""

    # An added shell has no value from the step's start: getnewenv adds it after the structure is solved, and ptime,
    # which limits the next step by the largest change of log P, T, r, and L at any shell, compares it with whatever its
    # arrays hold at that shell's number (an earlier model's value, for log P also hpoint's working values, or 0). Here
    # its own values are its old ones too; nothing else changes (with rotation, wtime's limit on the change of omega is
    # YREC's).

    def restore_fitting_point(self, state: State) -> None:
        """Rezoner's, then the added shells' values as their old ones."""
        before, adds = state.n_shells, state.new_fitting_point
        super().restore_fitting_point(state)
        if not adds or state.n_shells <= before:
            return
        new = slice(before + 1, state.n_shells + 1)
        state.old_log_pressure[new] = state.log_pressure[new]
        state.old_log_temperature[new] = state.log_temperature[new]
        state.old_log_radius[new] = state.log_radius[new]
        state.old_luminosity[new] = state.luminosity[new]
        state.old_log_density[new] = state.log_density[new]
        bridge.load(state)
