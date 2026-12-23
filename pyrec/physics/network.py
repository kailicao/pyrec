"""The network family's default: YREC's nuclear energy generation (engeb.f), burning (mix.f's rates, kemcom, eqburn,
deutrate, dburn), and light-element burning (lirate88, liburn), wrapping the translated kernels and routines unchanged
(the bit-for-bit rule: docs/design.md, Bit for bit).

Names: the family's arguments and results map to YREC's (engeb.f, mix.f) one to one (NAMES below).

What lives where (docs/design.md, `Model` and State): engeb's SAVE'd scalars (F1-F4, RHO, T9 and its powers, TM1, XXL8,
Z58, Z28, the Be7 rates, CONVERT; the translated engeb.SSV_NAMES) are carried from call to call, and read on the path
below TCUT(1), where they feed the rates' branchings HF1, HF2 and the solar-neutrino flux of 3He + p: a carried value
that can change results (main.f's neutrino-flux output when TCUT(1) > 6), so State's `network_saved`. Above TCUT(1), the
only path the solar run takes, each is set before it is read. kernel_args(saved=...) takes it from a State; by default,
from the translated engeb module (where the translated code keeps it, for now). engeb's SAVE'd arrays (XFRAC, RATE,
DRATRO, DRATT, UTOT, DSCR, DSCT, DG, EG) and fluxes_mod.flux are set before they are read on every path: work arrays.

Classes
-------
Network : The default: the translated engeb (point), mix's burning chains (burn, burn_deuterium) and clean-up
    (renormalize), lirate88 and liburn.

"""

from __future__ import annotations

from typing import ClassVar

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import engeb as _engeb
from pyrec._translated.network import lirate88 as _lirate88
from pyrec._translated.network import liburn as _liburn
from pyrec._translated.convection import liov_mod
from pyrec._translated.convection import mix as _mix
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.network.engeb import EngebData, _engeb_nb
from pyrec.family import needs_setup
from pyrec.physics import NetworkBase

# The family's names -> YREC's (engeb.f; mix.f, lirate88.f, liburn.f for the stage methods), for the glossary.
NAMES = {"log_density": "DL", "log_temperature": "TL",
         "composition": "HCOMP (rows read: X 1, Y 2, XHE3 4, XC12 5, XC13 6, XN14 7, XO16 9, XO18 11, XH2 12)",
         "shell": "IU",
         "rates": "HR1-HR13, HF1, HF2", "epsilon_pp1": "EPP1", "epsilon_pp2": "EPP2", "epsilon_pp3": "EPP3",
         "epsilon_cno": "ECN", "epsilon_triple_alpha": "E3AL", "depsilon_dlnrho": "PEP", "depsilon_dlnt": "PET",
         "epsilon": "SUM1", "be7_mass_fraction": "BE7MASSFRACTION", "epsilon_alpha_capture": "EALPCA",
         "epsilon_neutrino": "ENU", "timestep": "DELTS", "level": "ITLVL", "step_years": "DDAGE",
         "saved": "engeb's SAVE (SSV_NAMES)"}


class Network(NetworkBase):
    """YREC's default network: the energy generation of the pp chains, the CNO cycle, and helium burning (engeb.f), with
    screening and the thermal neutrino losses; the composition burned over a step, implicitly (KEMCOM) and, at the
    step's start, explicitly (EQBURN). With LEXCOM, it also burns deuterium (DBURN), Li, and Be (LIRATE88, LIBURN).
    The site's page The families, section `network`, has its reactions, settings, and known bugs."""

    # Its settings and tables live in the translated modules (nmlpar_mod, cross_mod, constants_mod), which the
    # translated setup fills; kernel_args() reads them into engeb.EngebData with the saved scalars (see the module's
    # docstring). `point` is engeb's kernel, `serves` its path test (always True); `plain` is the translated engeb.

    # Whether the light elements burn outside a center without hydrogen (light_elements): set by
    # pyrec.mixing.advance_composition once a family's diffusive mixing has acted, which can carry them there.
    light_elements_past_core = False

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"save_start": ("main._step_save_comp_nb",),
             "burn": ("mix.f:mix",), "burn_deuterium": ("mix.f:mix",), "renormalize": ("mix.f:mix",),
             "light_elements_start": ("lirate88.f:lirate88",), "light_elements_due": (),
             "light_elements": ("lirate88.f:lirate88", "liburn.f:liburn")}

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, composition, shell, rates, data):
        """engeb's kernel (pyrec._translated.network.engeb._engeb_nb, unchanged) on the family's data, the mass
        fractions read from composition[:, shell] (`species`), SUM1 and BE7MASSFRACTION passed in as 0 (as every caller
        of engeb does): the 11 results and status (always 0: the neutrino losses above TCUT(5) are in the kernel)."""
        d = data
        c = composition
        j = shell
        return _engeb_nb(0.0, log_density, log_temperature, c[1, j], c[2, j], c[4, j], c[5, j], c[6, j], c[7, j],
                         c[9, j], c[11, j], c[12, j], shell, rates[0],
                         rates[1], rates[2], rates[3], rates[4], rates[5], rates[6], rates[7], rates[8], rates[9],
                         rates[10], rates[11], rates[12], rates[13], rates[14], 0.0, d.xfrac, d.rate, d.dratro,
                         d.dratt, d.utot, d.dscr, d.dsct, d.dg, d.eg, d.ssv, d.flux, d.tcut, d.weakscreening,
                         d.sstandard, d.lsnu, d.qs0e, d.qqs0ee, d.fo16, d.fc12, d.jcz, d.taucz, d.cln, d.cc13, d.cc23,
                         d.cavog, d.lnulos1)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def serves(log_temperature, data):
        """Whether `point` serves a point at log T: always (engeb's kernel computes the neutrino losses above
        TCUT(5))."""
        return True

    def kernel_args(self, saved: np.ndarray | None = None) -> EngebData:
        """engeb's kernel arguments as EngebData. saved: State.network_saved (shape (18,)), the saved scalars'
        home; default: the translated engeb module (its own array, written back by kernel_args_out)."""
        needs_setup(type(self).__name__)
        if saved is None:
            return _engeb.data_in()
        d = _engeb.data_in()
        return d._replace(ssv=saved)

    def kernel_args_out(self, data: EngebData) -> None:
        """The saved scalars written back to the translated engeb module (a no-op for the module's own array's
        values)."""
        _engeb.state_out(data.ssv)

    def _grid_data(self) -> EngebData:
        # Without a model: no surface convection zone limits deuterium burning (TAUCZ = 0, so the IU >= JCZ test
        # never applies); the saved scalars are engeb's, carried point to point as in a run.
        return self.kernel_args()._replace(taucz=0.0)

    def __call__(self, log_density, log_temperature, composition):
        """NetworkBase.__call__, with the translated engeb module's saved scalars and TAUCZ restored afterwards, so that
        an evaluation leaves a run's state as it found it."""
        keep = _engeb.state_in().copy()
        taucz = ovrtrn_mod.taucz
        try:
            ovrtrn_mod.taucz = 0.0         # plain points read the module's TAUCZ
            return super().__call__(log_density, log_temperature, composition)
        finally:
            ovrtrn_mod.taucz = taucz
            _engeb.state_out(keep)

    def plain(self, log_density, log_temperature, composition, shell, rates):
        """The translated engeb for one point: the 11 results."""
        c = composition
        j = int(shell)
        return _engeb.engeb(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, log_density, log_temperature, c[1, j], c[2, j],
                            c[4, j], c[5, j], c[6, j], c[7, j], c[9, j], c[11, j], c[12, j], j, *rates, 0.0, 0.0, 0.0)

    # --- Stage methods (State in, changed in place) ---------------------------------------------------------------

    @staticmethod
    def _zones_in(state) -> None:
        # mix's chains read the radiative zones from mix's module array (MRZONE): the State's copied in, unless the
        # State holds that very array (the translated code's call sites pass a view of it).
        if state.radiative_zones is not _mix.mrzone:
            _mix.mrzone[...] = state.radiative_zones

    def burn(self, state, start, timestep, level=1, zones=None):
        """mix.f's burning (Fortran lines 173–351): the translated mix.mix_burn, unchanged. DDAGE = timestep / CSECYR,
        as MIX computes it. zones: the zones MIX found (pyrec.mixing.Zones), as pyrec.mixing.advance_composition passes
        them, with the start-of-step composition read from state.old_composition (YREC's HCOMPP) by name; None: the
        State's zone fields (n_radiative_zones, radiative_zones, n_mixed_zones, mixed_zones)."""
        ddage = timestep / constants_mod.csecyr
        if zones is not None:
            _mix.mix_burn(state.composition, state.log_density, state.log_temperature, state.mass_between_centers,
                          state.n_shells, level, ddage, zones.n_radiative, zones.n_mixed, zones.mixed,
                          zones.radiative, state.old_composition)
            return
        self._zones_in(state)
        _mix.mix_burn(state.composition, state.log_density, state.log_temperature, state.mass_between_centers,
                      state.n_shells, level, ddage, state.n_radiative_zones, state.n_mixed_zones, state.mixed_zones)

    def burn_deuterium(self, state, start, timestep, zones=None):
        """mix.f's deuterium burning (Fortran lines 481–505): the translated mix.mix_dburn, unchanged. zones as
        `burn`'s; with zones (pyrec.mixing.advance_composition's call), only with LEXCOM (deuterium tracked), as MIX
        does."""
        ddage = timestep / constants_mod.csecyr
        if zones is not None:
            if not nmlpar_mod.lexcom:
                return
            _mix.mix_dburn(state.composition, state.log_temperature, state.mass_between_centers, state.n_shells,
                           ddage, zones.n_radiative, zones.n_mixed, zones.mixed, zones.radiative,
                           state.old_composition)
            return
        self._zones_in(state)
        _mix.mix_dburn(state.composition, state.log_temperature, state.mass_between_centers, state.n_shells, ddage,
                       state.n_radiative_zones, state.n_mixed_zones, state.mixed_zones)

    @property
    def n_species(self) -> int:
        """The species MIX treats (NSPEC, mix.f lines 115-120): 15 with LEXCOM (D, Li, Be), else 11."""
        return 15 if nmlpar_mod.lexcom else 11

    def renormalize(self, state):
        """mix.f's clean-up (DO 180, Fortran lines 466–475): each abundance clipped to [0, 1], Z at most
        1 - X - 3He, Y the rest (the translated mix.mix_clean, its kernel when compiled)."""
        (_mix._mix_clean_nb if accel.USE_NUMBA else _mix.mix_clean)(state.composition, state.n_shells,
                                                                    self.n_species)

    def light_elements_start(self, state):
        """main.f's light elements at the start of the step (Fortran lines 849–866), with LEXCOM, before the
        solver: the surface convection zone's base at the start (envelope_base_shell_start, YREC's JENV0), the
        zone's base radius at the start reset (cz_base_radius_start, RBASE0), the overshoot distance there
        (overshoot_start, PSCAL0; with LOVSTE), each in the State and in the translated module, and the start-of-step
        rates (the translated lirate88, J = 2)."""
        nml = nmlpar_mod
        if not nml.lexcom:
            return
        from pyrec._translated.network import prevcz_mod
        state.cz_base_radius_start = prevcz_mod.rbase0 = 0.0
        jenv = state.envelope_base_shell
        state.envelope_base_shell_start = jenv
        if nml.lovste:
            c = constants_mod
            hp, hr, hd, hs = state.log_pressure, state.log_radius, state.log_density, state.log_mass
            state.overshoot_start = liov_mod.pscal0 = nml.alphae * math.exp(
                c.clndp * (hp[jenv] + 2.0 * hr[jenv] - hd[jenv] - c.cgl - hs[jenv]))
        else:
            state.overshoot_start = liov_mod.pscal0 = 0.0
        _lirate88.lirate88(state.composition, state.log_density, state.log_temperature, state.n_shells, 2)

    def light_elements_due(self, state, timestep):
        """main.f's guard of the light-element burning (Fortran lines 1066-1067): LEXCOM, a model number >= 0, an
        aging step (timestep > 0), and not both LROT and LINSTB (then GETW burns them)."""
        nml = nmlpar_mod
        return bool(nml.lexcom and state.model_number >= 0 and timestep > 0.0 and (not nml.lrot or not nml.linstb))

    def save_start(self, state):
        """The start-of-step composition, HCOMPP (main.f 776-783): NSPEC rows, or NSPEC_EXCOM with LEXCOM (the
        translated main.step_save_comp, its kernel when compiled)."""
        from pyrec.support import accel
        from pyrec._translated.control import main as _main
        from pyrec._translated.solver import oldmod_mod
        nspec = _main.NSPEC_EXCOM if nmlpar_mod.lexcom else _main.NSPEC
        f = _main._step_save_comp_nb if accel.USE_NUMBA else _main.step_save_comp
        f(state.n_shells, nspec, state.composition, oldmod_mod.hcompp)

    def light_elements(self, state, start, timestep):
        """main.f's light-element burning (Fortran lines 1066–1086, after CONVEC): the translated lirate88 (J = 1) and
        liburn, with the surface convection zone's base now (envelope_base_shell) and at the start of the step
        (envelope_base_shell_start). First the overshoot distance at the step's end for the light elements
        (PSCAL1, Fortran lines 1073-1079), at the convection zone's base that convec just set.

        LIBURN leaves its loop over the radiative interior at the first shell from the center whose Be9 rate is at
        most 1e-32. The rate goes with X, so YREC burns nothing there once the center has no hydrogen; nor need it,
        since that interior lost its Li and Be long before. With light_elements_past_core, the loop goes on to the
        shells with hydrogen."""
        nml = nmlpar_mod
        jenv = state.envelope_base_shell
        if nml.lovste:
            c = constants_mod
            hp, hr, hd, hs = state.log_pressure, state.log_radius, state.log_density, state.log_mass
            state.overshoot_end = liov_mod.pscal1 = nml.alphae * math.exp(
                c.clndp * (hp[jenv] + 2.0 * hr[jenv] - hd[jenv] - c.cgl - hs[jenv]))
        else:
            state.overshoot_end = liov_mod.pscal1 = 0.0
        _lirate88.lirate88(state.composition, state.log_density, state.log_temperature, state.n_shells, 1)
        if self.light_elements_past_core:
            _past_core(state.n_shells)
        _liburn.liburn(timestep, state.composition, state.log_radius, state.shell_mass, state.mass_between_centers,
                       state.log_temperature, state.envelope_base_shell, state.envelope_base_shell_start,
                       state.n_shells)
        # What LIBURN keeps for the next step, into the State too: after accretion, the fitting point's restoring, in
        # this same stage, loads the State's scalars into the translated modules.
        from pyrec._translated.network import prevcz_mod
        state.cz_base_radius_start, state.envelope_base_shell_end = prevcz_mod.rbase0, prevcz_mod.jenvos
        state.li6_burning_old, state.li7_burning_old = prevcz_mod.bli6old, prevcz_mod.bli7old
        state.be9_burning_old, state.light_burning_stored = prevcz_mod.bbe9old, prevcz_mod.lbliold


def _past_core(n_shells: int) -> None:
    """The Be9 rates of the central shells without hydrogen, at the step's start and end, raised just above the value at
    which LIBURN leaves its loop (they hold no Li or Be to burn, or are hotter than 1e7 K, where LIBURN removes it)."""

    from pyrec._translated.network import newrat_mod, oldrat_mod
    for rates in (newrat_mod.rbe9, oldrat_mod.rbe90):
        burning = np.flatnonzero(rates[1:n_shells + 1] > 1.0e-32)
        if burning.size:
            rates[1:burning[0] + 1] = 1.1e-32
