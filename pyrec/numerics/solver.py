"""The solver's default, YREC's: the Henyey iteration in four levels (crrect, with coefft, reduce, and hsolve on its
path), wrapping the translated routines unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

`Solver.__call__` is main.f's lines 874-1060 (the translated main.step()) on a State, as a sequence of methods, each a
block of main.f: CRRECT's flags (`prepare`), the first guess (`first_guess`), levels 1-3 (`level`), the stored rates
(`store_rates`), and level 4 with the convection zones mixed and, with rotation, the structure-rotation iteration
(`rotation_iteration`). The light elements at the start of the step (main.f 849-866) come before it, in the structure
stage (the network's light_elements_start). coefft's compiled loop calls the physics families' kernels as the translated
code's chains bind them (pyrec/support/hook.py); the solver does not route them.

A level is CRRECT's three pieces (the translated crrect_boundary, crrect_reset_composition, crrect_iterate), with the
composition redone at levels 3 and 4 between them by the composition operator (pyrec.mixing.advance_composition, YREC's
MIX through the convection, network, and diffusion families, the same as the composition stage's), its zones landing
where CRRECT keeps them: MXZONE main's (State's mixed_zones), MXZON0 CRRECT's own, and JCORE, JENV CRRECT's SAVE'd
values (State's solver_core_shell, solver_envelope_base_shell), JENV the one COEFFT reads at every level. Without
physics (the translated main.step routing the stage), a level is the translated crrect whole, with the translated mix.

Calls to other families on the solver's path (through the Physics passed in, else the translated routines): the
composition operator's at levels 3 and 4 (above), the convection's zones mixed (mixcz), and the rotation (getw, fpft),
inside YREC's structure-rotation iteration.

The solver works on the translated code's storage between `bridge.load` at its top and `bridge.store` at its end: the
State's own fields (main.f's locals) are set on the State as each block ends, and the module fields (CRRECT's JENV, the
rates of change, HCOMPP) in the translated modules, which `bridge.store` reads back.

Classes
-------
Solver : YREC's solver.

Functions
---------
first_guess : The structure's first guess (main.f 880-909).
store_rates : The rates of change for the next first guess (main.f 943-950).

Constants
---------
NAMES : The State fields and settings the solver reads or sets, by descriptive name, mapped to YREC's.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec.support import accel
from pyrec._translated.io import constants_mod as c
from pyrec._translated.solver import ctol_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec._translated.timestep import entrop_mod as ent
from pyrec._translated.solver import crrect as crrect_m
from pyrec._translated.control import main as _main
from pyrec._translated.io import nmlpar_mod as nml
from pyrec._translated.solver import oldmod_mod as old
from pyrec._translated.control import runloop_mod as rl_
from pyrec._translated.solver.crrect import crrect, crrect_boundary, crrect_iterate, crrect_reset_composition
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rotation.getw import getw
from pyrec._translated.convection.mixcz import mixcz
from pyrec.support import bridge
from pyrec.mixing import RADIATIVE_ZONES, Zones, advance_composition
from pyrec.numerics import SolverBase, SolveResult
from pyrec.state import State

# Descriptive name -> YREC's (lower case): the solver's settings and the State fields it sets (the model's arrays
# and CRRECT's work arrays besides; State's metadata names those).
NAMES = {
    'iterations_level1': 'niter1 (setting)', 'iterations_level2': 'niter2 (setting)',
    'iterations_level3': 'niter3 (setting)', 'iterations_level4': 'niter4 (setting)',
    'correction_factor': 'fcorr (ctol_mod), from fcorr0 and fcorri (settings)',
    'new_triangle_always': 'lnew0 (setting)', 'extrapolate_guess': 'lnews (setting)',
    'rotation_iterations': 'itdif1 (setting; set to 1 without rotation)',
    'timestep': 'delts', 'diverged': 'large', 'converged': 'lfini', 'iterations_done': 'itdone',
    'surface_condition': 'lsbc', 'level': 'itlvl', 'iterations': 'niter',
    'new_envelope': 'lnew', 'reset': 'lreset', 'envelope_triangle_orientation': 'ftri',
    'stored_envelope_corner': 'istore',
    'log_luminosity': 'bl', 'log_teff': 'teffl', 'in_atmosphere': 'latmo', 'want_derivatives': 'lderiv',
    'mixed': 'lmix', 'conductive_opacity': 'locond', 'envelope_base_shell_start': 'jenv0',
    'max_omega_change': 'dwmax', 'rotation_summary': 'lprt0',
}


def first_guess(m, extrapolate, delts, htt, hpp, ht, hp, hl, hr, hhc, htt0, hpp0, hll0, hrr0) -> None:
    """The translated main.step_first_guess (its compiled kernel when accel.USE_NUMBA), main.f 880-909."""
    f = _main._step_first_guess_nb if accel.USE_NUMBA else _main.step_first_guess
    f(m, extrapolate, delts, htt, hpp, ht, hp, hl, hr, hhc, htt0, hpp0, hll0, hrr0)


def store_rates(m, delts, htt, hpp, hl, hr, hlo, hro, htt0, hpp0, hll0, hrr0) -> None:
    """The translated main.step_store_rates (its compiled kernel when accel.USE_NUMBA), main.f 943-950."""
    f = _main._step_store_rates_nb if accel.USE_NUMBA else _main.step_store_rates
    f(m, delts, htt, hpp, hl, hr, hlo, hro, htt0, hpp0, hll0, hrr0)


class Solver(SolverBase):
    """The Henyey solver of the four structure equations: up to four levels of iterations, the outer boundary checked at
    the second, the composition redone with the new structure at the third and fourth. It returns a SolveResult; after a
    failed one, the Model retries the step with half its length, as YREC does.
    The site's page The families, section `solver`, has the levels, the settings, and the known bugs."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree, by method.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {
        "__call__": (), "prepare": (), "first_guess": ("main._step_first_guess_nb",), "level": ("crrect.f:crrect",),
        "store_rates": ("main._step_store_rates_nb",), "rotation_iteration": ()}
    # The methods each method calls, its own and other families' (with rotation: physics.rotation).
    CALLS: ClassVar[dict[str, tuple[str, ...]]] = {
        "__call__": ("solver.prepare", "solver.first_guess", "solver.level", "solver.store_rates",
                     "solver.rotation_iteration"),
        "level": ("convection.mixing_flags", "convection.zones", "network.burn", "convection.semiconvection",
                  "convection.mix_zones_mean", "diffusion.__call__", "network.renormalize", "network.burn_deuterium"),
        "rotation_iteration": ("solver.level", "convection.mix_zones", "rotation.__call__")}

    def __call__(self, state: State, start: State | None = None, physics=None,
                 timestep: float | None = None) -> SolveResult:
        """Solve the structure over one step, in place (main.f 874-1060).

        Parameters
        ----------
        state : State
        start : State or None
            Not read (YREC's start-of-step copies are State's 'old' fields).
        physics : Physics or None
            The families called inside the iteration (the composition operator's at levels 3 and 4,
            convection.mix_zones, rotation); None: the translated crrect (with mix), mixcz, getw, fpft.
        timestep : float or None
            s, negative for a step that does not age the star; None: state.timestep.

        Returns
        -------
        SolveResult
            converged False when a level diverged or level 4 did not converge (state.diverged set); the
            Model then retries the step, as YREC does.

        """
        bridge.load(state)
        st = state
        delts = st.timestep if timestep is None else timestep
        st.timestep = delts
        self.prepare(st)
        reason = 'diverged'
        # The steps below, as a loop that runs once, so that a failed level leaves it (main.f: GOTO 15).
        while True:
            self.first_guess(st, delts)
            # Level 1: the previous envelope triangle (Fortran lines 914-928).
            lfini = self.level(st, physics, 1, nml.niter1, False, False, delts)
            if st.diverged:
                break
            # Level 2: check the surface boundary condition (Fortran lines 929-940).
            lfini = self.level(st, physics, 2, nml.niter2, True, lfini, delts)
            if st.diverged:
                break
            # Store the rates of change for the next step's guess (Fortran lines 943-950).
            if delts > 0.0:
                self.store_rates(st, delts)
            # Level 3 (Fortran lines 952-966).
            lfini = self.level(st, physics, 3, nml.niter3, False, lfini, delts)
            if st.diverged:
                break
            # Level 4, with rotation the structure-rotation iteration (Fortran lines 967-1060).
            if not self.rotation_iteration(st, start, physics, delts, lfini):
                reason = 'not converged at level 4'
            break
        bridge.store(state)
        large = st.diverged
        return SolveResult(not large, st.iterations_done, None, reason if large else '')

    def prepare(self, st: State) -> None:
        """CRRECT's flags (Fortran lines 874-879; DELTS's sign is the caller's, lines 876-877): LNEW0, a new envelope
        triangle on the first iteration; the damping's start (ctol_mod.fcorr); no iterations done; not diverged."""
        if nml.lnew0:
            st.new_envelope = True
        ctol_mod.fcorr = abs(nml.fcorr0) - nml.fcorri
        st.iterations_done = 0
        st.diverged = False

    def first_guess(self, st: State, delts: float) -> None:
        """The structure's first guess (Fortran lines 880-909): extrapolated with the rates of change (LNEWS, on a
        step that ages the star)."""
        first_guess(st.n_shells, not (not nml.lnews or delts <= 0.0), delts, st.first_guess_log_t_rate,
                    st.first_guess_log_p_rate, st.log_temperature, st.log_pressure, st.luminosity, st.log_radius,
                    st.henyey_c, ent.htt0, ent.hpp0, ent.hll0, ent.hrr0)

    def store_rates(self, st: State, delts: float) -> None:
        """The rates of change for the next step's guess (Fortran lines 943-950)."""
        store_rates(st.n_shells, delts, st.first_guess_log_t_rate, st.first_guess_log_p_rate, st.luminosity,
                    st.log_radius, old.hlo, old.hro, ent.htt0, ent.hpp0, ent.hll0, ent.hrr0)

    def level(self, st: State, physics, itlvl: int, niter: int, lsbc: bool, lfini: bool, delts: float) -> bool:
        """One level of the Henyey iteration (main.f's call of CRRECT; crrect.f lines 112-322): the surface
        boundary condition, at levels 3 and 4 the composition redone from the start of the step, then up to niter
        iterations. The State's scalars are set from CRRECT's results (st.diverged: LARGE).

        Parameters
        ----------
        st : State
        physics : Physics or None
            None: the translated crrect whole (its own mix at levels 3 and 4).
        itlvl, niter : int
            The level (ITLVL) and its iterations (NITER).
        lsbc : bool
            Whether the surface boundary condition is due (LSBC: level 2's).
        lfini : bool
            Converged at the previous level.
        delts : float
            s.

        Returns
        -------
        bool
            Converged (LFINI).

        """
        m = st.n_shells
        if physics is None:
            r = crrect(
                delts, m, niter, lfini, st.diverged, st.new_envelope, st.reset, lsbc, st.envelope_triangle_log_teff,
                st.envelope_triangle_log_l, st.envelope_fit_coefficients, st.envelope_triangle_log_p,
                st.envelope_triangle_log_t, st.envelope_triangle_log_r, st.envelope_triangle_orientation,
                st.stored_envelope_corner, st.stored_envelope_point, st.log_total_mass, st.log_luminosity,
                st.log_teff, st.log_density, st.henyey_a, st.henyey_b, st.henyey_c, st.luminosity, st.max_correction,
                st.log_pressure,
                st.first_guess_log_p_rate, st.log_radius, st.log_mass, st.shell_mass, st.mass_between_centers,
                st.surface_equations, st.log_temperature, st.first_guess_log_t_rate, st.composition, st.convective,
                st.max_correction_shell, st.luminosity_by_source, st.in_atmosphere, st.want_derivatives, st.mixed,
                st.conductive_opacity, st.distortion_fp, st.distortion_ft, st.radau_eta2, st.omega,
                st.equivalent_radius, st.iterations_done, st.mean_gravity, st.moment_of_inertia,
                st.specific_angular_momentum, itlvl, st.mixed_zones, st.dinertia_domega, st.rotational_energy,
                st.rotational_energy_old, st.mixing_length)
        else:
            # Fortran line 112: no iterations at this level, nothing changes.
            if niter <= 0:
                return lfini
            # The surface boundary condition (Fortran lines 113-149).
            (st.log_luminosity, ksaha, st.new_envelope, st.reset, lsbc, st.envelope_triangle_orientation,
             st.stored_envelope_corner) = crrect_boundary(
                m, st.new_envelope, st.reset, lsbc, st.envelope_triangle_log_teff, st.envelope_triangle_log_l,
                st.envelope_fit_coefficients, st.envelope_triangle_log_p, st.envelope_triangle_log_t,
                st.envelope_triangle_log_r, st.envelope_triangle_orientation, st.stored_envelope_corner,
                st.stored_envelope_point,
                st.log_total_mass, st.log_teff, st.luminosity, st.log_pressure, st.log_mass, st.composition,
                st.convective, st.distortion_fp, st.distortion_ft, itlvl, st.mixing_length)
            # The composition from the start of the step, burned, mixed, and settled again with the current
            # structure (Fortran lines 150-162): the composition operator, its zones where CRRECT keeps them.
            if itlvl > 2 and delts > 0.0:
                crrect_reset_composition(st.composition, m)
                zones = advance_composition(st, physics, delts, itlvl, Zones(
                    RADIATIVE_ZONES, 0, st.mixed_zones, 0, crrect_m.mxzon0, 0, crrect_m.jcore, crrect_m.jenv))
                crrect_m.jcore, crrect_m.jenv = zones.core_shell, zones.envelope_base_shell
                crrect_m.ddage = delts / c.csecyr
            # The iterations, with CRRECT's own JENV (State's solver_envelope_base_shell; Fortran lines 163-322).
            r = crrect_iterate(
                delts, m, niter, lfini, st.diverged, st.new_envelope, st.reset, lsbc, st.envelope_fit_coefficients,
                st.envelope_triangle_orientation, st.stored_envelope_corner, st.log_luminosity, st.log_teff,
                st.log_density,
                st.henyey_a, st.henyey_b, st.henyey_c, st.luminosity, st.max_correction, st.log_pressure,
                st.first_guess_log_p_rate, st.log_radius, st.log_mass, st.shell_mass, st.mass_between_centers,
                st.surface_equations, st.log_temperature, st.first_guess_log_t_rate, st.composition, st.convective,
                st.max_correction_shell, st.luminosity_by_source, st.in_atmosphere, st.want_derivatives, st.mixed,
                st.conductive_opacity, st.distortion_fp, st.distortion_ft, st.radau_eta2, st.omega,
                st.equivalent_radius, st.iterations_done, st.mean_gravity, st.moment_of_inertia,
                st.specific_angular_momentum, st.dinertia_domega, st.rotational_energy, st.rotational_energy_old,
                st.mixing_length, ksaha, crrect_m.jenv)
        (lfini, st.diverged, st.new_envelope, st.reset, _, st.envelope_triangle_orientation, st.stored_envelope_corner,
         st.log_luminosity, st.log_teff, st.in_atmosphere, st.want_derivatives, st.mixed, st.conductive_opacity,
         st.iterations_done) = r
        return lfini

    def rotation_iteration(self, st: State, start: State | None, physics, delts: float, lfini: bool) -> bool:
        """Level 4, repeated ITDIF1 times with rotation from the start-of-step j and composition (the structure-
        rotation iteration, Fortran lines 967-1060): after each converged level 4, the convection zones mixed fully
        (MIXCZ), the age for disk locking, and with rotation the new Omega and the distortion terms.

        Returns
        -------
        bool
            False when level 4 did not converge (st.diverged then set, as YREC treats it).

        """
        m = st.n_shells
        hjm, hjm0, hcompp0 = st.specific_angular_momentum, st.angular_momentum_start_iteration, \
            st.composition_start_iteration
        if not nml.lrot:
            nml.itdif1 = 1
        # With rotation, iterate between structure and rotation ITDIF1 times from the start-of-step j and
        # composition (Fortran lines 972-989); HCOMPP in the translated module (and the State's, when it is a copy).
        hcompps = (old.hcompp,) if st.old_composition is old.hcompp else (old.hcompp, st.old_composition)
        if nml.itdif1 > 1:
            hjm0[1:m + 1] = hjm[1:m + 1]
            hcompp0[1:16, 1:m + 1] = old.hcompp[1:16, 1:m + 1]
        for itrot in range(1, nml.itdif1 + 1):
            if itrot > 1:
                for hcompp in hcompps:
                    hcompp[1:16, 1:m + 1] = hcompp0[1:16, 1:m + 1]

            # Level 4: repeats the iteration between mixing and structure (Fortran lines 990-1014).
            lfini = self.level(st, physics, 4, nml.niter4, False, lfini, delts)
            if not lfini:
                # Not converged: treat as diverged.
                st.diverged = True
                return False

            # Converged: fully mix the convection zones (Fortran lines 1025-1027).
            if physics is not None:   # the convection family
                physics.convection.mix_zones(st)
            else:
                mixcz(st.composition, st.mass_between_centers, st.convective, m)

            # The total age, for disk locking (MHP 9/94); rotation (Fortran lines 1031-1060).
            disk_mod.sage = st.age
            if nml.lrot:
                if itrot > 1:
                    for i in range(1, m + 1):
                        hjm[i] = hjm0[i]
                # Print the rotation summary at the final age.
                nk = st.kind_card
                st.rotation_summary = bool(rl_.lendag[nk] and nml.endage[nk] > 0.0
                                           and abs(nml.endage[nk] - st.age * 1.0e9 - st.step_years) <= 1.0)
                # The new Omega: transport and wind loss; the distortion terms.
                if physics is not None:   # the rotation family, on the State
                    physics.rotation(st, start, delts)
                else:
                    ljdot = nml.ljdot0
                    (st.log_luminosity, st.max_omega_change, ljdot, st.envelope_base_shell_start) = getw(
                        st.log_luminosity, delts, st.max_omega_change, st.distortion_fp, st.distortion_ft,
                        st.composition, st.log_density, hjm, st.luminosity, st.log_pressure, st.log_radius,
                        st.log_mass, st.shell_mass, st.mass_between_centers, st.log_total_mass, st.log_temperature,
                        st.convective, ljdot, m, st.mass, st.log_teff, st.radau_eta2, st.mean_gravity,
                        st.moment_of_inertia, st.omega, st.dinertia_domega, st.equivalent_radius,
                        st.envelope_base_shell_start, st.mixing_length, st.rotation_summary)
                    fpft(st.log_density, st.log_radius, st.log_mass, m, st.omega, st.radau_eta2,
                         st.distortion_fp, st.distortion_ft, st.mean_gravity, st.equivalent_radius)
        return True
