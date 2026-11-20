"""The solver's default, YREC's: the Henyey iteration in four levels (crrect, with coefft, hsolve, reduce, and
simeqc on its path), wrapping pyrec's routines unchanged (the bit-for-bit rule: README, The object-oriented version).

`Solver.__call__` is main.f's lines 799-1010 (main.py's step()) on a State: the light elements' start-of-step rates,
CRRECT's flags, the first guess, levels 1-3, the stored rates, and level 4 with the convection zones mixed (and,
with rotation, the structure-rotation iteration). Its body keeps YREC's names as locals, read from the State at the
top and written back at the end, so that it reads as the Fortran does. coefft's compiled loop calls the physics
families' kernels as pyrec's chains bind them (pyrec/families.py); the solver does not route them.

Calls to other families on the solver's path (through the Physics passed in, else pyrec's own): the
network's light-element start rates (lirate88), the convection's zones mixed (mixcz), and the rotation (getw, fpft),
inside YREC's structure-rotation iteration.

Classes
-------
Solver : YREC's solver.

Functions
---------
first_guess : The structure's first guess (main.f 830-859).
store_rates : The rates of change for the next first guess (main.f 893-900).

Constants
---------
NAMES : The State fields and settings the solver reads or sets, by descriptive name, mapped to YREC's.

"""

from __future__ import annotations

from typing import ClassVar

import math

from pyrec import accel
from pyrec import constants_mod as c
from pyrec import ctol_mod
from pyrec import disk_mod
from pyrec import entrop_mod as ent
from pyrec import liov_mod
from pyrec import main as _main
from pyrec import nmlpar_mod as nml
from pyrec import oldmod_mod as old
from pyrec import prevcz_mod
from pyrec import runloop_mod as rl_
from pyrec.crrect import crrect
from pyrec.fpft import fpft
from pyrec.getw import getw
from pyrec.lirate88 import lirate88
from pyrec.mixcz import mixcz
from pyrec_oop import bridge
from pyrec_oop.numerics import SolverBase, SolveResult
from pyrec_oop.state import State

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
    'new_envelope': 'lnew', 'reset': 'lreset', 'envelope_triangle_size': 'ftri', 'store_index': 'istore',
    'log_luminosity': 'bl', 'log_teff': 'teffl', 'in_atmosphere': 'latmo', 'want_derivatives': 'lderiv',
    'mixed': 'lmix', 'conductive_opacity': 'locond', 'envelope_base_shell_start': 'jenv0',
    'max_omega_change': 'dwmax', 'rotation_summary': 'lprt0',
}


def first_guess(m, extrapolate, delts, htt, hpp, ht, hp, hl, hr, hhc, htt0, hpp0, hll0, hrr0) -> None:
    """main.py's step_first_guess (its compiled kernel when accel.USE_NUMBA), main.f 830-859."""
    f = _main._step_first_guess_nb if accel.USE_NUMBA else _main.step_first_guess
    f(m, extrapolate, delts, htt, hpp, ht, hp, hl, hr, hhc, htt0, hpp0, hll0, hrr0)


def store_rates(m, delts, htt, hpp, hl, hr, hlo, hro, htt0, hpp0, hll0, hrr0) -> None:
    """main.py's step_store_rates (its compiled kernel when accel.USE_NUMBA), main.f 893-900."""
    f = _main._step_store_rates_nb if accel.USE_NUMBA else _main.step_store_rates
    f(m, delts, htt, hpp, hl, hr, hlo, hro, htt0, hpp0, hll0, hrr0)


class Solver(SolverBase):
    """YREC's solver (crrect.f's Henyey iteration, in main.f's four levels)."""

    # The pyrec routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree (Nov 18, 2026).
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("crrect.f:crrect", "main._step_first_guess_nb",
                                                                "main._step_store_rates_nb")}
    # The other families' stage methods the solver calls inside its iteration (with rotation: physics.rotation).
    CALLS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("network.light_elements_start", "convection.mix_zones",
                                                                "rotation.__call__")}

    def __call__(self, state: State, start: State | None = None, physics=None,
                 timestep: float | None = None) -> SolveResult:
        """Solve the structure over one step, in place (main.f 799-1010).

        Parameters
        ----------
        state : State
        start : State or None
            Not read (YREC's start-of-step copies are State's 'old' fields).
        physics : Physics or None
            The families called inside the iteration (network.light_elements_start, convection.mix_zones,
            rotation); None: pyrec's own lirate88, mixcz, getw, fpft.
        timestep : float or None
            s, negative for a step that does not age the star; None: state.timestep.

        Returns
        -------
        SolveResult
            converged False when a level diverged or level 4 did not converge (state.diverged set): YREC then
            stops the run (STARIN: RUN STOPPED).

        """
        bridge.load(state)
        st = state
        # YREC's names, from the State (arrays: the same objects, changed in place).
        hs, hl, hr, hp, ht, hd = st.log_mass, st.luminosity, st.log_radius, st.log_pressure, st.log_temperature, \
            st.log_density
        lc, hcomp, hs1, hs2, hhc = st.convective, st.composition, st.shell_mass, st.mass_between_centers, st.henyey_c
        hha, hhb, hpp, htt = st.henyey_a, st.henyey_b, st.first_guess_log_p_rate, st.first_guess_log_t_rate
        fp, ft, omega, hi, hjm = st.distortion_fp, st.distortion_ft, st.omega, st.moment_of_inertia, \
            st.specific_angular_momentum
        hkerot, r0, eta2, qiw, hg, hkeroto = st.rotational_energy, st.equivalent_radius, st.radau_eta2, \
            st.dinertia_domega, st.mean_gravity, st.rotational_energy_old
        tlumx, tril, trit = st.luminosity_by_source, st.envelope_triangle_log_l, st.envelope_triangle_log_teff
        ps, ts, rs, cfenv = st.envelope_triangle_log_p, st.envelope_triangle_log_t, st.envelope_triangle_log_r, \
            st.envelope_fit_coefficients
        estore, hmax, nhmax, hsrf = st.stored_energies, st.max_correction, st.max_correction_shell, st.surface_values
        hjm0, hcompp0, mxzone = st.angular_momentum_start_iteration, st.composition_start_iteration, st.mixed_zones
        delts = st.timestep if timestep is None else timestep
        bl, teffl, hstot, smass, dage, ddage = st.log_luminosity, st.log_teff, st.log_total_mass, st.mass, st.age, \
            st.step_years
        ftri, dwmax, cmixl = st.envelope_triangle_size, st.max_omega_change, st.mixing_length
        istore, jenv, jenv0, m, nk = st.store_index, st.envelope_base_shell, st.envelope_base_shell_start, \
            st.n_shells, st.kind_card
        latmo, lderiv, lmix, locond = st.in_atmosphere, st.want_derivatives, st.mixed, st.conductive_opacity
        lnew, lreset, lprt0 = st.new_envelope, st.reset, st.rotation_summary
        itdone = st.iterations_done

        def _crrect(niter, lsbc, itlvl):
            """The four calls to CRRECT differ only in NITER, LSBC and ITLVL (main.py's step()._crrect)."""
            return crrect(
                delts, m, niter, lfini, large, lnew, lreset, lsbc,
                trit, tril, cfenv, ps, ts, rs, ftri, istore, estore,
                hstot, bl, teffl, hd, hha, hhb, hhc, hl, hmax, hp,
                hpp, hr, hs, hs1, hs2, hsrf, ht, htt, hcomp, lc,
                nhmax, tlumx, latmo, lderiv, lmix, locond,
                fp, ft, eta2, omega, r0, itdone, hg, hi, hjm, itlvl,
                mxzone, qiw, hkerot, hkeroto, cmixl)

        # Light elements at the start of the step (Fortran lines 799-816).
        if nml.lexcom:
            prevcz_mod.rbase0 = 0.0
            jenv0 = jenv
            if nml.lovste:
                liov_mod.pscal0 = nml.alphae * math.exp(
                    c.clndp * (hp[jenv] + 2.0 * hr[jenv] - hd[jenv]
                               - c.cgl - hs[jenv]))
            else:
                liov_mod.pscal0 = 0.0
            # J = 2: the start-of-step rates, from the saved model.
            if physics is not None:   # the network family
                physics.network.light_elements_start(st)
            else:
                lirate88(hcomp, hd, ht, m, 2)

        # Flags for CRRECT: LNEW0, a new envelope triangle on the first iteration; LFINI, converged; LARGE,
        # diverged (Fortran lines 824-829; DELTS's sign is the caller's, lines 826-827).
        if nml.lnew0:
            lnew = True
        ctol_mod.fcorr = abs(nml.fcorr0) - nml.fcorri
        itdone = 0
        large = False
        lfini = False
        reason = 'diverged'

        # The steps below, as a loop that runs once, so that a failed level leaves it (main.f: GOTO 15).
        while True:
            # First guess of the structure (Fortran lines 830-859).
            first_guess(m, not (not nml.lnews or delts <= 0.0), delts, htt, hpp, ht, hp, hl, hr, hhc, ent.htt0,
                        ent.hpp0, ent.hll0, ent.hrr0)

            # Level 1: the previous envelope triangle (Fortran lines 864-878).
            (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
             latmo, lderiv, lmix, locond, itdone) = _crrect(nml.niter1, False, 1)
            if large:
                break

            # Level 2: check the surface boundary condition (Fortran lines 879-890).
            (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
             latmo, lderiv, lmix, locond, itdone) = _crrect(nml.niter2, True, 2)
            if large:
                break

            # Store the rates of change for the next step's guess (Fortran lines 893-900).
            if delts > 0.0:
                store_rates(m, delts, htt, hpp, hl, hr, old.hlo, old.hro, ent.htt0, ent.hpp0, ent.hll0, ent.hrr0)

            # Level 3 (Fortran lines 902-916).
            (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
             latmo, lderiv, lmix, locond, itdone) = _crrect(nml.niter3, False, 3)
            if large:
                break
            if not nml.lrot:
                nml.itdif1 = 1

            # With rotation, iterate between structure and rotation ITDIF1 times from the start-of-step j and
            # composition (Fortran lines 922-939).
            if nml.itdif1 > 1:
                for i in range(1, m + 1):
                    hjm0[i] = hjm[i]
                    for j in range(1, 16):
                        hcompp0[j, i] = old.hcompp[j, i]
            for itrot in range(1, nml.itdif1 + 1):
                if itrot > 1:
                    for i in range(1, m + 1):
                        for j in range(1, 16):
                            old.hcompp[j, i] = hcompp0[j, i]

                # Level 4: repeats the iteration between mixing and structure (Fortran lines 940-964).
                (lfini, large, lnew, lreset, lsbc, ftri, istore, bl,
                 teffl, latmo, lderiv, lmix, locond,
                 itdone) = _crrect(nml.niter4, False, 4)
                if not lfini:
                    # Not converged: treat as diverged.
                    large = True
                    reason = 'not converged at level 4'
                    break

                # Converged: fully mix the convection zones (Fortran lines 975-977).
                if physics is not None:   # the convection family
                    physics.convection.mix_zones(st)
                else:
                    mixcz(hcomp, hs2, lc, m)

                # The total age, for disk locking (MHP 9/94); rotation (Fortran lines 981-1010).
                disk_mod.sage = dage
                if nml.lrot:
                    if itrot > 1:
                        for i in range(1, m + 1):
                            hjm[i] = hjm0[i]
                    # Print the rotation summary at the final age.
                    if (rl_.lendag[nk] and nml.endage[nk] > 0.0
                            and abs(nml.endage[nk] - dage * 1.0e9
                                    - ddage) <= 1.0):
                        lprt0 = True
                    else:
                        lprt0 = False
                    # The new Omega: transport and wind loss; the distortion terms.
                    if physics is not None:   # the rotation family, on the State (its scalars set first)
                        st.log_luminosity, st.log_teff, st.max_omega_change = bl, teffl, dwmax
                        st.envelope_base_shell_start, st.rotation_summary = jenv0, lprt0
                        physics.rotation(st, start, delts)
                        bl, dwmax, jenv0 = st.log_luminosity, st.max_omega_change, st.envelope_base_shell_start
                    else:
                        ljdot = nml.ljdot0
                        bl, dwmax, ljdot, jenv0 = getw(
                            bl, delts, dwmax, fp, ft, hcomp, hd, hjm, hl, hp,
                            hr, hs, hs1, hs2, hstot, ht, lc, ljdot, m, smass,
                            teffl, eta2, hg, hi, omega, qiw, r0, jenv0,
                            cmixl, lprt0)
                        fpft(hd, hr, hs, m, omega, eta2, fp, ft, hg, r0)
            break

        # The scalars back into the State.
        st.timestep, st.log_luminosity, st.log_teff = delts, bl, teffl
        st.envelope_triangle_size, st.max_omega_change = ftri, dwmax
        st.store_index, st.envelope_base_shell_start = istore, jenv0
        st.in_atmosphere, st.want_derivatives, st.mixed, st.conductive_opacity = latmo, lderiv, lmix, locond
        st.new_envelope, st.reset, st.rotation_summary = lnew, lreset, lprt0
        st.iterations_done, st.diverged = itdone, large
        bridge.store(state)
        return SolveResult(not large, itdone, None, reason if large else '')
