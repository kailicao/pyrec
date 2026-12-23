"""The time step's default, YREC's: htimer (with xtime, ytime, and the rest of its proposals), wrapping the
translated routines unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

`Timestep.__call__` is main.f's lines 1101-1125 (the translated main.step()) on a State: the next step from htimer,
then, for a run to a fixed final age, the step written to the output (the previous one, floored).

Classes
-------
Timestep : YREC's time step.

Constants
---------
NAMES : The State fields and settings the time step reads or sets, by descriptive name, mapped to YREC's.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.io import constants_mod as c
from pyrec._translated.io import nmlpar_mod as nml
from pyrec._translated.control import runloop_mod as rl_
from pyrec._translated.timestep.htimer import htimer
from pyrec.support import bridge
from pyrec.numerics import TimestepBase
from pyrec.state import State

# Descriptive name -> YREC's (lower case).
NAMES = {
    'timestep': 'delts', 'timestep_htimer': 'deltsh', 'timestep_previous': 'delts0', 'step_years': 'ddage',
    'max_omega_change': 'dwmax', 'core_shell': 'jcore', 'shell_middle': 'jxmid', 'shell_begin': 'jxbeg',
    'kind_card': 'nk', 'age': 'dage',
    'limits': 'atime (setting)', 'end_age': 'endage (setting, per kind card)',
    'end_age_set': 'lendag (runloop_mod, per kind card)',
}


class Timestep(TimestepBase):
    """YREC's time step (htimer): the smallest of the steps that the changes of structure, the rotation, the burning of
    hydrogen and helium, and the envelope triangle allow, at most TIME_MAX_DT_FRAC times the last one, and cut to end at
    the end age. Its limits are settings (`timestep: named_limits` chooses between YREC's two sets of names).
    The site's page The families, section `timestep`, has the limits in order, their settings, and known bugs."""

    # The translated routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"__call__": ("htimer.f:htimer",), "ages": (), "advance_age": (),
                                                   "counts_model": ()}

    def __call__(self, state: State, start: State | None = None) -> float:
        """The next time step, s (main.f 1101-1125); timestep, timestep_htimer, timestep_previous, step_years,
        and max_omega_change set in place."""
        bridge.load(state)
        st = state
        nk, dage, ddage = st.kind_card, st.age, st.step_years
        # The time step for the next model (Fortran lines 1101-1107).
        delts = abs(st.timestep)
        delts0 = delts
        delts, deltsh, ddage, dwmax = htimer(
            delts, st.timestep_htimer, st.n_shells, st.log_density, st.luminosity, st.shell_mass,
            st.mass_between_centers, st.log_temperature, st.composition, st.core_shell, st.shell_middle,
            st.luminosity_by_source, dage, ddage, nk, st.log_pressure, st.log_radius, st.omega,
            st.max_omega_change, st.shell_begin, st.log_teff)

        # At a fixed final age, write the previous step, floored at 1D-3 of the age (DAGE in Gyr), rather than the
        # clipped last one, so that the sequence can be continued (Fortran lines 1112-1125).
        if rl_.lendag[nk] and nml.endage[nk] > 0.0:
            if nml.endage[nk] - dage * 1.0e9 <= 1.0:
                delts = max(delts0, 1.0e-3 * dage * 1.0e9 * c.csecyr)
                ddage = delts / c.csecyr
            else:
                delts0 = delts
        else:
            delts0 = delts
        st.timestep, st.timestep_htimer, st.timestep_previous = delts, deltsh, delts0
        st.step_years, st.max_omega_change = ddage, dwmax
        bridge.store(state)
        return delts

    def ages(self, state: State) -> bool:
        """YREC's rule (main.f 762-770): `ages` below."""
        return ages(state)

    def advance_age(self, state: State) -> None:
        """The age after the composition stage (main.f 789-790): DDAGE = DELTS / CSECYR, DAGE += 1D-9 DDAGE."""
        state.step_years = state.timestep / c.csecyr
        state.age = state.age + 1.0e-9 * state.step_years

    def counts_model(self, state: State) -> bool:
        """The model number advances unless the kind card is a pure rescaling (IRESCA 2) (main.f 1126)."""
        return bool(rl_.iresca[state.kind_card] != 2)


def ages(state: State) -> bool:
    """Whether this step ages the star (main.f 762-770): unless the kind card only relaxes a rescaled model
    (KINDRN 2: IRESCA 2), with a model number >= 0; a pre-main-sequence model (log Tc < 6.6) still ages as a
    failsafe, unless L_ZERODT_PREMS. Read at the step's start (before mass loss)."""
    nk, model = state.kind_card, state.model_number
    if rl_.iresca[nk] != 2 and model >= 0:
        return True
    return bool(not nml.l_zerodt_prems and model >= 0 and state.log_temperature[1] < 6.6)


# --- YREC's stopping conditions (main.f 1148-1187), for pyrec.model.yrec_stops ------------------------------


class Stop:
    """A stopping condition: stop(model) -> True to end the kind card. `outcome` names how the run goes on:
    'end_kind' (main.f: GOTO 110, the kind card done) or 'rescale' (GOTO 200, the next kind card).

    YREC's conditions also act (print, set the pulsation and sound-speed output, the rotation summary), as in
    main.f; they read the State and the settings in the translated modules."""

    outcome = 'end_kind'

    def __call__(self, model) -> bool:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class EndAge(Stop):
    """ENDAGE reached, for a kind card that sets it (LENDAG) (main.f 1150-1152)."""

    def __call__(self, model) -> bool:
        st = model.state
        nk = st.kind_card
        return bool(rl_.lendag[nk] and nml.endage[nk] > 0.0 and (nml.endage[nk] - st.age * 1.0e9) <= 1.0)


class CentralAbundance(Stop):
    """The central D, X, or Y below END_DCEN, END_XCEN, END_YCEN (each checked and printed, as main.f 1154-1176);
    then the pulsation output and the sound speed are written, and the rotation summary printed."""

    def __call__(self, model) -> bool:
        from pyrec._translated.io import sound_mod
        from pyrec._translated.control.main import _e0p
        st = model.state
        nk, hcomp = st.kind_card, st.composition
        lend_kind = False
        if rl_.lendag[nk] and nml.end_dcen[nk] > 0.0 and hcomp[12, 1] < nml.end_dcen[nk]:
            print(f"CENTRAL D {_e0p(hcomp[12, 1], 12, 4)} BELOW STOP VALUE "
                  f"{_e0p(nml.end_dcen[nk], 12, 4)}")            # format 104
            lend_kind = True
        if rl_.lendag[nk] and nml.end_xcen[nk] > 0.0 and hcomp[1, 1] < nml.end_xcen[nk]:
            print(f"CENTRAL X {_e0p(hcomp[1, 1], 12, 4)} BELOW STOP VALUE "
                  f"{_e0p(nml.end_xcen[nk], 12, 4)}")            # format 105
            lend_kind = True
        if rl_.lendag[nk] and nml.end_ycen[nk] > 0.0 and hcomp[2, 1] < nml.end_ycen[nk]:
            print(f"CENTRAL Y {_e0p(hcomp[2, 1], 12, 4)} BELOW STOP VALUE "
                  f"{_e0p(nml.end_ycen[nk], 12, 4)}")            # format 106
            lend_kind = True
        if lend_kind:
            nml.lpulse = st.pulse_output
            sound_mod.lsound = True
            st.rotation_summary = True
        return lend_kind


class StarCalibration(Stop):
    """The calibration of a star of given Teff and L (LCALST): on its even kind cards after the first pass,
    CHKSCAL; matched (LPASSR), the run goes on with the next kind card (main.f 1178-1187)."""

    outcome = 'rescale'

    def __call__(self, model) -> bool:
        st = model.state
        if not (nml.lcalst and not st.star_calibration):
            return False
        if st.kind_card % 2 != 0 or st.pass_number == 1:
            return False
        from pyrec._translated.control.chkscal import chkscal
        st.star_calibration_log_radius, st.star_calibration, st.star_matched = chkscal(
            st.log_luminosity, st.log_teff, st.age, st.kind_card, st.star_calibration_log_radius, st.star_calibration,
            st.star_matched)
        return bool(st.star_matched)


def stops() -> list[Stop]:
    """YREC's conditions, in main.f's order. Checked in turn until one is met (main.f's IF ... ELSE ... ELSE IF:
    a met ENDAGE skips the rest; a met abundance skips the calibration)."""
    return [EndAge(), CentralAbundance(), StarCalibration()]
