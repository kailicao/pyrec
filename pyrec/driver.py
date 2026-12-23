"""YREC's run with a Model: the translated main() hands each kind card's model loop to a Model.

`YRECDriver.run_job` runs YREC's job (main.f outside its model loop, DO 100) from the translated blocks of main.f
(main_setup, main_start_kind, main_end_kind) with the calibrations (pyrec.calibration.Calibration); for each kind card,
`YRECDriver.run_kind` runs the model loop (DO 100) with the run's one Model, whose step (model.STAGES) calls the
installed families on a State. The State lives in the translated code's own arrays (bridge.PyrecStorage), since YREC's
default families wrap the translated routines; the Model installs its families into the hook (pyrec.support.hook) at its
creation.

What main.f's step does besides the families is YREC's run control and output, given to the Model as a control and
an output: `YRECControl` (main.f 617-691: the pulsation and sound-speed output switches, AGEOUT, PDIST; then
LPUNCH and LNEWFIT at label 15), `yrec_output` (WRTOUT, main.f 1138-1142). A step that fails to converge is retried
by the Model as main.f retries it (`yrec_retry`, with the State fields main.f restores, RETRY_FIELDS); a step whose
retries all fail (StepFailed) goes to STARIN with LARGE set, as main.f's GOTO 15 does, which stops the run.

The copy test checks that the State holds every value a run carries (docs/design.md, `Model` and State): With
PYREC_COPY_AT set (step numbers over the run, comma separated), after each such step the model is copied; the
original runs on to the end of the kind card's loop, its output files, screen text, and State are kept, then the
output files are put back as they were at the copy, the copy is bound to the translated code's storage (its values
copied in place), and the run goes on with the copy. When the copy reaches the original's last step, its outputs and
State are compared with the original's (`copytest.txt` in the run's output folder); the run's own files are then the
copy's, compared with the reference run as any run's.

Classes
-------
YRECDriver : The model loop of each kind card, driven by a Model.
YRECControl : main.f's controls at the top of each step.

Functions
---------
warn_of_unspent_deuterium : The warning for a star whose deuterium burns without being used up (LEXCOM off).
yrec_output : WRTOUT, the step's output.

"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

from pyrec._translated.io import iounits_mod as io
from pyrec._translated.io import nmlpar_mod as nml
from pyrec._translated.control import runloop_mod as rl_
from pyrec.support import bridge
from pyrec.config import Config
from pyrec.model import Model, Outcome, StepFailed, yrec_stops
from pyrec.state import State
from pyrec.numerics import Numerics
from pyrec.physics import Physics

# The configuration of the run under way (pyrec.runner sets it around the translated main), given to the driver's Model
# at its creation, so that the schema's own settings (run.retry_failed_step) reach the running Model; None: the
# defaults (a run from the namelists).
RUN_CONFIG: Config | None = None

# The user's additions to the run under way (pyrec.runner sets them around the translated main, as RUN_CONFIG):
# {'families': {name: family}, 'controls': [...], 'hooks': [...], 'stops': [...]}; None: YREC's families alone.
RUN_EXTRAS: dict | None = None


def warn_of_unspent_deuterium(deuterium: float, extended_cno: bool) -> None:
    """Warn when the star's center holds deuterium that burns (engeb: above 1e-11 by mass) and that nothing uses up,
    since MIX follows it with network.extended_cno (LEXCOM) alone: The star then never leaves the birthline. A star
    past it has none at its center, whatever its surface keeps."""

    if not extended_cno and deuterium > 1.0e-11:
        warnings.warn('the starting model holds deuterium, and network.extended_cno (LEXCOM) is off: as in YREC, the '
                      'deuterium burns but is never used up, and a star that has not yet burned it never reaches the '
                      'main sequence; set extended_cno: true', stacklevel=2)


def _with_families(physics: Physics, numerics: Numerics, families: dict) -> None:
    """Each family named in `families` put in place of YREC's default, on `physics` or `numerics` (by its name: an
    unknown name is refused, naming the families there are)."""

    if not families:
        return
    p, n = physics.families(), numerics.families()
    for name, family in families.items():
        if name in p:
            setattr(physics, name, family)
        elif name in n:
            setattr(numerics, name, family)
        else:
            raise ValueError(f"run: no family {name!r} (physics: {', '.join(p)}; numerics: {', '.join(n)})")

# YREC's name (main.f's locals) -> the State field.
_F = {yrec: name for name, yrec in bridge.MAIN_FIELDS}

# What main.f keeps at the start of a step to retry it from (STEPSAVE, before label 15; stepsave.f): main's locals,
# entrop_mod's and oldmod_mod's arrays, and the module values below that the State holds. The routines' saved starting
# guesses, and the rest of the State, keep the failed step's values, as in main.f.
_RETRY_YREC = {
    "main": {"hcomp", "hd", "hg", "hi", "hjm", "hkerot", "hkeroto", "hl", "hp", "hpp", "hr", "hs", "hs1", "hs2", "ht",
             "htt", "hhc", "omega", "qiw", "r0", "eta2", "fp", "ft", "cfenv", "tlumx", "tril", "trit", "ps", "ts", "rs",
             "estore", "v", "mxzone", "mxzon0", "mrzone", "lc", "bl", "dage", "ddage", "delts", "delts0", "deltsh",
             "ftri", "hstot", "sjtot", "skerot", "smass", "teffl", "vel", "senvold", "istore", "jcore", "jenv", "m",
             "model", "nzone", "nrzone", "jxbeg", "jxend", "jxmid", "lnew", "lshell", "lreset"},
    "entrop_mod": {"htt0", "hpp0", "hll0", "hrr0"},
    "oldmod_mod": {"hpo", "hto", "hro", "hlo", "hdo", "hcompp", "hss", "lco", "lczo", "tefflo", "hlsuro"},
    "ovrtrn_mod": {"taucz"}, "disk_mod": {"sage"}, "nmlpar_mod": {"ldify"}}
RETRY_FIELDS = tuple(name for name, meta in State.fields()
                     if (meta.get('attr') or meta.get('yrec') or '').lower() in _RETRY_YREC.get(meta['module'], ()))


def _g(st, yrec: str):
    return getattr(st, _F[yrec])


def _s(st, yrec: str, value) -> None:
    setattr(st, _F[yrec], value)


# The translated routines the default controls and output wrap, for the generated tree.
WRAPS = {"YRECControl": (), "yrec_output": ("wrtout.f:wrtout",),
         "run_job": ("main.f:main", "starin.f:starin", "wrthead.f:wrthead", "putstore.f:putstore")}


class YRECControl:
    """main.f's controls at the top of a step (Fortran lines 617-691), then label 15's LPUNCH and LNEWFIT (lines
    747, 770): the translated step()'s lines, on the State. fpatm, fpenv, fpmod (PDIST's file names) come from
    main.MainLocals (the framework leaves them to Config)."""

    def __init__(self, driver: YRECDriver) -> None:
        self.driver = driver

    def __call__(self, model: Model) -> None:
        from pyrec._translated.io import acdpth_mod, sound_mod
        from pyrec._translated.io.pdist import pdist
        from pyrec._translated.network import deuter_mod
        st = model.state
        nk, modeln = st.kind_card, st.pass_number
        # Fortran lines 617-620.
        if nml.lrwsh:
            io.rewind(io.ishort)
        # Pulsation output on the last model of the run (Fortran lines 622-624).
        if modeln == nml.nmodls[nk] and nk == nml.numrun:
            nml.lpulse = st.pulse_output
        # Pulsation output at chosen ages (AGEOUT), for the steps before and after each (Fortran lines 633-663).
        a = acdpth_mod
        a.ladon = bool(a.lacout)
        if a.lacout:
            if a.ljwrt:
                print('LJWRT on')
                nml.lpulse = st.pulse_output
                st.next_output_age = st.next_output_age + 1
                a.lclcd = True
                a.ljlast = False
                a.ljwrt = False
            elif not a.ljwrt:
                a.lclcd = False
            nao = st.next_output_age
            if nao < 6:
                if (st.age + st.step_years / 1.0e9 - a.ageout[nao] <= 0.0
                        and st.age + 2.0 * st.step_years / 1.0e9 - a.ageout[nao] >= 0.0
                        and not a.ljwrt):
                    print('AGEOUT reached')
                    nml.lpulse = st.pulse_output
                    a.lclcd = True
                    a.ljlast = True
                    a.ljwrt = True
        # The end-of-card flags before the final-age test, for a retry (yrec_retry).
        self.lsound_before, self.lpulse_before = sound_mod.lsound, nml.lpulse
        # At the final age, pulsation output and sound speed (Fortran lines 676-681).
        if (rl_.lendag[nk] and nml.endage[nk] > 0.0
                and abs(nml.endage[nk] - st.age * 1.0e9 - st.step_years) <= 1.0):
            nml.lpulse = st.pulse_output
            sound_mod.lsound = True
        # Fortran lines 687-691.
        if nml.lpout:
            ps = self.driver.storage.ps
            st.pulse_last_l, st.pulse_last_t, st.pulse_last_age, st.pulse_length = pdist(
                st.pulse_last_l, st.pulse_last_t, st.pulse_last_age, st.pulse_length, st.log_luminosity,
                st.log_teff, modeln, nk, ps.fpatm, ps.fpenv, ps.fpmod, st.age)
        # What main.f keeps outside the State for a retry (yrec_retry): the end-of-card flags as they were before the
        # final-age test above, and the start of the step's JCZ and LMDOT.
        model.yrec_retry_saved = (self.lsound_before, self.lpulse_before, deuter_mod.jcz, nml.lmdot)
        model.retry_structure = [(a, a.copy()) for a in _mixing_reads()] if _mixes(model.physics.convection) else []
        # Label 15 (after STARIN, which runs only after a failure: YRECDriver._failed): LPUNCH; LNEWFIT reset before
        # mass loss (Fortran lines 747, 770).
        st.computed = True
        st.new_fitting_point = False


def _mixes(convection) -> bool:
    """Whether a convection family adds mixing coefficients of its own (YREC's adds none)."""

    from pyrec.physics import ConvectionBase
    return any(getattr(type(convection), name) is not getattr(ConvectionBase, name)
               for name in ('mixing_coefficients', 'mixing_coefficients_before_burning'))


def _mixing_reads() -> tuple[np.ndarray, ...]:
    """The last structure's arrays, by shell, which such a family reads before the step's own structure exists."""

    from pyrec._translated.io import pulse1_mod
    from pyrec._translated.solver import scrtch_mod
    return scrtch_mod.sdel, scrtch_mod.so, scrtch_mod.scp, scrtch_mod.svel, pulse1_mod.pqdt


def yrec_retry(model: Model) -> None:
    """main.f's retry of a step that fails to converge, beside the Model's restore of RETRY_FIELDS and its shorter
    step: the end-of-card flags, JCZ and LMDOT as at the step's start (YRECControl keeps them), LPUNCH and LNEWFIT
    as label 15 sets them, and main.f's line in the .short file (format 16)."""
    from pyrec._translated.io import constants_mod, sound_mod
    from pyrec._translated.network import deuter_mod
    st = model.state
    sound_mod.lsound, nml.lpulse, deuter_mod.jcz, nml.lmdot = model.yrec_retry_saved
    # Not main.f's, and empty in a run of YREC's own mixing: the failed structure's arrays, on its rezoned shells,
    # put back to the last good one's for the family that mixes by them.
    for array, start in model.retry_structure:
        array[:] = start
    # LSOUND and LPULSE are State fields too (a copy carries them): set there as well, since the next stage's
    # storage.load writes the State's values over the modules'.
    st.sound_output_now, st.pulse_output_now = sound_mod.lsound, nml.lpulse
    io.write(io.ishort, f" MODEL{io.iw(st.model_number + 1, 7)} FAILED TO CONVERGE; RETRY{io.iw(model.retries, 2)} "
                        f"WITH TIME STEP{st.timestep / constants_mod.csecyr:12.4E} YR")
    st.computed = True
    st.new_fitting_point = False


def yrec_output(model: Model) -> None:
    """WRTOUT (main.f 1138-1142): the step's lines in the output files; sets gl and LPUNCH."""
    from pyrec._translated.io.wrtout import wrtout
    st = model.state
    g = lambda y: _g(st, y)   # noqa: E731
    nk, modeln, dage, hcomp = st.kind_card, st.pass_number, g('dage'), g('hcomp')
    # The last model of the last run, flagged for the pulsation model (WRTMOD) by the same tests that end the run:
    # its model count, its end age, and its central D, X, and Y (YREC's pull request #77; as main.step()).
    rl_.lplast = nk == nml.numrun and (modeln == nml.nmodls[nk] or (
        rl_.lendag[nk] and ((nml.endage[nk] > 0.0 and (nml.endage[nk] - dage * 1.0e9) <= 1.0)
                            or (nml.end_dcen[nk] > 0.0 and hcomp[12, 1] < nml.end_dcen[nk])
                            or (nml.end_xcen[nk] > 0.0 and hcomp[1, 1] < nml.end_xcen[nk])
                            or (nml.end_ycen[nk] > 0.0 and hcomp[2, 1] < nml.end_ycen[nk]))))
    gl, lpunch = wrtout(
        g('hcomp'), g('hd'), g('hl'), g('hp'), g('hr'), g('hs'), g('hs1'), g('ht'), g('lc'), g('m'), g('model'),
        g('dage'), g('ddage'), g('smass'), g('teffl'), g('bl'), g('gl'), g('lshell'), g('jxbeg'), g('jxmid'),
        g('jxend'), g('jcore'), g('jenv'), g('tlumx'), g('trit'), g('tril'), g('ps'), g('ts'), g('rs'), g('cfenv'),
        g('ftri'), g('hstot'), g('omega'), g('lpunch'), g('fp'), g('ft'), g('eta2'), g('r0'), g('hjm'), g('hi'),
        g('sjtot'), g('skerot'), g('hs2'), g('cmixl'), g('xmsol'), g('compmix'))
    rl_.lplast = False
    _s(st, 'gl', gl)
    _s(st, 'lpunch', lpunch)


class YRECDriver:
    """The model loop of each kind card (main.f's DO 100), driven by one Model with YREC's families.

    Attributes
    ----------
    storage : bridge.PyrecStorage
    model : Model
        The running model (after a copy test, the copy).
    steps : int
        Steps done over the run.
    copy_at : set of int
        The steps after which the copy test copies the model (PYREC_COPY_AT).
    copy_span : int or None
        How many steps the original runs past each copy before the two are compared (PYREC_COPY_SPAN; default: to
        the end of the kind card's loop), to find the first step at which a copy departs.
    copy_restore : list of str
        With a span, the prefixes of the translated modules' values put back on the copy after binding it
        (PYREC_COPY_RESTORE, comma separated, such as 'rotation.oldphy_mod'; 'all': every value the binding did not
        put back), to find a value the run carries outside State by halving the list.

    """

    def __init__(self) -> None:
        self.storage = bridge.PyrecStorage(None)
        extras = RUN_EXTRAS or {}
        physics, numerics = Physics.yrec(), Numerics.yrec()
        _with_families(physics, numerics, extras.get('families') or {})
        self.model = Model(RUN_CONFIG if RUN_CONFIG is not None else Config(), None, physics, numerics,
                           storage=self.storage)
        # YREC's control first (the kind card's settings), then the user's, which may change them; the user's hooks
        # after each stage; the user's stops beside YREC's.
        self.model.controls = [YRECControl(self)] + list(extras.get('controls') or ())
        self.model.hooks = list(extras.get('hooks') or ())
        self.model.stops = yrec_stops() + list(extras.get('stops') or ())
        self.model.outputs = [yrec_output]
        self.model.retry_fields = RETRY_FIELDS
        self.model.retry_hooks = [yrec_retry]
        self.steps = 0
        self.copy_at = {int(x) for x in os.environ.get("PYREC_COPY_AT", "").split(",") if x.strip()}
        span = os.environ.get("PYREC_COPY_SPAN", "").strip()
        self.copy_span = int(span) if span else None   # the steps the original runs past a copy (default: to the end)
        self.copy_restore = [x.strip() for x in os.environ.get("PYREC_COPY_RESTORE", "").split(",") if x.strip()]
        self._pending = []                   # the copy test's originals still to compare, one per copy

    def run_job(self, ps) -> None:
        """YREC's run (main.f outside the model loop, lines 357-1296) on main.MainLocals ps: the setup, then for each
        kind card its start (the translated main_start_kind), its model loop (run_kind), its end (main_end_kind) and
        the calibrations' check; the calibrations' summary and STOP (SystemExit) last."""
        from pyrec._translated.control import main as m
        from pyrec.calibration import Calibration
        from pyrec.support import hook
        hook.surface_from(ps)                             # the envelope's other species: HCOMP(:, M), as it stands
        m.main_setup(ps)
        calibration = Calibration()
        calibration.start(ps)
        for nk in range(1, nml.numrun + 1):
            m.main_start_kind(ps, nk)
            if nk == 1 or nml.lfirst[nk]:                 # a starting model was read
                warn_of_unspent_deuterium(ps.hcomp[12, 1], nml.lexcom)
            if self.run_kind(ps, nk) == 'rescale':
                continue                                  # main.f: go to 200
            m.main_end_kind(ps)
            if calibration.check(ps, nk):
                break                                     # main.f: go to 250
        else:
            nk = max(1, nml.numrun + 1)                   # as main.f leaves NK after DO 200 (control.main.main)
        calibration.summary(ps, nk)

    def run_kind(self, ps, nk: int) -> str:
        """The model loop of kind card nk on main.MainLocals ps: 'next' (the loop ran out), 'end_kind', or 'rescale'."""
        self.storage.ps = ps
        self.storage.rebind(self.model)
        model = self.model
        outcome = 'next'
        modeln = 1
        while modeln <= nml.nmodls[nk]:
            model.state.pass_number = modeln
            outcome = self._step(model)
            self.steps += 1
            if self.steps in self.copy_at:
                model = self._copy(model, nk, modeln, outcome)
            for p in [p for p in self._pending if p['steps'] == self.steps]:
                self._compare(p, model, outcome)
            if outcome != 'next':
                break
            modeln += 1
        for p in list(self._pending):
            self._compare(p, model, outcome)
        self.model = model
        bridge.back(model.state, ps)
        from pyrec.support import hook
        hook.surface_from(ps)                             # main.f's M is the model's again
        return outcome

    def _step(self, model: Model) -> str:
        try:
            out = model.model()
            while out is Outcome.PAUSED:     # a user's hook paused the step: a case run resumes it at once
                out = model.model()
        except StepFailed:
            self._failed(model)
            raise
        if out is Outcome.END:
            # YREC's stops name their outcome; a user's stop ends the kind card, as YREC's END_* stops do.
            return getattr(model.stopped_by, 'outcome', 'end_kind')
        return 'next'

    def _failed(self, model: Model) -> None:
        """YREC on a failed structure (main.f GOTO 15 with LARGE): STARIN, which prints RUN STOPPED and stops."""
        from pyrec._translated.io.starin import starin
        st = model.state
        g = lambda y: _g(st, y)   # noqa: E731
        starin(g('bl'), g('cfenv'), g('dage'), g('ddage'), g('delts'), g('deltsh'), g('eta2'), g('fp'), g('ft'),
               g('ftri'), g('hcomp'), g('hd'), g('hi'), g('hjm'), g('hkerot'), g('hl'), g('hp'), g('hr'), g('hs'),
               g('hs1'), g('hs2'), g('hstot'), g('ht'), g('ikut'), g('istore'), g('jenv'), True, g('lc'), g('lnew'),
               g('m'), g('model'), g('nk'), g('omega'), g('ps'), g('qiw'), g('r0'), g('rs'), g('sjtot'),
               g('skerot'), g('smass'), g('teffl'), g('tlumx'), g('tril'), g('trit'), g('ts'), g('vel'), g('hg'),
               g('v'), g('cmixl'), g('compmix'))

    # --- The copy test ------------------------------------------------------------------------------------------

    def _copy(self, a: Model, nk: int, modeln: int, outcome: str) -> Model:
        """Copy the model after this step; run the original on to the end of the kind card's loop, keep its
        outputs and State; put the outputs back and go on with the copy."""
        snap = _outputs_snapshot()
        modules = _modules_snapshot() if self.copy_span is not None else None
        b = a.copy()
        steps, out, m2 = self.steps, outcome, modeln
        while out == 'next' and m2 < nml.nmodls[nk] and (self.copy_span is None or steps - self.steps < self.copy_span):
            m2 += 1
            a.state.pass_number = m2
            out = self._step(a)
            steps += 1
        self._pending.append(dict(at=self.steps, steps=steps, outcome=out, outputs=_outputs_snapshot(),
                                  state=a.state.copy()))
        _outputs_restore(snap)
        self.storage.bind(b)
        if modules is not None:
            # With a span (a search for where copies depart): the translated modules' values that binding the copy
            # does not put back, the candidates for a value the run carries outside State; those whose names start
            # with one of PYREC_COPY_RESTORE's prefixes ('all': every one) are put back, to find which the run needs.
            changed = _modules_changed(modules)
            put = [k for k in changed if 'all' in self.copy_restore or k.startswith(tuple(self.copy_restore))] \
                if self.copy_restore else []
            _modules_restore(modules, put)
            root = os.environ.get("YREC_OUTPUT", ".")
            with open(os.path.join(root, "copytest.txt"), "a") as f:
                f.write(f"after step {self.steps}, module values the copy's binding did not put back: {changed}\n")
                if put:
                    f.write(f"  put back (PYREC_COPY_RESTORE): {len(put)}\n")
        return b

    def _compare(self, p: dict, b: Model, outcome: str) -> None:
        self._pending = [q for q in self._pending if q is not p]   # by identity (a dict of arrays has no ==)
        mine = _outputs_snapshot()
        files = sorted(set(p['outputs']) | set(mine))
        differ = [f for f in files if p['outputs'].get(f) != mine.get(f)]
        fields = b.state.differences(p['state'])
        same_step = self.steps == p['steps'] and outcome == p['outcome']
        verdict = 'IDENTICAL' if not differ and not fields and same_step else 'DIFFERENT'
        root = os.environ.get("YREC_OUTPUT", ".")
        with open(os.path.join(root, "copytest.txt"), "a") as f:
            f.write(f"copied after step {p['at']}; original ran to step {p['steps']} ({p['outcome']}); copy at "
                    f"step {self.steps} ({outcome}): {verdict}\n")
            if differ:
                f.write(f"  output files differing: {differ}\n")
            if fields:
                f.write(f"  State fields differing: {fields}\n")


# --- The translated modules' values, for the copy test's search (PYREC_COPY_SPAN) ----------------------------------

def _modules_snapshot() -> dict:
    """Every module-level array and scalar (bool, int, float, str) of pyrec._translated's modules, copied."""
    import numpy as np
    out = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith("pyrec._translated.") or mod is None:
            continue
        for k, v in vars(mod).items():
            if k.startswith("__"):
                continue
            if isinstance(v, np.ndarray):
                out[f"{name[18:]}.{k}"] = v.copy()
            elif isinstance(v, (bool, int, float, str, np.generic)):
                out[f"{name[18:]}.{k}"] = v
    return out


def _modules_changed(before: dict) -> list[str]:
    """The names whose values now differ from the snapshot `before`."""
    import numpy as np
    now = _modules_snapshot()
    changed = []
    for k, v in before.items():
        w = now.get(k)
        if isinstance(v, np.ndarray):
            same = isinstance(w, np.ndarray) and v.shape == w.shape and np.array_equal(v, w, equal_nan=True)
        else:
            same = w == v or (isinstance(v, float) and isinstance(w, float) and v != v and w != w)
        if not same:
            changed.append(k)
    return sorted(changed)


def _modules_restore(before: dict, names: list[str]) -> None:
    """The values `names` of the snapshot `before` put back into their modules (arrays in place)."""
    import numpy as np
    for k in names:
        modname, attr = k.rsplit(".", 1)
        mod = sys.modules["pyrec._translated." + modname]
        v = before[k]
        cur = getattr(mod, attr)
        if isinstance(v, np.ndarray) and isinstance(cur, np.ndarray) and cur.shape == v.shape:
            cur[...] = v
        else:
            setattr(mod, attr, v.copy() if isinstance(v, np.ndarray) else v)


# --- Output files, for the copy test ----------------------------------------------------------------------------

def _out_files(root: str) -> list[str]:
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != "start"]
        out += [os.path.join(d, n) for n in names if n not in ("copytest.txt", "diag.txt", "status.txt", "probe.log")]
    return out


def _outputs_snapshot() -> dict:
    """Every output file's bytes (the run's folder, YREC_OUTPUT, without the start models) and each open unit's
    position; the screen (stdout.txt) included."""
    sys.stdout.flush()
    sys.stderr.flush()
    for f in io._units.values():
        f.flush()
    root = os.environ.get("YREC_OUTPUT", ".")
    snap = {p: open(p, "rb").read() for p in _out_files(root)}
    snap["<units>"] = {u: (f.name, f.tell()) for u, f in io._units.items()}
    return snap


def _outputs_restore(snap: dict) -> None:
    """The output files as they were at the snapshot, the units at their positions, the screen's offset too."""
    import builtins
    sys.stdout.flush()
    sys.stderr.flush()
    root = os.environ.get("YREC_OUTPUT", ".")
    units = snap["<units>"]
    for u in list(io._units):
        if u not in units or io._units[u].name != units[u][0]:
            io.close(u)
    for p in _out_files(root):
        if p not in snap:
            os.remove(p)
    for p, data in snap.items():
        if p == "<units>":
            continue
        with open(p, "r+b" if os.path.exists(p) else "wb") as f:
            f.write(data)
            f.truncate()
        if os.path.basename(p) == "stdout.txt":
            os.lseek(1, len(data), os.SEEK_SET)
    for u, (name, pos) in units.items():
        if u not in io._units:
            io._units[u] = builtins.open(name, "r+")
        io._units[u].seek(pos)
