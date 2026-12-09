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
yrec_output : WRTOUT, the step's output.

"""

from __future__ import annotations

import os
import sys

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
        # Label 15 (after STARIN, which runs only after a failure: YRECDriver._failed): LPUNCH; LNEWFIT reset before
        # mass loss (Fortran lines 747, 770).
        st.computed = True
        st.new_fitting_point = False


def yrec_retry(model: Model) -> None:
    """main.f's retry of a step that fails to converge, beside the Model's restore of RETRY_FIELDS and its shorter
    step: the end-of-card flags, JCZ and LMDOT as at the step's start (YRECControl keeps them), LPUNCH and LNEWFIT
    as label 15 sets them, and main.f's line in the .short file (format 16)."""
    from pyrec._translated.io import constants_mod, sound_mod
    from pyrec._translated.network import deuter_mod
    st = model.state
    sound_mod.lsound, nml.lpulse, deuter_mod.jcz, nml.lmdot = model.yrec_retry_saved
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
    # its model count, its end age, and its central D, X, and Y (YREC's fix of wrtmod.f bug 2; as main.step()).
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

    """

    def __init__(self) -> None:
        self.storage = bridge.PyrecStorage(None)
        self.model = Model(RUN_CONFIG if RUN_CONFIG is not None else Config(), None, Physics.yrec(), Numerics.yrec(),
                           storage=self.storage)
        self.model.controls = [YRECControl(self)]
        self.model.stops = yrec_stops()
        self.model.outputs = [yrec_output]
        self.model.retry_fields = RETRY_FIELDS
        self.model.retry_hooks = [yrec_retry]
        self.steps = 0
        self.copy_at = {int(x) for x in os.environ.get("PYREC_COPY_AT", "").split(",") if x.strip()}
        self._pending = None

    def run_job(self, ps) -> None:
        """YREC's run (main.f outside the model loop, lines 357-1296) on main.MainLocals ps: the setup, then for each
        kind card its start (the translated main_start_kind), its model loop (run_kind), its end (main_end_kind) and
        the calibrations' check; the calibrations' summary and STOP (SystemExit) last."""
        from pyrec._translated.control import main as m
        from pyrec.calibration import Calibration
        m.main_setup(ps)
        calibration = Calibration()
        calibration.start(ps)
        for nk in range(1, nml.numrun + 1):
            m.main_start_kind(ps, nk)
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
            if self._pending is not None and self.steps == self._pending['steps']:
                self._compare(model, outcome)
            if outcome != 'next':
                break
            modeln += 1
        if self._pending is not None:
            self._compare(model, outcome)
        self.model = model
        bridge.back(model.state, ps)
        return outcome

    def _step(self, model: Model) -> str:
        try:
            out = model.model()
        except StepFailed:
            self._failed(model)
            raise
        if out is Outcome.END:
            return model.stopped_by.outcome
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
        b = a.copy()
        steps, out, m2 = self.steps, outcome, modeln
        while out == 'next' and m2 < nml.nmodls[nk]:
            m2 += 1
            a.state.pass_number = m2
            out = self._step(a)
            steps += 1
        self._pending = dict(at=self.steps, steps=steps, outcome=out, outputs=_outputs_snapshot(),
                             state=a.state.copy())
        _outputs_restore(snap)
        self.storage.bind(b)
        return b

    def _compare(self, b: Model, outcome: str) -> None:
        p, self._pending = self._pending, None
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
