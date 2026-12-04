"""YREC's run on the object-oriented version: pyrec's main() hands each kind card's model loop to a Model.

`YRECDriver.run_job` runs YREC's job (main.f outside DO 100) from pyrec's blocks of main.f (main_setup,
main_start_kind, main_end_kind) with the calibrations (pyrec_oop.calibration.Calibration); for each kind card,
`YRECDriver.run_kind` runs the model loop (DO 100) with one Model, whose step (model.STAGES) calls the
installed families on a State. The State lives in pyrec's own arrays (bridge.PyrecStorage), since YREC's default
families wrap pyrec's routines; the Model installs its families into pyrec's hook at its creation.

What main.f's step does besides the families is YREC's run control and output, given to the Model as a control and
an output: `YRECControl` (main.f 609-677: the pulsation and sound-speed output switches, AGEOUT, PDIST; then
LPUNCH and LNEWFIT at label 15), `yrec_output` (WRTOUT, main.f 1078-1082). A failed structure (StepFailed: YREC
does not retry) goes to STARIN with LARGE set, as main.f's GOTO 15 does, which stops the run.

The copy test (the design pages: what lives where): with PYREC_COPY_AT set (step numbers over the run, comma separated),
after each such step the model is copied; the original runs on to the end of the kind card's loop, its output files,
screen text, and State are kept, then the output files are put back as they were at the copy, the copy is bound to
pyrec's storage (its values copied in place), and the run goes on with the copy. When the copy reaches the
original's last step, its outputs and State are compared with the original's (`copytest.txt` in the run's output
folder); the run's own files are then the copy's, compared with the reference run as any run's.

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

from pyrec_oop.io import iounits_mod as io
from pyrec_oop.io import nmlpar_mod as nml
from pyrec_oop.control import runloop_mod as rl_
from pyrec_oop import bridge
from pyrec_oop.config import Config
from pyrec_oop.model import Model, Outcome, StepFailed, yrec_stops
from pyrec_oop.numerics import Numerics
from pyrec_oop.physics import Physics

# The configuration of the run under way (pyrec_oop.runner sets it around pyrec's main), given to the driver's Model
# at its creation, so that the schema's own settings (run.retry_failed_step) reach the running Model; None: the
# defaults (a run from the namelists).
RUN_CONFIG: Config | None = None

# YREC's name (main.f's locals) -> the State field.
_F = {yrec: name for name, yrec in bridge.MAIN_FIELDS}


def _g(st, yrec: str):
    return getattr(st, _F[yrec])


def _s(st, yrec: str, value) -> None:
    setattr(st, _F[yrec], value)


# The pyrec routines the default controls and output wrap, for the generated tree (Nov 18, 2026).
WRAPS = {"YRECControl": (), "yrec_output": ("wrtout.f:wrtout",),
         "run_job": ("main.f:main", "starin.f:starin", "wrthead.f:wrthead", "putstore.f:putstore")}


class YRECControl:
    """main.f's controls at the top of a step (Fortran lines 609-677), then label 15's LPUNCH and LNEWFIT (lines
    698, 720): pyrec's step() lines, on the State. fpatm, fpenv, fpmod (PDIST's file names) come from main.State
    (the framework leaves them to Config)."""

    def __init__(self, driver: YRECDriver) -> None:
        self.driver = driver

    def __call__(self, model: Model) -> None:
        from pyrec_oop.io import acdpth_mod, sound_mod
        from pyrec_oop.io.pdist import pdist
        st = model.state
        nk, modeln = st.kind_card, st.pass_number
        # Fortran lines 609-612.
        if nml.lrwsh:
            io.rewind(io.ishort)
        # Pulsation output on the last model of the run (Fortran lines 614-616).
        if modeln == nml.nmodls[nk] and nk == nml.numrun:
            nml.lpulse = st.pulse_output
        # Pulsation output at chosen ages (AGEOUT), for the steps before and after each (Fortran lines 625-655).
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
        # At the final age, pulsation output and sound speed (Fortran lines 662-667).
        if (rl_.lendag[nk] and nml.endage[nk] > 0.0
                and abs(nml.endage[nk] - st.age * 1.0e9 - st.step_years) <= 1.0):
            nml.lpulse = st.pulse_output
            sound_mod.lsound = True
        # Fortran lines 673-677.
        if nml.lpout:
            ps = self.driver.storage.ps
            st.pulse_last_l, st.pulse_last_t, st.pulse_last_age, st.pulse_length = pdist(
                st.pulse_last_l, st.pulse_last_t, st.pulse_last_age, st.pulse_length, st.log_luminosity,
                st.log_teff, modeln, nk, ps.fpatm, ps.fpenv, ps.fpmod, st.age)
        # Label 15 (after STARIN, which runs only after a failure: YRECDriver._failed): LPUNCH; LNEWFIT reset before
        # mass loss (Fortran lines 698, 720).
        st.computed = True
        st.new_fitting_point = False


def yrec_output(model: Model) -> None:
    """WRTOUT (main.f 1078-1082): the step's lines in the output files; sets gl and LPUNCH."""
    from pyrec_oop.io.wrtout import wrtout
    st = model.state
    g = lambda y: _g(st, y)   # noqa: E731
    gl, lpunch = wrtout(
        g('hcomp'), g('hd'), g('hl'), g('hp'), g('hr'), g('hs'), g('hs1'), g('ht'), g('lc'), g('m'), g('model'),
        g('dage'), g('ddage'), g('smass'), g('teffl'), g('bl'), g('gl'), g('lshell'), g('jxbeg'), g('jxmid'),
        g('jxend'), g('jcore'), g('jenv'), g('tlumx'), g('trit'), g('tril'), g('ps'), g('ts'), g('rs'), g('cfenv'),
        g('ftri'), g('hstot'), g('omega'), g('lpunch'), g('fp'), g('ft'), g('eta2'), g('r0'), g('hjm'), g('hi'),
        g('sjtot'), g('skerot'), g('hs2'), g('cmixl'), g('xmsol'), g('compmix'))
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
        self.steps = 0
        self.copy_at = {int(x) for x in os.environ.get("PYREC_COPY_AT", "").split(",") if x.strip()}
        self._pending = None

    def run_job(self, ps) -> None:
        """YREC's run (main.f outside the model loop, lines 349-1235) on main.State ps: the setup, then for each kind
        card its start (pyrec's main_start_kind), its model loop (run_kind), its end (main_end_kind) and the
        calibrations' check; the calibrations' summary and STOP (SystemExit) last."""
        from pyrec_oop.control import main as m
        from pyrec_oop.calibration import Calibration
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
        """The model loop of kind card nk on main.State ps: 'next' (the loop ran out), 'end_kind', or 'rescale'."""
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
        from pyrec_oop.io.starin import starin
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
