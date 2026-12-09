"""The step test: the translated main.step() advances one model from the Fortran's recorded state, and the state it
leaves is compared with the Fortran's after the same model.

The recording (scripts/record_calls.py build --main-state; build/record/step7, a cache out of git) holds, at models 30,
150, and 285 of YREC's solar sample case, main.f's locals and every variable of the modules main.f and its callees USE,
at the top of the model loop's pass that computes the model and at its end (label 100). For each model: every module
variable is set from the dump (the recorded run's folder in strings replaced by the sandbox's), a main.MainLocals is
filled from main.f's locals, step() runs once in record_calls.py's sandbox (the output units opened to files there, the
screen captured), and every MainLocals field and every module variable is compared with what the Fortran left
(record_calls.diff: NaN-safe; RTOL below), and the step's screen lines are looked for, as one block, in the recorded
run's screen output.

What a dump cannot hold: the routines' SAVE'd locals (eqsaha's starting guess, coefft's EG, engeb's rates, crrect's and
hpoint's saved values, ...). The translated routines' start from their values at import, or from the previous model
tested in the same process, while the Fortran's carry the run's history; a difference that the recordings of single
routines do not show may come from them.

    PYREC_QUICK=1 python -m pytest tests/test_step.py   # from a working folder under build/; skips without dumps
    python tests/test_step.py [30 150 285]              # a report of the largest differences

The recording, from build/test-cwd-step7/ (docs/checks/replays.md, The step test):
    python ../../pyrec/scripts/record_calls.py --set step7 build ctol_mod --main-state --models 30,150,285
    python ../../pyrec/scripts/record_calls.py --set step7 run --no-compress
"""

import dataclasses
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
GROUP = os.path.join(BUILD, "record", "step7")
DUMPS = os.path.join(GROUP, "dumps")
WORK = os.path.join(BUILD, "test-cwd-step7")
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
from conftest import quick_subset  # noqa: E402
from pyrec.support import layout  # noqa: E402

rc.REC = GROUP                                        # the sandbox: build/record/step7/replay

MODELS = (30, 150, 285)
RTOL = 0.0      # the aim: the Fortran's state to the last bit

# Elements set from a SAVE'd local the dump cannot hold, compared apart and reported, not failed: {module variable:
# (how many leading elements, their name)}. ATMOR(1) is envint's first DELTR, (TAUN - TAUP)/(...) with TAUP, OP,
# and DP left by envint's previous call (suspected bug 3 on envint's page; envint.py: taup, op, dp); every other
# element, and everything else, must agree (first found by this test).
KNOWN = {"atmstruct_mod.atmor": (1, "(1)")}


def dump_of(model: int) -> str:
    return os.path.join(DUMPS, f"main_m{model:05d}_0000001.npz")


def have_dumps() -> bool:
    return all(os.path.isfile(dump_of(n)) for n in MODELS)


def load(path: str) -> dict:
    with np.load(path) as d:
        return dict(d)


def set_modules(d: dict, run_dir: str) -> None:
    """Every module variable of dump d into the translated modules (record_calls.set_pyrec), the recorded run's folder
    in strings replaced by run_dir (so that nothing is written into the recorded run)."""
    rec = rc.recorded_run()
    fixed = {}
    for k, v in d.items():
        if k.startswith("in__") and "." in k and np.asarray(v).dtype.kind in "SU" and np.ndim(v) == 0:
            fixed[k] = np.array(rc._str(v).replace(rec, run_dir))
        else:
            fixed[k] = v
    rc.set_pyrec(fixed)


def state_from(d: dict):
    """A main.MainLocals filled from dump d's main.f locals (arrays copied into its own, with Fortran's shapes
    padded)."""
    from pyrec._translated.control import main as pm
    s = pm.MainLocals()
    missing = []
    for f in dataclasses.fields(s):
        key = f"in__{f.name}"
        if key not in d:
            missing.append(f.name); continue
        v = d[key]
        cur = getattr(s, f.name)
        if isinstance(cur, np.ndarray):
            cur[...] = rc.pad(v)
        elif isinstance(cur, bool):
            setattr(s, f.name, bool(v))
        elif isinstance(cur, int):
            setattr(s, f.name, int(v))
        elif isinstance(cur, float):
            setattr(s, f.name, float(v))
        else:
            setattr(s, f.name, rc._str(v))
    if missing:
        raise KeyError(f"MainLocals fields not in the dump: {missing}")
    return s


def expected(d: dict, key: str):
    return d[f"out__{key}"] if f"out__{key}" in d else d[f"in__{key}"]


def run_step(model: int, perturb=None):
    """step() once from the state before `model`: (outcome, {name: (abs, rel)} for every compared value, the
    screen text, the number of screen lines not found in the recorded run's screen). perturb(d), if given, changes
    the dump's inputs first (the control: the comparison must then fail)."""
    from pyrec._translated.control import main as pm
    d = load(dump_of(model))
    if perturb is not None:
        perturb(d)
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)
    inputs, infiles = rc.input_files(d, None)
    units = [int(v) for k, v in d.items() if k.startswith("in__iounits_mod.") and int(v) not in inputs]
    sb = rc.Sandbox("pyrc", units)
    sb.inputs.update(infiles)
    set_modules(d, sb.dir)
    s = state_from(d)
    sb.__enter__()
    try:
        outcome = pm.step(s)
    finally:
        sb.__exit__(None, None, None)
    paths = (sb.dir, rc.recorded_run())
    res = {}
    for f in dataclasses.fields(s):
        got = getattr(s, f.name)
        got = rc.unpad(got) if isinstance(got, np.ndarray) else got
        res[f.name] = rc.diff(rc.norm(got, paths), rc.norm(expected(d, f.name), paths))
    for k in d:
        if not k.startswith("in__") or "." not in k: continue
        name = k[4:]
        mod, var = name.split(".")
        got = rc.unpad(getattr(layout.module(mod), var))
        exp = expected(d, name)
        if name in KNOWN:                                 # the elements a hidden SAVE'd local sets, apart
            cut = KNOWN[name][0]
            res[f"{name}{KNOWN[name][1]} (known)"] = rc.diff(got[:cut], exp[:cut])
            got, exp = got[cut:], exp[cut:]
        res[name] = rc.diff(rc.norm(got, paths), rc.norm(exp, paths))
    screen = sb.texts.get("stdout", "")
    recorded = open(os.path.join(rc.recorded_run(), "stdout.txt"), errors="replace").read()
    recorded = recorded.replace(rc.recorded_run(), "{RUN}")
    lines = [x.rstrip() for x in screen.split("\n") if x.strip()]
    block = "\n".join(lines)
    unmatched = 0 if block in "\n".join(x.rstrip() for x in recorded.split("\n")) else len(lines)
    return outcome, res, screen, unmatched


def _differ(res: dict, known: bool = False) -> dict:
    """The values that differ beyond RTOL: those of KNOWN's elements (known=True), or all others."""
    return {k: v for k, v in res.items() if k.endswith("(known)") == known
            and (v[1] > RTOL if np.isfinite(v[1]) else True)}


def report(models=MODELS) -> None:
    for n in models:
        outcome, res, screen, unmatched = run_step(n)
        bad, known = _differ(res), _differ(res, known=True)
        nscreen = len([x for x in screen.split("\n") if x.strip()])
        print(f"model {n}: outcome {outcome}; {len(res)} values compared, {len(bad)} differ (and {len(known)} "
              f"known); {nscreen} screen lines, {unmatched} not in the recorded run")
        for k, v in sorted({**bad, **known}.items(),
                           key=lambda kv: -kv[1][1] if np.isfinite(kv[1][1]) else -np.inf)[:25]:
            print(f"   {k}: abs {v[0]:.3g}, rel {v[1]:.3g}")


try:
    import pytest
except ImportError:  # the script still runs
    pytest = None

if pytest is not None:
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/step7/dumps (record_calls.py)")

    @skip
    @pytest.mark.parametrize("model", quick_subset(MODELS))
    def test_step(model):
        outcome, res, screen, unmatched = run_step(model)
        bad = _differ(res)
        assert outcome == 0, f"step() ended with {outcome}, the Fortran went on to the next model"
        assert not bad, f"model {model}: {len(bad)} values differ: " + "; ".join(
            f"{k} {v}" for k, v in sorted(bad.items())[:20])
        assert unmatched == 0, f"model {model}: the step's screen lines are not in the recorded run:\n{screen}"

    @skip
    def test_control():
        """The control: the time step's last bit changed in the state before model 150, the step's state differs."""
        def nudge(d):
            d["in__delts"] = np.nextafter(d["in__delts"], np.inf)
        outcome, res, screen, unmatched = run_step(150, perturb=nudge)
        assert _differ(res), "a changed time step left the whole state equal: the comparison sees nothing"

    @skip
    def test_fields_recorded():
        """Every MainLocals field is one of main.f's recorded locals."""
        from pyrec._translated.control import main as pm
        d = load(dump_of(MODELS[0]))
        assert [f.name for f in dataclasses.fields(pm.MainLocals) if f"in__{f.name}" not in d] == []


if __name__ == "__main__":
    args = [int(x) for x in sys.argv[1:] if re.fullmatch(r"\d+", x)]
    if not have_dumps():
        sys.exit(f"no recordings in {DUMPS}: see this file's docstring")
    print(f"dumps: {len(glob.glob(os.path.join(DUMPS, 'main_m*.npz')))} in {DUMPS}")
    report(args or MODELS)
