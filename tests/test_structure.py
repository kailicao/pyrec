"""Tests of the structure (group 3) on arrays recorded from YREC's solar sample case.

Each recorded call (scripts/record_calls.py --set g3; build/record/g3, a cache out of git) is replayed through the
Fortran file isolated by f2py (scripts/build_f2py.sh) and through pyrec's routine, with the module variables set
from the dump: on its Numba path (accel.USE_NUMBA: the routine's own kernel, or its callees') where one runs
(NUMBA_SIDE), else in plain Python (Numba first: back to plain Python only where the results
do not match; --plain adds the plain path, and the comparison of the two to the last bit). Every output is compared
with what the Fortran gave in the run (the scalar arguments it sets, the arrays it changes, every module variable
recorded), NaN-safe (record_calls.diff), and pyrec with the f2py replay, output by output. Routines that write
(crrect, convec, oversh, hpoint, splintd2, and those whose callees write) are replayed in record_calls.py's sandbox,
their texts compared Fortran against pyrec.

State a dump cannot hold: eqsaha (through eqstat, called by coefft, physic, and hsubp) keeps its last solution as the
next call's starting guess, and coefft keeps EG, engeb its rates and scalars, crrect, ovrot, and hpoint their own
SAVE'd locals. So each side replays the calls of a routine in the recorded order, as one sequence (the f2py extension
from its DATA values, pyrec from its values at import, reset before its side): where the hidden state matters, the
f2py side may differ from the recording, and pyrec must then agree with the f2py side, which ran the same sequence.

The large tables a dump leaves out (~LEAN) are set from the first recorded call of the same routine in the same
model, which holds them (fill()).

meval is tested inside osplin, which calls it once per call, with slopes, search, cases, choose, and spline: f2py
could not build it when the group was recorded (its local named END), fixed since (tests/results.md, Nov 15, 2026:
the structure (group 3); the cleanups, the harness, and the test tiers).

    python -m pytest tests/test_structure.py           # skips if build/record/g3/dumps is absent
    python tests/test_structure.py [names] [--max N] [--plain] [--bench]
    PYREC_STRUCTURE_SET=solar-coefft python tests/test_structure.py coefft --check     # the solar model's calls

coefft's calls from the solar model Test_solarGS98_base (set solar-coefft: two calls at each of models 23, 30, 100,
300, 700, and 1200, with the pulsation output, LPULSE, whose seven per-point values the kernel stores) are replayed
by test_coefft_pulsation in a process of its own, since the f2py extension's SAVE'd state (eqsaha's starting guess)
cannot be reset after the ZAMS calls. The recording: scripts/record_calls.py's docstring (PYREC_CASE).

The recording (tests/results.md, Nov 15, 2026: the structure (group 3)), from build/test-cwd-g3/:
    L='~xz,t6list,esk,esk2,epl,captalex06,cappa2,cappa,tablex,tabley,tablez,tablenv'
    python ../../pyrec/scripts/record_calls.py --set g3 build "coefft+*@2$L" "crrect+*@4$L" 'engeb@30,67' \\
        'reduce@20,97' 'hsolve@2' "hsubp+*@5$L" "oversh+*@3$L" "convec+*@3$L" "physic+*@2$L" 'viscos@2' \\
        "ovrot+*@2$L" "hpoint+*@1$L" 'osplin@3,13' 'slopes@3,13' 'search@3,13' 'cases@20,1117' 'choose@20,1117' \\
        'spline@20,1117' 'splintd2@20,83' 'splinc@3' ctol_mod debhu_mod dpmix_mod dwmax_mod entrop_mod oldmod_mod \\
        oldphy_mod oldrot2_mod oldrot_mod pulse1_mod rotder_mod roten_mod scrtch_mod temp_mod \\
        --models 0,23,30,60,100,150,200,240,270,289
    python ../../pyrec/scripts/record_calls.py --set g3 run
"""

import glob
import importlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
# The recordings replayed: the ZAMS case's (g3, every routine below), or, with PYREC_STRUCTURE_SET=solar-coefft,
# coefft's calls from the solar model Test_solarGS98_base with the pulsation output (LPULSE), which
# test_coefft_pulsation replays in a process of its own.
SETS = {"g3": "sample_cases/lowerMS/SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS",
        "solar-coefft": "testsuite/Test_solarGS98_base"}
SET = os.environ.get("PYREC_STRUCTURE_SET", "g3")
GROUP = os.path.join(BUILD, "record", SET)
DUMPS = os.path.join(GROUP, "dumps")
WORK = os.path.join(BUILD, f"test-cwd-{SET}")         # the working folder (Fortran's fort.N files land here)
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
from conftest import quick_subset  # noqa: E402
from pyrec_oop import accel  # noqa: E402
from pyrec_oop import layout  # noqa: E402

rc.REC = GROUP                                        # replay()'s sandbox: build/record/<set>/replay
rc.CASE = SETS[SET]                                   # the case whose namelists the sandbox links

# The routines in the order tested (callees first), whether each is replayed in the sandbox (it, or a callee,
# writes), and the routines whose Numba path runs (their own kernel, or their callees').
ORDER = ["spline", "cases", "choose", "search", "slopes", "splinc", "splintd2", "osplin", "reduce", "hsolve",
         "engeb", "viscos", "physic", "coefft", "hsubp", "convec", "oversh", "ovrot", "crrect", "hpoint"]
IO = {"splintd2", "convec", "oversh", "ovrot", "crrect", "hpoint", "coefft", "hsubp", "physic"}
KERNELS = {"spline", "cases", "choose", "search", "slopes", "splinc", "splintd2", "osplin", "reduce", "hsolve",
           "engeb", "coefft"}                                      # their own kernels (crrect: its two loops)
NUMBA_SIDE = KERNELS | {"crrect", "hsubp", "physic", "hpoint"}  # these run their callees' kernels
# What pyrec's function returns, in order, where record_calls.map_returns cannot match it to the scalar arguments
# ('result': a FUNCTION's value; the other names are the scalar arguments it sets).
RETURNS = {
    "cases": ["e1", "e2", "v1", "v2", "w1", "w2", "z1", "z2", "y1", "y2"],
    "choose": ["ncase"],
    "search": ["lcn", "fnd"],
    "splintd2": ["y", "klo", "khi"],
    "coefft": ["latmo", "lderiv", "lmix", "locond", "ksaha"],
    "crrect": ["lfini", "large", "lnew", "lreset", "lsbc", "ftri", "istore", "bl", "teffl", "latmo", "lderiv", "lmix",
               "locond", "itdone"],
    "engeb": ["epp1", "epp2", "epp3", "ecn", "e3al", "pep", "pet", "sum1", "be7massfraction", "ealpca", "enu"],
    "hsubp": ["pscahe"],
    "convec": ["jcore", "jenv", "nrzone", "nzone", "nzone0"],
    "ovrot": ["nrzone", "nzone"],
    "hpoint": ["m", "lreset", "jcore", "jenv", "sjtot", "skerot"],
}
LEAN = ("aeos06_mod.xz", "aeos06_mod.t6list", "aeos06_mod.esk", "aeos06_mod.esk2", "eeeos06_mod.epl",
        "alot06all_mod.captalex06", "llot95a_mod.cappa2", "llot95_mod.cappa", "scveos_mod.tablex",
        "scveos_mod.tabley", "scveos_mod.tablez", "scveos_mod.tablenv")


def have_dumps():
    return bool(glob.glob(os.path.join(DUMPS, "coefft_m*.npz")))


def dumps_of(name):
    return sorted(glob.glob(os.path.join(DUMPS, f"{name}_m*.npz")))


# The routines whose calls depend on earlier calls (SAVE'd state, eqsaha's guess): in the quick tier (PYREC_QUICK=1,
# conftest.quick_subset) a prefix of the recorded sequence; the others a spread.
SEQUENCE = {"engeb", "physic", "coefft", "hsubp", "convec", "oversh", "ovrot", "crrect", "hpoint"}


def subset(name, files):
    """The calls replayed: all, or in the quick tier about 50 (conftest.quick_subset)."""
    return quick_subset(files, prefix=name in SEQUENCE)


def load(path):
    with np.load(path) as d:
        return dict(d)


def expected(d):
    """{name: value} the Fortran left: every recorded variable's output, or its input where it did not change."""
    exp = {k[4:]: v for k, v in d.items() if k.startswith("in__")}
    exp.update({k[5:]: v for k, v in d.items() if k.startswith("out__")})
    exp.pop("alt", None)
    return {k: rc.norm(v, (rc.recorded_run(),)) for k, v in exp.items()}


_lean = {}


def fill(d, name):
    """Dump d with the LEAN tables it leaves out (of the modules it holds) set from the last dump of the same routine
    that held them, the first recorded call of the same model (dumps read in their recorded order)."""
    cache = _lean.setdefault(name, {})
    cache.update({k: d[f"in__{k}"] for k in LEAN if f"in__{k}" in d})
    mods = {k[4:].split(".")[0] for k in d if k.startswith("in__") and "." in k}
    for k, v in cache.items():
        if f"in__{k}" not in d and k.split(".")[0] in mods:
            d[f"in__{k}"] = v
    return d


CONDALL = os.path.join(os.environ.get("YREC", os.path.join(PROJ, "yrec")), "input", "opacity", "conductive",
                       "potekhin", "condall06.d")
_unit = None


def unit_condopacp():
    global _unit
    if _unit is None:
        with np.load(dumps_of("coefft")[0]) as d:
            _unit = int(d["in__iounits_mod.icondopacp"])
    return _unit


def workdir():
    """The working folder, with fort.<IcondOpacP> linked to Potekhin's table, which condopacp reads at its first call
    (as tests/test_opacity.py does)."""
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)
    link = os.path.join(WORK, f"fort.{unit_condopacp()}")
    if not os.path.islink(link):
        if os.path.exists(link): os.remove(link)
        os.symlink(CONDALL, link)


class Sandbox(rc.Sandbox):
    """record_calls.py's sandbox, with condopacp's table at hand: the unit IcondOpacP is left closed and fort.<unit>
    in the folder linked to the table (gfortran and pyrec's iounits_mod read an unopened unit N from fort.N), as in
    tests/test_envelope.py."""

    def __init__(self, side, units, ext=None):
        super().__init__(side, [u for u in units if u != unit_condopacp()], ext=ext)

    def __enter__(self):
        r = super().__enter__()
        os.symlink(CONDALL, os.path.join(self.dir, f"fort.{unit_condopacp()}"))
        return r


rc.Sandbox = Sandbox

# --- The two sides ---------------------------------------------------------------------------------------------------

_ext, _routines = {}, {}


def ext_of(stem):
    if stem not in _ext:
        workdir()
        w = os.path.join(BUILD, "f2py", stem)
        sys.path.insert(0, w)
        _ext[stem] = importlib.import_module(f"{stem}_f2py")
        sys.path.pop(0)
        _routines[stem] = rc.parse_pyf(os.path.join(w, "orig.pyf"))[0]
    return _ext[stem]


def run(side, name, d):
    """One recorded call through 'f2py', 'plain', or 'numba': (got, texts)."""
    ext = ext_of(name)
    workdir()
    if side == "f2py":
        return rc.replay("f2py", name, name, d, ext=ext, routines=_routines[name], io=name in IO)
    accel.USE_NUMBA = side == "numba"
    keep = rc.map_returns
    if name in RETURNS:
        rc.map_returns = lambda r, args, vals, d: dict(zip(RETURNS[name], r)) if len(r) == len(RETURNS[name]) else None
    try:
        return rc.replay("pyrc", name, name, d, routines=_routines[name], io=name in IO)
    finally:
        accel.USE_NUMBA = accel.HAVE_NUMBA
        rc.map_returns = keep


# pyrec's files whose SAVE'd locals (module-level names) a dump cannot hold.
SAVED = ["eqsaha", "coefft", "engeb", "reduce", "crrect", "physic", "viscos", "ovrot", "hpoint", "hsubp", "osplin",
         "splinc"]
_initial = None


def reset_state():
    """pyrec's SAVE'd state a dump cannot hold, back to its values at import, before each side's sequence."""
    global _initial
    mods = [layout.module(m) for m in SAVED]
    if _initial is None:
        _initial = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(m).items()
                     if not k.startswith("__") and isinstance(v, (int, float, bool, np.ndarray))} for m in mods]
    for m, init in zip(mods, _initial):
        for k, v in init.items():
            if isinstance(v, np.ndarray): getattr(m, k)[...] = v
            else: setattr(m, k, v)


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str): return a == b
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return False
    if a.dtype.kind in "SUO" or b.dtype.kind in "SUO": return bool(np.all(a == b))
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f" and b.dtype.kind == "f"))


def compare(got, exp):
    """{name: (abs, rel)} for every output in both; a reported problem (a '(...)' key) as (inf, text)."""
    res = {}
    for k, g in got.items():
        if k.startswith("("):
            res[k] = (float("inf"), g)
            continue
        if k not in exp or k == "alt": continue
        e = exp[k]
        if isinstance(g, (bool, np.bool_)) or np.asarray(e).dtype == bool or np.asarray(g).dtype == bool:
            g, e = np.asarray(g).astype(int), np.asarray(e).astype(int)
        res[k] = rc.diff(g, e)
    return res


def _key(v):
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])


# The f2py side's results per routine, kept for the rest of the process: an extension's SAVE'd state (eqsaha's
# starting guess) cannot be reset, so a routine's sequence is replayed through the Fortran once, from its DATA values.
_f2py_runs = {}


def replay(name, limit=None, sides=None):
    """Every recorded call of `name`, each side as one sequence in the recorded order. Returns {side: {output: worst
    (abs, rel) against the recording}}, {output: worst (abs, rel) of pyrec against f2py}, the number of calls, the
    problems (texts that differ; Numba against plain when both run), and whether plain and Numba agreed to the last
    bit (True when only one runs)."""
    files = subset(name, dumps_of(name))
    if limit: files = files[:limit]
    if sides is None: sides = ("f2py", "numba") if name in NUMBA_SIDE else ("f2py", "plain")
    if not accel.HAVE_NUMBA: sides = tuple("plain" if s == "numba" else s for s in sides)
    worst = {s: {} for s in sides}
    keep = {s: [] for s in sides}
    texts = {s: [] for s in sides}
    problems = []
    for s in sides:
        if s == "f2py" and name in _f2py_runs and len(_f2py_runs[name][0]) >= len(files):
            # The Fortran's sequence, already replayed in this process (its extension's SAVE'd state cannot be
            # reset): the same calls' results, a prefix of the earlier run.
            keep[s], texts[s], per = (v[:len(files)] for v in _f2py_runs[name])
            for w in per:
                for k, v in w.items():
                    worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
            continue
        if s != "f2py": reset_state()
        _lean.pop(name, None)
        per = []
        for f in files:
            d = load(f)
            exp = expected(d)
            d = fill(d, name)
            try:
                got, txt = run(s, name, d)
            except SystemExit as e:
                problems.append(f"{os.path.basename(f)} {s}: SystemExit {e}")
                keep[s].append({}); texts[s].append({}); per.append({}); continue
            per.append(compare(got, exp))
            for k, v in per[-1].items():
                worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
            changed = {k[5:] for k in d if k.startswith("out__") and k != "out__alt"} | \
                      {k[4:] for k in d if k.startswith("in__") and "." not in k} | \
                      {k for k in got if k == "result"}
            keep[s].append({k: got[k] for k in changed if k in got})
            texts[s].append(txt)
        if s == "f2py" and name not in _f2py_runs:
            _f2py_runs[name] = (keep[s], texts[s], per)
    cross = {}
    py = "numba" if "numba" in keep else "plain"
    if "f2py" in keep and py in keep:
        for i, (a, b) in enumerate(zip(keep["f2py"], keep[py])):
            for k in set(a) & set(b):
                if isinstance(a[k], str) or np.asarray(a[k]).dtype.kind in "SUO":
                    v = (0.0, 0.0) if _same(a[k], b[k]) else (float("inf"), "strings differ")
                else:
                    x, y = np.asarray(b[k]), np.asarray(a[k])
                    if x.dtype == bool or y.dtype == bool: x, y = x.astype(int), y.astype(int)
                    v = rc.diff(x, y)
                cross[k] = max(cross.get(k, (0.0, 0.0)), v, key=_key)
            for k in set(texts["f2py"][i]) | set(texts[py][i]):
                n, first = rc.text_diff(texts["f2py"][i].get(k, "(no file)"), texts[py][i].get(k, "(no file)"))
                if n: problems.append(f"{os.path.basename(files[i])} text {k}: {n} lines differ; {first}")
    ident = True
    if "plain" in keep and "numba" in keep:
        for i, (a, b) in enumerate(zip(keep["plain"], keep["numba"])):
            for k in a:
                if not _same(a[k], b.get(k)):
                    ident = False
                    problems.append(f"{os.path.basename(files[i])}: Numba and plain differ in {k}")
    return worst, cross, len(files), problems, ident


# --- The tests -------------------------------------------------------------------------------------------------------

SIDES = None                                          # replay()'s default; ("f2py", "plain", "numba") with --plain


def check(name):
    """The assertions of one routine's test: pyrec agrees with the recording, or, where the f2py side differs from it
    (hidden state), with the f2py side exactly; pyrec agrees with f2py output by output; Numba agrees with plain
    Python to the last bit when both run."""
    worst, cross, n, problems, ident = replay(name, sides=SIDES)
    assert n > 0
    fbad = {k for k, v in worst.get("f2py", {}).items() if v[0] != 0}
    for side in ("plain", "numba"):
        if side not in worst: continue
        pbad = {k: v for k, v in worst[side].items() if v[0] != 0 and (k not in fbad or cross.get(k, (1,))[0] != 0)}
        assert not pbad, (side, pbad)
    assert not {k: v for k, v in cross.items() if v[0] != 0}, ("pyrec against f2py", cross)
    assert not problems, problems[:5]
    assert ident


try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/g3/dumps (record_calls.py)")

    @skip
    @pytest.mark.parametrize("name", ORDER)
    def test_against_fortran(name):
        check(name)

    @skip
    @pytest.mark.parametrize("name,var", [("engeb", "in__tl"), ("reduce", "in__qp"), ("osplin", "in__xval")])
    def test_control(name, var):
        """The control: the kernels' outputs change when an input changes by one part in 1e12."""
        if not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        d = load(dumps_of(name)[1])
        ext_of(name)
        exp = expected(d)
        d[var] = d[var] * (1 + 1e-12)
        got, _ = run("numba", name, d)
        assert max(v[0] for v in compare(got, exp).values()) > 0

    have_solar = bool(glob.glob(os.path.join(BUILD, "record", "solar-coefft", "dumps", "coefft_m*.npz")))

    @pytest.mark.skipif(not have_solar, reason="no recordings in build/record/solar-coefft/dumps (record_calls.py)")
    @pytest.mark.parametrize("stop", ["", "2,1", "2,300", "4,300"])
    def test_coefft_pulsation(stop):
        """coefft on the solar model's calls with the pulsation output (LPULSE), on its Numba path, against the
        f2py-isolated Fortran and the recording, as test_against_fortran; with `stop` (stage, point), the kernel
        stopped there and resumed, as test_coefft_resume. Run in a fresh process (the f2py extension's SAVE'd state)."""
        import subprocess
        args = [sys.executable, os.path.abspath(__file__), "coefft", "--check"] + (["--stop", stop] if stop else [])
        env = dict(os.environ, PYREC_STRUCTURE_SET="solar-coefft")
        r = subprocess.run(args, env=env, capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout[-2000:] + r.stderr[-2000:]

    @skip
    @pytest.mark.parametrize("stage", [1, 2, 3, 4])
    @pytest.mark.parametrize("point", [1, 2, 300])
    def test_coefft_resume(stage, point):
        """coefft's kernel stopped at a point, as its callees' kernels would stop it (stage 1 before the point, 2
        after the EOS, 3 after the EOS with the opacity left, 4 after the opacity with tpgrad left): the plain code
        does the rest of the point and the kernel resumes; the results agree with the Fortran as without the stop."""
        check_resume(stage, point)
except ImportError:  # run as a script without pytest
    pass


def check_resume(stage, point, limit=6):
    from pyrec_oop.solver import coefft
    if not accel.HAVE_NUMBA:
        return
    coefft.test_stop = (point, stage)
    try:
        worst, cross, n, problems, ident = replay("coefft", limit=limit, sides=("f2py", "numba"))
    finally:
        coefft.test_stop = (-1, 0)
    assert n > 0
    assert not {k: v for k, v in cross.items() if v[0] != 0}, ("pyrec against f2py", stage, point, cross)
    assert not problems, problems[:5]


# --- Benchmarks --------------------------------------------------------------------------------------------------


def bench_one(name, nplain=2, limit=None):
    """Per-call times from Python of the f2py extension (the Fortran, with f2py's own overhead), Numba, and plain
    Python (on the first nplain calls only), each recorded call run from its own recorded state (set before the
    call, not timed; the LEAN tables only where the dump holds them), in order, with the screen and the units sent
    to /dev/null. Each side is run once over the calls before it is timed (Numba's compilation, or its loading
    from the cache). Returns (calls, {side: seconds a call})."""
    files = subset(name, dumps_of(name))
    if limit: files = files[:limit]
    ext = ext_of(name)
    workdir()
    fun = getattr(layout.module(name), name)
    f = getattr(ext, name)
    args, _ = rc.args_of(load(files[0]), _routines[name], name)
    ds = []
    _lean.pop(name, None)
    for path in files:
        ds.append(fill(load(path), name))
    stdout, devnull = sys.stdout, open(os.devnull, "w")
    fd1 = os.dup(1)
    tot = {}
    try:
        for side in ("numba", "f2py", "numba", "plain"):
            reset_state()
            t = 0.0
            for d in (ds[:nplain] if side == "plain" else ds):
                vals = [d[f"in__{x}"] for x in args]
                if side == "f2py":
                    rc.set_f2py(ext, d)
                    a = [np.asfortranarray(v.astype(np.int32) if v.dtype == bool else v.copy()) if np.ndim(v)
                         else (rc._str(v) if v.dtype.kind in "SU" else v.item()) for v in vals]
                    call = f
                else:
                    rc.set_pyrec(d)
                    a = [rc.pad(v.copy()) if np.ndim(v) else (rc._str(v) if v.dtype.kind in "SU" else v.item())
                         for v in vals]
                    call = fun
                    accel.USE_NUMBA = side == "numba"
                sys.stdout = devnull
                os.dup2(devnull.fileno(), 1)
                try:
                    t0 = time.perf_counter()
                    call(*a)
                    t += time.perf_counter() - t0
                finally:
                    os.dup2(fd1, 1)
                    sys.stdout = stdout
                    accel.USE_NUMBA = accel.HAVE_NUMBA
            tot[side] = t / (nplain if side == "plain" else len(ds))
    finally:
        os.close(fd1)
        devnull.close()
    return len(ds), tot


# Calls in the whole solar run (gcov; tests/results.md, Nov 14, 2026, The path), for the projection.
RUN_CALLS = {"coefft": 1121, "crrect": 1072, "engeb": 537458, "reduce": 640921, "hsolve": 911, "osplin": 10720,
             "splintd2": 460188, "hpoint": 268, "convec": 538, "oversh": 261, "hsubp": 113, "splinc": 804}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    p.add_argument("--check", action="store_true", help="assert as the tests do (exit status 1 on a failure)")
    p.add_argument("--plain", action="store_true", help="also the plain path where Numba runs (to locate a mismatch)")
    p.add_argument("--bench", action="store_true", help="time f2py, Numba, and plain Python")
    p.add_argument("--nplain", type=int, default=2, help="with --bench: the calls timed in plain Python")
    p.add_argument("--stop", default="", help="with --check: coefft's kernel stopped at STAGE,POINT (check_resume)")
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS); return
    global SIDES
    if a.plain: SIDES = ("f2py", "plain", "numba")
    if a.bench:
        for n in a.names:
            calls, t = bench_one(n, a.nplain, a.max or None)
            print(f"{n:10s} {calls:6d} calls: f2py {t['f2py'] * 1e6:10.1f} us, Numba {t['numba'] * 1e6:10.1f} us, "
                  f"plain {t['plain'] * 1e6:12.1f} us, Numba/f2py {t['numba'] / t['f2py']:6.2f}, "
                  f"plain/f2py {t['plain'] / t['f2py']:7.1f}", flush=True)
            if RUN_CALLS.get(n):
                k = RUN_CALLS[n]
                print(f"{'':10s} run ({k} calls): f2py {t['f2py'] * k:.2f} s, Numba {t['numba'] * k:.2f} s, "
                      f"plain {t['plain'] * k:.0f} s")
        return
    if a.check:
        if a.stop:
            stage, point = (int(x) for x in a.stop.split(","))
            check_resume(stage, point, limit=None)
        else:
            for n in a.names: check(n)
        print("ok"); return
    print(f"{'routine':10s} {'side':7s} {'calls':>6s} {'outputs':>8s} {'differ':>6s} {'max abs':>10s} "
          f"{'max rel':>10s} {'s':>6s}")
    for n in a.names:
        t0 = time.time()
        worst, cross, calls, problems, ident = replay(n, a.max or None, sides=SIDES)
        for side, res in list(worst.items()) + [("py-f2py", cross)]:
            bad = {k: v for k, v in res.items() if v[0] != 0}
            mabs = max((v[0] for v in res.values() if isinstance(v[0], float)), default=0.0)
            mrel = max((v[1] for v in res.values() if isinstance(v[1], float)), default=0.0)
            print(f"{n:10s} {side:7s} {calls:6d} {len(res):8d} {len(bad):6d} {mabs:10.3g} {mrel:10.3g} "
                  f"{time.time() - t0:6.1f}", flush=True)
            for k, v in sorted(bad.items())[:8]: print(f"      {k}: {v[0]!s:.60}, {v[1]!s:.60}")
        if not ident: print("      Numba and plain Python differ")
        for x in problems[:6]: print("      " + x)


if __name__ == "__main__":
    main()
