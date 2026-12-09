"""Replay tests of the other equations of state, a feature of YREC's test suite beyond the solar path: eqstat2's Saha
and relativistic-gas branches (eqsaha, eqrelv) and the SCV equation of state (eqscve, eqscvg), on calls recorded from
two of YREC's test-suite cases.

Each routine's recorded calls (scripts/record_calls.py) are replayed as one sequence, in the recorded order, through
the Fortran file isolated by f2py (in a fresh process, from its DATA values) and through pyrec (from its state at
import), with the module variables set from each dump: on the Numba path (every routine here has a kernel; Numba
first; PYREC_PLAIN=1 adds the plain path, to locate a mismatch). Every output is compared with the run's, NaN-safe
(record_calls.diff), and pyrec with the f2py replay, output by output; the routines are replayed in record_calls.py's
sandbox, their texts compared Fortran against pyrec. eqsaha keeps its solution (E, SAHEX1, SAHEX2; SAVE) as the next
call's starting guess, which a dump cannot hold: where that hidden state makes the f2py side differ from the
recording, pyrec must agree with the f2py side, which ran the same sequence from the same start. The controls: an
input changed by one part in 1e12 changes the kernels' outputs.

    python -m pytest tests/test_ts_eos.py           # skips a set whose recordings are absent
    PYREC_QUICK=1 python -m pytest tests/test_ts_eos.py -x -k eqsaha   # while iterating on one routine
    python tests/test_ts_eos.py [NAME ...]          # the differences, routine by routine

The recordings (BUILD/record/<set>, a cache out of git), each from its working folder
BUILD/test-cwd-<set>/, with $RC standing for `python3 <pyrec>/scripts/record_calls.py`:

Set ts-eos, from Test_m0p3feh+0p0GS98_yaleeos_ZAMS (LOPALE06 and LSCV off: the Yale EOS, eqsaha and eqrelv under
eqstat2; models 5-275; 575 dumps, 38 MB; the build about 70 s, the run 5 s):
    export PYREC_CASE=testsuite/Test_m0p3feh+0p0GS98_yaleeos_ZAMS
    L='~esk,esk2,t6list,xz,epl,tablenv,tablex,tabley,tablez'
    $RC --set ts-eos build 'eqrelv@20,97' 'eqsaha:eqstat2@50' 'eqscvg@3~tablex,tabley,smix,tablez,tablenv' \\
        "eqscve+*@3$L" "eqstat2+*@20,97$L" scveos_mod debhu_mod ccr_mod \\
        --models 0,6,7,8,15,35,65,105,155,205,270
    $RC --set ts-eos run

Set ts-eos-scv, from Test_m0p3feh+0p0GS98_scv_ZAMS (LSCV on, LOPALE06 off: the SCV tables; models 5-264; 550
dumps, 38 MB; the build about 75 s, the run 10 s):
    export PYREC_CASE=testsuite/Test_m0p3feh+0p0GS98_scv_ZAMS
    L='~esk,esk2,t6list,xz,epl,tablenv,tablex,tabley,tablez'
    $RC --set ts-eos-scv build 'eqscvg@20,97~tablex,tabley,smix,tablez,tablenv' \\
        "eqscve+*@20,97$L" "eqstat2+*@20,97$L" scveos_mod debhu_mod ccr_mod \\
        --models 0,6,7,8,15,35,65,105,155,205,260
    $RC --set ts-eos-scv run

Each recorded run's track is byte-identical to the case's plain Fortran run. The case's
eqstat2 calls neither SCV routine in ts-eos (LSCV off) nor eqrelv nor eqsaha in ts-eos-scv in the models recorded
there, so each routine is replayed from the set that reaches it (SET_OF). The test also needs PYREC_CASE set as for
the recording only for the sandbox's namelist links, which this file sets itself per set (CASE_OF).

Functions
---------
have_dumps : Whether a set's recordings are present.
dumps_of : A routine's recorded dumps, in the recorded order.
use_set : Point record_calls at a routine's set (its replay sandbox and its case).
subset : The calls replayed (all, or the quick tier's subset).
load : One dump as a dictionary.
expected : What the Fortran left in one recorded call.
filler : The prepare() hook that fills the large tables a dump leaves out.
workdir : Change to the set's working folder.
sequence : One side's replay of a routine's calls, as one sequence.
compare : Each output's largest difference from the expected values.
replay : Every side's replay of a routine, with the worst differences.
check : The assertions of one routine's test.
control : The kernels' control on one routine.
main : Print the differences, routine by routine (run as a script).

Tests
-----
test_against_fortran : Each routine of ORDER against the recording and the f2py-isolated Fortran.
test_control : The kernels' outputs change when an input changes by one part in 1e12.

"""

import glob
import os
import re
import sys
import time
from collections.abc import Callable

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# pyrec/: this file's parent in pyrec/tests/, else (a generated file not yet moved there) PYREC_DIR or the generator's
PYREC = os.path.dirname(HERE)
if os.path.basename(HERE) != "tests":
    PYREC = os.environ.get("PYREC_DIR", PYREC)
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
# The recording sets (BUILD/record/<set>), each with its case (PYREC_CASE), and the set each routine is replayed from.
CASES = {"ts-eos": "testsuite/Test_m0p3feh+0p0GS98_yaleeos_ZAMS",
         "ts-eos-scv": "testsuite/Test_m0p3feh+0p0GS98_scv_ZAMS"}
SET_OF = {"eqrelv": "ts-eos", "eqsaha": "ts-eos", "eqstat2": "ts-eos", "eqscvg": "ts-eos-scv", "eqscve": "ts-eos-scv",
          "eqstat2_scv": "ts-eos-scv"}
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))
sys.path.insert(0, os.path.join(PYREC, "tests"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402
from pyrec.support import accel  # noqa: E402


# Step 1: The family's constants (gen_tests.py's skeleton from precheck.py's report, completed by hand).
# The routines in the order tested (callees first; eqstat2_scv is eqstat2 on the SCV case's calls); those replayed in
# the sandbox (precheck: io.sandbox); those with their own kernel; those whose Numba path runs.
ORDER = ["eqrelv", "eqsaha", "eqscvg", "eqscve", "eqstat2", "eqstat2_scv"]
ROUTINE = {"eqstat2_scv": "eqstat2"}                  # a test's name -> the routine it replays
IO = {"eqrelv", "eqsaha", "eqscve", "eqstat2"}
KERNELS = {"eqrelv", "eqsaha", "eqscvg", "eqscve", "eqstat2"}
NUMBA_SIDE = KERNELS | set()
# Numba could compile these (precheck), and they have no kernel yet: candidates for scripts/gen_kernel.py.
COMPILABLE = set()
# The Fortran file of a routine whose file has another name.
STEM = {}
# What the translated function returns, in order ('result': a FUNCTION's value), as tests/test_eqstat.py states them.
_EQ = ["t", "p", "dl", "d", "beta", "betai", "beta14", "rmu", "amu", "emu", "eta", "qdt", "qdp", "qcp", "dela",
       "qdtt", "qdtp", "qat", "qap", "qcpt", "qcpp", "ksaha"]
RETURNS = {
    "eqrelv": ["dl", "d", "eta", "qdt", "qdp", "qcp", "dela", "qdtt", "qdtp", "qat", "qap", "qcpt", "qcpp"],
    "eqsaha": ["dl", "d", "rmu", "emu", "qdt", "qdp", "qcp", "dela", "qdtt", "qdtp", "qat", "qap", "qcpt", "qcpp",
               "ksaha"],
    "eqscvg": ["dl", "d", "qdt", "qdp", "qcp", "dela", "lcalc"],
    "eqscve": ["dl", "d", "qdt", "qdp", "qcp", "dela", "lcalc"],
    "eqstat2": _EQ,
}
# The controls: a scalar input of each kernel's routine, changed by one part in 1e12.
CONTROL = {"eqrelv": "in__tl", "eqsaha": "in__tl", "eqscvg": "in__tl", "eqscve": "in__tl", "eqstat2": "in__tl",
           "eqstat2_scv": "in__tl"}
# The integer arguments that are unit numbers (record_calls.replay's units=), opened to files by the sandbox.
UNITS = {}
CALLBACKS = {}                                        # {routine: {argument: (f2py's, the translation's)}}: none here
LEAN = ("aeos06_mod.esk", "aeos06_mod.esk2", "aeos06_mod.t6list", "aeos06_mod.xz", "eeeos06_mod.epl",
    "scveos_mod.smix", "scveos_mod.tablenv", "scveos_mod.tablex", "scveos_mod.tabley", "scveos_mod.tablez")
# The routines whose calls depend on earlier calls (precheck: state.sequence_replay): a prefix in the quick tier.
SEQUENCE = {"eqrelv", "eqsaha", "eqscvg", "eqscve", "eqstat2"}
# Translated files whose SAVE'd locals (module-level names) a dump cannot hold, restored before each Python sequence.
SAVED = ["eqrelv", "eqsaha", "eqscve", "eqscvg", "eqstat2", "esac06", "gmass06", "kspline", "quadeos06",
    "t6rinteos06"]


def have_dumps(name: str) -> bool:
    """Whether the recordings of a test's set are present.

    Parameters
    ----------
    name : str
        The test's name (ORDER).

    Returns
    -------
    bool
        True if BUILD/record/<set>/dumps holds any dump.

    """
    return bool(glob.glob(os.path.join(BUILD, "record", SET_OF[name], "dumps", "*_m*.npz")))


def dumps_of(name: str) -> list:
    """A test's recorded dumps, in the recorded order.

    Parameters
    ----------
    name : str
        The test's name (ORDER): the routine, or ROUTINE's key.

    Returns
    -------
    list of str
        The dump paths (`<routine>_m<model>_<call>.npz`), sorted.

    """
    r = ROUTINE.get(name, name)
    files = glob.glob(os.path.join(BUILD, "record", SET_OF[name], "dumps", f"{r}_m*.npz"))
    return sorted(f for f in files if re.fullmatch(rf"{r}_m\d+_\d+\.npz", os.path.basename(f)))   # not microdiff_mte's


def use_set(name: str) -> None:
    """Point record_calls at a test's set: its replay sandbox (BUILD/record/<set>/replay), its recorded run (the
    paths in recorded strings), and its case (the sandbox's namelists).

    Parameters
    ----------
    name : str
        The test's name (ORDER).

    """
    rc.REC = os.path.join(BUILD, "record", SET_OF[name])
    rc.CASE = CASES[SET_OF[name]]


def subset(name: str, files: list) -> list:
    """The calls replayed: all, or in the quick tier (PYREC_QUICK=1) about 50 (conftest.quick_subset).

    Parameters
    ----------
    name : str
        The routine; a prefix of its calls if it is in SEQUENCE, else a spread.
    files : list of str
        Its dumps, in the recorded order.

    Returns
    -------
    list of str
        The dumps replayed, in the recorded order.

    """
    return quick_subset(files, prefix=name in SEQUENCE)


def load(path: str) -> dict:
    """One dump as a dictionary ({'in__<name>' or 'out__<name>': np.ndarray})."""
    with np.load(path) as d:
        return dict(d)


def expected(d: dict) -> dict:
    """What the Fortran left in one recorded call.

    Parameters
    ----------
    d : dict
        The dump (load()).

    Returns
    -------
    dict
        {name: value}: every recorded variable's output, or its input where it did not change.

    """
    exp = {k[4:]: v for k, v in d.items() if k.startswith("in__")}
    exp.update({k[5:]: v for k, v in d.items() if k.startswith("out__")})
    exp.pop("alt", None)
    return {k: rc.norm(v, (rc.recorded_run(),)) for k, v in exp.items()}


def filler() -> Callable:
    """The prepare() hook for replay_sequence that fills the large tables a dump leaves out.

    Returns
    -------
    callable
        fill(d) -> d: the dump with the LEAN tables it leaves out (of the modules it holds) set from the last dump
        of the sequence that held them (the first recorded call of the same model).

    """
    cache = {}

    def fill(d: dict) -> dict:
        cache.update({k: d[f"in__{k}"] for k in LEAN if f"in__{k}" in d})
        mods = {k[4:].split(".")[0] for k in d if k.startswith("in__") and "." in k}
        for k, v in cache.items():
            if f"in__{k}" not in d and k.split(".")[0] in mods:
                d[f"in__{k}"] = v
        return d
    return fill


def workdir(name: str) -> None:
    """Change to a test's working folder, BUILD/test-cwd-<set> (where a Fortran routine's fort.N files land)."""
    work = os.path.join(BUILD, f"test-cwd-{SET_OF[name]}")
    os.makedirs(work, exist_ok=True)
    os.chdir(work)


# --- The two sides ---------------------------------------------------------------------------------------------------

INITIAL = rc.InitialState(SAVED)                      # the translated files' SAVE'd state at import, before any call


def sequence(side: str, name: str, files: list, prepare: Callable = None) -> list:
    """One side's replay of a test's recorded calls, as one sequence in the recorded order.

    Parameters
    ----------
    side : str
        'f2py' (the Fortran, in a fresh process), 'plain', or 'numba' (pyrec, from its state at import).
    name : str
        The test's name (ORDER).
    files : list of str
        The dumps replayed.
    prepare : callable, optional
        The prepare() hook (default: filler()).

    Returns
    -------
    list of tuple
        (got, texts) per call, as record_calls.replay() returns them.

    """
    use_set(name)
    workdir(name)
    r = ROUTINE.get(name, name)
    kw = dict(io=r in IO, returns=RETURNS.get(r), units=UNITS.get(r, ()), prepare=prepare or filler())
    stem = STEM.get(r, r)
    if side == "f2py":
        if r in CALLBACKS:
            kw["callbacks"] = {k: v[0] for k, v in CALLBACKS[r].items()}
        return rc.replay_sequence("f2py", stem, r, files, **kw)
    if r in CALLBACKS:
        kw["callbacks"] = {k: v[1] for k, v in CALLBACKS[r].items()}
    accel.USE_NUMBA = side == "numba"
    try:
        return rc.replay_sequence("pyrc", stem, r, files, initial=INITIAL, **kw)
    finally:
        accel.USE_NUMBA = accel.HAVE_NUMBA


def _key(v: tuple) -> tuple:
    """Sort key of an (abs, rel) difference: a reported problem (not a number) above any number."""
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])


def _num(x) -> np.ndarray:
    """x as an array, booleans as integers (for record_calls.diff)."""
    x = np.asarray(x)
    return x.astype(int) if x.dtype == bool else x


def compare(got: dict, exp: dict) -> dict:
    """Each output's largest difference from the expected values.

    Parameters
    ----------
    got : dict
        {output: value} of one call (a '(...)' key: a reported problem).
    exp : dict
        {output: value} expected.

    Returns
    -------
    dict
        {output: (abs, rel)} for every output in both; a reported problem as (inf, text).

    """
    res = {}
    for k, g in got.items():
        if k.startswith("("):
            res[k] = (float("inf"), g)
        elif k in exp and k != "alt":
            e = exp[k]
            if isinstance(g, str) or np.asarray(e).dtype.kind in "SUO":
                res[k] = (0.0, 0.0) if rc.norm(g) == rc.norm(e) else (float("inf"), "strings differ")
            else:
                res[k] = rc.diff(_num(g), _num(e))
    return res


def replay(name: str, limit: int = None, sides: tuple = None) -> tuple:
    """Every side's replay of a routine's recorded calls (a subset in the quick tier), each as one sequence.

    Parameters
    ----------
    name : str
        The test's name (ORDER).
    limit : int, optional
        At most this many calls.
    sides : tuple of str, optional
        The sides; by default f2py and the Numba path (NUMBA_SIDE) or plain, and plain too with PYREC_PLAIN=1.

    Returns
    -------
    worst : dict
        {side: {output: worst (abs, rel) against the recording}}.
    cross : dict
        {output: worst (abs, rel) of pyrec against f2py}.
    n : int
        The number of calls replayed.
    problems : list of str
        Texts that differ, and outputs where Numba and plain differ when both run.

    """
    # Step 1: Replay each side.
    use_set(name)
    files = subset(name, dumps_of(name))
    if limit:
        files = files[:limit]
    py = "numba" if ROUTINE.get(name, name) in NUMBA_SIDE and accel.HAVE_NUMBA else "plain"
    sides = sides or (("f2py", "plain", "numba") if PLAIN and py == "numba" else ("f2py", py))
    exps = [expected(load(f)) for f in files]
    runs = {s: sequence(s, name, files) for s in sides}
    # Step 2: Compare each side with the recording.
    worst = {s: {} for s in sides}
    for s in sides:
        for (got, _), exp in zip(runs[s], exps):
            for k, v in compare(got, exp).items():
                worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
    # Step 3: Compare pyrec with f2py, outputs and texts.
    cross, problems = {}, []
    pys = "numba" if "numba" in runs else "plain"
    for i, ((a, ta), (b, tb)) in enumerate(zip(runs["f2py"], runs[pys])):
        for k, v in compare(b, a).items():
            cross[k] = max(cross.get(k, (0.0, 0.0)), v, key=_key)
        for k in set(ta) | set(tb):
            n, first = rc.text_diff(ta.get(k, "(no file)"), tb.get(k, "(no file)"))
            if n:
                problems.append(f"{os.path.basename(files[i])} text {k}: {n} lines differ; {first}")
    # Step 4: Compare Numba with plain, when both ran.
    if "plain" in runs and "numba" in runs:
        for i, ((a, _), (b, _)) in enumerate(zip(runs["plain"], runs["numba"])):
            bad = [k for k, v in compare(b, a).items() if v[0] != 0]
            if bad:
                problems.append(f"{os.path.basename(files[i])}: Numba and plain differ in {', '.join(bad[:5])}")
    return worst, cross, len(files), problems


# --- The tests -------------------------------------------------------------------------------------------------------


def check(name: str) -> None:
    """The assertions of one routine's test.

    pyrec agrees with the recording, or, where the f2py side differs from it (hidden state), with the f2py side
    exactly; pyrec agrees with f2py output by output; the texts agree; Numba agrees with plain to the last bit.

    Parameters
    ----------
    name : str
        The routine.

    """
    worst, cross, n, problems = replay(name)
    assert n > 0
    fbad = {k for k, v in worst["f2py"].items() if v[0] != 0}
    for side in ("plain", "numba"):
        if side in worst:
            bad = {k: v for k, v in worst[side].items()
                   if v[0] != 0 and (k not in fbad or cross.get(k, (1,))[0] != 0)}
            assert not bad, (side, bad)
    assert not {k: v for k, v in cross.items() if v[0] != 0}, ("pyrec against f2py", cross)
    assert not problems, problems[:5]


def control(name: str, n: int = 2) -> float:
    """The kernels' control on one test: its first n calls replayed on the Numba path with CONTROL's input changed by
    one part in 1e12.

    Parameters
    ----------
    name : str
        The test's name (CONTROL).
    n : int, optional
        The number of calls replayed.

    Returns
    -------
    float
        The largest finite difference of any output from the recording (0 if the change reached none).

    """
    files = dumps_of(name)[:n]
    use_set(name)
    exps = [expected(load(f)) for f in files]
    fill, var = filler(), CONTROL[name]

    def prepare(d: dict) -> dict:
        d = fill(d)
        d[var] = d[var] * (1 + 1e-12)
        return d
    runs = sequence("numba", name, files, prepare=prepare)
    diffs = [v[0] for (got, _), exp in zip(runs, exps) for k, v in compare(got, exp).items() if not k.startswith("(")]
    return max((x for x in diffs if np.isfinite(x)), default=0.0)


def _params(names: list) -> list:
    """pytest's parameters for the tests named, each skipped if its set's recordings are absent."""
    import pytest
    return [pytest.param(n, marks=pytest.mark.skipif(not have_dumps(n), reason=f"no recordings in "
                         f"BUILD/record/{SET_OF[n]}/dumps (record_calls.py)")) for n in names]


try:
    import pytest

    @pytest.mark.parametrize("name", _params(ORDER))
    def test_against_fortran(name: str) -> None:
        """Each routine of ORDER against the recording and the f2py-isolated Fortran (check())."""
        check(name)

    @pytest.mark.parametrize("name", _params(list(CONTROL)))
    def test_control(name: str) -> None:
        """The control: the kernels' outputs change when an input changes by one part in 1e12."""
        if not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        assert control(name) > 0
except ImportError:  # run as a script without pytest
    pass


def main() -> None:
    """Print the differences, routine by routine (python <this file> [names] [--max N])."""
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    a = p.parse_args()
    for n in a.names:
        if not have_dumps(n):
            print(f"{n}: no recordings in BUILD/record/{SET_OF[n]}/dumps")
            continue
        t0 = time.time()
        worst, cross, calls, problems = replay(n, a.max or None)
        for side, res in list(worst.items()) + [("py-f2py", cross)]:
            bad = {k: v for k, v in res.items() if v[0] != 0}
            print(f"{n:10s} {side:7s} {calls:6d} calls {len(res):6d} outputs {len(bad):4d} differ "
                  f"{time.time() - t0:6.1f} s", flush=True)
            for k, v in sorted(bad.items())[:8]:
                print(f"      {k}: {v[0]!s:.60}, {v[1]!s:.60}")
        for x in problems[:6]:
            print("      " + x)


if __name__ == "__main__":
    main()
