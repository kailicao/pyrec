"""Tests of the rotation routines that tests/test_ts_rotation.py's 2 Msun case never calls, on calls recorded from
Test_m0p8..._cus_TAMS.

The case: a rotating 0.8 Msun model (models 26-788) with a convective envelope, the custom wind law (AWIND = "CUS",
so mwind and mcowind call amcalc), deuterium (midmod calls dburnm), and settling of helium and metals (rotmix calls
the microdiff routines). The machinery is tests/test_ts_rotation.py's (set ts-rotwind, build/record/ts-rotwind).

    python -m pytest tests/test_ts_rotwind.py       # from build/test-cwd-ts-rotwind/; skips without recordings

The recording (on OSC's Cardinal: the build 1 min 2 s, the run 2 min 58 s with the conversion; 87
dumps, 14 MB; the recorded run's .track, .last, .store, .snu, and .full the same as a plain run's), from
build/test-cwd-ts-rotwind/:
    export PYREC_CASE=testsuite/Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4cus_TAMS
    python ../../pyrec/scripts/record_calls.py --set ts-rotwind build 'mwind+*@3' 'amcalc@3' 'dburnm@3' \\
        'mcowind+*@3' 'rotmix+*@3' --models 0,26,27,28,35,55,85,125,175,225,325,525,700,788
    python ../../pyrec/scripts/record_calls.py --set ts-rotwind run

Functions
---------
have_dumps : Whether the group's recordings are present.
dumps_of : A routine's recorded dumps, in the recorded order.
subset : The calls replayed (all, or the quick tier's subset).
load : One dump as a dictionary.
expected : What the Fortran left in one recorded call.
filler : The prepare() hook that fills the large tables a dump leaves out.
workdir : Change to the group's working folder.
sequence : One side's replay of a routine's calls, as one sequence.
compare : Each output's largest difference from the expected values.
replay : Every side's replay of a routine, with the worst differences.
check : The assertions of one routine's test.
main : Print the differences, routine by routine (run as a script).

Tests
-----
test_against_fortran : Each routine of ORDER against the recording and the f2py-isolated Fortran.
test_control : An input of each kernel changed by one part in 1e12 changes its outputs.

"""

import glob
import os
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
CASE = "testsuite/Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4cus_TAMS"   # PYREC_CASE of the recording
GROUP = os.path.join(BUILD, "record", "ts-rotwind")
DUMPS = os.path.join(GROUP, "dumps")
WORK = os.path.join(BUILD, "test-cwd-ts-rotwind")       # the working folder (Fortran's fort.N files land here)
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))
sys.path.insert(0, os.path.join(PYREC, "tests"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402
from pyrec.support import accel  # noqa: E402

rc.REC = GROUP                                        # replay()'s sandbox: build/record/ts-rotwind/replay
rc.CASE = CASE                                        # the case whose namelists the sandbox links

# Step 1: The group's constants, generated from precheck.py's report.
# The routines in the order tested (callees first); those replayed in the sandbox (precheck: io.sandbox); those with
# their own kernel; those whose Numba path runs (their own kernel, or their callees').
ORDER = ["amcalc", "mwind", "mcowind", "dburnm", "rotmix"]
IO = {"mwind", "mcowind", "rotmix"}
KERNELS = set()                                       # none of their own
NUMBA_SIDE = set(ORDER)                               # rotmix's settling calls kernels (microdiff_cod, thdiff)
CONTROLS = []
# Numba could compile these (precheck), and they have no kernel yet: candidates for scripts/gen_kernel.py.
COMPILABLE = set(ORDER) - KERNELS
# The Fortran file of a routine whose file has another name.
STEM = {}
# What the translated function returns, in order ('result': a FUNCTION's value), read from its source by the generator.
RETURNS = {
    "intmom": ["him", "qiwm"],
    "amcalc": ["structfactor"],
    "midmod": ["fx", "hicz", "hsbot", "hstop", "imin", "imax", "lallcz", "lczsur", "nrzone",
    "nzone"],
    "vcirc": ["ldo"],
    "rotgrid": ["dr", "ldum2"],
    "mcowind": ["wind1", "wind2"],
    "tridia": ["sumdj"],
    "mixgrid": ["ldum2"],
    "ndifcom": ["ibeg", "iend"],
    "checkj": ["dt", "iredo", "lok", "lredo", "idm"],
    "checkc": ["dt", "iredo", "lok", "lredo"],
    "seculr": ["dt", "lredo", "iredo", "hicz", "omegas", "lok"],
    "bsrotmix": ["lconv"],
    "bursmix": ["jenv0"],
    "getw": ["bl", "dwmax", "ljdot", "jenv0"],
    "trapzd": ["s", "q"],
    "func": ["g", "s"],
    "qgauss": ["g0g", "ginvg", "sphig"],
    "wtime": ["deltsw", "dwmax"],
    "hpoint": ["m", "lreset", "jcore", "jenv", "sjtot", "skerot"],
    "coefft": ["latmo", "lderiv", "lmix", "locond", "ksaha", "ieosnan"],
}
# The integer arguments that are unit numbers (record_calls.replay's units=), opened to files by the sandbox.
UNITS = {}
CALLBACKS = {}                                        # TODO: {routine: {argument: (f2py's, the translation's)}}
LEAN = ("aeos06_mod.esk", "aeos06_mod.esk2", "aeos06_mod.t6list", "aeos06_mod.xz",
    "alot06all_mod.captalex06", "eeeos06_mod.epl", "llot95a_mod.cappa2", "llot95_mod.cappa", "scveos_mod.tablenv",
    "scveos_mod.tablex", "scveos_mod.tabley", "scveos_mod.tablez")
# The routines whose calls depend on earlier calls (precheck: state.sequence_replay): a prefix in the quick tier.
SEQUENCE = {"getrot", "mwind", "rotmix", "midmod", "setupv", "getqua", "vcirc", "getfc", "getgrid", "rotgrid",
    "tridia", "eq2mod", "mixcom", "mixgrid", "ndifcom", "checkj", "seculr", "liburn2", "bsrotmix", "bursmix",
    "getw", "trapzd", "fpft", "hpoint", "coefft"}
# Translated files whose SAVE'd locals (module-level names) a dump cannot hold, restored before each Python sequence.
SAVED = ["amcalc", "bsrotmix", "bursmix", "ccoeft", "checkc", "checkj", "codiff", "coefft", "ctridi",
    "dburnm", "dcoeft", "eq2mod", "fpft", "func", "getfc", "getgrid", "getqua", "getrot", "getw", "hpoint",
    "intmom", "liburn2", "mcowind", "midmod", "mixcom", "mixgrid", "momi", "mwind", "ndifcom", "qgauss", "rotgrid",
    "rotmix", "seculr", "setupv", "shape", "solid", "trapzd", "tridia", "vcirc", "wczimp", "wtime", "alex06tab",
    "alsurfp", "bsstep", "condopacp", "convec", "cspline", "dadcoeft", "engeb", "envint", "eqrelv", "eqsaha",
    "eqscve", "eqscvg", "eqstat", "eqstat2", "equal_to_model", "esac06", "getalex06", "getopac", "getopal95",
    "gettau", "gmass06", "grsett", "gtpurz", "hsubp", "kcsurfp", "kemcom", "kspline", "liburn", "ludcmp", "meval",
    "microdiff", "microdiff_cod", "microdiff_etm", "microdiff_mte", "microdiff_run", "mixcz", "mmid",
    "model_to_equal", "op952d", "op953d", "op954d", "op95xtab", "oversh", "ovrot", "physic", "polint", "qatm",
    "qenv", "quadeos06", "rates", "ratext", "reduce", "setup_grsett", "simeqc", "sneut", "splinc", "surfp",
    "t6rinteos06", "taucal", "tauintnew", "thdiff", "tridiag_gs", "viscos"]
# Calls in the whole solar run (gcov), for the benchmarks' projection.
RUN_CALLS = {'shape': 290, 'intmom': 290, 'momi': 290, 'solid': 290, 'wczimp': 290, 'getrot': 290,
    'amcalc': 290, 'mwind': 290, 'rotmix': 290, 'dburnm': 290, 'midmod': 14500, 'setupv': 290, 'getqua': 290,
    'vcirc': 290, 'getfc': 290, 'codiff': 290, 'getgrid': 290, 'rotgrid': 290, 'mcowind': 290, 'dcoeft': 290,
    'tridia': 290, 'eq2mod': 290, 'ccoeft': 290, 'ctridi': 290, 'mixcom': 290, 'mixgrid': 290, 'ndifcom': 290,
    'checkj': 14500, 'checkc': 290, 'seculr': 290, 'liburn2': 290, 'bsrotmix': 290, 'bursmix': 290, 'getw': 290,
    'trapzd': 290, 'func': 290, 'qgauss': 290, 'fpft': 290, 'wtime': 290, 'hpoint': 290, 'coefft': 290}


def have_dumps() -> bool:
    """Whether the group's recordings are present.

    Returns
    -------
    bool
        True if build/record/<set>/dumps holds any dump.

    """
    return bool(glob.glob(os.path.join(DUMPS, "*_m*.npz")))


def dumps_of(name: str) -> list:
    """A routine's recorded dumps, in the recorded order.

    Parameters
    ----------
    name : str
        The routine, lower case.

    Returns
    -------
    list of str
        The dump paths (`<name>_m<model>_<call>.npz`), sorted.

    """
    return sorted(glob.glob(os.path.join(DUMPS, f"{name}_m*.npz")))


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


def workdir() -> None:
    """Change to the group's working folder (where a Fortran routine's fort.N files land), made if needed."""
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)


# --- The two sides ---------------------------------------------------------------------------------------------------

INITIAL = rc.InitialState(SAVED)                      # the translated files' SAVE'd state at import, before any call


def sequence(side: str, name: str, files: list) -> list:
    """One side's replay of a routine's recorded calls, as one sequence in the recorded order.

    Parameters
    ----------
    side : str
        'f2py' (the Fortran, in a fresh process), 'plain', or 'numba' (pyrec, from its state at import).
    name : str
        The routine.
    files : list of str
        The dumps replayed.

    Returns
    -------
    list of tuple
        (got, texts) per call, as record_calls.replay() returns them.

    """
    workdir()
    kw = dict(io=name in IO, returns=RETURNS.get(name), units=UNITS.get(name, ()), prepare=filler())
    stem = STEM.get(name, name)
    if side == "f2py":
        if name in CALLBACKS:
            kw["callbacks"] = {k: v[0] for k, v in CALLBACKS[name].items()}
        return rc.replay_sequence("f2py", stem, name, files, **kw)
    if name in CALLBACKS:
        kw["callbacks"] = {k: v[1] for k, v in CALLBACKS[name].items()}
    accel.USE_NUMBA = side == "numba"
    try:
        return rc.replay_sequence("pyrc", stem, name, files, initial=INITIAL, **kw)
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
        The routine.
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
    files = subset(name, dumps_of(name))
    if limit:
        files = files[:limit]
    py = "numba" if name in NUMBA_SIDE and accel.HAVE_NUMBA else "plain"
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


try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(),
                              reason="no recordings in build/record/ts-rotwind/dumps (record_calls.py)")

    @skip
    @pytest.mark.parametrize("name", ORDER)
    def test_against_fortran(name: str) -> None:
        """Each routine of ORDER against the recording and the f2py-isolated Fortran (check())."""
        check(name)

    @skip
    @pytest.mark.parametrize("name,var", CONTROLS)
    def test_control(name: str, var: str) -> None:
        """A control: the input var changed by one part in 1e12 changes the kernel's outputs (check_control())."""
        check_control(name, var)
except ImportError:  # run as a script without pytest
    pass


def check_control(name: str, var: str) -> None:
    """Replay a few of the routine's calls on its Numba path with var multiplied by 1 + 1e-12, and require that some
    output of some call then differs from the recording (the test would see a change of that size).

    Parameters
    ----------
    name : str
        The routine.
    var : str
        The input changed (an argument; an array changed element by element).

    """
    files = dumps_of(name)
    files = files[:3] + files[-3:]
    changed = 0
    for f in files:
        d = filler()(load(f))
        d[f"in__{var}"] = d[f"in__{var}"] * (1.0 + 1e-12)
        exp = expected(load(f))
        workdir()
        accel.USE_NUMBA = accel.HAVE_NUMBA
        got, _ = rc.replay("pyrc", STEM.get(name, name), name, d, io=name in IO, returns=RETURNS.get(name))
        changed += any(v[0] != 0 for v in compare(got, exp).values())
    assert changed, (name, var, "no output changed")


def main() -> None:
    """Print the differences, routine by routine (python <this file> [names] [--max N])."""
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS)
        return
    for n in a.names:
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
