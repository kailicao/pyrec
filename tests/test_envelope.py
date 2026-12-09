"""Tests of the envelope, the atmosphere, and the starting model on arrays recorded from YREC's solar sample case.

Each recorded call (scripts/record_calls.py --set g2; build/record/g2, a cache out of git) is replayed through the
Fortran file isolated by f2py (scripts/build_f2py.sh) and through the translated routine, with the module variables set
from the dump: on its Numba path (accel.USE_NUMBA: the routine's own kernel, or its callees') where one runs
(NUMBA_SIDE), else in plain Python (Numba first: back to plain Python only where the results do not match; --plain adds
the plain path, and the comparison of the two to the last bit); every output is compared with what the Fortran gave in
the run: the scalar arguments it sets, the arrays it changes, and every module variable recorded (an output not recorded
as changed must keep its input value), NaN-safe (record_calls.diff). pyrec is also compared with the f2py replay, output
by output. Routines that write (envint, gettau, surfbc, stitch, rscale, getmodel2, starin) are replayed in
record_calls.py's sandbox, their texts compared Fortran against pyrec.

State a dump cannot hold: eqsaha (called through eqstat by qatm, qenv, and the envelope) keeps its last solution as
the next call's starting guess (SAVE), as test_eqstat.py explains, and ratext keeps its extrapolation tableau between
the calls of one bsstep step. So each side replays the calls of a routine in the recorded order, as one sequence (the
f2py extension from its DATA values, pyrec from eqsaha's DATA values, reset before each side): where the guess matters,
the f2py side may differ from the recording, and pyrec must then agree with the f2py side, which ran the same
sequence. ratext is recorded inside envint's recorded calls (a child target), from each step's first call.

The large tables a dump leaves out (~LEAN: the EOS, SCV, and opacity tables, and the EOS's work arrays esk and epl)
are set from the first recorded call of the same routine in the same model, which holds them (fill()); the SCV
tables change between models.

    python -m pytest tests/test_envelope.py           # skips if build/record/g2/dumps is absent
    python tests/test_envelope.py [names] [--m151] [--max N] [--plain] [--bench]

The recordings (docs/checks/replays-envelope.md, The recordings), from build/test-cwd-g2/:
    L='~xz,t6list,esk,esk2,epl,captalex06,cappa2,cappa,tablex,tabley,tablez,tablenv'
    python ../../pyrec/scripts/record_calls.py --set g2 build 'kspline@200,97' 'ksplint@200,97' 'tpgrad@200,17' \\
        "qatm+*@60,37$L" "qenv+*@60,29$L" "envint+*@6$L" 'ratext:envint@1200' 'hra@1' "gettau+*@3$L" \\
        "tauintnew+*@3" "surfbc+*@3$L" 'findsh@3' "stitch+*@2$L" "starin+*@2$L" 'getmodel2@1' 'rscale+*@1' \\
        alatm05_mod atmprt_mod atmstruct_mod comp2_mod comp_mod envprt_mod envstruct_mod ovrtrn_mod pualpha_mod \\
        pulse2_mod qenvmix_mod temp2_mod --models 0,22,23,59,120,149,151,200,239,270,289
    python ../../pyrec/scripts/record_calls.py --set g2 run
    python ../../pyrec/scripts/record_calls.py --set g2/m151 build 'kspline@100000' 'ksplint@100000' \\
        'tpgrad@100000' "qenv+*@100000$L" "qatm+*@100000$L" --models 151
    python ../../pyrec/scripts/record_calls.py --set g2/m151 run
(qenv is called only in the models where the envelope is integrated again, about 110 of 268, not in models 0 or 150:
hence 22, 23, 59, 120, 149, 151, 200, 239, 270, 289, and model 151 for every call of the hot routines. kspline and
ksplint are called almost only by eqscve, in the early models (0 to 59 here; 3 calls in model 151), so the ten models'
807 calls of each stand for them.)
bsstep and mmid take the derivative routine as an argument (EXTERNAL), which f2py's extension cannot build without a
callback signature: they are tested inside envint (every call of each recorded envint call), not on their own.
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
GROUP = os.path.join(BUILD, "record", "g2")
DUMPS = os.path.join(GROUP, "dumps")
M151 = os.path.join(GROUP, "m151", "dumps")           # every call of the hot routines in model 151
WORK = os.path.join(BUILD, "test-cwd-g2")             # the working folder (Fortran's fort.N files land here)
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402  (the quick tier: PYREC_QUICK=1)
from pyrec.support import accel  # noqa: E402
from pyrec.support import layout  # noqa: E402

rc.REC = GROUP                                        # replay()'s sandbox: build/record/g2/replay

# Each routine: what the translated function returns, in order ('result': a FUNCTION's value; the other names are the
# scalar arguments it sets), and whether it is replayed in the sandbox (it writes, or reads files).
ROUTINES = {
    "kspline": ([], False),
    "ksplint": (["y"], False),
    "tpgrad": (["del", "delr", "qact", "qacp", "qacr", "vel", "lconv"], False),
    "ratext": ([], False),
    "hra": (["result"], False),
    "qatm": (["katm", "ksaha"], False),
    "qenv": (["rl", "kenv", "ksaha"], False),
    "envint": (["rl", "istore", "katm", "kenv", "ksaha"], True),
    "tauintnew": (["rbcz"], False),
    "gettau": (["rbcz"], True),
    "surfbc": (["ftri", "istore", "lnew", "lreset", "ksaha", "kenv", "katm", "lflp"], True),
    "findsh": (["jcore", "jenv", "jxbeg", "jxend", "jxmid", "lshell"], False),
    "stitch": ([], True),
    "rscale": (["hstot", "smass"], True),
    "getmodel2": (["bl", "cmixl", "dage", "ddage", "ftri", "hstot", "jcore", "jenv", "lexcom", "lrot", "m", "model",
                   "smass", "teffl", "atm", "eos", "hik", "ldify", "ldifz", "ldisk", "linstb", "ljdot0", "alok",
                   "lovstc", "lovste", "lovstm", "lpurez", "lsemic", "compmix", "pdisk", "tdisk", "wmax"], True),
    "starin": (["bl", "dage", "ddage", "delts", "deltsh", "ftri", "hstot", "ikut", "istore", "lnew", "m", "model",
                "sjtot", "skerot", "smass", "teffl", "vel", "compmix"], True),
}
ORDER = ["kspline", "ksplint", "hra", "ratext", "tpgrad", "qatm", "qenv", "envint", "tauintnew", "gettau", "surfbc",
         "findsh", "stitch", "getmodel2", "rscale", "starin"]
KERNELS = {"kspline", "ksplint", "tpgrad", "ratext", "hra", "qatm", "qenv"}   # their own kernels (the others run
#                                                                              their callees')
NUMBA_SIDE = {"kspline", "ksplint", "tpgrad", "ratext", "hra", "qatm", "qenv", "envint", "gettau", "surfbc"}
LEAN = ("aeos06_mod.xz", "aeos06_mod.t6list", "aeos06_mod.esk", "aeos06_mod.esk2", "eeeos06_mod.epl",
        "alot06all_mod.captalex06", "llot95a_mod.cappa2", "llot95_mod.cappa", "scveos_mod.tablex",
        "scveos_mod.tabley", "scveos_mod.tablez", "scveos_mod.tablenv")
M151_NAMES = ["kspline", "ksplint", "tpgrad", "qatm", "qenv"]


def have_dumps():
    return bool(glob.glob(os.path.join(DUMPS, "qatm_m*.npz")))


def dumps_of(name, folder=None):
    return sorted(glob.glob(os.path.join(folder or DUMPS, f"{name}_m*.npz")))


def load(path):
    with np.load(path) as d:
        return dict(d)


def expected(d):
    """{name: value} the Fortran left: every recorded variable's output, or its input where it did not change."""
    exp = {k[4:]: v for k, v in d.items() if k.startswith("in__")}
    exp.update({k[5:]: v for k, v in d.items() if k.startswith("out__")})
    return {k: rc.norm(v, (rc.recorded_run(),)) for k, v in exp.items()}


_lean = {}


def fill(d, name=None):
    """Dump d with the LEAN tables it leaves out (of the modules it holds) set from the last dump of the same routine
    that held them, which is the first recorded call of the same model (record_calls.py's ~VAR; dumps read in their
    recorded order). Not constant over the run: scveos_mod's tablex, tabley, and tablenv change between models (the
    SCV tables are recomputed for the envelope's composition)."""
    cache = _lean.setdefault(name, {})
    cache.update({k: d[f"in__{k}"] for k in LEAN if f"in__{k}" in d})
    mods = {k[4:].split(".")[0] for k in d if k.startswith("in__") and "." in k}
    for k, v in cache.items():
        if f"in__{k}" not in d and k.split(".")[0] in mods:
            d[f"in__{k}"] = v
    return d


CONDALL = os.path.join(os.environ.get("YREC", os.path.join(PROJ, "yrec")), "input", "opacity", "conductive",
                       "potekhin", "condall06.d")


def workdir():
    """The working folder, with fort.<IcondOpacP> linked to Potekhin's table, which condopacp reads at its first call
    (SAVE'd locals; as tests/test_opacity.py does)."""
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)
    link = os.path.join(WORK, f"fort.{unit_condopacp()}")
    if not os.path.islink(link):
        if os.path.exists(link): os.remove(link)
        os.symlink(CONDALL, link)


_unit = None


def unit_condopacp():
    global _unit
    if _unit is None:
        with np.load(dumps_of("qatm")[0]) as d:
            _unit = int(d["in__iounits_mod.icondopacp"])
    return _unit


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


def replay_pyrec(name, d):
    """The Python side of record_calls.replay(), its returns named by ROUTINES: (got, texts)."""
    returns, io = ROUTINES[name]
    routines = _routines[name]
    args, _ = rc.args_of(d, routines, name)
    vals = [d[f"in__{x}"] for x in args]
    rc.set_pyrec(d)
    pargs = [rc.pad(v.copy()) if np.ndim(v) else (rc._str(v) if v.dtype.kind in "SU" else v.item()) for v in vals]
    units = [int(v) for k, v in d.items() if k.startswith("in__iounits_mod.")]
    sb = rc.Sandbox("pyrc", units) if io else None
    if sb: sb.__enter__()
    try:
        r = getattr(layout.module(name), name)(*pargs)
    finally:
        if sb: sb.__exit__(None, None, None)
    r = () if r is None else (r if isinstance(r, tuple) else (r,))
    got = rc.get_pyrec(d)
    if len(r) != len(returns):
        got["(returns)"] = f"{len(r)} values returned, {len(returns)} expected"
    got.update(dict(zip(returns, r)))
    for i, x in enumerate(args):
        if np.ndim(vals[i]): got[x] = rc.unpad(pargs[i])
    paths = (os.path.join(rc.REC, "replay", "pyrc"), rc.recorded_run())
    got = {k: (v if isinstance(v, str) and k.startswith("(") else rc.norm(v, paths)) for k, v in got.items()}
    return got, (sb.texts if sb else {})


def run(side, name, d):
    """One recorded call through 'f2py', 'plain', or 'numba': (got, texts)."""
    ext = ext_of(name)
    workdir()
    if side == "f2py" and name == "ratext":
        return replay_ratext_f2py(ext, d), {}
    if side == "f2py":
        return rc.replay("f2py", name, name, d, ext=ext, routines=_routines[name], io=ROUTINES[name][1])
    accel.USE_NUMBA = side == "numba"
    try:
        return replay_pyrec(name, d)
    finally:
        accel.USE_NUMBA = accel.HAVE_NUMBA


def replay_ratext_f2py(ext, d):
    """ratext through f2py, which makes NV, the arrays' adjustable size, an optional last argument (replay() passes
    the arguments by position): NV by keyword (as tests/test_opacity.py does for cspline)."""
    yest, yz, dy = (np.asfortranarray(d[f"in__{k}"].copy()) for k in ("yest", "yz", "dy"))
    iest, xest, nv, nuse = ext.ratext(int(d["in__iest"]), float(d["in__xest"]), yest, yz, dy, int(d["in__nuse"]),
                                      nv=int(d["in__nv"]))
    return {"iest": iest, "xest": xest, "yest": yest, "yz": yz, "dy": dy, "nv": nv, "nuse": nuse}


YREC = os.environ.get("YREC", os.path.join(PROJ, "yrec"))
FIRST = os.path.join(YREC, "startmodels", "dbl", "m1000gs98z018804_Dbl.first")   # the case's FFIRST (nml1)
IFIRST = 12                                                                      # iounits_mod.ifirst (parmin)


class Sandbox(rc.Sandbox):
    """record_calls.py's sandbox, with the two files the replays read at hand. A routine replayed in the sandbox runs in
    a fresh folder, where condopacp's first call (SAVE'd table, read from the unit IcondOpacP) would find no table, and
    getmodel2 (through starin) its start model on IFIRST, which the run's parmin opened; and the sandbox would open
    those units for writing. Here they are left closed, and fort.<unit> in the folder is linked to the file (a link, so
    the texts read back skip it): gfortran and the translated iounits_mod both read an unopened unit N from fort.N."""

    def __init__(self, side, units, ext=None):
        super().__init__(side, [u for u in units if u not in (unit_condopacp(), IFIRST)], ext=ext)

    def __enter__(self):
        r = super().__enter__()
        os.symlink(CONDALL, os.path.join(self.dir, f"fort.{unit_condopacp()}"))
        os.symlink(FIRST, os.path.join(self.dir, f"fort.{IFIRST}"))
        return r

    def __exit__(self, *exc):
        """The base class's exit, then the two units closed on the f2py side: a routine whose extension has no
        iounits_mod (getmodel2) opens fort.<unit> implicitly, with ACTION='READWRITE' where the file is writable, and
        the base class does not know to close it; a later replay's OPEN(..., ACTION='READ') of the same file on that
        unit (shim.f's F2PY_OPEN_OLD) then stops the process ("Cannot change ACTION parameter in OPEN statement"; the
        a clone whose start models are writable). libgfortran's units are the process's,
        shared by every extension."""
        r = super().__exit__(*exc)
        if self.ext is not None:
            for u in (unit_condopacp(), IFIRST): self.ext.f2py_close(u)
        return r


rc.Sandbox = Sandbox


# Translated files whose SAVE'd locals (module-level names) a dump cannot hold: eqsaha's starting guess; envint's
# TAUP, OP, and DP (the atmosphere's first step reads the last call's), and the others' work arrays and flags.
SAVED = ["eqsaha", "envint", "qatm", "ratext", "mmid", "gettau", "surfbc", "stitch", "starin"]
# The routines whose replays carry SAVE'd state from call to call (theirs or eqsaha's): in the quick tier, a prefix.
SEQUENTIAL = {"qatm", "qenv", "envint", "ratext", "gettau", "surfbc", "stitch", "starin"}
_initial = None


def reset_state():
    """The translated files' SAVE'd state a dump cannot hold, back to its values at import (the DATA values; the f2py
    extension starts from its own, zero for SAVE'd locals without DATA, as the translated files' are), before each
    side's sequence."""
    global _initial
    mods = [layout.module(m) for m in SAVED]
    if _initial is None:
        _initial = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(m).items()
                     if not k.startswith("__") and isinstance(v, (int, float, bool, np.ndarray))} for m in mods]
    for m, init in zip(mods, _initial):
        for k, v in init.items():
            if isinstance(v, np.ndarray): getattr(m, k)[...] = v
            else: setattr(m, k, v)
    if PRIME: prime_condopacp()


# Whether the Python side reads condopacp's table before a sequence (prime_condopacp). The envelope's points lie below
# log rho = -6, where condopacpint does not call condopacp, so in a fresh process the table is never read during
# envint's calls and every derivative call of the chain's kernels stops at stage 1 (getopac.fast_path: the table not
# read) and runs as plain code; in the run, coefft reads it in the first model. test_chain_stops runs without it.
PRIME = True


def prime_condopacp():
    """Read condopacp's table as its first call does, leaving HUNT's guesses where that call leaves them before its
    search (the table's middle), so that the state is the one the plain code would have after reading it."""
    from pyrec._translated.opacity import condopacp
    from pyrec._translated.io import iounits_mod
    if condopacp.krun == 12345: return
    workdir()
    unit = iounits_mod.icondopacp
    iounits_mod.icondopacp = unit_condopacp()
    try:
        condopacp.condopacp(1.0, 6.0, 0.0, 0.0, 0.0, 0.0)
    finally:
        iounits_mod.icondopacp = unit
    condopacp.iz = int(condopacp.MAXZ / 2.0) + 1
    condopacp.it = int(condopacp.MAXT / 2.0) + 1
    condopacp.ir = int(condopacp.MAXR / 2.0) + 1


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
        if k not in exp: continue
        e = exp[k]
        if isinstance(g, (bool, np.bool_)) or np.asarray(e).dtype == bool:
            g, e = np.asarray(g).astype(int), np.asarray(e).astype(int)
        res[k] = rc.diff(g, e)
    return res


def _key(v):
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])


def replay(name, folder=None, limit=None, sides=None):
    """Every recorded call of `name`, each side as one sequence in the recorded order. Returns {side: {output: worst
    (abs, rel) against the recording}}, {output: worst (abs, rel) of pyrec against f2py} (pyrec: the Numba path where
    it runs, else plain Python), the number of calls, the problems (texts that differ; Numba against plain when both
    run), and whether plain and Numba agreed to the last bit (True when only one runs).

    By default (Numba first: back to plain Python only where the results do not match)
    the routines whose Numba path runs (NUMBA_SIDE) are replayed through f2py and Numba only; the others through
    f2py and plain Python. sides=("f2py", "plain", "numba") (--plain) adds the plain path, to locate a mismatch."""
    files = dumps_of(name, folder)
    if limit: files = files[:limit]
    else: files = quick_subset(files, prefix=name in SEQUENTIAL)
    if sides is None: sides = ("f2py", "numba") if name in NUMBA_SIDE else ("f2py", "plain")
    if not accel.HAVE_NUMBA: sides = tuple("plain" if s == "numba" else s for s in sides)
    worst = {s: {} for s in sides}
    keep = {s: [] for s in sides}                    # per call: the outputs the call changed (for cross-checks)
    texts = {s: [] for s in sides}
    problems = []
    for s in sides:
        if s != "f2py": reset_state()
        for f in files:
            d = load(f)
            exp = expected(d)                        # the LEAN tables only where the dump holds them (work arrays
            d = fill(d, name)                        # among them, esk and epl, change in every call)
            try:
                got, txt = run(s, name, d)
            except SystemExit as e:
                problems.append(f"{os.path.basename(f)} {s}: SystemExit {e}")
                keep[s].append({}); texts[s].append({}); continue
            for k, v in compare(got, exp).items():
                worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
            changed = {k[5:] for k in d if k.startswith("out__")} | set(ROUTINES[name][0]) | \
                      {k[4:] for k in d if k.startswith("in__") and "." not in k}
            keep[s].append({k: got[k] for k in changed if k in got})
            texts[s].append(txt)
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


def chain_outputs(ncalls=2, stop=(-1, 0), prime=True, loops=True):
    """The translated routines' outputs (Numba) for envint's first ncalls recorded calls, in order, with
    qenv.test_stop = stop, the loops as kernels or step by step (envint.LOOP_KERNELS = loops)."""
    global PRIME
    from pyrec._translated.opacity import condopacp
    from pyrec._translated.atmosphere import envint, qenv
    ext_of("envint")
    PRIME = prime
    envint.LOOP_KERNELS = loops
    if not prime: condopacp.krun = -1                # the table read again at its first call
    qenv.test_stop[:] = stop
    try:
        reset_state()
        return [run("numba", "envint", fill(load(f), "envint"))[0] for f in dumps_of("envint")[:ncalls]]
    finally:
        qenv.test_stop[:] = (-1, 0)
        PRIME = True
        envint.LOOP_KERNELS = True


def chain_stops(ncalls=2):
    """{case: [outputs that differ from the unstopped calls']} for the cases of test_chain_stops."""
    ref = chain_outputs(ncalls)
    cases = {"unprimed": ((-1, 0), False, True), "step by step": ((-1, 0), True, False),
             "step by step, call 40 stage 2": ((40, 2), True, False)}
    cases.update({f"call {n} stage {st}": ((n, st), True, True) for n in (1, 2, 40) for st in (1, 2, 3, 4)})
    res = {}
    for k, (stop, prime, loops) in cases.items():
        got = chain_outputs(ncalls, stop, prime, loops)
        res[k] = [f"call {i}: {x}" for i, (a, b) in enumerate(zip(ref, got)) for x in a if not _same(a[x], b.get(x))]
    return res


def lean_first():
    """Whether the first recorded call of each model, of each routine recorded with ~LEAN, holds every LEAN table of
    the modules it records (so that fill() takes each model's own): {routine: [models where one is missing]}."""
    res = {}
    for name in ("qatm", "qenv", "envint", "gettau", "surfbc", "stitch", "starin"):
        seen = set()
        for f in dumps_of(name):
            model = os.path.basename(f).split("_m")[1][:5]
            if model in seen: continue
            seen.add(model)
            with np.load(f) as d:
                mods = {k[4:].split(".")[0] for k in d.files if k.startswith("in__") and "." in k}
                if any(f"in__{k}" not in d.files for k in LEAN if k.split(".")[0] in mods):
                    res.setdefault(name, []).append(model)
    return res


# --- The tests -------------------------------------------------------------------------------------------------------

SIDES = ("f2py", "plain", "numba") if PLAIN else None  # replay()'s default; all three with --plain or PYREC_PLAIN=1

def check(name, folder=None):
    """The assertions of one routine's test: the recording explains every difference of the f2py side (the
    eqsaha guess; reported, not failed); pyrec (its Numba path, or plain Python where no Numba path runs, and both
    with --plain) agrees with the recording, or, where the f2py side differs from it, with the f2py side exactly;
    Numba agrees with plain Python to the last bit when both run."""
    worst, cross, n, problems, ident = replay(name, folder, sides=SIDES)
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
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/g2/dumps (record_calls.py)")

    @skip
    @pytest.mark.parametrize("name", ORDER)
    def test_against_fortran(name):
        check(name)

    @skip
    @pytest.mark.parametrize("name", M151_NAMES)
    def test_model151(name):
        """Every call of model 151, in a fresh process (the f2py extensions' SAVE'd state starts from DATA)."""
        import subprocess
        if not dumps_of(name, M151):
            pytest.skip("no recording of model 151 (record_calls.py --set g2/m151)")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), name, "--m151", "--check"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    @skip
    def test_chain_stops():
        """The envelope chain's resumption (bsstep.Chain): envint's first two recorded calls with every derivative call
        stopped at stage 1 (condopacp's table not read: PRIME off), with the n-th derivative call of each chain
        stopped at each stage (qenv.test_stop), and with the loops run step by step (as where a step writes output;
        the recorded calls never do), agree to the last bit with the calls run as they are (which
        test_against_fortran checks against the Fortran)."""
        for k, v in chain_stops().items():
            assert not v, (k, v[:5])

    @skip
    def test_lean_tables_per_model():
        assert not lean_first()

    @skip
    @pytest.mark.parametrize("use_numba", (False, True) if PLAIN or not accel.HAVE_NUMBA else (True,))
    def test_control(use_numba):
        """The control: tpgrad's and ksplint's outputs change when an input changes by one part in 1e12."""
        if use_numba and not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        for name, var in (("tpgrad", "in__o"), ("ksplint", "in__x")):
            d = load(dumps_of(name)[1])
            ext_of(name)
            d[var] = d[var] * (1 + 1e-12)
            got, _ = run("numba" if use_numba else "plain", name, d)
            assert max(v[0] for v in compare(got, expected(d)).values()) > 0
except ImportError:  # run as a script without pytest
    pass


# --- Benchmarks --------------------------------------------------------------------------------------------------

BENCH = {"kspline": ["x", "y", "y2"], "ksplint": ["xa", "ya", "y2a", "x"], "tpgrad": None}


STATEFUL = {"envint"}                                 # timed call by call, each from its own recorded state


def bench_one(name, folder, nrep=3):
    """Per-call times of f2py's extension (the Fortran with f2py's own overhead), plain Python, and Numba on every
    recorded call of `name` in `folder`, from Python. The routines of STATEFUL are timed call by call, the module
    state of each call set from its dump first (not timed; the LEAN tables only where the dump holds them, so that
    the module arrays stay bound to the same memory); the others on the inputs alone, the module state of the
    first call set once (the calls of one model: the tables are constant, and the module scalars nearly so).
    Each side is run once before it is timed (Numba's compilation, or its loading from the cache)."""
    files = dumps_of(name, folder)
    ext = ext_of(name)
    d0 = fill(load(files[0]), name)
    args, _ = rc.args_of(d0, _routines[name], name)
    fun = getattr(layout.module(name), name)
    f = getattr(ext, name)
    out = {}
    if name in STATEFUL:
        stdout, devnull = sys.stdout, open(os.devnull, "w")
        tot = {"f2py": 0.0, "plain": 0.0, "numba": 0.0}
        workdir()
        for side in ("numba", "f2py", "plain", "numba"):   # Numba compiled (or loaded) in the first pass
            reset_state()
            tot[side] = 0.0
            for path in files:
                d = load(path)
                d = fill(d, name)
                vals = [d[f"in__{x}"] for x in args]
                if side == "f2py":
                    rc.set_f2py(ext, d)
                    a = [np.asfortranarray(v.astype(np.int32) if v.dtype == bool else v.copy()) if np.ndim(v)
                         else v.item() for v in vals]
                    call = f
                else:
                    rc.set_pyrec(d)
                    a = [rc.pad(v.copy()) if np.ndim(v) else v.item() for v in vals]
                    call = fun
                    accel.USE_NUMBA = side == "numba"
                sys.stdout = devnull
                try:
                    t0 = time.perf_counter()
                    call(*a)
                    tot[side] += time.perf_counter() - t0
                finally:
                    sys.stdout = stdout
            accel.USE_NUMBA = accel.HAVE_NUMBA
        devnull.close()
        return len(files), {k: v / len(files) for k, v in tot.items()}
    ds = [load(p) for p in files]
    rc.set_pyrec(d0)
    pcalls, fcalls = [], []
    for d in ds:
        vals = [d[f"in__{x}"] for x in args]
        pcalls.append([rc.pad(v.copy()) if np.ndim(v) else v.item() for v in vals])
        fcalls.append([np.asfortranarray(v.astype(np.int32) if v.dtype == bool else v.copy()) if np.ndim(v)
                       else v.item() for v in vals])
    rc.set_f2py(ext, d0)
    for a in fcalls: f(*a)
    t0 = time.perf_counter()
    for _ in range(nrep):
        for a in fcalls: f(*a)
    out["f2py"] = (time.perf_counter() - t0) / nrep / len(ds)
    for side in ("plain", "numba"):
        accel.USE_NUMBA = side == "numba"
        for a in pcalls: fun(*a)
        t0 = time.perf_counter()
        for _ in range(nrep if side == "numba" else 1):
            for a in pcalls: fun(*a)
        out[side] = (time.perf_counter() - t0) / (nrep if side == "numba" else 1) / len(ds)
    accel.USE_NUMBA = accel.HAVE_NUMBA
    return len(ds), out


# The Fortran's own time per call: a driver linked to the -O3 objects (BUILD/f2py/obj/libyrec.a; generated in
# BUILD/bench-g2), which sets the module scalars tpgrad reads from the first recorded call and calls the routine on
# every recorded input, NREP times, from Fortran.
TPGRAD_ARGS = ["tl", "t", "pl", "p", "d", "rl", "sl", "b", "o", "qdt", "qdp", "qot", "qod", "qcp", "del", "delr",
               "dela", "qdtt", "qdtp", "qat", "qap", "qact", "qacp", "qacr", "qcpt", "qcpp", "vel", "lderiv", "lconv",
               "fpl", "ftl", "teffl", "cmixl"]
TPGRAD_STATE = [("constants_mod", v) for v in ("cln", "clsunl", "cgl", "cdelrl", "cmixl2", "cmixl3", "cc13")] + \
    [("nmlpar_mod", v) for v in ("tgcut", "spotf", "spotx")] + [("dpmix_mod", v) for v in ("iovim", "iov1", "iov2")] + \
    [("nmlpar_mod", v) for v in ("ladov", "lsdepth")]

FDRIVER = {
    "kspline": (12, """      DO K = 1, NREP
      DO I = 1, N
         CALL KSPLINE(A(1,I), A(5,I), A(9,I))
         CHK = CHK + A(10,I)
      ENDDO
      ENDDO"""),
    "ksplint": (13, """      DO K = 1, NREP
      DO I = 1, N
         CALL KSPLINT(A(1,I), A(5,I), A(9,I), A(13,I), Y)
         CHK = CHK + Y
      ENDDO
      ENDDO"""),
    "tpgrad": (33, """      DO K = 1, NREP
      DO I = 1, N
         LD = A(28,I) .NE. 0D0
         CALL TPGRAD(A(1,I),A(2,I),A(3,I),A(4,I),A(5,I),A(6,I),A(7,I),A(8,I),A(9,I),A(10,I),A(11,I),A(12,I),
     &      A(13,I),A(14,I),DL,DR,A(17,I),A(18,I),A(19,I),A(20,I),A(21,I),QT,QP,QR,A(25,I),A(26,I),V,LD,LC,
     &      A(30,I),A(31,I),A(32,I),A(33,I))
         CHK = CHK + DL + V
      ENDDO
      ENDDO"""),
}


def _rows(name, ds):
    if name == "tpgrad":
        return np.array([[float(d[f"in__{k}"]) for k in TPGRAD_ARGS] for d in ds])
    keys = BENCH[name]
    return np.array([np.concatenate([np.ravel(d[f"in__{k}"]).astype(float) for k in keys]) for d in ds])


def bench_fortran(name, ds, nrep):
    import subprocess
    w = os.path.join(BUILD, "bench-g2")
    os.makedirs(w, exist_ok=True)
    rowlen, body = FDRIVER[name]
    state = TPGRAD_STATE if name == "tpgrad" else []
    reals = [v for m, v in state if v not in ("iovim", "iov1", "iov2", "ladov", "lsdepth")]
    uses = [f"      USE {m.upper()}" for m in sorted({m for m, _ in state})]
    src = [f"      PROGRAM BENCH_{name.upper()}"] + uses + [
        "      IMPLICIT NONE",
        "      INTEGER*4 N, NREP, I, K, IST(5)",
        "      INTEGER*8 C0, C1, RATE",
        "      REAL*8, ALLOCATABLE :: A(:,:)",
        "      REAL*8 CHK, Y, DL, DR, QT, QP, QR, V, RS(10)",
        "      LOGICAL*4 LD, LC",
        "      CHARACTER*512 FN",
        "      CALL GET_COMMAND_ARGUMENT(1, FN)",
        "      OPEN(10, FILE=TRIM(FN), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD')",
        "      READ(10) N, NREP, IST, RS"]
    for i, v in enumerate(reals): src.append(f"      {v.upper()} = RS({i + 1})")
    if state:
        src += ["      IOVIM = IST(1)", "      IOV1 = IST(2)", "      IOV2 = IST(3)", "      LADOV = IST(4) .NE. 0",
                "      LSDEPTH = IST(5) .NE. 0"]
    src += [f"      ALLOCATE(A({rowlen}, N))", "      READ(10) A", "      CLOSE(10)", "      CHK = 0D0",
            "      CALL SYSTEM_CLOCK(C0, RATE)", body, "      CALL SYSTEM_CLOCK(C1)",
            "      WRITE(*, '(ES14.6, 1X, ES24.16)') DBLE(C1 - C0) / DBLE(RATE) / DBLE(N) / DBLE(NREP), CHK",
            "      END PROGRAM", ""]
    open(os.path.join(w, f"bench_{name}.f"), "w").write("\n".join(src))
    obj = os.path.join(BUILD, "f2py", "obj")
    exe = os.path.join(w, f"bench_{name}")
    subprocess.run(["gfortran", "-O3", "-ffixed-line-length-none", f"-I{obj}", f"bench_{name}.f", f"-L{obj}",
                    "-lyrec", "-o", exe], cwd=w, check=True)
    d0 = ds[0]
    ist = np.zeros(5, dtype="<i4")
    rs = np.zeros(10)
    if state:
        ist[:] = [int(d0[f"in__dpmix_mod.{v}"]) for v in ("iovim", "iov1", "iov2")] + \
                 [int(bool(d0[f"in__nmlpar_mod.{v}"])) for v in ("ladov", "lsdepth")]
        rs[:len(reals)] = [float(d0[f"in__{m}.{v}"]) for m, v in state if v in reals]
    a = _rows(name, ds)
    with open(os.path.join(w, f"inputs_{name}.bin"), "wb") as f:
        np.array([len(a), nrep], dtype="<i4").tofile(f)
        ist.tofile(f)
        rs.astype("<f8").tofile(f)
        np.ascontiguousarray(a).astype("<f8").tofile(f)     # A(rowlen, N): each row's values together
    out = subprocess.run([exe, os.path.join(w, f"inputs_{name}.bin")], cwd=w, capture_output=True, text=True,
                         check=True).stdout.split()
    return float(out[-2])


# Calls in the whole solar run (gcov), for the projection.
RUN_CALLS = {"kspline": 7349060, "ksplint": 7349060, "tpgrad": 885107, "qatm": 604892, "qenv": 241683,
             "ratext": 231095, "envint": 410}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--m151", action="store_true", help="the recording of every call in model 151")
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    p.add_argument("--check", action="store_true", help="assert as the tests do (exit status 1 on a failure)")
    p.add_argument("--plain", action="store_true", help="also the plain path where Numba runs (to locate a mismatch)")
    p.add_argument("--bench", action="store_true", help="time f2py, plain Python, and Numba")
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS); return
    folder = M151 if a.m151 else None
    global SIDES
    if a.plain: SIDES = ("f2py", "plain", "numba")
    if a.bench:
        for n in a.names:
            calls, t = bench_one(n, folder)
            ds = [load(f) for f in dumps_of(n, folder)] if n in FDRIVER else []
            tf = bench_fortran(n, ds, max(1, 2000000 // len(ds))) if n in FDRIVER else t["f2py"]
            tag = "" if n in FDRIVER else " (f2py)"
            print(f"{n:10s} {calls:6d} calls: Fortran{tag} {tf * 1e6:8.3f} us, f2py {t['f2py'] * 1e6:8.3f} us, "
                  f"plain {t['plain'] * 1e6:8.2f} us, Numba {t['numba'] * 1e6:8.3f} us, Numba/Fortran "
                  f"{t['numba'] / tf:6.1f}")
            if n in RUN_CALLS:
                k = RUN_CALLS[n]
                print(f"{'':10s} run ({k} calls): Fortran {tf * k:.2f} s, plain {t['plain'] * k:.0f} s, "
                      f"Numba {t['numba'] * k:.2f} s")
        return
    if a.check:
        for n in a.names: check(n, folder)
        print("ok"); return
    print(f"{'routine':10s} {'side':6s} {'calls':>6s} {'outputs':>8s} {'differ':>6s} {'max abs':>10s} "
          f"{'max rel':>10s} {'s':>6s}")
    for n in a.names:
        t0 = time.time()
        worst, cross, calls, problems, ident = replay(n, folder, a.max or None, sides=SIDES)
        for side, res in list(worst.items()) + [("py-f2py", cross)]:
            bad = {k: v for k, v in res.items() if v[0] != 0}
            mabs = max((v[0] for v in res.values() if isinstance(v[0], float)), default=0.0)
            mrel = max((v[1] for v in res.values() if isinstance(v[1], float)), default=0.0)
            print(f"{n:10s} {side:6s} {calls:6d} {len(res):8d} {len(bad):6d} {mabs:10.3g} {mrel:10.3g} "
                  f"{time.time() - t0:6.1f}")
            for k, v in sorted(bad.items())[:8]: print(f"      {k}: {v[0]!s:.60}, {v[1]!s:.60}")
        if not ident: print("      Numba and plain Python differ")
        for x in problems[:6]: print("      " + x)


if __name__ == "__main__":
    main()
