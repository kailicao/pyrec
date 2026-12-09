"""Tests of eqstat, eqstat2, and the equations of state it calls besides OPAL 2006 (Saha, SCV, the relativistic gas),
on arrays recorded from YREC's solar sample case.

As tests/test_eos06.py does for the OPAL 2006 block: each recorded call (scripts/record_calls.py --set eos2;
build/record/eos2/dumps, a cache out of git) is replayed through the translated routine, with its module variables set
from the dump, in plain Python and with the Numba kernels (accel.USE_NUMBA), and every output is compared with what the
Fortran gave: the scalar arguments the routine sets, the arrays it changes, and every module variable recorded (an
output not recorded as changed must keep its input value; NaNs agree only at the same places). The two Python runs must
agree with each other to the last bit. The large tables a dump leaves out (record_calls.py's ~VAR) are taken from the
first recorded call of the same routine in the same model. With --f2py, each dump is also replayed through the Fortran
file isolated by f2py (scripts/build_f2py.sh), which checks that the dump holds everything the routine reads.

    python -m pytest tests/test_eqstat.py        # skips if build/record/eos2/dumps is absent
    python tests/test_eqstat.py [--f2py] [--coverage] [--bench] [NAME ...]

The recordings (docs/checks/replays-eos.md, `eqstat`, `eqstat2`, and the other equations of state), from pyrec's
folder:
    L='~xz,t6list,esk,esk2,epl,tablex,tabley,smix,tablez,tablenv,dtable'
    X='+aeos06_mod+eeeos06_mod+eos06misc_mod+scveos_mod+debhu_mod+ccr_mod'
    python scripts/record_calls.py --set eos2 build 'setscv@2' scveos_mod debhu_mod ccr_mod "eqstat$X@50,113$L" \\
        "eqstat2$X@50,113$L" 'eqsaha@50,97' 'eqrelv+debhu_mod+ccr_mod@50,53~dtable' \\
        'eqscve@50,97~tablex,tabley,smix,tablez,tablenv' 'eqscvg@50,83~tablex,tabley,smix,tablez,tablenv' \\
        'mu@50,113' --models 0,23,30,60,100,150,200,240,270,289
    python scripts/record_calls.py --set eos2 run
    python scripts/record_calls.py --set eos2seq build 'eqsaha@100000,1' "eqstat2$X@100000,1$L" \
        "eqstat$X@100000,1$L" --models 0,22,23
    python scripts/record_calls.py --set eos2seq run
    python scripts/record_calls.py --set eos2st build "eqstat+*@100000,1$L" --models 0,22,23
    python scripts/record_calls.py --set eos2st run

eqsaha keeps its solution (E, SAHEX1, SAHEX2; SAVE) as the next call's starting guess, which a dump cannot hold (nor
f2py reach), so eqsaha, and eqstat2 and eqstat, which call it, are compared with the Fortran on eos2seq: every call
from the start of the run (models 0, the setup; 22, the starting model's pass; 23, the first model), replayed in
order from the DATA values. On the ten models of eos2, eqsaha and eqstat2 are run plain and with Numba from the same
starting guess, and the two compared. eqstat is recorded on its own (eos2st) with every module its callees use (+*):
it does not use comp_mod itself, so eos2's and eos2seq's recordings of it leave out the composition eqstat2 reads.
"""

import glob
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
DUMPS = os.path.join(BUILD, "record", "eos2", "dumps")
SEQ = os.path.join(BUILD, "record", "eos2seq", "dumps")    # every call of the setup and models 22 and 23, in order
SEQ_EQSTAT = os.path.join(BUILD, "record", "eos2st", "dumps")   # the same for eqstat, with its callees' modules
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))
sys.path.insert(0, HERE)

import record_calls as rc  # noqa: E402
from conftest import PLAIN, QUICK, quick_subset  # noqa: E402  (the quick tier: PYREC_QUICK=1)
import test_eos06 as T  # noqa: E402
from pyrec.support import accel  # noqa: E402
from pyrec.support import layout  # noqa: E402

LEAN = {"xz", "t6list", "esk", "esk2", "epl", "tablex", "tabley", "smix", "tablez", "tablenv", "dtable"}
_EQ = ["t", "p", "dl", "d", "beta", "betai", "beta14", "rmu", "amu", "emu", "eta", "qdt", "qdp", "qcp", "dela",
       "qdtt", "qdtp", "qat", "qap", "qcpt", "qcpp", "ksaha"]
_SCV = ["dl", "d", "qdt", "qdp", "qcp", "dela", "lcalc"]
# Each routine: its source file, and what the translated function returns, in order (scalar arguments it sets).
ROUTINES = {
    "setscv": ("setscv", []),
    "mu": ("mu", ["rmu", "amu", "emu"]),
    "eqrelv": ("eqrelv", ["dl", "d", "eta", "qdt", "qdp", "qcp", "dela", "qdtt", "qdtp", "qat", "qap", "qcpt",
                          "qcpp"]),
    "eqsaha": ("eqsaha", ["dl", "d", "rmu", "emu", "qdt", "qdp", "qcp", "dela", "qdtt", "qdtp", "qat", "qap", "qcpt",
                          "qcpp", "ksaha"]),
    "eqscvg": ("eqscvg", _SCV),
    "eqscve": ("eqscve", _SCV),
    "eqstat2": ("eqstat2", _EQ),
    "eqstat": ("eqstat", _EQ),
}
ORDER = ["setscv", "mu", "eqrelv", "eqsaha", "eqscvg", "eqscve", "eqstat2", "eqstat"]


def have_dumps():
    return bool(glob.glob(os.path.join(DUMPS, "eqstat2_m*.npz")))


def dumps_of(name, folder=None):
    return sorted(glob.glob(os.path.join(folder or DUMPS, f"{name}_m*.npz")))


def arg_names(name):
    routines, _ = rc.parse_pyf(os.path.join(BUILD, "f2py", ROUTINES[name][0], "orig.pyf"))
    kind, args, _, _ = routines[name]
    return [a for a in args if not a.startswith("e__e")], kind


def lean_inputs(path):
    """The large variables of a dump's model: those of the first recorded call of the routine in that model."""
    base = os.path.basename(path)
    first = sorted(glob.glob(os.path.join(os.path.dirname(path), base[:base.rindex("_")] + "_*.npz")))[0]
    d = T.load(first)
    return {k[4:]: v for k, v in d.items() if k.startswith("in__") and k[4:].split(".")[-1] in LEAN}


# --- pyrec ---------------------------------------------------------------------------------------------------------

def run_pyrec(name, d, use_numba):
    """Call the translated routine on dump d (its module variables set beforehand); {name: value} of what it gave."""
    file, returns = ROUTINES[name]
    args, kind = arg_names(name)
    fun = getattr(layout.module(file), name)
    accel.USE_NUMBA = use_numba
    vals = [d[f"in__{a}"] for a in args]
    pargs = [rc.pad(v.copy()) if np.ndim(v) else v.item() for v in vals]
    r = fun(*pargs)
    r = r if isinstance(r, tuple) else (r,) if returns else ()
    got = dict(zip(returns, r))
    for a, v in zip(args, pargs):
        if np.ndim(v): got[a] = rc.unpad(v)
    for k in d:
        if k.startswith("in__") and "." in k:
            got[k[4:]] = np.array(T.get_module(k[4:]))
    return got


# --- f2py ----------------------------------------------------------------------------------------------------------

_ext = {}


def ext_of(name):
    file = ROUTINES[name][0]
    if file not in _ext:
        w = os.path.join(BUILD, "f2py", file)
        sys.path.insert(0, w)
        _ext[file] = importlib.import_module(f"{file}_f2py")
        sys.path.pop(0)
    return _ext[file]


def run_f2py(name, d):
    ext = ext_of(name)
    args, kind = arg_names(name)
    for k, v in d.items():
        if k.startswith("in__") and "." in k:
            T._set_f2py(ext, k[4:], v)
    vals = [d[f"in__{a}"] for a in args]
    fargs = [np.asfortranarray(v.copy()) if np.ndim(v) else v.item() for v in vals]
    r = getattr(ext, name)(*fargs)
    r = r if isinstance(r, tuple) else (r,) if r is not None else ()
    got = {}
    if kind == "function": got["result"] = r[0]; r = r[1:]
    r = iter(r)                                         # the scalars, in order (arrays are changed in place)
    for a, v in zip(args, fargs):
        got[a] = v if np.ndim(v) else next(r)
    for k in d:
        if k.startswith("in__") and "." in k:
            mod, var = k[4:].split(".")
            if hasattr(ext, mod): got[k[4:]] = np.array(getattr(getattr(ext, mod), var))
    return got


# --- The replays ---------------------------------------------------------------------------------------------------

STATEFUL = {"eqsaha", "eqstat2", "eqstat"}     # through eqsaha's SAVE'd starting guess


_cache = {}


def replay_cached(name, use_numba):
    """replay(name, use_numba) on the default recording, once per process (the ordered recordings take minutes)."""
    if (name, use_numba) not in _cache:
        _cache[(name, use_numba)] = replay(name, use_numba)
    return _cache[(name, use_numba)]


def replay(name, use_numba, f2py=False, limit=None, folder=None, before=None):
    """Replay every recorded call of `name`; ({output: worst (abs, rel)}, calls, [problems], [results per call]).
    eqsaha, eqstat2, and eqstat are replayed from eos2seq unless another folder is given, eqsaha's starting guess
    reset to its DATA values first (for f2py, the extension must not have run before in the process)."""
    if folder is None and name in STATEFUL:
        folder = SEQ_EQSTAT if name == "eqstat" else SEQ
    if not f2py:
        from pyrec._translated.eos import eqsaha
        eqsaha.sv[:] = (0.1, 0.0, 0.0)
    files = dumps_of(name, folder)
    files = files[:limit] if limit else quick_subset(files, prefix=folder in (SEQ, SEQ_EQSTAT))
    worst, problems, outs, model, last = {}, [], [], None, {}
    for f in files:
        d = T.load(f)
        if d["meta"][0] != model:                      # the large tables of this model, set once
            model = d["meta"][0]
            for k, v in lean_inputs(f).items():
                if f2py: T._set_f2py(ext_of(name), k, v)
                else: T.set_module(*k.split("."), v)
        exp = T.expected(d)
        if before: before(d)
        if f2py:
            got = run_f2py(name, d)
        else:
            for k, v in d.items():
                if k.startswith("in__") and "." in k and not (k in last and _equal(last[k], v)):
                    T.set_module(*k[4:].split("."), v)
                    last[k] = v
            try:
                got = run_pyrec(name, d, use_numba)
            except SystemExit as e:
                problems.append(f"{os.path.basename(f)}: SystemExit {e}"); continue
            returns = ROUTINES[name][1]
            args = arg_names(name)[0]
            outs.append({k: v for k, v in got.items()                # what the call set (for plain vs Numba)
                         if k in returns or k in args or f"out__{k}" in d})
            for a in arg_names(name)[0]:
                if f"out__{a}" in d and np.ndim(d[f"out__{a}"]) == 0 and a not in returns:
                    problems.append(f"{os.path.basename(f)}: the Fortran sets {a}, which pyrec does not return")
        for k, v in compare(got, exp).items():
            worst[k] = max(worst.get(k, (0.0, 0.0)), v)
            if v[0] != 0 or f"out__{k}" in d:          # the module may now hold another value: set it again
                last.pop(f"in__{k}", None)
    return worst, len(files), problems, outs


def _equal(a, b):
    """The same value (NaNs at the same places count as equal: they were set from a dump)."""
    return np.array_equal(a, b, equal_nan=np.asarray(a).dtype.kind == "f" and np.asarray(b).dtype.kind == "f")


def compare(got, exp):
    """T.compare, with a fast path for values that agree exactly (NaNs and the rest go to rc.diff)."""
    res = {}
    for k, e in exp.items():
        if k not in got:
            continue
        g = got[k]
        if isinstance(g, (bool, np.bool_)) or (np.ndim(e) == 0 and np.asarray(e).dtype == bool):
            g, e = int(bool(g)), int(bool(e))
        if np.ndim(g) == 0 and np.ndim(e) == 0:
            res[k] = (0.0, 0.0) if g == e else rc.diff(g, e)
        else:
            res[k] = (0.0, 0.0) if np.shape(g) == np.shape(e) and np.array_equal(g, e) else rc.diff(g, e)
    return res


def summary(res):
    worst, n, problems, _ = res
    bad = {k: v for k, v in worst.items() if v[0] != 0}
    return n, len(worst), bad, problems


KERNELS = ["mu", "eqrelv", "eqsaha", "eqscvg", "eqscve", "eqstat2", "eqstat"]

try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/eos2/dumps (record_calls.py)")
    paths = (False, True) if PLAIN or not accel.HAVE_NUMBA else (True,)     # Numba only, unless PYREC_PLAIN=1
    params = [(n, u) for n in ORDER for u in ((False,) if n == "setscv" else paths)]
    plain_only = pytest.mark.skipif(not PLAIN, reason="the plain path: PYREC_PLAIN=1")

    @skip
    @pytest.mark.parametrize("name,use_numba", params)
    def test_against_fortran(name, use_numba):
        if use_numba and not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        if name in STATEFUL and not dumps_of(name, SEQ_EQSTAT if name == "eqstat" else SEQ):
            pytest.skip("no recording from the start of the run (record_calls.py --set eos2seq)")
        n, ncomp, bad, problems = summary(replay_cached(name, use_numba))
        assert n > 0 and ncomp > 0
        assert not problems, problems[:5]
        assert not bad, bad

    def _same(plain, fast):
        assert len(plain) == len(fast)
        for p, q in zip(plain, fast):
            for k in p:
                assert np.array_equal(np.asarray(p[k]), np.asarray(q[k]), equal_nan=True), k

    @skip
    @plain_only
    @pytest.mark.parametrize("name", KERNELS)
    def test_numba_equals_plain(name):
        """Plain and Numba agree to the last bit, each also agreeing with the Fortran."""
        if not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        wp, _, _, plain = replay_cached(name, False)
        wf, _, _, fast = replay_cached(name, True)
        assert not {k: v for k, v in wp.items() if v[0] != 0} and not {k: v for k, v in wf.items() if v[0] != 0}
        _same(plain, fast)

    @skip
    @plain_only
    @pytest.mark.parametrize("name", ["eqsaha", "eqstat2"])
    def test_numba_equals_plain_ten_models(name):
        """eqsaha and eqstat2 at the ten models: plain and Numba from the same starting guess of eqsaha
        (its DATA values, set before each call), compared with each other (the Fortran's guess is not recorded)."""
        if not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        from pyrec._translated.eos import eqsaha

        def reset(d):
            eqsaha.sv[:] = (0.1, 0.0, 0.0)
        _, n, problems, plain = replay(name, False, folder=DUMPS, before=reset)
        _, _, _, fast = replay(name, True, folder=DUMPS, before=reset)
        assert n > (0 if QUICK else 300) and not problems
        _same(plain, fast)

    @skip
    @pytest.mark.parametrize("use_numba", paths)
    def test_nan_control(use_numba):
        """The control: a NaN put into the SCV tables must make the replay of eqscvg fail."""
        def nan_tables(d):
            for k in list(d):
                if k.startswith("in__scveos_mod.table"):
                    d[k] = np.full_like(d[k], np.nan)
        n, ncomp, bad, problems = summary(replay("eqscvg", use_numba, limit=5, before=nan_tables))
        assert bad and max(v[0] for v in bad.values()) == np.inf
except ImportError:  # run as a script without pytest
    pass


# --- Coverage ------------------------------------------------------------------------------------------------------

def coverage(names):
    """Lines of each pyrec routine's file run by the plain replays (sys.settrace), and those not run."""
    import inspect
    hit = {}

    def tracer(frame, event, arg):
        f = frame.f_code.co_filename
        if "/pyrec/_translated/" in f:  # the routines' modules
            hit.setdefault(f, set()).add(frame.f_lineno)
            return tracer
        return None
    sys.settrace(tracer)
    try:
        for n in names:
            replay(n, False)
    finally:
        sys.settrace(None)
    for n in names:
        mod = layout.module(ROUTINES[n][0])
        path = inspect.getsourcefile(mod)
        src = open(path).read().split("\n")
        fun = getattr(mod, n)
        lines, start = inspect.getsourcelines(fun)
        code = [start + i for i, l in enumerate(lines) if l.strip() and not l.strip().startswith(("#", '"""'))]
        not_run = [ln for ln in code if ln not in hit.get(path, set())]
        print(f"{n:8s} {len(not_run)} of {len(code)} lines not run: {not_run}")
        del src


# --- Benchmarks ----------------------------------------------------------------------------------------------------

def bench(folder=None):
    """Per-call times of eqstat2 (and eqstat) on the recorded inputs: plain Python and Numba (the Fortran is timed
    by tests/bench_eqstat.f, below)."""
    import time
    from pyrec._translated.eos.eqstat2 import eqstat2
    from pyrec._translated.eos import eqsaha
    files = dumps_of("eqstat2", folder or SEQ)
    rows, model = [], None
    for f in files:
        d = T.load(f)
        if d["meta"][0] != model:
            model = d["meta"][0]
            lean = lean_inputs(f)
        rows.append({**{f"in__{k}": v for k, v in lean.items()}, **d})
    args, _ = arg_names("eqstat2")
    res = {}
    for use_numba in (True, True, False):
        accel.USE_NUMBA = use_numba
        eqsaha.sv[:] = (0.1, 0.0, 0.0)
        best = None
        for _ in range(1 if not use_numba else 3):
            el = 0.0
            for d in rows:
                for k, v in d.items():
                    if k.startswith("in__") and "." in k and (k[4:].split(".")[-1] not in LEAN or d is rows[0]):
                        T.set_module(*k[4:].split("."), v)
                pargs = [rc.pad(d[f"in__{a}"].copy()) if np.ndim(d[f"in__{a}"]) else d[f"in__{a}"].item()
                         for a in args]
                t0 = time.perf_counter()
                eqstat2(*pargs)
                el += time.perf_counter() - t0
            best = el if best is None else min(best, el)
        res["numba" if use_numba else "plain"] = best / len(rows)
    return res, len(rows)


def main():
    import argparse
    import time
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--f2py", action="store_true", help="also replay through the f2py extensions")
    p.add_argument("--coverage", action="store_true", help="list the pyrec lines the replays do not run")
    p.add_argument("--ten", action="store_true", help="eqsaha and eqstat2 at the ten models (not in order)")
    p.add_argument("--bench", action="store_true", help="time eqstat2, plain Python and Numba")
    p.add_argument("names", nargs="*", default=ORDER)
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS); return
    folder = DUMPS if a.ten else None
    if a.bench:
        res, n = bench(folder)
        print(f"eqstat2, {n} calls: plain {res['plain'] * 1e6:.1f} us, Numba {res['numba'] * 1e6:.2f} us")
        return
    sides = [("plain", False, False)] + ([("numba", True, False)] if accel.HAVE_NUMBA else [])
    if a.f2py: sides.append(("f2py", False, True))
    print(f"{'routine':8s} {'side':6s} {'calls':>6s} {'outputs':>8s} {'differ':>6s} {'max abs':>10s} "
          f"{'max rel':>10s} {'s':>6s}")
    for n in a.names:
        for side, nb, f2 in sides:
            if n == "setscv" and nb: continue
            t0 = time.time()
            res = replay(n, nb, f2, folder=folder)
            calls, ncomp, bad, problems = summary(res)
            mabs = max((v[0] for v in res[0].values()), default=0.0)
            mrel = max((v[1] for v in res[0].values()), default=0.0)
            print(f"{n:8s} {side:6s} {calls:6d} {ncomp:8d} {len(bad):6d} {mabs:10.3g} {mrel:10.3g} "
                  f"{time.time() - t0:6.1f}")
            for k, v in sorted(bad.items())[:8]: print(f"      {k}: abs {v[0]:.3g}, rel {v[1]:.3g}")
            for x in problems[:5]: print("      " + x)
    if a.coverage: coverage([n for n in a.names if n != "setscv"])


if __name__ == "__main__":
    main()
