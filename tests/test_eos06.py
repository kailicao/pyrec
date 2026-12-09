"""Tests of the OPAL 2006 equation of state (the EOS block) on arrays recorded from YREC's solar sample case.

Each recorded call (scripts/record_calls.py; build/record/dumps, a cache out of git) is replayed through the translated
routine, with its module variables set from the dump, in plain Python and with the Numba kernels (accel.USE_NUMBA), and
every output is compared with what the Fortran gave: the routine's value, its alternate return, the scalar arguments it
sets, the arrays it changes, and every module variable recorded (an output not recorded as changed must keep its input
value). The two Python runs must agree with each other to the last bit. The tables the routines read are set once, from
the recorded call of seteos06 (the state after readcoeos06), and the large ones a dump leaves out (record_calls.py's
~VAR) are taken from there. With --f2py, each dump is also replayed through the Fortran file isolated by f2py
(scripts/build_f2py.sh), which checks that the dump holds everything the routine reads.

    python -m pytest tests/test_eos06.py        # skips if build/record/dumps is absent
    python tests/test_eos06.py [--f2py] [--coverage] [--max N]   # a table of the largest differences

The recordings are made by (docs/checks/replays-eos.md, OPAL 2006):
    python scripts/record_calls.py build 'seteos06@1' aeos06_mod eeeos06_mod eos06misc_mod \\
        'esac06@200,149~xz,t6list,esk,esk2,epl' 't6rinteos06@40,1999~xz,t6list,esk2' 'quadeos06:t6rinteos06@12' \\
        'gmass06@50,601' 'radsub06@50,113' 'rhoofp06+eeeos06_mod@50,113~xz,t6list,esk,esk2,epl' \\
        'oeqos06+aeos06_mod+eeeos06_mod+comp_mod@50,113~xz,t6list,esk,esk2,epl' \\
        'eqbound06@50,113~xz,t6list,esk,esk2' --models 0,23,30,60,100,150,200,240,270,289
    python scripts/record_calls.py run
"""

import glob
import importlib
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
YREC = os.environ.get("YREC", os.path.join(PROJ, "yrec"))
DUMPS = os.path.join(BUILD, "record", "dumps")
STEP150 = os.path.join(BUILD, "record", "step150", "dumps")   # every oeqos06 and eqbound06 call of model 150
EOSFILE = os.path.join(YREC, "input", "eos", "opal2006", "EOSOPAL06Z0.016492")
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402  (the quick tier: PYREC_QUICK=1)
from pyrec.support import accel  # noqa: E402
from pyrec.support import layout  # noqa: E402

# Each routine: its source file, and what the translated function returns, in order ('result': a FUNCTION's
# value; 'alt': the alternate return; the other names are scalar arguments the routine sets).
ROUTINES = {
    "seteos06": ("esac06", []),
    "esac06": ("esac06", ["alt"]),
    "t6rinteos06": ("t6rinteos06", []),
    "quadeos06": ("quadeos06", ["result"]),
    "gmass06": ("gmass06", ["result", "amoles", "eground", "fracz"]),
    "radsub06": ("radsub06", []),
    "rhoofp06": ("rhoofp06", ["result"]),
    "oeqos06": ("oeqos06", ["t", "p", "d10", "d", "beta", "betai", "beta14", "rmu", "amu", "emu", "qdt", "qdp",
                            "qcp", "dela", "alt"]),
    "eqbound06": ("eqbound06", ["fac", "ltab", "lramp"]),
}


def have_dumps():
    return bool(glob.glob(os.path.join(DUMPS, "seteos06_m*.npz")))


def dumps_of(name, folder=None):
    return sorted(glob.glob(os.path.join(folder or DUMPS, f"{name}_m*.npz")))


def load(path):
    with np.load(path) as d:
        return dict(d)


def arg_names(name):
    routines, _ = rc.parse_pyf(os.path.join(BUILD, "f2py", ROUTINES[name][0], "orig.pyf"))
    kind, args, _, _ = routines[name]
    return [a for a in args if not a.startswith("e__e")], kind, any(a.startswith("e__e") for a in args)


def expected(d):
    """{name: value} the Fortran left: every recorded variable's output, or its input where it did not change."""
    exp = {k[4:]: v for k, v in d.items() if k.startswith("in__")}
    exp.update({k[5:]: v for k, v in d.items() if k.startswith("out__")})
    return exp


_tables = None


def tables():
    """The EOS modules' state after setup (seteos06, which reads the tables): {'module.var': value}."""
    global _tables
    if _tables is None:
        d = load(dumps_of("seteos06")[0])
        _tables = {k: v for k, v in expected(d).items() if "." in k}
    return _tables


# --- pyrec ---------------------------------------------------------------------------------------------------------

def set_module(mod, var, val):
    """A module variable of pyrec set from a recorded (unpadded) value, an array in place where it can be."""
    m = layout.module(mod)
    if np.ndim(val) == 0:
        setattr(m, var, val.item() if hasattr(val, "item") else val)
        return
    p = rc.pad(val)
    cur = getattr(m, var, None)
    if isinstance(cur, np.ndarray) and cur.shape == p.shape:
        cur[...] = p
    else:
        setattr(m, var, p.astype(float) if p.dtype.kind == "f" else p.astype(int))


def get_module(key):
    mod, var = key.split(".")
    return rc.unpad(getattr(layout.module(mod), var))


_base_set = set()


def set_state(d, base=True):
    """Set the translated modules from dump d (its inputs), after the tables (once per process)."""
    if base and "tables" not in _base_set:
        for k, v in tables().items():
            set_module(*k.split("."), v)
        _base_set.add("tables")
    for k, v in d.items():
        if k.startswith("in__") and "." in k:
            set_module(*k[4:].split("."), v)


def run_pyrec(name, d, use_numba):
    """Call the translated routine on dump d; {name: value} of everything it gave, unpadded."""
    file, returns = ROUTINES[name]
    args, kind, alt = arg_names(name)
    fun = getattr(layout.module(file), name)
    accel.USE_NUMBA = use_numba
    vals = [d[f"in__{a}"] for a in args]
    pargs = [rc.pad(v.copy()) if np.ndim(v) else v.item() for v in vals]
    r = fun(*pargs)
    r = r if isinstance(r, tuple) else (r,) if returns else ()
    got = {}
    for n, v in zip(returns, r):
        got[n] = int(bool(v)) if n == "alt" else v
    for a, v in zip(args, pargs):
        if np.ndim(v): got[a] = rc.unpad(v)
    for k in d:
        if k.startswith("in__") and "." in k:
            got[k[4:]] = np.array(get_module(k[4:]))
    return got


def compare(got, exp, keys=None):
    """{name: (abs, rel)} for every name in both (or in keys)."""
    res = {}
    for k in (keys if keys is not None else exp):
        if k not in got:
            continue
        g, e = got[k], exp[k]
        if isinstance(g, (bool, np.bool_)) or (np.ndim(e) == 0 and np.asarray(e).dtype == bool):
            g, e = int(bool(g)), int(bool(e))
        res[k] = rc.diff(g, e)
    return res


# --- f2py ----------------------------------------------------------------------------------------------------------

_ext = {}


def ext_of(name):
    file = ROUTINES[name][0]
    if file not in _ext:
        w = os.path.join(BUILD, "f2py", file)
        sys.path.insert(0, w)
        _ext[file] = importlib.import_module(f"{file}_f2py")
        sys.path.pop(0)
        for k, v in tables().items():                 # the tables, in this extension's own copy of the modules
            _set_f2py(_ext[file], k, v)
    return _ext[file]


def _set_f2py(ext, key, val):
    mod, var = key.split(".")
    if not hasattr(ext, mod):
        return False
    m = getattr(ext, mod)
    if np.ndim(val): getattr(m, var)[...] = val
    else: setattr(m, var, val)
    return True


def run_f2py(name, d, before=None):
    ext = ext_of(name)
    args, kind, alt = arg_names(name)
    for k, v in d.items():
        if k.startswith("in__") and "." in k:
            _set_f2py(ext, k[4:], v)
    if before: before(ext)
    vals = [d[f"in__{a}"] for a in args]
    fargs = [np.asfortranarray(v.copy()) if np.ndim(v) else v.item() for v in vals]
    r = getattr(ext, f"{name}_alt" if alt else name)(*fargs)
    r = r if isinstance(r, tuple) else (r,)
    got = {}
    if kind == "function": got["result"] = r[0]; r = r[1:]
    if alt: got["alt"] = int(r[-1]); r = r[:-1]
    scal = [a for a in args]
    for i, a in enumerate(scal):
        got[a] = fargs[i] if np.ndim(fargs[i]) else r[i]
    for k in d:
        if k.startswith("in__") and "." in k:
            mod, var = k[4:].split(".")
            if hasattr(ext, mod): got[k[4:]] = np.array(getattr(getattr(ext, mod), var))
    return got


# --- The tests -----------------------------------------------------------------------------------------------------

def replay(name, use_numba, f2py=False, limit=None, folder=None):
    """Replay every recorded call of `name`; ({output: worst (abs, rel)}, calls, [problems], [results per call])."""
    files = dumps_of(name, folder)[:limit] if limit else quick_subset(dumps_of(name, folder))
    worst, problems, outs = {}, [], []
    for f in files:
        d = load(f)
        exp = expected(d)
        if f2py:
            got = run_f2py(name, d)
        else:
            set_state(d)
            try:
                got = run_pyrec(name, d, use_numba)
            except SystemExit as e:
                problems.append(f"{os.path.basename(f)}: SystemExit {e}"); continue
            outs.append(got)
            _, returns = ROUTINES[name]
            for a in arg_names(name)[0]:
                if f"out__{a}" in d and np.ndim(d[f"out__{a}"]) == 0 and a not in returns:
                    problems.append(f"{os.path.basename(f)}: the Fortran sets {a}, which pyrec does not return")
        for k, v in compare(got, exp).items():
            worst[k] = max(worst.get(k, (0.0, 0.0)), v)
    return worst, len(files), problems, outs


def replay_seteos06(use_numba=False, f2py=False):
    """seteos06 reads the tables from the file (unit IOPALE): from a fresh state, as at the start of the run."""
    d = load(dumps_of("seteos06")[0])
    exp = expected(d)
    iopale = int(load(dumps_of("esac06")[0])["in__iounits_mod.iopale"])   # set by parmin (49)
    if f2py:
        ext = ext_of("seteos06")
        for k, v in d.items():
            if k.startswith("in__") and "." in k: _set_f2py(ext, k[4:], v)
        ext.iounits_mod.iopale = iopale
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as t:
            os.chdir(t)
            os.symlink(EOSFILE, f"fort.{iopale}")   # the unit's default file
            try:
                ext.seteos06()
            finally:
                os.chdir(cwd)
        got = {k[4:]: np.array(getattr(getattr(ext, k[4:].split(".")[0]), k[4:].split(".")[1]))
               for k in d if k.startswith("in__") and "." in k}
    else:
        from pyrec._translated.io import iounits_mod
        from pyrec._translated.eos.esac06 import seteos06
        set_state(d, base=False)
        iounits_mod.iopale = iopale
        iounits_mod.open(iopale, EOSFILE, status="OLD")
        seteos06()
        got = {k[4:]: np.array(get_module(k[4:])) for k in d if k.startswith("in__") and "." in k}
    return compare(got, exp), 1, [], []


def replay_quadeos06(use_numba=False, f2py=False):
    """quadeos06 keeps its abscissa factors between calls (SAVE): its calls, recorded inside t6rinteos06's, are
    replayed in order, each window starting with a call that fills the cache (ic = 0). The Numba version is the
    kernel the other kernels call, given the cache as arrays."""
    from pyrec._translated.eos import quadeos06 as qm
    worst = {}
    files = quick_subset(dumps_of("quadeos06"), prefix=True)       # windows in order, from the first
    if f2py:
        ext = ext_of("quadeos06")
    for f in files:
        d = load(f)
        a = [d[f"in__{x}"].item() for x in ("ic", "i", "x", "y1", "y2", "y3", "x1", "x2", "x3")]
        if f2py:
            r = ext.quadeos06(*a)[0]
        elif use_numba and accel.HAVE_NUMBA:
            r = qm._quadeos06_nb(*a, qm.xx12, qm.xx13, qm.xx23, qm.xx1sq, qm.xx1pxx2)
        else:
            r = qm.quadeos06(*a)
        v = rc.diff(r, d["out__result"])
        worst["result"] = max(worst.get("result", (0.0, 0.0)), v)
    return worst, len(files), [], []


def run_one(name, use_numba=False, f2py=False, folder=None):
    if name == "seteos06": return replay_seteos06(use_numba, f2py)
    if name == "quadeos06": return replay_quadeos06(use_numba, f2py)
    return replay(name, use_numba, f2py, folder=folder)


# --- A chain of esac06 calls whose last one fails --------------------------------------------------------------------

SCALARS = ["aeos06_mod.mf", "aeos06_mod.midx"] + [f"eos06misc_mod.{v}" for v in
                                                  ("l1", "l2", "l3", "l4", "k1", "k2", "k3", "k4", "ip", "iq")]


def chained_failure(name, side):
    """rhoofp06 or oeqos06 on a recorded call, with the tables emptied (1e35, as in the table's empty region) at
    the density of rhoofp06's second call of esac06, so that the first call succeeds and the second takes the
    alternate return at label 65: the module scalars must then keep what the Fortran leaves (the second call's
    indices, the first call's esact). The module scalars start at a sentinel (-7). Returns {name: value}, or None
    if no recorded call has the two densities' stencils apart."""
    from pyrec._translated.eos import aeos06_mod
    from pyrec._translated.eos import rhoofp06 as rmod
    for f in dumps_of(name)[1:40]:
        d = load(f)
        set_state(d)
        dens = []
        real = rmod.esac06
        rmod.esac06 = lambda x, t6, r, io, ir: (dens.append(r), real(x, t6, r, io, ir))[1]
        accel.USE_NUMBA = False
        try:
            run_pyrec(name, d, False)
        finally:
            rmod.esac06 = real
        if len(dens) < 3:
            continue
        rho = tables()["aeos06_mod.rho"]
        i1, i2 = (int(np.searchsorted(rho, r)) + 1 for r in dens[:2])    # ihi of esac06's bisection (1-based)
        if abs(i2 - i1) < 4 or not 3 <= i2 <= NR_ - 2:
            continue
        xz = tables()["aeos06_mod.xz"].copy()
        xz[:, :, :, i2 - 3:i2 + 1] = 1.0e35                             # columns i2-2 ... i2+1 (1-based)
        break
    else:
        return None
    if side == "f2py":
        def before(ext):
            ext.aeos06_mod.xz[...] = xz
            for k in SCALARS: _set_f2py(ext, k, -7)
            ext.eos06misc_mod.esact = -7.0
        try:
            got = run_f2py(name, d, before)
        finally:
            ext_of(name).aeos06_mod.xz[...] = tables()["aeos06_mod.xz"]
    else:
        set_state(d)
        keep = aeos06_mod.xz
        aeos06_mod.xz = rc.pad(xz)
        for k in SCALARS: set_module(*k.split("."), np.int32(-7))
        set_module("eos06misc_mod", "esact", np.float64(-7.0))
        try:
            got = run_pyrec(name, d, side == "numba")
        finally:
            aeos06_mod.xz = keep
    return {k: np.asarray(got[k]) for k in SCALARS + ["eos06misc_mod.esact", "eos06misc_mod.eos"]
            + (["result"] if name == "rhoofp06" else ["alt", "d"])}


NR_ = 169


def summary(res):
    worst, n, problems, _ = res
    bad = {k: v for k, v in worst.items() if v[0] != 0}
    return n, len(worst), bad, problems


ORDER = ["seteos06", "quadeos06", "gmass06", "radsub06", "t6rinteos06", "esac06", "eqbound06", "rhoofp06", "oeqos06"]

try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/dumps (record_calls.py)")
    paths = (False, True) if PLAIN or not accel.HAVE_NUMBA else (True,)     # Numba only, unless PYREC_PLAIN=1
    params = [(n, u, None) for n in ORDER for u in ((False,) if n == "seteos06" else paths)]
    plain_only = pytest.mark.skipif(not PLAIN, reason="the plain path: PYREC_PLAIN=1")
    params += [(n, u, "step150") for n in ("oeqos06", "eqbound06") for u in paths]

    @skip
    @pytest.mark.parametrize("name,use_numba,recording", params)
    def test_against_fortran(name, use_numba, recording):
        if use_numba and not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        if recording and not dumps_of(name, STEP150):
            pytest.skip("no recording of model 150 (record_calls.py --set step150)")
        n, ncomp, bad, problems = summary(run_one(name, use_numba, folder=STEP150 if recording else None))
        assert n > 0 and ncomp > 0
        assert not problems, problems[:5]
        assert not bad, bad

    @skip
    @plain_only
    @pytest.mark.parametrize("name", ["esac06", "t6rinteos06", "gmass06", "radsub06", "rhoofp06", "oeqos06",
                                      "eqbound06"])
    def test_numba_equals_plain(name):
        if not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        # Each run is checked against the Fortran too (NaNs agree only where the Fortran's are), so that a NaN in
        # both runs passes only if the Fortran has it there.
        wp, _, _, plain = replay(name, False)
        wf, _, _, fast = replay(name, True)
        assert not {k: v for k, v in wp.items() if v[0] != 0} and not {k: v for k, v in wf.items() if v[0] != 0}
        assert len(plain) == len(fast)
        for p, q in zip(plain, fast):
            for k in p:
                assert np.array_equal(np.asarray(p[k]), np.asarray(q[k]), equal_nan=True), k

    def test_diff_nan():
        """A NaN on one side only is a mismatch; NaNs agree only at the same places."""
        assert rc.diff(np.nan, 1.0)[0] == np.inf and rc.diff(1.0, np.nan)[0] == np.inf
        assert rc.diff([np.nan, 1.0], [1.0, np.nan])[0] == np.inf
        assert rc.diff([np.nan, 1.0], [np.nan, 1.0]) == (0.0, 0.0)
        assert rc.diff(np.inf, np.inf) == (0.0, 0.0) and rc.diff(np.inf, 1.0)[0] == np.inf

    @skip
    @pytest.mark.parametrize("use_numba", paths)
    def test_nan_control(use_numba):
        """The control: a NaN put into the tables must make the replay of esac06 fail."""
        from pyrec._translated.eos import aeos06_mod
        keep = aeos06_mod.xz
        real = set_state

        def nan_state(d, base=True):
            real(d, base)
            aeos06_mod.xz = keep.copy()
            aeos06_mod.xz[...] = np.nan
        globals()["set_state"] = nan_state
        try:
            n, ncomp, bad, problems = summary(replay("esac06", use_numba, limit=5))
        finally:
            globals()["set_state"] = real
            aeos06_mod.xz = keep
        assert bad and max(v[0] for v in bad.values()) == np.inf

    @skip
    @pytest.mark.parametrize("name", ["rhoofp06", "oeqos06"])
    def test_chained_failure(name):
        """The first esac06 call of rhoofp06 succeeds, the second takes its alternate return (label 65): plain
        Python, Numba, and the Fortran (f2py) leave the same module scalars."""
        sides = (["plain"] if PLAIN or not accel.HAVE_NUMBA else []) + ["f2py"] + \
            (["numba"] if accel.HAVE_NUMBA else [])
        res = {s: chained_failure(name, s) for s in sides}
        if res[sides[0]] is None:
            pytest.skip("no recorded call with the two densities apart")
        f = res["f2py"]
        assert (f["result"] if name == "rhoofp06" else -999.0 * f["alt"]) == -999.0
        assert f["eos06misc_mod.esact"] != -7.0 and f["eos06misc_mod.l1"] != -7
        for s in sides:
            for k in f:
                assert rc.diff(res[s][k], f[k])[0] == 0, (s, k, res[s][k], f[k])
except ImportError:  # run as a script without pytest
    pass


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
            run_one(n, False)
    finally:
        sys.settrace(None)
    for n in names:
        file = ROUTINES[n][0]
        mod = layout.module(file)
        fun = getattr(mod, n)
        src, start = inspect.getsourcelines(fun)
        path = inspect.getsourcefile(fun)
        code = [start + i for i, l in enumerate(src) if l.strip() and not l.strip().startswith(("#", '"""'))]
        not_run = [ln for ln in code if ln not in hit.get(path, set())]
        print(f"{n:12s} lines not run: {not_run}")


# --- Benchmarks --------------------------------------------------------------------------------------------------

BENCH_F = """\
!    bench.f90: generated by pyrec's tests/test_eos06.py --bench. Times YREC's EOS routines (linked from the -O3
!    objects) on inputs recorded from the solar run: the tables read by SETEOS06, then each input called NREP times.
      PROGRAM BENCH
      USE IOUNITS_MOD
      USE CONSTANTS_MOD
      USE COMP_MOD
      USE EOS06MISC_MOD
      IMPLICIT NONE
      INTEGER*4 KIND, N, NREP, I, K, IORDER, IRAD
      INTEGER*8 C0, C1, RATE
      REAL*8, ALLOCATABLE :: A(:,:)
      REAL*8 T, P, D10, D, BETA, BETAI, BETA14, RMU, AMU, EMU, QDT, QDP, QCP, DELA, FAC, CHK
      LOGICAL*4 LTAB, LRAMP
      CHARACTER*512 FN
      CALL GET_COMMAND_ARGUMENT(1, FN)
      IOPALE = 49
      ISHORT = 6
      OPEN(IOPALE, FILE=TRIM(FN), STATUS='OLD')
      CALL SETEOS06
      CALL GET_COMMAND_ARGUMENT(2, FN)
      OPEN(10, FILE=TRIM(FN), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD')
      READ(10) KIND, N, NREP
      READ(10) CGAS, XENV, ZENV, AMUENV
      ALLOCATE(A(8, N))
      READ(10) A
      CLOSE(10)
      CHK = 0D0
      CALL SYSTEM_CLOCK(C0, RATE)
      DO K = 1, NREP
      DO I = 1, N
         IF (KIND .EQ. 1) THEN
            IORDER = NINT(A(4, I))
            IRAD = NINT(A(5, I))
            CALL ESAC06(A(1, I), A(2, I), A(3, I), IORDER, IRAD, *90)
   90       CHK = CHK + EOS(1)
         ELSE
            CALL OEQOS06(A(1, I), T, A(2, I), P, D10, D, A(3, I), A(4, I), BETA, BETAI, BETA14, RMU, AMU, EMU,
     &                   QDT, QDP, QCP, DELA, *91)
   91       CHK = CHK + D10
            IF (KIND .EQ. 3) THEN
               CALL EQBOUND06(A(5, I), A(6, I), FAC, LTAB, LRAMP)
               CHK = CHK + FAC
            ENDIF
         ENDIF
      ENDDO
      ENDDO
      CALL SYSTEM_CLOCK(C1)
      WRITE(*, '(ES14.6, 1X, ES24.16)') DBLE(C1 - C0) / DBLE(RATE) / DBLE(N) / DBLE(NREP), CHK
      END PROGRAM BENCH
"""


def _inputs(kind):
    """Rows of the recorded inputs for the benchmarks: 1 esac06 (xh, t6, r, iorder, irad); 2 oeqos06 (t10, p10,
    xc, z); 3 oeqos06 then eqbound06 (also t, dl), every call of model 150 (record_calls.py --set step150)."""
    if kind == 1:
        files = dumps_of("esac06")
        rows = [[load(f)[f"in__{k}"].item() for k in ("xh", "t6", "r", "iorder", "irad")] for f in files]
        d = load(dumps_of("oeqos06")[0])
    else:
        folder = DUMPS if kind == 2 else os.path.join(BUILD, "record", "step150", "dumps")
        fo = sorted(glob.glob(os.path.join(folder, "oeqos06_m*.npz")))
        fe = sorted(glob.glob(os.path.join(folder, "eqbound06_m*.npz"))) if kind == 3 else fo
        rows = []
        for f, g in zip(fo, fe):
            d1 = load(f)
            row = [d1[f"in__{k}"].item() for k in ("t10", "p10", "xc", "z")]
            if kind == 3:
                d2 = load(g)
                row += [d2["in__t"].item(), d2["in__dl"].item()]
            rows.append(row)
        d = load(fo[0])
    comp = [d["in__constants_mod.cgas"].item()] + [d[f"in__comp_mod.{k}"].item() for k in ("xenv", "zenv",
                                                                                             "amuenv")]
    return rows, comp, d


def bench_fortran(kind, rows, comp, nrep):
    import subprocess
    w = os.path.join(BUILD, "bench")
    os.makedirs(w, exist_ok=True)
    exe = os.path.join(w, "bench")
    if not os.path.isfile(exe):
        open(os.path.join(w, "bench.f"), "w").write(BENCH_F)
        obj = os.path.join(BUILD, "f2py", "obj")
        subprocess.run(["gfortran", "-O3", "-ffixed-line-length-132", f"-I{obj}", "bench.f", f"-L{obj}", "-lyrec",
                        "-o", "bench"], cwd=w, check=True)
    a = np.zeros((len(rows), 8))
    for i, r in enumerate(rows): a[i, :len(r)] = r
    with open(os.path.join(w, f"inputs{kind}.bin"), "wb") as f:
        np.array([kind, len(rows), nrep], dtype="<i4").tofile(f)
        np.array(comp, dtype="<f8").tofile(f)
        a.astype("<f8").tofile(f)                      # A(8, N), column-major: each row's 8 values together
    out = subprocess.run([exe, EOSFILE, os.path.join(w, f"inputs{kind}.bin")], cwd=w, capture_output=True,
                         text=True, check=True).stdout.split()
    return float(out[-2])


def bench_python(kind, rows, comp, d, use_numba, nrep):
    import time
    from pyrec._translated.convection import comp_mod
    from pyrec._translated.io import constants_mod
    from pyrec._translated.eos.eqbound06 import eqbound06
    from pyrec._translated.eos.esac06 import esac06
    from pyrec._translated.eos.oeqos06 import oeqos06
    set_state(d)
    constants_mod.cgas, comp_mod.xenv, comp_mod.zenv, comp_mod.amuenv = comp
    accel.USE_NUMBA = use_numba
    t0 = time.perf_counter()
    for _ in range(nrep):
        if kind == 1:
            for xh, t6, r, iorder, irad in rows:
                esac06(xh, t6, r, int(iorder), int(irad))
        else:
            for row in rows:
                t10, p10, xc, z = row[:4]
                oeqos06(t10, 0.0, p10, 0.0, 0.0, 0.0, xc, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if kind == 3:
                    eqbound06(row[4], row[5], 0.0, False, False)
    return (time.perf_counter() - t0) / nrep / len(rows)


def bench():
    """Per-call times of the Fortran (-O3), plain Python, and Numba, on the recorded inputs; Numba's compile
    time from an empty cache, in a fresh process."""
    import subprocess
    labels = {1: "esac06 (1,503 calls, 10 models)", 2: "oeqos06 (378 calls, 10 models)",
              3: "oeqos06 + eqbound06 (every call of model 150)"}
    for kind in (1, 2, 3):
        rows, comp, d = _inputs(kind)
        tf = bench_fortran(kind, rows, comp, nrep=max(1, 200000 // len(rows)))
        bench_python(kind, rows, comp, d, True, 1)                     # compile, or load from the cache
        tn = min(bench_python(kind, rows, comp, d, True, max(1, 20000 // len(rows))) for _ in range(3))
        tp = bench_python(kind, rows, comp, d, False, 1)
        print(f"{labels[kind]:48s} {len(rows):5d} calls: Fortran {tf * 1e6:8.3f} us, plain {tp * 1e6:9.1f} us, "
              f"Numba {tn * 1e6:8.3f} us; Numba/Fortran {tn / tf:5.2f}, plain/Fortran {tp / tf:7.0f}")
    with tempfile.TemporaryDirectory() as cache:
        code = ("import sys, time; sys.argv = ['x']; sys.path.insert(0, %r); import test_eos06 as T; "
                "rows, comp, d = T._inputs(2); t0 = time.perf_counter(); "
                "T.bench_python(2, rows[:1], comp, d, True, 1); print(time.perf_counter() - t0)") % HERE
        for label in ("compile (empty cache)", "load (from the cache)"):
            t = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, NUMBA_CACHE_DIR=cache),
                               capture_output=True, text=True, check=True).stdout.split()[-1]
            print(f"Numba, first oeqos06 call: {label}: {float(t):.1f} s")


def main():
    import argparse
    import time
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--f2py", action="store_true", help="also replay through the f2py extensions")
    p.add_argument("--coverage", action="store_true", help="list the pyrec lines the replays do not run")
    p.add_argument("--bench", action="store_true", help="time the Fortran, plain Python, and Numba")
    p.add_argument("names", nargs="*", default=ORDER)
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS); return
    if a.bench:
        bench(); return
    sides = [("plain", False, False)] + ([("numba", True, False)] if accel.HAVE_NUMBA else [])
    if a.f2py: sides.append(("f2py", False, True))
    print(f"{'routine':12s} {'side':6s} {'calls':>6s} {'outputs':>8s} {'differ':>6s} {'max abs':>10s} "
          f"{'max rel':>10s} {'s':>6s}")
    for n in a.names:
        for side, nb, f2 in sides:
            if n == "seteos06" and nb: continue
            t0 = time.time()
            res = run_one(n, nb, f2)
            calls, ncomp, bad, problems = summary(res)
            mabs = max((v[0] for v in res[0].values()), default=0.0)
            mrel = max((v[1] for v in res[0].values()), default=0.0)
            print(f"{n:12s} {side:6s} {calls:6d} {ncomp:8d} {len(bad):6d} {mabs:10.3g} {mrel:10.3g} "
                  f"{time.time() - t0:6.1f}")
            for k, v in sorted(bad.items())[:8]: print(f"      {k}: abs {v[0]:.3g}, rel {v[1]:.3g}")
            for x in problems[:5]: print("      " + x)
    if a.coverage: coverage([n for n in a.names if n != "seteos06"])


if __name__ == "__main__":
    main()
