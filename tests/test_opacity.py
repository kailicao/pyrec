"""Tests of the opacities on arrays recorded from YREC's solar sample case.

Each recorded call (scripts/record_calls.py; build/record/g1, a cache out of git) is replayed through the translated
routine, with its module variables set from the dump, in plain Python and with the Numba kernels (accel.USE_NUMBA), and
through the Fortran file isolated by f2py (scripts/build_f2py.sh); every output is compared with what the Fortran gave
in the run: the scalar arguments it sets, the arrays it changes, and every module variable recorded (an output not
recorded as changed must keep its input value). NaNs agree only at the same places (record_calls.diff). The two Python
runs must agree with each other to the last bit. The table readers (setupopac and what it calls) are replayed in
record_calls.py's sandbox (their files opened by name, their text compared Fortran against pyrec).

The tables a dump leaves out (~captalex06,cappa2,cappa: constant after setup) are set from setupopac's recorded
call. condopacp reads Potekhin's table at its first call (SAVE'd locals, out of reach of a dump), from the unit
IcondOpacP: a link fort.<unit> to the table, in the working folder (build/test-cwd-g1, made here), serves both the
f2py extension and pyrec (iounits_mod opens an unopened unit as fort.<unit>, as gfortran does). hunt's table is an
assumed-size argument the recording skips: its calls (recorded inside condopacp's) are replayed on condopacp's table.

    python -m pytest tests/test_opacity.py          # skips if build/record/g1/dumps is absent
    python tests/test_opacity.py [names] [--bench]  # a table of the largest differences; timings

The recordings (docs/checks/replays-opacity.md, The recordings):
    python scripts/record_calls.py --set g1 build 'setupopac+*@1' 'readalex06@1' 'll95tbl+*@1' 'op95ztab@1' \\
        'op95xtab@5' 'rdzlaol@1' 'zsulaol@1' 'cspline@100' 'surfopac+*@5' 'interp@50,331' 'intrp2@50,3' \\
        'inter3@50,1' 'op952d@50,59' 'op953d@50,3~cappa' 'alex06tab@5~captalex06' \\
        'getalex06+*@50,53~captalex06' 'getopal95+*@50,61~cappa2,cappa' 'condopacp@50,211' \\
        'cinterp3:condopacp@10' 'hunt:condopacp@3' 'condopacpint@50,113' \\
        'getopac+*@50,109~captalex06,cappa2,cappa' alot06_mod alot06all_mod galot06_mod llot95_mod llot95a_mod \\
        llot95e_mod newopac_mod op95interp_mod zlaol_mod zslaol_mod --models 0,23,30,60,100,150,200,240,270,289
    python scripts/record_calls.py --set g1 run
    python scripts/record_calls.py --set g1/m150 build 'getopac+*@100000~captalex06,cappa2,cappa' \\
        'getalex06+*@100000~captalex06' 'getopal95+*@100000~cappa2,cappa' 'op953d@100000~cappa' \\
        'condopacp@100000' --models 150
    python scripts/record_calls.py --set g1/m150 run
(Model 150 calls op953d not at all: its X is the table's, so op952d serves it; op953d is tested at the ten models.)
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
YREC = os.environ.get("YREC", os.path.join(PROJ, "yrec"))
GROUP = os.path.join(BUILD, "record", "g1")
DUMPS = os.path.join(GROUP, "dumps")
M150 = os.path.join(GROUP, "m150", "dumps")          # every call of the hot routines in model 150
WORK = os.path.join(BUILD, "test-cwd-g1")              # the working folder (Fortran's fort.N files land here)
CONDALL = os.path.join(YREC, "input", "opacity", "conductive", "potekhin", "condall06.d")
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402  (the quick tier: PYREC_QUICK=1)
from pyrec.support import accel  # noqa: E402
from pyrec.support import layout  # noqa: E402

rc.REC = GROUP                                         # replay()'s sandbox: build/record/g1/replay

FILE = {"cinterp3": "condopacp", "hunt": "condopacp"}  # routine -> source file (the stem), when they differ
READERS = ["setupopac", "readalex06", "ll95tbl", "op95ztab", "rdzlaol", "zsulaol", "cspline", "op95xtab"]
IO = {"setupopac", "readalex06", "ll95tbl", "rdzlaol"}  # open files: replayed in the sandbox, texts compared
COMPUTE = ["interp", "intrp2", "inter3", "op952d", "op953d", "alex06tab", "getalex06", "getopal95", "surfopac",
           "cinterp3", "condopacp", "condopacpint", "getopac"]
KERNELS = ["interp", "intrp2", "op952d", "op953d", "getalex06", "getopal95", "cinterp3", "condopacp",
           "condopacpint", "getopac"]
LEAN = ("alot06all_mod.captalex06", "llot95a_mod.cappa2", "llot95_mod.cappa")
ORDER = READERS + COMPUTE + ["hunt"]


def stem_of(name):
    return FILE.get(name, name)


def have_dumps():
    return bool(glob.glob(os.path.join(DUMPS, "setupopac_m*.npz")))


def dumps_of(name, folder=None):
    return sorted(glob.glob(os.path.join(folder or DUMPS, f"{name}_m*.npz")))


def load(path):
    with np.load(path) as d:
        return dict(d)


def workdir():
    """The working folder, with fort.<IcondOpacP> linked to Potekhin's table (read by condopacp's first call)."""
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)
    link = os.path.join(WORK, f"fort.{unit_condopacp()}")
    if not os.path.islink(link):
        os.symlink(CONDALL, link)


_unit = None


def unit_condopacp():
    global _unit
    if _unit is None:
        _unit = int(load(dumps_of("getopac")[0])["in__iounits_mod.icondopacp"])
    return _unit


def expected(d):
    """{name: value} the Fortran left: every recorded variable's output, or its input where it did not change."""
    exp = {k[4:]: v for k, v in d.items() if k.startswith("in__")}
    exp.update({k[5:]: v for k, v in d.items() if k.startswith("out__")})
    return {k: rc.norm(v, (rc.recorded_run(),)) for k, v in exp.items()}


_base = None


def base():
    """The tables a dump may leave out (LEAN), as setupopac left them: {'module.var': value}."""
    global _base
    if _base is None:
        exp = expected(load(dumps_of("setupopac")[0]))
        _base = {k: exp[k] for k in LEAN}
    return _base


def fill(d):
    """Dump d with the LEAN tables it leaves out (of the modules it holds) set from base(), so that replay() sets
    them on both sides."""
    mods = {k[4:].split(".")[0] for k in d if k.startswith("in__") and "." in k}
    for k, v in base().items():
        if f"in__{k}" not in d and k.split(".")[0] in mods:
            d[f"in__{k}"] = v
    return d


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
        if stem == "condopacpint":                     # its extension does not expose iounits_mod (no USE)
            m = getattr(_ext[stem], "iounits_mod", None)
            if m is None:
                raise RuntimeError("build condopacpint's extension with iounits_mod")
            m.icondopacp = unit_condopacp()            # the recording of condopacpint does not hold it
            layout.module("iounits_mod").icondopacp = unit_condopacp()     # nor for the translated side
    return _ext[stem]


def run(side, name, d, use_numba=False):
    """One recorded call through 'f2py' or 'pyrc' (plain or Numba): (got, texts)."""
    stem = stem_of(name)
    ext = ext_of(stem)
    accel.USE_NUMBA = use_numba
    io = name in IO
    if side == "f2py" and name == "cspline":
        return replay_cspline_f2py(ext, d), {}
    if side == "f2py":
        return rc.replay("f2py", stem, name, d, ext=ext, routines=_routines[stem], io=io)
    workdir()
    if name in RETURNS:
        return replay_named(stem, name, d), {}
    return rc.replay("pyrc", stem, name, d, routines=_routines[stem], io=io)


# What the translated function returns, in order, where replay()'s matching of the returned tuple to the scalar
# arguments (all of them, or those the recording shows changed) cannot tell: a subset of the scalars, some of which may
# keep their input value in a call.
RETURNS = {"cinterp3": ["vf", "df", "d2", "xh"], "condopacp": ["ck", "drk", "dtk"],
           "condopacpint": ["oc", "ocl", "qodc", "qotc", "lcondo"]}


def replay_named(stem, name, d):
    """The Python side of replay() (io=False), its returns named by RETURNS."""
    args, _ = rc.args_of(d, _routines[stem], name)
    vals = [d[f"in__{x}"] for x in args]
    rc.set_pyrec(d)
    pargs = [rc.pad(v.copy()) if np.ndim(v) else v.item() for v in vals]
    r = getattr(layout.module(stem), name)(*pargs)
    got = rc.get_pyrec(d)
    got.update(dict(zip(RETURNS[name], r)))
    for i, x in enumerate(args):
        if np.ndim(vals[i]): got[x] = rc.unpad(pargs[i])
    return got


def replay_cspline_f2py(ext, d):
    """cspline through f2py, which makes N, the arrays' adjustable size, an optional last argument (replay() passes
    the arguments by position): N by keyword."""
    x, y, y2 = (np.asfortranarray(d[f"in__{k}"].copy()) for k in ("x", "y", "y2"))
    n, yp1, ypn = ext.cspline(x, y, float(d["in__yp1"]), float(d["in__ypn"]), y2, n=int(d["in__n"]))
    return {"x": x, "y": y, "y2": y2, "n": n, "yp1": yp1, "ypn": ypn}


def compare(got, exp):
    """{name: (abs, rel)} for every output in both; a reported problem (a '(...)' key) as (inf, text)."""
    res = {}
    for k, g in got.items():
        if k.startswith("("):
            res[k] = (float("inf"), g)
            continue
        if k not in exp:
            continue
        e = exp[k]
        if isinstance(g, (bool, np.bool_)) or np.asarray(e).dtype == bool:
            g, e = np.asarray(g).astype(int), np.asarray(e).astype(int)
        res[k] = rc.diff(g, e)
    return res


CHILDREN = {"cinterp3", "hunt"}                    # recorded inside condopacp's calls, replayed in order


def replay(name, sides=("f2py", "plain", "numba"), folder=None, limit=None):
    """Every recorded call of `name`: {side: {output: worst (abs, rel)}}, the number of calls, the problems (the
    texts that differ, Numba against plain Python), and whether plain and Numba agreed to the last bit."""
    files = dumps_of(name, folder)
    if limit: files = files[:limit]
    else: files = quick_subset(files, prefix=name in CHILDREN)
    worst = {s: {} for s in sides}
    problems, ident = [], True
    for f in files:
        d = fill(load(f))
        exp = expected(d)
        outs, texts = {}, {}
        for s in sides:
            if s == "numba" and not accel.HAVE_NUMBA: continue
            try:
                got, txt = run("f2py" if s == "f2py" else "pyrc", name, d, use_numba=(s == "numba"))
            except SystemExit as e:
                problems.append(f"{os.path.basename(f)} {s}: SystemExit {e}"); continue
            outs[s], texts[s] = got, txt
            for k, v in compare(got, exp).items():
                worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
        if "f2py" in texts and "plain" in texts:
            for k in set(texts["f2py"]) | set(texts["plain"]):
                n, first = rc.text_diff(texts["f2py"].get(k, "(no file)"), texts["plain"].get(k, "(no file)"))
                if n: problems.append(f"{os.path.basename(f)} text {k}: {n} lines differ; {first}")
        if "plain" in outs and "numba" in outs:
            for k in outs["plain"]:
                p, q = outs["plain"][k], outs["numba"].get(k)
                if not (isinstance(p, str) or np.array_equal(np.asarray(p), np.asarray(q), equal_nan=True)):
                    ident = False
                    problems.append(f"{os.path.basename(f)}: Numba and plain differ in {k}")
    accel.USE_NUMBA = accel.HAVE_NUMBA
    return worst, len(files), problems, ident


def _key(v):
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])


# --- hunt: its table is condopacp's (an assumed-size argument the recording skips) ------------------------------------

def condopacp_tables():
    """condopacp's table (at, ar, az, akap), read by the translated routine's first call: {n: grid} for hunt."""
    from pyrec._translated.opacity import condopacp as cm
    workdir()
    if cm.krun != 12345:
        from pyrec._translated.io import iounits_mod
        iounits_mod.icondopacp = unit_condopacp()
        accel.USE_NUMBA = False
        cm.condopacp(1.0, 6.0, 0.0, 0.0, 0.0, 0.0)
    return {cm.MAXZ: cm.az, cm.MAXT: cm.at, cm.MAXR: cm.ar}


def replay_hunt(folder=None):
    """hunt on every recorded call, from its recorded guess and from guesses 0, 1, n/2, n, n+1 (the answer does not
    depend on the guess for a strictly monotonic table): the Fortran (f2py), plain Python, and Numba."""
    from pyrec._translated.opacity import condopacp as cm
    ext = ext_of("condopacp")
    grids = condopacp_tables()
    files = quick_subset(dumps_of("hunt", folder))
    worst = {"f2py": {}, "plain": {}, "numba": {}}
    problems, ident = [], True
    for f in files:
        d = load(f)
        n, x, jlo = int(d["in__n"]), float(d["in__x"]), int(d["in__jlo"])
        jout = int(d.get("out__jlo", jlo))
        xx = grids[n]
        for g in (jlo, 0, 1, n // 2, n, n + 1):
            r = ext.hunt(np.asfortranarray(xx[1:].copy()), n, x, g)
            fj = int(r[-1] if isinstance(r, tuple) else r)
            accel.USE_NUMBA = False
            nj = cm._hunt_nb(xx, n, x, g) if accel.HAVE_NUMBA else None
            pj = cm.hunt(xx, n, x, g) if PLAIN or nj is None else None      # plain only with PYREC_PLAIN=1
            for s, v in (("f2py", fj), ("plain", pj), ("numba", nj)):
                if v is None: continue
                worst[s]["jlo"] = max(worst[s].get("jlo", (0.0, 0.0)), rc.diff(v, jout))
            if pj is not None and nj is not None and pj != nj:
                ident = False
                problems.append(f"{os.path.basename(f)}: Numba {nj}, plain {pj} (guess {g})")
    accel.USE_NUMBA = accel.HAVE_NUMBA
    return worst, len(files), problems, ident


def run_one(name, folder=None, limit=None):
    if name == "hunt": return replay_hunt(folder)
    if name not in KERNELS or not accel.HAVE_NUMBA: sides = ("f2py", "plain")      # plain: the only path
    else: sides = ("f2py", "plain", "numba") if PLAIN else ("f2py", "numba")      # Numba only, unless PYREC_PLAIN=1
    return replay(name, sides, folder, limit)


def lean_constant():
    """The LEAN tables in the first recorded call of each model (getopac's) equal setupopac's: so they may be set
    from it. {name: (abs, rel)}."""
    res = {}
    for f in dumps_of("getopac"):
        d = load(f)
        for k in LEAN:
            if f"in__{k}" in d:
                res[k] = max(res.get(k, (0.0, 0.0)), rc.diff(d[f"in__{k}"], base()[k]))
    return res


# --- The tests -------------------------------------------------------------------------------------------------------

try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/g1/dumps (record_calls.py)")
    params = [(n, None) for n in ORDER] + [(n, "m150") for n in ("getopac", "getalex06", "getopal95", "condopacp")]

    @skip
    @pytest.mark.parametrize("name,recording", params)
    def test_against_fortran(name, recording):
        """Every recorded call: f2py, plain Python, and (for the kernels) Numba against the run's outputs; Numba
        against plain Python to the last bit."""
        folder = M150 if recording else None
        if recording and not dumps_of(name, folder):
            pytest.skip("no recording of model 150 (record_calls.py --set g1/m150)")
        worst, n, problems, ident = run_one(name, folder)
        assert n > 0
        for side, res in worst.items():
            bad = {k: v for k, v in res.items() if v[0] != 0}
            assert not bad, (side, bad)
        assert not problems, problems[:5]
        assert ident

    @skip
    def test_lean_tables_constant():
        res = lean_constant()
        assert len(res) == len(LEAN) and all(v[0] == 0 for v in res.values()), res

    @skip
    @pytest.mark.parametrize("use_numba", (False, True) if PLAIN or not accel.HAVE_NUMBA else (True,))
    def test_nan_control(use_numba):
        """The control: a NaN put into condopacp's table, or a change of 1e-12 in the OPAL table, must show."""
        from pyrec._translated.opacity import condopacp as cm
        from pyrec._translated.opacity import llot95_mod
        if use_numba and not accel.HAVE_NUMBA:
            pytest.skip("Numba is not installed")
        condopacp_tables()
        keep = cm.akap.copy()
        cm.akap[...] = np.nan
        try:
            for f in dumps_of("condopacp")[:3]:
                got, _ = run("pyrc", "condopacp", fill(load(f)), use_numba)
                assert np.isnan(got["ck"])
        finally:
            cm.akap[...] = keep
        real = rc.set_pyrec

        def scaled(d):
            real(d)
            llot95_mod.cappa = llot95_mod.cappa * (1 + 1e-12)
        rc.set_pyrec = scaled
        try:
            d = fill(load(dumps_of("op953d")[0]))
            got, _ = run("pyrc", "op953d", d, use_numba)
            assert max(v[0] for v in compare(got, expected(d)).values()) > 0
        finally:
            rc.set_pyrec = real
except ImportError:  # run as a script without pytest
    pass


# --- Benchmarks --------------------------------------------------------------------------------------------------
#
# Per call, on the inputs of model 150 (every call: --set g1/m150): the Fortran through a driver linked to the -O3
# objects (BUILD/bench-g1/, generated here: it reads the module state of the first recorded call, variable by
# variable, then calls the routine on every recorded input, NREP times), plain Python, and Numba, from the same state.

def _state_vars(stem, d):
    """[(module, var, decl, value)] of every numeric module variable in dump d that the extension's signature lists."""
    _, mods = rc.parse_pyf(os.path.join(BUILD, "f2py", stem, "sig.pyf"))
    out = []
    for m, vs in mods.items():
        for v, decl in vs:
            vv = "index" if v == "index_bn" else v
            code, _ = rc.code_dims(decl)
            key = f"in__{m}.{vv}"
            if code in (None, "ch") or key not in d: continue
            out.append((m, vv, decl, d[key]))
    return out


def _driver(name, state, rowlen, call):
    """The Fortran driver's source: the state read from unit 10, rows of `rowlen` reals from unit 11, `call` per row."""
    uses, reads, k = [], [], 0
    for m in sorted({x[0] for x in state}):
        ren = []
        for mm, v, decl, val in state:
            if mm != m: continue
            k += 1; ren.append(f"RX_{k} => {v.upper()}"); reads.append(f"      READ(10) RX_{k}")
        uses.append(rc.fline(f"      USE {m.upper()}, ONLY: " + ", ".join(ren)))
    return "\n".join([f"      PROGRAM BENCH_{name.upper()}"] + uses + [
        "      IMPLICIT NONE",
        "      INTEGER*4 N, NREP, I, K, IU, JLO",
        "      INTEGER*8 C0, C1, RATE",
        "      REAL*8, ALLOCATABLE :: A(:,:)",
        "      REAL*8 O, OL, QOD, QOT, CHK, FX(3), VF, DF, D2, XH, CK, DRK, DTK, TAB(98)",
        "      CHARACTER*512 FN",
        "      CALL GET_COMMAND_ARGUMENT(1, FN)",
        "      OPEN(10, FILE=TRIM(FN), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD')"] + reads + [
        "      READ(10) N, NREP, IU",
        f"      ALLOCATE(A({rowlen}, N))",
        "      READ(10) TAB",
        "      READ(10) A",
        "      CLOSE(10)",
        "      CALL GET_COMMAND_ARGUMENT(2, FN)",
        "      IF (IU .GT. 0) OPEN(IU, FILE=TRIM(FN), STATUS='OLD')",
        "      CHK = 0D0",
        "      CALL SYSTEM_CLOCK(C0, RATE)",
        "      DO K = 1, NREP",
        "      DO I = 1, N"] + call + [
        "      ENDDO",
        "      ENDDO",
        "      CALL SYSTEM_CLOCK(C1)",
        "      WRITE(*, '(ES14.6, 1X, ES24.16)') DBLE(C1 - C0) / DBLE(RATE) / DBLE(N) / DBLE(NREP), CHK",
        "      END PROGRAM", ""])


CALLS = {
    "getopac": (7, ["         FX(1:3) = A(5:7, I)",
                    "         CALL GETOPAC(A(1,I), A(2,I), A(3,I), A(4,I), O, OL, QOD, QOT, FX)",
                    "         CHK = CHK + OL"]),
    "condopacp": (3, ["         CALL CONDOPACP(A(1,I), A(2,I), A(3,I), CK, DRK, DTK)",
                      "         CHK = CHK + CK"]),
    "op953d": (1, ["         CALL OP953D(O, OL, QOD, QOT)",
                   "         CHK = CHK + OL"]),
    "cinterp3": (13, ["         CALL CINTERP3(A(1,I), A(2,I), A(3,I), A(4,I), A(5,I), NINT(A(6,I)), NINT(A(7,I)),",
                      "     &      A(8,I), A(9,I), A(10,I), A(11,I), VF, DF, D2, XH)",
                      "         CHK = CHK + VF"]),
    "hunt": (3, ["         JLO = NINT(A(3,I))",
                 "         IF (NINT(A(1,I)) .EQ. 15) CALL HUNT(TAB(1), 15, A(2,I), JLO)",
                 "         IF (NINT(A(1,I)) .EQ. 19) CALL HUNT(TAB(16), 19, A(2,I), JLO)",
                 "         IF (NINT(A(1,I)) .EQ. 64) CALL HUNT(TAB(35), 64, A(2,I), JLO)",
                 "         CHK = CHK + JLO"]),
}


def _rows(name):
    """The inputs of every recorded call (model 150; the ten models for cinterp3, hunt, and op953d, which is timed
    on the state of its first recorded call, repeated), and the dump whose module state the timing starts from."""
    if name in ("cinterp3", "hunt"):
        files = dumps_of(name)
        keys = (["zm", "z0", "z1", "zp", "z", "n0", "mxnv", "vm", "v0", "v1", "vp", "vf", "df"]
                if name == "cinterp3" else ["n", "x", "jlo"])
    elif name == "op953d":                           # model 150 calls op952d instead (its X is the table's)
        files = dumps_of(name)
        keys = []
    else:
        files = dumps_of(name, M150)
        keys = {"getopac": ["dl", "tl", "x", "z", "fxion"], "condopacp": ["zion", "tlg", "rlg"]}[name]
    rows, first = [], None
    for f in files:
        d = load(f)
        if first is None: first = fill(d)
        if name == "op953d":
            rows.append([0.0]); continue
        r = []
        for k in keys:
            v = d[f"in__{k}"]
            r += list(np.ravel(v)) if np.ndim(v) else [float(v)]
        rows.append(r)
    return np.array(rows, dtype=float), first


def bench_fortran(name, rows, d, nrep):
    import subprocess
    w = os.path.join(BUILD, "bench-g1")
    os.makedirs(w, exist_ok=True)
    rowlen, call = CALLS[name]
    stem = stem_of(name)
    state = _state_vars(stem, d) if name not in ("cinterp3", "hunt") else []
    exe = os.path.join(w, f"bench_{name}")
    open(os.path.join(w, f"bench_{name}.f"), "w").write(_driver(name, state, rowlen, call))
    obj = os.path.join(BUILD, "f2py", "obj")
    subprocess.run(["gfortran", "-O3", "-ffixed-line-length-none", f"-I{obj}", f"bench_{name}.f", f"-L{obj}",
                    "-lyrec", "-o", exe], cwd=w, check=True)
    tabs = condopacp_tables()
    tab = np.concatenate([tabs[15][1:], tabs[19][1:], tabs[64][1:]])
    unit = unit_condopacp() if name in ("getopac", "condopacp") else 0
    a = np.zeros((len(rows), rowlen))
    a[:, :rows.shape[1]] = rows[:, :rowlen]
    with open(os.path.join(w, f"inputs_{name}.bin"), "wb") as f:
        for _, _, decl, val in state:
            code, _ = rc.code_dims(decl)
            np.asfortranarray(np.asarray(val).astype(rc.DTYPES[code])).T.tofile(f) if np.ndim(val) > 1 else \
                np.asarray(val).astype(rc.DTYPES[code]).tofile(f)
        np.array([len(rows), nrep, unit], dtype="<i4").tofile(f)
        tab.astype("<f8").tofile(f)
        a.astype("<f8").tofile(f)                       # A(rowlen, N): each row's values together
    out = subprocess.run([exe, os.path.join(w, f"inputs_{name}.bin"), CONDALL], cwd=w, capture_output=True,
                         text=True, check=True).stdout.split()
    return float(out[-2])


def bench_python(name, rows, d, use_numba, nrep):
    from pyrec._translated.opacity import condopacp as cm
    accel.USE_NUMBA = False
    if d is not None:
        rc.set_pyrec(d)
    condopacp_tables()
    accel.USE_NUMBA = use_numba
    if name == "getopac":
        from pyrec._translated.opacity.getopac import getopac
        args = [(r[0], r[1], r[2], r[3], np.array([0.0, r[4], r[5], r[6]])) for r in rows]
        t0 = time.perf_counter()
        for _ in range(nrep):
            for dl, tl, x, z, fx in args: getopac(dl, tl, x, z, 0.0, 0.0, 0.0, 0.0, fx)
    elif name == "condopacp":
        t0 = time.perf_counter()
        for _ in range(nrep):
            for zi, tg, rg in rows: cm.condopacp(zi, tg, rg, 0.0, 0.0, 0.0)
    elif name == "op953d":
        from pyrec._translated.opacity.op953d import op953d
        t0 = time.perf_counter()
        for _ in range(nrep):
            for _r in rows: op953d(0.0, 0.0, 0.0, 0.0)
    elif name == "cinterp3":
        args = [tuple(r[:5]) + (int(r[5]), int(r[6])) + tuple(r[7:11]) + (0.0, 0.0, 0.0, 0.0) for r in rows]
        t0 = time.perf_counter()
        for _ in range(nrep):
            for a in args: cm.cinterp3(*a)
    else:
        grids = condopacp_tables()
        args = [(grids[int(n)], int(n), x, int(j)) for n, x, j in rows]
        t0 = time.perf_counter()
        for _ in range(nrep):
            for a in args: cm.hunt(*a)
    t = (time.perf_counter() - t0) / nrep / len(rows)
    accel.USE_NUMBA = accel.HAVE_NUMBA
    return t


# Calls in the whole solar run (gcov), for the projection.
RUN_CALLS = {"getopac": 1490409, "op953d": 49378}   # cinterp3 and hunt run inside condopacp's kernel


def bench():
    """Per-call times of the Fortran (-O3), plain Python, and Numba; the opacity's projected time for the run."""
    print(f"{'routine':10s} {'calls':>6s} {'Fortran us':>11s} {'plain us':>10s} {'Numba us':>10s} {'Numba/F':>8s}")
    for name in ("getopac", "condopacp", "op953d", "cinterp3", "hunt"):
        rows, d = _rows(name)
        if name == "op953d": rows = np.zeros((1000, 1))
        tf = bench_fortran(name, rows, d, nrep=max(1, 2000000 // len(rows)))
        bench_python(name, rows[:50], d, True, 1)                   # compile, or load from the cache
        tn = min(bench_python(name, rows, d, True, max(1, 20000 // len(rows))) for _ in range(3))
        tp = bench_python(name, rows[:2000], d, False, 1)
        print(f"{name:10s} {len(rows):6d} {tf * 1e6:11.3f} {tp * 1e6:10.2f} {tn * 1e6:10.3f} {tn / tf:8.2f}")
        if RUN_CALLS.get(name):
            n = RUN_CALLS[name]
            print(f"{'':10s} run ({n} calls): Fortran {tf * n:.2f} s, plain {tp * n:.0f} s, Numba {tn * n:.2f} s")


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--m150", action="store_true", help="the recording of every call in model 150")
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    p.add_argument("--bench", action="store_true", help="time the Fortran, plain Python, and Numba")
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS); return
    if a.bench:
        bench(); return
    print(f"{'routine':13s} {'side':6s} {'calls':>6s} {'outputs':>8s} {'differ':>6s} {'max abs':>10s} "
          f"{'max rel':>10s} {'s':>6s}")
    for n in a.names:
        t0 = time.time()
        if n == "hunt": worst, calls, problems, ident = replay_hunt(M150 if a.m150 else None)
        else: worst, calls, problems, ident = run_one(n, M150 if a.m150 else None, a.max or None)
        for side, res in worst.items():
            bad = {k: v for k, v in res.items() if v[0] != 0}
            mabs = max((v[0] for v in res.values() if isinstance(v[0], float)), default=0.0)
            mrel = max((v[1] for v in res.values() if isinstance(v[1], float)), default=0.0)
            print(f"{n:13s} {side:6s} {calls:6d} {len(res):8d} {len(bad):6d} {mabs:10.3g} {mrel:10.3g} "
                  f"{time.time() - t0:6.1f}")
            for k, v in sorted(bad.items())[:8]: print(f"      {k}: {v[0]!s:.60}, {v[1]!s:.60}")
        if not ident: print("      Numba and plain Python differ")
        for x in problems[:6]: print("      " + x)
    print("lean tables constant:", lean_constant())


if __name__ == "__main__":
    main()
