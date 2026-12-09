"""Unit tests of the opacities' utility functions against the Fortran lines they translate.

Each routine's small utility functions (its own copies, named with the routine as prefix) are tested here, as
tests/test_evolution_util.py tests the evolution's: the Fortran lines a utility translates are copied from yrec/src at
test time, by line range, into a subroutine with the routine's own declarations (its header, from its first USE or
IMPLICIT line to its SAVE), with the routine's locals that the lines read or set made its arguments; a small main
program reads the inputs (arguments and module variables) and writes the outputs as bit patterns (Z16). Both are
compiled with gfortran's release flags (-O3), in separate files. The plain Python utility and its Numba kernel
(`_<name>_nb`) are compared with the Fortran to the last bit on random inputs and on each branch's edges. The
routine-level replays (every recorded call, against the Fortran) are in tests/test_opacity.py.

    python -m pytest tests/test_opacity_util.py      # gfortran on the path

Functions
---------
fortran : Compile the Fortran lines of one utility (cached) and run them on rows of inputs.
same_bits : Whether two float arrays are identical to the last bit.

Tests
-----
test_getopac_ramp, test_getopac_hubbard_lampe, test_getopac_add_conductive : getopac.py's utilities.
test_op952d_extrap, test_op953d_extrap : op952d.py's and op953d.py's extrapolation in log R.
test_condopacpint_weights : condopacpint.py's ionized number fractions.
test_getalex06_stencil : getalex06.py's stencil search, in log T and in log R.
test_getopal95_stencil : getopal95.py's stencil search, in log T and in log R.

(condopacp.condopacp_in_rho is one CINTERP3 call, tested by the replays of cinterp3 and condopacp.)

"""

import hashlib
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
YREC_SRC = os.path.join(os.environ.get("YREC", os.path.join(PROJ, "yrec")), "src")
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
UNIT = os.path.join(BUILD, "test-cwd-g1", "unit")  # Compiled snippets, keyed by their source's hash.
sys.path.insert(0, PYREC)

from pyrec._translated.opacity import condopacpint as condopacpint_m  # noqa: E402
from pyrec._translated.opacity import galot06_mod  # noqa: E402
from pyrec._translated.opacity import getalex06 as getalex06_m  # noqa: E402
from pyrec._translated.opacity import getopac as getopac_m  # noqa: E402
from pyrec._translated.opacity import getopal95 as getopal95_m  # noqa: E402
from pyrec._translated.opacity import op952d as op952d_m  # noqa: E402
from pyrec._translated.opacity import op953d as op953d_m  # noqa: E402

FFLAGS = ["-ffixed-line-length-132", "-O3", "-w"]  # yrec/src/Makefile's release flags (warnings off).
MODULES = ["dimensions_mod", "constants_mod", "nmlpar_mod", "iounits_mod", "comp_mod", "newopac_mod",
           "acdpth_mod", "op95interp_mod", "llot95_mod", "llot95a_mod", "llot95e_mod", "galot06_mod",
           "alot06_mod", "pualpha_mod", "dpmix_mod", "alatm05_mod"]  # The modules a snippet may USE, compiled
# first, in this order (the last three for group 2's snippets, tests/test_env_util.py).
RNG_SEED = 20261115  # The random inputs' seed.
N_RANDOM = 2000  # Random rows per test.

# The routines' heads (first USE or IMPLICIT line to SAVE) in yrec/src.
GETOPAC_HEAD = (9, 68)
OP952D_HEAD = (9, 37)
OP953D_HEAD = (9, 37)
CONDOPACPINT_HEAD = (14, 22)
GETALEX06_HEAD = (5, 25)
GETOPAL95_HEAD = (20, 85)

# Grids for the OPAL95 stencil (read from the tables in a run; here the OPAL 1995 tables' grids): log T from 3.75
# by 0.05 to 6.0, by 0.1 to 8.0, by 0.2 to 8.8 (70 points); log R from -8 by 0.5 to 1 (19 points).
OPAL_TGR = np.concatenate((3.75 + 0.05 * np.arange(46), 6.1 + 0.1 * np.arange(20), 8.2 + 0.2 * np.arange(4)))
OPAL_R0GR = -8.0 + 0.5 * np.arange(19)

needs_gfortran = pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran not found")


def _lines(src: str, first: int, last: int) -> list:
    """Lines first..last (1-based, inclusive) of yrec/src/<src>."""
    with open(os.path.join(YREC_SRC, src)) as f:
        return f.read().split("\n")[first - 1:last]


def _modules_built() -> None:
    """Compile the modules snippets USE (their .mod and .o files in UNIT), once."""
    os.makedirs(UNIT, exist_ok=True)
    for m in MODULES:
        if not os.path.isfile(os.path.join(UNIT, m + ".o")):
            subprocess.run(["gfortran", *FFLAGS, "-c", os.path.join(YREC_SRC, m + ".f"), "-o", m + ".o"],
                           cwd=UNIT, check=True)


def _fmt(v) -> str:
    """One input value as Fortran list-directed input reads it back exactly (repr of a double; T/F; integers)."""
    if isinstance(v, (bool, np.bool_)):
        return "T" if v else "F"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v)).replace("e", "D") if np.isfinite(v) else repr(float(v))


def _wrap(start: str, items: list, end: str = "") -> str:
    """A fixed-form statement `start item, item, ... end`, continued (column 6 '*') to stay within 132 columns."""
    lines, cur = [], start
    for k, it in enumerate(items):
        piece = it + ("," if k < len(items) - 1 else "")
        if len(cur) + len(piece) > 120:
            lines.append(cur)
            cur = "     *  "
        cur += piece
    return "\n".join(lines + [cur + end])


def fortran(src: str, header: tuple, body: list, args: dict, inputs: list, outputs: list, rows: list,
            extra: str = "", post: str = "") -> np.ndarray:
    """Run the Fortran lines of one utility on rows of inputs.

    Parameters
    ----------
    src : str
        The routine's file in yrec/src (getopac.f).
    header : tuple of int
        The line range of the routine's head copied before the lines (its SAVE dropped: dummies cannot be SAVE'd).
    body : list of tuple of int
        The line ranges copied, in order.
    args : dict
        {name: (type, dims)} of the routine's locals made the snippet's arguments, as the driver declares them;
        their declarations in the header stand (names new to the routine are declared in `extra`).
    inputs : list of str
        The names read for each row, in order: arguments and module variables (USE'd by the driver).
    outputs : list of str
        The names written after the lines ran (REAL*8 only), arrays in full.
    rows : list of list
        The input values, one list per row (an array's values in order).
    extra : str, optional
        Declarations placed after the header.
    post : str, optional
        Statements placed after the lines (an integer result copied to a REAL*8 output).

    Returns
    -------
    np.ndarray, shape: `(len(rows), n_out)`, dtype: ``float64``
        The outputs, row by row (bit patterns read back as doubles).

    """
    # Step 1: Write the snippet and the driver.
    names = list(args)
    head = [_wrap("      SUBROUTINE SNIP(", names, ")")] + _lines(src, *header)
    head = [ln for ln in head if not ln.strip().upper().startswith("SAVE")]
    lines = (head + extra.split("\n") + sum((_lines(src, a, b) for a, b in body), []) + post.split("\n")
             + ["      RETURN", "      END"])
    snip = "\n".join(lines) + "\n"
    used = [ln.split()[1] for ln in _lines(src, *header) if ln.strip().upper().startswith("USE ")]
    decl = [f"      {t} {n}" + (f"({d})" if d else "") for n, (t, d) in args.items()]
    main = "\n".join(["      PROGRAM DRIVER"] + [f"      USE {u}" for u in used] + ["      IMPLICIT NONE"]
                     + decl + ["      INTEGER K_, N_", "      READ(5,*) N_", "      DO K_ = 1, N_"]
                     + [f"      READ(5,*) {n}" for n in inputs]
                     + [_wrap("      CALL SNIP(", names, ")"),
                        _wrap("      WRITE(6,'(*(Z16.16,1X))') ", outputs), "      END DO", "      END"]) + "\n"
    # Step 2: Compile (cached by the sources' hash).
    _modules_built()
    key = hashlib.sha1((snip + main + " ".join(FFLAGS)).encode()).hexdigest()[:16]
    exe = os.path.join(UNIT, f"snip_{key}")
    if not os.path.isfile(exe):
        for name, text in ((f"snip_{key}.f", snip), (f"main_{key}.f", main)):
            with open(os.path.join(UNIT, name), "w") as f:
                f.write(text)
        objs = [m + ".o" for m in MODULES]
        subprocess.run(["gfortran", *FFLAGS, "-c", f"snip_{key}.f"], cwd=UNIT, check=True)
        subprocess.run(["gfortran", *FFLAGS, "-c", f"main_{key}.f"], cwd=UNIT, check=True)
        subprocess.run(["gfortran", "-o", exe, f"main_{key}.o", f"snip_{key}.o", *objs], cwd=UNIT, check=True)
    # Step 3: Run on the rows, one input name a line.
    text = f"{len(rows)}\n" + "".join("\n".join(" ".join(_fmt(v) for v in np.ravel(x, order="F"))
                                                for x in row) + "\n" for row in rows)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()
    vals = [struct.unpack(">d", bytes.fromhex(h))[0] for h in out]
    return np.array(vals).reshape(len(rows), -1)


def same_bits(a, b) -> bool:
    """Whether two float arrays are identical to the last bit (NaNs alike, signed zeros distinguished)."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def _sides(f, rows) -> tuple:
    """The plain function and its kernel applied to each row: two arrays of results."""
    nb = getattr(sys.modules[f.__module__], f"_{f.__name__}_nb")
    plain = np.array([np.ravel(f(*r)) for r in rows], dtype=np.float64)
    numba = np.array([np.ravel(nb(*r)) for r in rows], dtype=np.float64)
    return plain, numba


def _check(fort: np.ndarray, plain: np.ndarray, numba: np.ndarray) -> None:
    """Assert Fortran, plain, and Numba agree to the last bit, naming the first row that does not."""
    for side, got in (("plain", plain), ("numba", numba)):
        assert fort.shape == got.shape, (side, fort.shape, got.shape)
        bad = np.nonzero(np.any(fort.view(np.int64) != got.view(np.int64), axis=1))[0]
        assert not len(bad), (side, int(bad[0]), fort[bad[0]], got[bad[0]], f"{len(bad)} rows differ")


def _p(a) -> np.ndarray:
    """A Fortran array as pyrec holds it: index 0 unused."""
    return np.concatenate(([0], np.asarray(a)))


# --- getopac.py ------------------------------------------------------------------------------------------------------

@needs_gfortran
def test_getopac_ramp() -> None:
    """getopac_ramp against getopac.f lines 174–187: in the ramp, at its ends, and below TMOLMIN."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for k in range(N_RANDOM):
        tmolmin, tmolmax = 3.0 + 0.5 * rng.random(), 4.0 + 0.5 * rng.random()
        tl = [tmolmin, tmolmax, np.nextafter(tmolmin, 0.0)][k % 3] if k < 30 else rng.uniform(tmolmin - 0.3, tmolmax)
        o, so = 10.0 ** rng.uniform(-4.0, 2.0, 2)
        rows.append([tl, tmolmin, tmolmax, o, *rng.uniform(-3.0, 3.0, 2), so, np.log10(so),
                     *rng.uniform(-3.0, 3.0, 2)])
    names = ["TL", "O", "QOD", "QOT", "SO", "SOL", "SQOD", "SQOT"]
    args = {n: ("REAL*8", "") for n in names + ["OL"]}
    fort = fortran("getopac.f", GETOPAC_HEAD, [(174, 187)], args,
                   ["TL", "TMOLMIN", "TMOLMAX", "O", "QOD", "QOT", "SO", "SOL", "SQOD", "SQOT"],
                   ["O", "OL", "QOD", "QOT"], rows)
    plain, numba = _sides(getopac_m.getopac_ramp, rows)
    _check(fort, plain, numba)


@needs_gfortran
def test_getopac_hubbard_lampe() -> None:
    """getopac_hubbard_lampe against getopac.f lines 206–211, over the region where it applies."""
    rng = np.random.default_rng(RNG_SEED + 1)
    rows = []
    for _ in range(N_RANDOM):
        tl = rng.uniform(4.2, 9.0)
        rows.append([rng.uniform(2.0 * tl - 13.0, 10.0), tl, rng.uniform(0.0, 1.0)])
    args = {n: ("REAL*8", "") for n in ("DL", "TL", "X", "OC", "QODC", "QOTC")}
    fort = fortran("getopac.f", GETOPAC_HEAD, [(206, 211)], args, ["DL", "TL", "X"], ["OC", "QODC", "QOTC"], rows)
    plain, numba = _sides(getopac_m.getopac_hubbard_lampe, rows)
    _check(fort, plain, numba)


@needs_gfortran
def test_getopac_add_conductive() -> None:
    """getopac_add_conductive against getopac.f lines 215–222."""
    rng = np.random.default_rng(RNG_SEED + 2)
    rows = [[10.0 ** rng.uniform(-4.0, 4.0), *rng.uniform(-3.0, 3.0, 2), 10.0 ** rng.uniform(-4.0, 10.0),
             *rng.uniform(-3.0, 3.0, 2)] for _ in range(N_RANDOM)]
    names = ["O", "QOD", "QOT", "OC", "QODC", "QOTC"]
    args = {n: ("REAL*8", "") for n in names + ["OL"]}
    fort = fortran("getopac.f", GETOPAC_HEAD, [(215, 222)], args, names, ["O", "OL", "QOD", "QOT"], rows)
    plain, numba = _sides(getopac_m.getopac_add_conductive, rows)
    _check(fort, plain, numba)


# --- op952d.py, op953d.py --------------------------------------------------------------------------------------------

def _extrap_rows(rng) -> list:
    """Inputs of the extrapolation in log R: C, QC, LEXTL, LEXTH, LEXH, RHO_T63L, RHO_T63LL, RLH (each case)."""
    rows = []
    for k in range(N_RANDOM):
        lextl, lexth = [(True, False), (False, True), (False, False), (True, True)][k % 4]
        rows.append([rng.uniform(-3.0, 5.0, 4), rng.uniform(-2.0, 2.0, 4), lextl, lexth, rng.random(4) < 0.5,
                     rng.uniform(-10.0, 3.0), rng.uniform(-9.0, -7.0), rng.uniform(-2.0, 1.0, 4)])
    return rows


def _check_extrap(src: str, head: tuple, lines: tuple, f, rng) -> None:
    """Compare one routine's extrapolation in log R with the Fortran lines, plain and Numba."""
    rows = _extrap_rows(rng)
    fort = fortran(src, head, [lines], {"C": ("REAL*8", "4"), "QC": ("REAL*8", "4")},
                   ["C", "QC", "LEXTL", "LEXTH", "LEXH", "RHO_T63L", "RHO_T63LL", "RLH"], ["C"], rows)
    nb = getattr(sys.modules[f.__module__], f"_{f.__name__}_nb")
    out = []
    for g in (f, nb):
        res = []
        for c, qc, lextl, lexth, lexh, rl, rll, rlh in rows:
            cc = _p(c).astype(np.float64)
            g(cc, _p(qc), lextl, lexth, _p(lexh).astype(bool), rl, rll, _p(rlh))
            res.append(cc[1:])
        out.append(np.array(res))
    _check(fort, *out)


@needs_gfortran
def test_op952d_extrap() -> None:
    """op952d_extrap against op952d.f lines 51–65: below the table, above it at some T, and inside."""
    _check_extrap("op952d.f", OP952D_HEAD, (51, 65), op952d_m.op952d_extrap, np.random.default_rng(RNG_SEED + 3))


@needs_gfortran
def test_op953d_extrap() -> None:
    """op953d_extrap against op953d.f lines 54–68 (the same cases)."""
    _check_extrap("op953d.f", OP953D_HEAD, (54, 68), op953d_m.op953d_extrap, np.random.default_rng(RNG_SEED + 4))


# --- condopacpint.py -------------------------------------------------------------------------------------------------

@needs_gfortran
def test_condopacpint_weights() -> None:
    """condopacpint_weights against condopacpint.f lines 24–41, with X + Z up to 1 and every ionization."""
    rng = np.random.default_rng(RNG_SEED + 5)
    rows = []
    for _ in range(N_RANDOM):
        x = rng.uniform(0.0, 0.9)
        z = rng.uniform(0.0, min(0.1, 1.0 - x))
        rows.append([x, z, rng.random(3)])
    rows += [[0.7, 0.02, np.array([1.0, 0.0, 1.0])], [0.0, 0.02, np.array([0.0, 0.5, 0.5])]]
    args = {"X": ("REAL*8", ""), "Z": ("REAL*8", ""), "FXION": ("REAL*8", "3"),
            **{n: ("REAL*8", "") for n in ("WTH1", "WTHE4", "WTOX")}}
    fort = fortran("condopacpint.f", CONDOPACPINT_HEAD, [(24, 41)], args, ["X", "Z", "FXION"],
                   ["WTH1", "WTHE4", "WTOX"], rows)
    plain, numba = _sides(condopacpint_m.condopacpint_weights, [[x, z, _p(f)] for x, z, f in rows])
    _check(fort, plain, numba)


# --- getalex06.py ----------------------------------------------------------------------------------------------------

def _stencil_rows(rng, grid: np.ndarray, lo: int, hi: int) -> list:
    """(value, start index) rows: values over the grid and past its ends, at its nodes, starts from lo to hi."""
    n = len(grid)
    span = grid[-1] - grid[0]
    rows = []
    for k in range(N_RANDOM):
        if k % 4 == 0:
            v = float(grid[rng.integers(0, n)])  # at a node
        else:
            v = rng.uniform(grid[0] - 0.05 * span, grid[-1] + 0.05 * span)
        rows.append([v, int(rng.integers(lo, hi + 1))])
    return rows


@needs_gfortran
def test_getalex06_stencil() -> None:
    """getalex06_stencil against getalex06.f lines 37–59 (log T, IT) and 66–88 (log R, ID), with the module's grids
    (DATA) and starts out of range (clamped by the lines)."""
    rng = np.random.default_rng(RNG_SEED + 6)
    g = galot06_mod
    for var, ivar, lines, grid, n in (("TL", "IT", (37, 59), g.tgr06, getalex06_m.NUMT),
                                      ("R", "ID", (66, 88), g.r0gr06, getalex06_m.NUMD)):
        rows = _stencil_rows(rng, np.asarray(grid[1:n + 1]), -2, n + 2)
        fort = fortran("getalex06.f", GETALEX06_HEAD, [lines], {var: ("REAL*8", ""), "OUTI": ("REAL*8", "")},
                       [var, ivar], ["OUTI"], rows, extra="      REAL*8 OUTI", post=f"      OUTI = DBLE({ivar})")
        f = getalex06_m.getalex06_stencil
        plain = np.array([[f(grid, n, v, i0)] for v, i0 in rows], dtype=np.float64)
        numba = np.array([[getalex06_m._getalex06_stencil_nb(grid, n, v, i0)] for v, i0 in rows], dtype=np.float64)
        _check(fort, plain, numba)


# --- getopal95.py ----------------------------------------------------------------------------------------------------

@needs_gfortran
def test_getopal95_stencil() -> None:
    """getopal95_stencil against getopal95.f lines 113–131 (log T, JT) and 154–172 (log R, JD(1)), on the OPAL95
    grids, with starts from 1 to n-3."""
    rng = np.random.default_rng(RNG_SEED + 7)
    for var, ivar, lines, grid, n, gname in (("TL", "JT", (113, 131), OPAL_TGR, getopal95_m.NUMT, "TGR"),
                                             ("RHO_T63L", "JD(1)", (154, 172), OPAL_R0GR, getopal95_m.NUMD,
                                              "R0GR")):
        rows = _stencil_rows(rng, grid, 1, n - 3)
        args = {"OUTI": ("REAL*8", "")}
        inputs = [var, ivar, gname]
        if var == "TL":
            args = {"TL": ("REAL*8", ""), **args}
        fort = fortran("getopal95.f", GETOPAL95_HEAD, [lines], args, inputs, ["OUTI"],
                       [[v, i0, grid] for v, i0 in rows], extra="      REAL*8 OUTI",
                       post=f"      OUTI = DBLE({ivar})")
        gp = _p(grid)
        f = getopal95_m.getopal95_stencil
        plain = np.array([[f(gp, n, v, i0)] for v, i0 in rows], dtype=np.float64)
        numba = np.array([[getopal95_m._getopal95_stencil_nb(gp, n, v, i0)] for v, i0 in rows], dtype=np.float64)
        _check(fort, plain, numba)
