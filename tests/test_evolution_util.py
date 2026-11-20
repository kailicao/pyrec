"""Unit tests of group 4's utility functions against the Fortran lines they translate.

Group 4 (the evolution: rates, kemcom, eqburn, dburn, deutrate, mix, ...) has unit tests of its utilities: each
routine's small utility functions (its own copies, named with the routine as prefix) are tested here, before the
routine-level replays of tests/test_evolution.py.

How a utility is tested: The Fortran lines it translates are copied from yrec/src at test time, by line range, into a
subroutine with the routine's own declarations and DATA (its header, from its USE lines to its first executable
line), with the routine's locals that the lines read or set made its arguments; a small main program reads the inputs
(arguments and module variables) and writes the outputs as bit patterns (Z16). The two are compiled with gfortran's
release flags (-O3, as yrec/src/Makefile), in separate files so that the lines are not inlined into the driver. The
Python utility (plain) and its Numba kernel (`_<name>_nb`) are then compared with the Fortran to the last bit on
random inputs over the ranges the solar run meets and on the edge cases of each branch.

    python -m pytest tests/test_evolution_util.py      # from build/test-cwd-g4/ (gfortran on the path)

Functions
---------
fortran : Compile the Fortran lines of one utility (cached) and run them on rows of inputs.
same_bits : Whether two float arrays are identical to the last bit (NaNs alike).

Tests
-----
test_rates_comp_sums, test_rates_fprf, test_rates_screen, test_rates_r1 : rates.py's utilities.
test_kemcom_mean_abund, test_kemcom_residuals, test_kemcom_jacobian, test_kemcom_prune : kemcom.py's.
test_kemcom_jacobian_derivative : kemcom's Jacobian is the derivative of its residuals (finite differences).
test_eqburn_mean_abund, test_eqburn_mean_rates : eqburn.py's.
test_dburn_means, test_dburn_substeps : dburn.py's.
test_deutrate_rdeut : deutrate.py's.
test_mix_zone_lines : mix.py's format 110, against gfortran's output.
test_safedivexp : liburn.py's SAFEDIVEXP (not recorded: the harness cannot rename it), against the f2py extension.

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
YREC_SRC = os.path.join(PROJ, "yrec", "src")
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
UNIT = os.path.join(BUILD, "test-cwd-g4", "unit")  # Compiled snippets, keyed by their source's hash.
sys.path.insert(0, PYREC)

from pyrec import dburn as dburn_m  # noqa: E402
from pyrec import deutrate as deutrate_m  # noqa: E402
from pyrec import eqburn as eqburn_m  # noqa: E402
from pyrec import kemcom as kemcom_m  # noqa: E402
from pyrec import mix as mix_m  # noqa: E402
from pyrec import rates as rates_m  # noqa: E402

FFLAGS = ["-ffixed-line-length-132", "-O3", "-w"]  # yrec/src/Makefile's release flags (warnings off).
MODULES = ["dimensions_mod", "constants_mod", "nmlpar_mod", "cross_mod", "oldmod_mod", "deuter_mod",
           "ovrtrn_mod", "iounits_mod"]  # The modules a snippet may USE, compiled first, in this order.
RNG_SEED = 20261115  # The random inputs' seed.
N_RANDOM = 2000  # Random rows per test.
EPS = np.finfo(np.float64).eps  # The double precision unit roundoff (times 2).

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
            extra: str = "", raw: bool = False):
    """Run the Fortran lines of one utility on rows of inputs.

    Parameters
    ----------
    src : str
        The routine's file in yrec/src (rates.f).
    header : tuple of int
        The line range of the routine's head copied before the lines: from its first USE to its last declaration
        (DATA and SAVE included).
    body : list of tuple of int
        The line ranges copied, in order.
    args : dict
        {name: (type, dims)} of the routine's locals made the snippet's arguments, as the driver declares them
        (`("REAL*8", "13")`, `("INTEGER", "")`); their declarations in the header stand.
    inputs : list of str
        The names read for each row, in order: arguments and module variables (USE'd by the driver).
    outputs : list of str
        The names written after the lines ran (REAL*8 only), arrays in full.
    rows : list of list
        The input values, one list per row (an array's values in order, flattened as Fortran stores them).
    extra : str, optional
        Lines placed after the header (declarations the copied lines need beyond the routine's own).
    raw : bool, optional
        Return the program's standard output as text (lines that write to unit 6 themselves).

    Returns
    -------
    np.ndarray, shape: `(len(rows), n_out)`, dtype: ``float64``
        The outputs, row by row (bit patterns read back as doubles).

    """
    # Step 1: Write the snippet and the driver.
    names = list(args)
    head = [_wrap("      SUBROUTINE SNIP(", names, ")")] + _lines(src, *header)
    head = [ln for ln in head if not ln.strip().upper().startswith("SAVE")]  # dummies cannot be SAVE'd
    lines = head + extra.split("\n") + sum((_lines(src, a, b) for a, b in body), []) + ["      RETURN", "      END"]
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
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout
    if raw:
        return out
    out = out.split()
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
        bad = np.nonzero(np.any(fort.view(np.int64) != got.view(np.int64), axis=1))[0]
        assert not len(bad), (side, int(bad[0]), fort[bad[0]], got[bad[0]], f"{len(bad)} rows differ")


# --- rates.py --------------------------------------------------------------------------------------------------------

RATES_HEAD = (12, 281)  # rates.f: USE DIMENSIONS_MOD ... SAVE.


@needs_gfortran
def test_rates_comp_sums() -> None:
    """rates_comp_sums against rates.f lines 320–330 (loop 10, with ZNUC**1.58 through gfortran's own code)."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for _ in range(N_RANDOM):
        xf = np.zeros(13)
        xf[[1, 4, 5, 6, 7, 8, 9, 10]] = rng.uniform(0.0, 1.0, 8) * np.array([0.75, 1e-4, 0.3, 3e-3, 4e-5, 1e-3,
                                                                              9e-3, 2e-5])
        rows.append([xf])
    rows.append([np.zeros(13)])
    sums = {n: ("REAL*8", "") for n in ("AMU", "EMU", "XTR", "ZET")}
    fort = fortran("rates.f", RATES_HEAD, [(320, 330)], {"XFRAC": ("REAL*8", "13"), **sums}, ["XFRAC"],
                   ["AMU", "EMU", "XTR", "ZET"], rows)
    plain, numba = _sides(rates_m.rates_comp_sums, [[np.concatenate(([0.0], r[0]))] for r in rows])
    _check(fort, plain, numba)


@needs_gfortran
def test_rates_fprf() -> None:
    """rates_fprf against rates.f lines 382–392, both cuts (0.01 in single precision, DEGD = 1.5) and between."""
    rng = np.random.default_rng(RNG_SEED + 1)
    efm = list(10.0 ** rng.uniform(-3.0, 2.0, N_RANDOM))
    sp = float(np.float32(1e-2))
    efm += [sp, np.nextafter(sp, 1.0), np.nextafter(sp, 0.0), 1e-2, 10.0 ** 1.5, np.nextafter(10.0 ** 1.5, 0.0)]
    rows = [[e] for e in efm]
    fort = fortran("rates.f", RATES_HEAD, [(382, 392)], {"EFMKT": ("REAL*8", ""), "FPRF": ("REAL*8", "")},
                   ["EFMKT"], ["FPRF"], rows)
    plain, numba = _sides(rates_m.rates_fprf, rows)
    _check(fort, plain, numba)


@needs_gfortran
def test_rates_screen() -> None:
    """rates_screen against rates.f lines 430–458 (loop 30): weak, intermediate, and strong branches."""
    rng = np.random.default_rng(RNG_SEED + 2)
    rows, py = [], []
    for k in range(N_RANDOM):
        tm1 = 10.0 ** rng.uniform(-3.0, 1.0)  # UWK = TM1*ZPRD spans all three branches.
        xxl6, xxl8, xtr = rng.uniform(0.01, 2.0, 3)
        amu, zbar, z58, z28, z33 = rng.uniform(0.3, 2.0, 5)
        weak = 0.03 if k % 2 else 10.0 ** rng.uniform(-2.0, 1.0)
        rows.append([tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, weak])
        py.append([tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, weak])
    names = ["TM1", "XXL6", "XXL8", "XTR", "AMU", "ZBAR", "Z58", "Z28", "Z33"]
    fort = fortran("rates.f", RATES_HEAD, [(430, 458)], {**{n: ("REAL*8", "") for n in names},
                                                        "UTOT": ("REAL*8", "13")},
                   names + ["WEAKSCREENING"], ["UTOT"], rows)

    def run(f):
        out = []
        for r in py:
            utot = np.zeros(14)
            f(*r, utot)
            out.append(utot[1:])
        return np.array(out)

    _check(fort, run(rates_m.rates_screen), run(rates_m._rates_screen_nb))


@needs_gfortran
def test_rates_r1() -> None:
    """rates_r1 against rates.f lines 490–491 (R1 of loop 40) for I = 1-7, and lines 536–537 (QRBE7) for I = 8."""
    rng = np.random.default_rng(RNG_SEED + 3)
    rows8, rows = [], []
    for _ in range(N_RANDOM):
        t9 = 10.0 ** rng.uniform(-3.0, -1.0)
        t9p13 = t9 ** (1.0 / 3.0)
        vals = [t9m23 := 1.0 / (t9p13 * t9p13), 1.0 / t9p13, t9p13, t9p13 * t9p13, t9]
        qs0e, qqs0ee = rng.uniform(0.5, 1.5, 8), rng.uniform(0.5, 1.5, 8)
        del t9m23
        for i in range(1, 8):
            rows.append([i, *vals, qs0e, qqs0ee])
        rows8.append([8, *vals, qs0e, qqs0ee])
    names = ["T9M23", "T9M13", "T9P13", "T9P23", "T9"]
    args = {"I": ("INTEGER", ""), **{n: ("REAL*8", "") for n in names}, "R1": ("REAL*8", "")}
    fort = fortran("rates.f", RATES_HEAD, [(490, 491)], args, ["I", *names, "QS0E", "QQS0EE"], ["R1"], rows)
    fort8 = fortran("rates.f", RATES_HEAD, [(536, 537)], {**args, "QRBE7": ("REAL*8", "")},
                    ["I", *names, "QS0E", "QQS0EE"], ["QRBE7"], rows8)
    padded = [[r[0], *r[1:6], np.concatenate(([0.0], r[6])), np.concatenate(([0.0], r[7]))] for r in rows + rows8]
    plain, numba = _sides(rates_m.rates_r1, padded)
    _check(np.vstack([fort, fort8]), plain, numba)


# --- kemcom.py -------------------------------------------------------------------------------------------------------

KEMCOM_HEAD = (10, 68)  # kemcom.f: USE DIMENSIONS_MOD ... SAVE.
JSON = 5000  # dimensions_mod's JSON (the Fortran arrays' length).
N_ARRAY = 12  # Rows for the tests whose inputs hold whole JSON arrays (each row is about 75,000 numbers).


def _zone(rng) -> tuple:
    """A random zone (ibegin, iend): one shell in a third of the draws, else up to 40 shells."""
    ib = int(rng.integers(1, 200))
    return (ib, ib) if rng.random() < 0.33 else (ib, ib + int(rng.integers(1, 40)))


@needs_gfortran
def test_kemcom_mean_abund() -> None:
    """kemcom_mean_abund against kemcom.f lines 97–119 (one shell, and a zone's mass-weighted means)."""
    rng = np.random.default_rng(RNG_SEED + 10)
    rows, py = [], []
    for _ in range(N_ARRAY):
        hcompp = np.zeros((15, JSON))
        hcompp[:11, :300] = rng.uniform(0.0, 1.0, (11, 300))
        hs2 = np.zeros(JSON)
        hs2[:300] = 10.0 ** rng.uniform(28.0, 31.0, 300)
        ib, ie = _zone(rng)
        rows.append([hcompp, hs2, ib, ie])
        hp = np.zeros((16, JSON + 1))
        hp[1:, 1:] = hcompp
        py.append([hp, np.concatenate(([0.0], hs2)), ib, ie])
    args = {"HS2": ("REAL*8", "JSON"), "IBEGIN": ("INTEGER", ""), "IEND": ("INTEGER", ""),
            "XSUM": ("REAL*8", "11"), "WTSUM": ("REAL*8", "")}
    fort = fortran("kemcom.f", KEMCOM_HEAD, [(97, 119)], args, ["HCOMPP", "HS2", "IBEGIN", "IEND"],
                   ["XSUM", "WTSUM"], rows)

    def run(f):
        out = []
        for r in py:
            xs = np.zeros(12)
            wt = f(*r, xs)
            out.append(np.concatenate((xs[1:], [wt])))
        return np.array(out)

    plain, numba = run(kemcom_m.kemcom_mean_abund), run(kemcom_m._kemcom_mean_abund_nb)
    one = np.array([r[2] == r[3] for r in rows])
    fort[one, -1] = 0.0  # WTSUM is not set for one shell (the snippet's argument keeps its value: compared apart).
    _check(fort, plain, numba)


@needs_gfortran
def test_kemcom_mean_rates() -> None:
    """kemcom_mean_rates against kemcom.f lines 150–223 (GR1..GR12 without GR9, and F3)."""
    rng = np.random.default_rng(RNG_SEED + 11)
    names = ["HR1", "HR2", "HR3", "HR4", "HR5", "HR6", "HR7", "HR8", "HR10", "HR11", "HR12", "HF1", "HS2"]
    rows, py = [], []
    for _ in range(N_ARRAY):
        arrs = [np.zeros(JSON) for _ in names]
        for k, x in enumerate(arrs):
            x[:300] = 10.0 ** rng.uniform(28.0, 31.0, 300) if k == 12 else 10.0 ** rng.uniform(-30.0, 5.0, 300)
        ib, ie = _zone(rng)
        wtsum = 0.0
        for i in range(ib, ie + 1):  # the zone's mass as kemcom_mean_abund sums it
            wtsum = wtsum + arrs[12][i - 1]
        rows.append([*arrs, ib, ie, wtsum])
        py.append([*[np.concatenate(([0.0], x)) for x in arrs], ib, ie, wtsum])
    gnames = ["GR1", "GR2", "GR3", "GR4", "GR5", "GR6", "GR7", "GR8", "GR10", "GR11", "GR12"]
    args = {**{n: ("REAL*8", "JSON") for n in names}, "IBEGIN": ("INTEGER", ""), "IEND": ("INTEGER", ""),
            "WTSUM": ("REAL*8", ""), **{g: ("REAL*8", "") for g in gnames}, "F3": ("REAL*8", "")}
    fort = fortran("kemcom.f", KEMCOM_HEAD, [(150, 223)], args, [*names, "IBEGIN", "IEND", "WTSUM"],
                   [*gnames, "F3"], rows)

    def run(f):
        out = []
        for r in py:
            gr = np.zeros(13)
            f3 = f(*r, gr)
            out.append(np.concatenate((gr[[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]], [f3])))
        return np.array(out)

    _check(fort, run(kemcom_m.kemcom_mean_rates), run(kemcom_m._kemcom_mean_rates_nb))


def _network_rows(rng, n: int) -> list:
    """Random network states: w (7), x0 (7), gr (GR1..GR12, GR9 zero), f3, ddage, over the solar run's ranges."""
    rows = []
    for _ in range(n):
        w = rng.uniform(0.0, 1.0, 7) * np.array([0.75, 1e-4, 0.3, 3e-3, 4e-5, 1e-3, 9e-3])
        x0 = w * rng.uniform(0.9, 1.1, 7)
        gr = 10.0 ** rng.uniform(-6.0, 4.0, 12)
        gr[8] = 0.0
        f3 = rng.uniform(0.0, 1.0)
        ddage = 10.0 ** rng.uniform(3.0, 9.0)
        rows.append((w, x0, gr, f3, ddage))
    return rows


KEMCOM_SCALARS = ["XPR", "Y3R", "YPR", "X2R", "X3R", "X4R", "X6R"]
KEMCOM_GR = ["GR1", "GR2", "GR3", "GR4", "GR5", "GR6", "GR7", "GR8", "GR10", "GR11", "GR12"]


def _kemcom_fortran(body: list, outputs: list, rows: list) -> np.ndarray:
    """The Fortran of the residuals or the Jacobian (DELT ... DELT16 from DDAGE, lines 134–140, first)."""
    args = {"W": ("REAL*8", "7"), **{n: ("REAL*8", "") for n in KEMCOM_SCALARS},
            **{g: ("REAL*8", "") for g in KEMCOM_GR}, "F3": ("REAL*8", ""), "F4": ("REAL*8", ""),
            "DDAGE": ("REAL*8", ""), "A": ("REAL*8", "56")}
    frows = [[w, *x0, *gr[[0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]], f3, 1.0 - f3, dd] for w, x0, gr, f3, dd in rows]
    return fortran("kemcom.f", KEMCOM_HEAD, [(134, 140)] + body, args,
                   ["W", *KEMCOM_SCALARS, *KEMCOM_GR, "F3", "F4", "DDAGE"], outputs, frows)


def _kemcom_py(f, rows: list, sl: slice, residuals: bool) -> np.ndarray:
    """A residuals (residuals=True) or Jacobian utility on the rows: A's elements sl."""
    out = []
    for w, x0, gr, f3, dd in rows:
        a = np.zeros(57)
        args = (np.concatenate(([0.0], w)),) + ((np.concatenate(([0.0], x0)),) if residuals else ())
        f(*args, np.concatenate(([0.0], gr)), f3, 1.0 - f3, dd * 1.0e-9, a)
        out.append(a[sl])
    return np.array(out)


@needs_gfortran
def test_kemcom_residuals() -> None:
    """kemcom_residuals against kemcom.f lines 264–284 (A(50..56))."""
    rows = _network_rows(np.random.default_rng(RNG_SEED + 12), N_RANDOM)
    fort = _kemcom_fortran([(264, 284)], ["A(50:56)"], rows)
    _check(fort, _kemcom_py(kemcom_m.kemcom_residuals, rows, slice(50, 57), True),
           _kemcom_py(kemcom_m._kemcom_residuals_nb, rows, slice(50, 57), True))


@needs_gfortran
def test_kemcom_jacobian() -> None:
    """kemcom_jacobian against kemcom.f lines 290–346 (A(1..49))."""
    rows = _network_rows(np.random.default_rng(RNG_SEED + 13), N_RANDOM)
    fort = _kemcom_fortran([(290, 346)], ["A(1:49)"], rows)
    _check(fort, _kemcom_py(kemcom_m.kemcom_jacobian, rows, slice(1, 50), False),
           _kemcom_py(kemcom_m._kemcom_jacobian_nb, rows, slice(1, 50), False))


def test_kemcom_jacobian_derivative() -> None:
    """kemcom's Jacobian is the derivative of its residuals: A(7(j-1)+k) = d A(49+k) / d W(j), by central differences.

    A check of the translation's structure (the Jacobian's column order against the residuals), independent of the
    Fortran's arithmetic: The residuals are quadratic and cubic in W, so the central difference is exact up to
    rounding and the cubic term's h^2.
    """
    rng = np.random.default_rng(RNG_SEED + 14)
    worst = 0.0
    for w, x0, gr, f3, dd in _network_rows(rng, 200):
        w1, x1, g1 = (np.concatenate(([0.0], v)) for v in (w, x0, gr))
        delt = dd * 1.0e-9
        jac = np.zeros(57)
        kemcom_m.kemcom_jacobian(w1, g1, f3, 1.0 - f3, delt, jac)
        for j in range(1, 8):
            h = 1e-6 * max(abs(w1[j]), 1e-12)
            rp, rm = np.zeros(57), np.zeros(57)
            wp, wm = w1.copy(), w1.copy()
            wp[j] += h
            wm[j] -= h
            kemcom_m.kemcom_residuals(wp, x1, g1, f3, 1.0 - f3, delt, rp)
            kemcom_m.kemcom_residuals(wm, x1, g1, f3, 1.0 - f3, delt, rm)
            for k in range(1, 8):
                fd = (rp[49 + k] - rm[49 + k]) / (2.0 * h)
                an = jac[7 * (j - 1) + k]
                # The tolerance: the truncation (relative 1e-5) and the rounding of the residuals' difference.
                tol = 1e-5 * max(abs(an), abs(fd)) + 8.0 * EPS * max(abs(rp[49 + k]), abs(rm[49 + k]), 1.0) / h
                worst = max(worst, abs(an - fd) / tol)
                assert abs(an - fd) <= tol, (j, k, an, fd)
    assert worst <= 1.0


@needs_gfortran
def test_kemcom_prune() -> None:
    """kemcom_prune against kemcom.f lines 349–359: entries below 1e-8 off the diagonal zeroed, and J1J."""
    rng = np.random.default_rng(RNG_SEED + 15)
    rows = []
    for k in range(N_RANDOM):
        a = 10.0 ** rng.uniform(-10.0, -6.0, 56) * rng.choice([-1.0, 1.0], 56)
        if k % 3 == 0:
            a[[i for i in range(49) if i % 8]] = 1e-9  # every off-diagonal entry small: J1J = 0
        a[5] = 1e-8  # an entry exactly at the threshold (kept: the test is < 1e-8)
        rows.append([a])
    args = {"A": ("REAL*8", "56"), "J1J": ("INTEGER", "")}
    fort = fortran("kemcom.f", KEMCOM_HEAD, [(349, 359)], args, ["A"], ["A(1:49)", "DBLE(J1J)"], rows)

    def run(f):
        out = []
        for (a,) in rows:
            a1 = np.concatenate(([0.0], a))
            j1j = f(a1)
            out.append(np.concatenate((a1[1:50], [float(j1j)])))
        return np.array(out)

    _check(fort, run(kemcom_m.kemcom_prune), run(kemcom_m._kemcom_prune_nb))


# --- eqburn.py -------------------------------------------------------------------------------------------------------

EQBURN_HEAD = (12, 48)  # eqburn.f: USE DIMENSIONS_MOD ... SAVE.


@needs_gfortran
def test_eqburn_mean_abund() -> None:
    """eqburn_mean_abund against eqburn.f lines 61–83."""
    rng = np.random.default_rng(RNG_SEED + 20)
    rows, py = [], []
    for _ in range(N_ARRAY):
        hcompp = np.zeros((15, JSON))
        hcompp[:11, :300] = rng.uniform(0.0, 1.0, (11, 300))
        hs2 = np.zeros(JSON)
        hs2[:300] = 10.0 ** rng.uniform(28.0, 31.0, 300)
        ib, ie = _zone(rng)
        rows.append([hcompp, hs2, ib, ie])
        hp = np.zeros((16, JSON + 1))
        hp[1:, 1:] = hcompp
        py.append([hp, np.concatenate(([0.0], hs2)), ib, ie])
    args = {"HS2": ("REAL*8", "JSON"), "IBEGIN": ("INTEGER", ""), "IEND": ("INTEGER", ""),
            "XSUM": ("REAL*8", "11"), "WTSUM": ("REAL*8", "")}
    fort = fortran("eqburn.f", EQBURN_HEAD, [(61, 83)], args, ["HCOMPP", "HS2", "IBEGIN", "IEND"],
                   ["XSUM", "WTSUM"], rows)

    def run(f):
        out = []
        for r in py:
            xs = np.zeros(12)
            wt = f(*r, xs)
            out.append(np.concatenate((xs[1:], [wt])))
        return np.array(out)

    one = np.array([r[2] == r[3] for r in rows])
    fort[one, -1] = 0.0  # WTSUM is not set for one shell.
    _check(fort, run(eqburn_m.eqburn_mean_abund), run(eqburn_m._eqburn_mean_abund_nb))


@needs_gfortran
def test_eqburn_mean_rates() -> None:
    """eqburn_mean_rates against eqburn.f lines 84–157 (GR1..GR7, GR10, GR12)."""
    rng = np.random.default_rng(RNG_SEED + 21)
    names = ["HR1", "HR2", "HR3", "HR4", "HR5", "HR6", "HR7", "HR10", "HR12", "HS2"]
    rows, py = [], []
    for _ in range(N_ARRAY):
        arrs = [np.zeros(JSON) for _ in names]
        for k, x in enumerate(arrs):
            x[:300] = 10.0 ** rng.uniform(28.0, 31.0, 300) if k == 9 else 10.0 ** rng.uniform(-30.0, 5.0, 300)
        ib, ie = _zone(rng)
        wtsum = 0.0
        for i in range(ib, ie + 1):
            wtsum = wtsum + arrs[9][i - 1]
        rows.append([*arrs, ib, ie, wtsum])
        py.append([*[np.concatenate(([0.0], x)) for x in arrs], ib, ie, wtsum])
    gnames = ["GR1", "GR2", "GR3", "GR4", "GR5", "GR6", "GR7", "GR10", "GR12"]
    args = {**{n: ("REAL*8", "JSON") for n in names}, "IBEGIN": ("INTEGER", ""), "IEND": ("INTEGER", ""),
            "WTSUM": ("REAL*8", ""), **{g: ("REAL*8", "") for g in gnames}}
    fort = fortran("eqburn.f", EQBURN_HEAD, [(84, 157)], args, [*names, "IBEGIN", "IEND", "WTSUM"], gnames, rows)

    def run(f):
        out = []
        for r in py:
            gr = np.zeros(13)
            f(*r, gr)
            out.append(gr[[1, 2, 3, 4, 5, 6, 7, 10, 12]])
        return np.array(out)

    _check(fort, run(eqburn_m.eqburn_mean_rates), run(eqburn_m._eqburn_mean_rates_nb))


# --- dburn.py --------------------------------------------------------------------------------------------------------

DBURN_HEAD = (8, 42)  # dburn.f: USE DIMENSIONS_MOD ... SAVE.


@needs_gfortran
def test_dburn_means() -> None:
    """dburn_means against dburn.f lines 43–74 (one shell, and a zone's mass-weighted means)."""
    rng = np.random.default_rng(RNG_SEED + 30)
    rows, py = [], []
    for _ in range(N_ARRAY):
        hcompp = np.zeros((15, JSON))
        hcompp[:12, :300] = rng.uniform(0.0, 1.0, (12, 300))
        hs2, drate, drate0 = (np.zeros(JSON) for _ in range(3))
        hs2[:300] = 10.0 ** rng.uniform(28.0, 31.0, 300)
        drate[:300] = 10.0 ** rng.uniform(-3.0, 6.0, 300)
        drate0[:300] = 10.0 ** rng.uniform(-3.0, 6.0, 300)
        ib, ie = _zone(rng)
        rows.append([hcompp, drate, drate0, hs2, ib, ie])
        hp = np.zeros((16, JSON + 1))
        hp[1:, 1:] = hcompp
        pad = (np.concatenate(([0.0], v)) for v in (hs2, drate, drate0))
        py.append([ib, ie, next(pad), hp, next(pad), next(pad)])
    outs = ["SUMM", "RATE0", "RATE1", "X", "XH2", "XHE3"]
    args = {"HS2": ("REAL*8", "JSON"), "IBEGIN": ("INTEGER", ""), "IEND": ("INTEGER", ""),
            **{n: ("REAL*8", "") for n in outs}}
    fort = fortran("dburn.f", DBURN_HEAD, [(43, 74)], args, ["HCOMPP", "DRATE", "DRATE0", "HS2", "IBEGIN", "IEND"],
                   outs, rows)
    plain, numba = _sides(dburn_m.dburn_means, py)
    _check(fort, plain, numba)


@needs_gfortran
def test_dburn_substeps() -> None:
    """dburn_substeps against dburn.f lines 93–104 (D after the substeps, ISTEP, FSTEP, TSTEP, DELRATE)."""
    rng = np.random.default_rng(RNG_SEED + 31)
    rows = []
    for _ in range(N_RANDOM // 4):  # Up to a few hundred substeps a row.
        rate0, rate1 = 10.0 ** rng.uniform(-3.0, 4.0, 2)
        dt = 10.0 ** rng.uniform(-6.0, -2.0)
        rows.append([rate0, rate1, dt, rng.uniform(0.0, 3e-5)])
    names = ["RATE0", "RATE1", "DT", "XH2"]
    outs = ["XH2NO", "ISTEP", "FSTEP", "TSTEP", "DELRATE"]
    args = {**{n: ("REAL*8", "") for n in names + outs if n != "ISTEP"}, "ISTEP": ("INTEGER", "")}
    fort = fortran("dburn.f", DBURN_HEAD, [(93, 104)], args, names, ["XH2NO", "DBLE(ISTEP)", "FSTEP", "TSTEP",
                                                                     "DELRATE"], rows)
    plain, numba = _sides(dburn_m.dburn_substeps, rows)
    _check(fort, plain, numba)


# --- deutrate.py -----------------------------------------------------------------------------------------------------

DEUTRATE_HEAD = (8, 34)  # deutrate.f: USE OVRTRN_MOD ... SAVE.


@needs_gfortran
def test_deutrate_rdeut() -> None:
    """deutrate_rdeut against deutrate.f lines 39–62 (CLN and CC13 as the run sets them; CAVOG a PARAMETER)."""
    from pyrec import constants_mod as c
    rng = np.random.default_rng(RNG_SEED + 40)
    rows = [[rng.uniform(-6.0, 2.5), rng.uniform(5.0, 7.3), c.cln, c.cc13] for _ in range(N_RANDOM)]
    args = {"DL": ("REAL*8", ""), "TL": ("REAL*8", ""), "RDEUT": ("REAL*8", "")}
    fort = fortran("deutrate.f", DEUTRATE_HEAD, [(39, 62)], args, ["DL", "TL", "CLN", "CC13"], ["RDEUT"], rows)
    plain, numba = _sides(deutrate_m.deutrate_rdeut, [[*r, c.cavog] for r in rows])
    _check(fort, plain, numba)


# --- mix.py ----------------------------------------------------------------------------------------------------------

MIX_HEAD = (32, 113)  # mix.f: USE DIMENSIONS_MOD ... SAVE.


@needs_gfortran
def test_mix_zone_line() -> None:
    """mix_zone_line against gfortran's output of mix.f lines 400–403 (format 110, ISHORT = 6), for 1-12 zones."""
    rng = np.random.default_rng(RNG_SEED + 50)
    rows, lines = [], []
    for nzone in list(range(1, 13)) * 3:
        mx = np.zeros((12, 2), dtype=int)
        mx[:nzone] = np.sort(rng.integers(1, 99999, (nzone, 2)), axis=1)
        rows.append([mx, nzone, 6])
        m1 = np.zeros((13, 3), dtype=int)
        m1[1:, 1:] = mx
        lines.append(mix_m.mix_zone_line(m1, nzone))
    args = {"MXZONE": ("INTEGER", "12,2"), "NZONE": ("INTEGER", "")}
    out = fortran("mix.f", MIX_HEAD, [(400, 403)], args, ["MXZONE", "NZONE", "ISHORT"], [], rows, raw=True)
    fort = [ln for ln in out.split("\n") if ln.startswith(" ZONES")]
    assert fort == lines


@needs_gfortran
def test_mix_zones_mean() -> None:
    """mix_zones_mean against mix.f lines 369–397 (DO 100), with zones that the test I1 /= 1 .AND. I1 >= I2 skips."""
    rng = np.random.default_rng(RNG_SEED + 51)
    rows, py = [], []
    for k in range(N_ARRAY):
        hcomp = np.zeros((15, JSON))
        hcomp[:, :600] = rng.uniform(0.0, 1.0, (15, 600))
        hs2 = np.zeros(JSON)
        hs2[:600] = 10.0 ** rng.uniform(28.0, 31.0, 600)
        nzone = int(rng.integers(1, 13))
        mx = np.zeros((12, 2), dtype=int)
        starts = np.sort(rng.choice(np.arange(1, 550), nzone, replace=False))
        mx[:nzone, 0] = starts
        mx[:nzone, 1] = starts + rng.integers(0, 30, nzone) * (rng.random(nzone) < 0.8)  # some one-shell zones
        mx[0, 0] = 1 if k % 2 else mx[0, 0]
        nspec = 15 if k % 3 else 11
        rows.append([hcomp, hs2, mx, nzone, nspec])
        h1 = np.zeros((16, JSON + 1))
        h1[1:, 1:] = hcomp
        m1 = np.zeros((13, 3), dtype=int)
        m1[1:, 1:] = mx
        py.append([h1, np.concatenate(([0.0], hs2)), m1, nzone, nspec])
    args = {"HCOMP": ("REAL*8", "15,JSON"), "HS2": ("REAL*8", "JSON"), "MXZONE": ("INTEGER", "12,2"),
            "NZONE": ("INTEGER", ""), "NSPEC": ("INTEGER", "")}
    fort = fortran("mix.f", MIX_HEAD, [(369, 397)], args, ["HCOMP", "HS2", "MXZONE", "NZONE", "NSPEC"],
                   ["HCOMP(:,1:600)"], rows)

    def run(f):
        out = []
        for h1, hs2, m1, nzone, nspec in py:
            h = h1.copy()
            f(h, hs2, m1, nzone, nspec, np.zeros(16))
            out.append(h[1:, 1:601].ravel(order="F"))
        return np.array(out)

    _check(fort, run(mix_m.mix_zones_mean), run(mix_m._mix_zones_mean_nb))


@needs_gfortran
def test_mix_clean() -> None:
    """mix_clean against mix.f lines 468–475 (DO 180), abundances drawn around 0 and 1 to reach every clip."""
    rng = np.random.default_rng(RNG_SEED + 52)
    rows, py = [], []
    for k in range(N_ARRAY):
        hcomp = np.zeros((15, JSON))
        hcomp[:, :600] = rng.uniform(-0.1, 1.1, (15, 600))
        m, nspec = int(rng.integers(500, 600)), (15 if k % 2 else 11)
        rows.append([hcomp, m, nspec])
        h1 = np.zeros((16, JSON + 1))
        h1[1:, 1:] = hcomp
        py.append([h1, m, nspec])
    args = {"HCOMP": ("REAL*8", "15,JSON"), "M": ("INTEGER", ""), "NSPEC": ("INTEGER", "")}
    fort = fortran("mix.f", MIX_HEAD, [(468, 475)], args, ["HCOMP", "M", "NSPEC"], ["HCOMP(:,1:600)"], rows)

    def run(f):
        out = []
        for h1, m, nspec in py:
            h = h1.copy()
            f(h, m, nspec)
            out.append(h[1:, 1:601].ravel(order="F"))
        return np.array(out)

    _check(fort, run(mix_m.mix_clean), run(mix_m._mix_clean_nb))


# --- liburn.py: SAFEDIVEXP -------------------------------------------------------------------------------------------


def test_safedivexp() -> None:
    """liburn's safedivexp against SAFEDIVEXP through liburn's f2py extension (the recording harness cannot rename
    SAFEDIVEXP, which shares liburn.f; its calls are covered by liburn's replays too), around the cut 709.7827."""
    sys.path.insert(0, os.path.join(BUILD, "f2py", "liburn"))
    ext = pytest.importorskip("liburn_f2py")
    from pyrec.liburn import safedivexp
    rng = np.random.default_rng(RNG_SEED + 60)
    cases = [(rng.uniform(-1.0, 1.0) * 10.0 ** rng.uniform(-30, 30), rng.uniform(-800.0, 800.0))
             for _ in range(N_RANDOM)]
    cases += [(1.0, 709.7827), (1.0, np.nextafter(709.7827, 0.0)), (-2.5, 709.0), (0.0, 1e3), (3.0, -745.0)]
    for num, ex in cases:
        got, _ = ext.safedivexp(num, ex)                   # scalars are intent(in,out): returned
        assert same_bits(got, safedivexp(num, ex)), (num, ex)
