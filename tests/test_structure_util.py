"""Unit tests of group 3's utility functions against the Fortran lines they translate.

Group 3 (the structure: engeb, spline, crrect, ...) got its per-routine utility functions in the light
reorganization of Nov 15, 2026 (each routine its own copies, named with the routine as prefix).
Each is tested here as tests/test_evolution_util.py tests group 4's: the Fortran lines it translates are copied
from yrec/src by line range into a subroutine with the routine's own declarations and DATA, compiled with gfortran's
release flags, and run on random inputs over the ranges the solar run meets and on the edges of each branch; the
Python utility (plain) and its Numba kernel (`_<name>_nb`) must agree with the Fortran to the last bit. The
routine-level replays (every recorded call) are in tests/test_structure.py.

    python -m pytest tests/test_structure_util.py      # gfortran on the path

The snippets are compiled in build/test-cwd-g3/unit (test_evolution_util's machinery, with the modules group 3's
routines USE added).

Functions
---------
fortran : test_evolution_util.fortran, compiled in this group's folder with its modules.
fortran_mixed : The same, for outputs that mix REAL*8 and INTEGER (read back by their kinds).

Tests
-----
test_engeb_comp_sums, test_engeb_fprf, test_engeb_screen, test_engeb_r1 : engeb.py's utilities.
test_spline_piece, test_spline_linear : spline.py's.
test_crrect_largest, test_crrect_apply : crrect.py's.

"""

import os
import struct
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_evolution_util as teu  # noqa: E402
from pyrec_oop.solver import crrect as crrect_m  # noqa: E402
from pyrec_oop.network import engeb as engeb_m  # noqa: E402
from pyrec_oop.utilities import spline as spline_m  # noqa: E402

UNIT = os.path.join(teu.BUILD, "test-cwd-g3", "unit")  # Compiled snippets, keyed by their source's hash.
MODULES = teu.MODULES + ["fluxes_mod", "debhu_mod", "ctol_mod", "comp_mod"]  # Group 3's USEs added.
RNG_SEED = 20261116  # The random inputs' seed.
N_RANDOM = 2000  # Random rows per test.
N_ARRAY = 8  # Rows for the tests whose inputs hold whole JSON arrays.
JSON = teu.JSON  # dimensions_mod's JSON (the Fortran arrays' length).

ENGEB_HEAD = (13, 462)  # engeb.f: USE DIMENSIONS_MOD ... SAVE.
SPLINE_HEAD = (6, 48)  # spline.f: IMPLICIT NONE ... the declarations (no USE).
CRRECT_HEAD = (26, 109)  # crrect.f: USE DIMENSIONS_MOD ... SAVE.

needs_gfortran = teu.needs_gfortran
_check = teu._check
_sides = teu._sides


def fortran(*args, **kwargs):
    """test_evolution_util.fortran, compiled in build/test-cwd-g3/unit with MODULES (its globals restored after)."""
    saved = teu.UNIT, teu.MODULES
    teu.UNIT, teu.MODULES = UNIT, MODULES
    try:
        return teu.fortran(*args, **kwargs)
    finally:
        teu.UNIT, teu.MODULES = saved


def fortran_mixed(src: str, header: tuple, body: list, args: dict, inputs: list, outputs: list, rows: list,
                  kinds: list) -> list:
    """Run the Fortran lines as fortran() does, with outputs of mixed kinds.

    Parameters
    ----------
    src, header, body, args, inputs, outputs, rows
        As fortran()'s.
    kinds : list of tuple
        (kind, count) for each output name, in order: kind "d" for REAL*8, "i" for a default INTEGER (written by
        Z16.16 as 16 hex digits); count, the number of values.

    Returns
    -------
    list of list
        The outputs of each row, floats and ints as their kinds.

    """
    out = fortran(src, header, body, args, inputs, outputs, rows, raw=True)
    res = []
    for line in out.strip().split("\n"):
        toks = line.split()
        vals, k = [], 0
        for kind, n in kinds:
            for h in toks[k:k + n]:
                vals.append(struct.unpack(">d", bytes.fromhex(h))[0] if kind == "d" else int(h, 16))
            k += n
        res.append(vals)
    return res


# --- engeb.py --------------------------------------------------------------------------------------------------------


@needs_gfortran
def test_engeb_comp_sums() -> None:
    """engeb_comp_sums against engeb.f lines 507–517 (loop 10, with ZNUC**1.58 through gfortran's own code)."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for _ in range(N_RANDOM):
        xf = np.zeros(13)
        xf[[1, 2, 4, 5, 6, 7, 8, 9, 10]] = rng.uniform(0.0, 1.0, 9) * np.array([0.75, 2e-5, 1e-4, 0.3, 3e-3, 4e-5,
                                                                                1e-3, 9e-3, 2e-5])
        rows.append([xf])
    rows.append([np.zeros(13)])
    sums = {n: ("REAL*8", "") for n in ("AMU", "EMU", "XTR", "ZET")}
    fort = fortran("engeb.f", ENGEB_HEAD, [(507, 517)], {"XFRAC": ("REAL*8", "13"), **sums}, ["XFRAC"],
                   ["AMU", "EMU", "XTR", "ZET"], rows)
    plain, numba = _sides(engeb_m.engeb_comp_sums, [[np.concatenate(([0.0], r[0]))] for r in rows])
    _check(fort, plain, numba)


@needs_gfortran
def test_engeb_fprf() -> None:
    """engeb_fprf against engeb.f lines 620–630, both cuts (0.01 in single precision, DEGD = 1.5) and between."""
    rng = np.random.default_rng(RNG_SEED + 1)
    efm = list(10.0 ** rng.uniform(-3.0, 2.0, N_RANDOM))
    sp = float(np.float32(1e-2))
    efm += [sp, np.nextafter(sp, 1.0), np.nextafter(sp, 0.0), 1e-2, 10.0 ** 1.5, np.nextafter(10.0 ** 1.5, 0.0)]
    rows = [[e] for e in efm]
    fort = fortran("engeb.f", ENGEB_HEAD, [(620, 630)], {"EFMKT": ("REAL*8", ""), "FPRF": ("REAL*8", "")},
                   ["EFMKT"], ["FPRF"], rows)
    plain, numba = _sides(engeb_m.engeb_fprf, rows)
    _check(fort, plain, numba)


@needs_gfortran
def test_engeb_screen() -> None:
    """engeb_screen against engeb.f lines 668–710 (loop 30): weak, intermediate, and strong branches, with the
    derivatives DSCR and DSCT."""
    rng = np.random.default_rng(RNG_SEED + 2)
    rows = []
    for k in range(N_RANDOM):
        tm1 = 10.0 ** rng.uniform(-3.0, 1.0)  # UWK = TM1*ZPRD spans all three branches.
        xxl6, xxl8, xtr = rng.uniform(0.01, 2.0, 3)
        amu, zbar, z58, z28, z33 = rng.uniform(0.3, 2.0, 5)
        weak = 0.03 if k % 2 else 10.0 ** rng.uniform(-2.0, 1.0)
        rows.append([tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, weak])
    names = ["TM1", "XXL6", "XXL8", "XTR", "AMU", "ZBAR", "Z58", "Z28", "Z33"]
    outs = ["UTOT", "DSCR", "DSCT"]
    fort = fortran("engeb.f", ENGEB_HEAD, [(668, 710)], {**{n: ("REAL*8", "") for n in names},
                                                        **{n: ("REAL*8", "13") for n in outs}},
                   names + ["WEAKSCREENING"], outs, rows)

    def run(f):
        out = []
        for r in rows:
            utot, dscr, dsct = np.zeros(14), np.zeros(14), np.zeros(14)
            f(*r, utot, dscr, dsct)
            out.append(np.concatenate((utot[1:], dscr[1:], dsct[1:])))
        return np.array(out)

    _check(fort, run(engeb_m.engeb_screen), run(engeb_m._engeb_screen_nb))


@needs_gfortran
def test_engeb_r1() -> None:
    """engeb_r1 against engeb.f lines 749–750 (R1 of loop 40) for I = 1-7, and lines 805–806 (QRBE7) for I = 8."""
    rng = np.random.default_rng(RNG_SEED + 3)
    rows8, rows = [], []
    for _ in range(N_RANDOM):
        t9 = 10.0 ** rng.uniform(-3.0, -1.0)
        t9p13 = t9 ** (1.0 / 3.0)
        vals = [1.0 / (t9p13 * t9p13), 1.0 / t9p13, t9p13, t9p13 * t9p13, t9]
        qs0e, qqs0ee = rng.uniform(0.5, 1.5, 8), rng.uniform(0.5, 1.5, 8)
        for i in range(1, 8):
            rows.append([i, *vals, qs0e, qqs0ee])
        rows8.append([8, *vals, qs0e, qqs0ee])
    names = ["T9M23", "T9M13", "T9P13", "T9P23", "T9"]
    args = {"I": ("INTEGER", ""), **{n: ("REAL*8", "") for n in names}, "R1": ("REAL*8", "")}
    fort = fortran("engeb.f", ENGEB_HEAD, [(749, 750)], args, ["I", *names, "QS0E", "QQS0EE"], ["R1"], rows)
    fort8 = fortran("engeb.f", ENGEB_HEAD, [(805, 806)], {**args, "QRBE7": ("REAL*8", "")},
                    ["I", *names, "QS0E", "QQS0EE"], ["QRBE7"], rows8)
    padded = [[r[0], *r[1:6], np.concatenate(([0.0], r[6])), np.concatenate(([0.0], r[7]))] for r in rows + rows8]
    plain, numba = _sides(engeb_m.engeb_r1, padded)
    _check(np.vstack([fort, fort8]), plain, numba)


# --- spline.py -------------------------------------------------------------------------------------------------------


def _spline_rows(rng, n: int) -> list:
    """n random pieces (x, a, ya, b, yb, c) with a < x < b, and the edges x = a, x = b."""
    rows = []
    for k in range(n):
        a = rng.uniform(-1.0, 1.0)
        b = a + 10.0 ** rng.uniform(-6.0, 0.0)
        x = a if k % 50 == 0 else b if k % 50 == 1 else rng.uniform(a, b)
        ya, yb, c = rng.uniform(-10.0, 10.0, 3)
        rows.append([x, a, ya, b, yb, c])
    return rows


@needs_gfortran
def test_spline_piece() -> None:
    """spline_piece against spline.f lines 68–69 (label 10's piece: a = Z1, b = XTABS1, c = W2) and 81–82 (label
    30's: a = XTABS, b = Z1, c = V2), which fix how the arguments map; 104–105, 128–129, and 141–142 are the same
    formula under other names."""
    rng = np.random.default_rng(RNG_SEED + 20)
    rows = _spline_rows(rng, N_RANDOM)
    names = ["XVALS", "Z1", "Z2", "XTABS1", "YTABS1", "W2"]
    fort10 = fortran("spline.f", SPLINE_HEAD, [(68, 69)], {**{n: ("REAL*8", "") for n in names},
                                                          "SPLINE": ("REAL*8", "")}, names, ["SPLINE"], rows)
    names30 = ["XVALS", "XTABS", "YTABS", "Z1", "Z2", "V2"]
    fort30 = fortran("spline.f", SPLINE_HEAD, [(81, 82)], {**{n: ("REAL*8", "") for n in names30},
                                                          "SPLINE": ("REAL*8", "")}, names30, ["SPLINE"], rows)
    plain, numba = _sides(spline_m.spline_piece, rows)
    _check(fort10, plain, numba)
    _check(fort30, plain, numba)


@needs_gfortran
def test_spline_linear() -> None:
    """spline_linear against spline.f lines 71–72 (the linear fallback)."""
    rng = np.random.default_rng(RNG_SEED + 21)
    rows = []
    for _ in range(N_RANDOM):
        xt = rng.uniform(-1.0, 1.0)
        xt1 = xt + 10.0 ** rng.uniform(-6.0, 0.0)
        rows.append([rng.uniform(xt - 1.0, xt1 + 1.0), xt, rng.uniform(-10, 10), xt1, rng.uniform(-10, 10)])
    names = ["XVALS", "XTABS", "YTABS", "XTABS1", "YTABS1"]
    fort = fortran("spline.f", SPLINE_HEAD, [(71, 72)], {**{n: ("REAL*8", "") for n in names},
                                                        "SPLINE": ("REAL*8", "")}, names, ["SPLINE"], rows)
    plain, numba = _sides(spline_m.spline_linear, rows)
    _check(fort, plain, numba)


# --- crrect.py -------------------------------------------------------------------------------------------------------


def _crrect_rows(rng) -> list:
    """N_ARRAY random corrections HHB(4,JSON) and luminosities HL(JSON), with M from 3 to 1200, ties included."""
    rows = []
    for k in range(N_ARRAY):
        m = int(rng.integers(3, 1200))
        hhb = np.zeros((4, JSON))
        hhb[:, :m] = rng.normal(0.0, 1.0, (4, m)) * 10.0 ** rng.uniform(-8.0, -2.0, (4, m))
        if k % 2:
            hhb[:, m // 2] = hhb[:, m // 3]  # A tie: the later shell wins (.LE.).
        hl = np.zeros(JSON)
        hl[:m] = 10.0 ** rng.uniform(-3.0, 1.0, m) * np.sign(rng.uniform(-0.1, 1.0, m))
        rows.append([m, hhb, hl])
    return rows


@needs_gfortran
def test_crrect_largest() -> None:
    """crrect_largest against crrect.f lines 214–240 (loops 30 and 40): HMAX and NHMAX."""
    rng = np.random.default_rng(RNG_SEED + 30)
    rows = _crrect_rows(rng)
    args = {"M": ("INTEGER", ""), "HHB": ("REAL*8", "4,JSON"), "HL": ("REAL*8", "JSON"), "HMAX": ("REAL*8", "4"),
            "NHMAX": ("INTEGER", "4"), "TEST": ("REAL*8", "")}
    fort = fortran_mixed("crrect.f", CRRECT_HEAD, [(214, 240)], args, ["M", "HHB", "HL"], ["HMAX", "NHMAX"], rows,
                         [("d", 4), ("i", 4)])
    for f in (crrect_m.crrect_largest, crrect_m._crrect_largest_nb):
        for r, want in zip(rows, fort):
            m, hhb, hl = r
            hb = np.zeros((5, JSON + 1))
            hb[1:, 1:] = hhb
            h = np.concatenate(([0.0], hl))
            hmax = np.zeros(5)
            nhmax = np.zeros(5, dtype=np.int64)
            f(m, hb, h, hmax, nhmax)
            assert teu.same_bits(hmax[1:], np.array(want[:4])), (f.__name__, m)
            assert list(nhmax[1:]) == want[4:], (f.__name__, m)


@needs_gfortran
def test_crrect_apply() -> None:
    """crrect_apply against crrect.f lines 282–291 (loop 90): the damped corrections added to HP, HPP, HT, HTT, HR,
    and HL."""
    rng = np.random.default_rng(RNG_SEED + 31)
    rows, py = [], []
    for m, hhb, hl in _crrect_rows(rng):
        fact = float(rng.uniform(0.1, 1.0))
        base = [np.zeros(JSON) for _ in range(5)]
        for b in base:
            b[:m] = rng.uniform(-20.0, 40.0, m)
        rows.append([m, fact, hhb, *base, hl])
        py.append((m, fact, hhb, base, hl))
    names = ["HP", "HPP", "HT", "HTT", "HR", "HL"]
    args = {"M": ("INTEGER", ""), "FACT": ("REAL*8", ""), "HHB": ("REAL*8", "4,JSON"),
            **{n: ("REAL*8", "JSON") for n in names}, "TEMP": ("REAL*8", "")}
    fort = fortran("crrect.f", CRRECT_HEAD, [(282, 291)], args, ["M", "FACT", "HHB", *names], names, rows)

    def run(f):
        out = []
        for m, fact, hhb, base, hl in py:
            hb = np.zeros((5, JSON + 1))
            hb[1:, 1:] = hhb
            arrs = [np.concatenate(([0.0], a)) for a in (*base, hl)]
            f(m, fact, hb, *arrs)
            out.append(np.concatenate([a[1:] for a in arrs]))
        return np.array(out)

    _check(fort, run(crrect_m.crrect_apply), run(crrect_m._crrect_apply_nb))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
