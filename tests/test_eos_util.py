"""Unit tests of the EOS block's and eqstat2's chain's utility functions against the Fortran lines they translate.

In the OPAL 2006 EOS (esac06, rhoofp06, radsub06) and eqstat2's chain (eqstat2, eqsaha, eqrelv, mu), each routine's
small utility functions (its own copies, named with the routine as prefix) are tested here, before the routine-level
replays of tests/test_eos06.py and tests/test_eqstat.py.

How a utility is tested (as tests/test_evolution_util.py): The Fortran lines it translates are copied from yrec/src
at test time, by line range, into a subroutine with the routine's own declarations and DATA (its header, from its
first USE to its SAVE), with the routine's locals that the lines read or set made its arguments; a small main program
reads the inputs (arguments and module variables) and writes the outputs as bit patterns (Z16). Integer outputs are
copied into REAL*8 variables by lines appended after the copied ones. The two are compiled with gfortran's release
flags (-O3, as yrec/src/Makefile), in separate files so that the lines are not inlined into the driver. The Python
utility (plain) and its Numba kernel (`_<name>_nb`) are then compared with the Fortran to the last bit on random
inputs over the ranges the solar run meets and on the edge cases of each branch.

    python -m pytest tests/test_eos_util.py      # from build/test-cwd/ (gfortran on the path)

Functions
---------
fortran : Compile the Fortran lines of one utility (cached) and run them on rows of inputs.

Tests
-----
test_radsub06_prad : radsub06.py's radiation pressure.
test_rhoofp06_prad, test_rhoofp06_xindex, test_rhoofp06_tindex : rhoofp06.py's utilities.
test_esac06_xindex, test_esac06_rindex, test_esac06_tindex : esac06.py's bisections.
test_eqbound06_tsearch, test_eqbound06_rsearch : eqbound06.py's linear searches.
test_oeqos06_derivs, test_oeqos06_beta : oeqos06.py's derivatives and radiation fraction.
test_mu_ions : mu.py's ions' term.
test_eqsaha_saha_k, test_eqsaha_helium_k : eqsaha.py's Saha constants.
test_eqrelv_tcolumns : eqrelv.py's columns for the interpolation in log T.
test_eqstat2_comp, test_eqstat2_step : eqstat2.py's composition (without metal diffusion) and smooth step.
test_setscv_three_point : setscv.py's stencil start (plain only: setscv has no kernel).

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
UNIT = os.path.join(BUILD, "test-cwd", "unit-eos")  # Compiled snippets, keyed by their source's hash.
sys.path.insert(0, PYREC)

from pyrec._translated.eos import aeos06_mod  # noqa: E402
from pyrec._translated.eos import eqbound06 as eqbound06_m  # noqa: E402
from pyrec._translated.eos import eqrelv as eqrelv_m  # noqa: E402
from pyrec._translated.eos import eqsaha as eqsaha_m  # noqa: E402
from pyrec._translated.eos import eqstat2 as eqstat2_m  # noqa: E402
from pyrec._translated.eos import esac06 as esac06_m  # noqa: E402
from pyrec._translated.eos import mu as mu_m  # noqa: E402
from pyrec._translated.eos import oeqos06 as oeqos06_m  # noqa: E402
from pyrec._translated.eos import radsub06 as radsub06_m  # noqa: E402
from pyrec._translated.eos import rhoofp06 as rhoofp06_m  # noqa: E402
from pyrec._translated.eos import setscv as setscv_m  # noqa: E402

FFLAGS = ["-ffixed-line-length-132", "-O3", "-w"]  # yrec/src/Makefile's release flags (warnings off).
MODULES = ["aeos06_mod", "eeeos06_mod", "eos06misc_mod", "iounits_mod", "constants_mod", "comp_mod",
           "nmlpar_mod", "ccr_mod", "debhu_mod", "scveos_mod"]  # The modules a snippet may USE, compiled first.
RNG_SEED = 20261115  # The random inputs' seed.
N_RANDOM = 2000  # Random rows per test.
N_GRID = 200  # Rows for the tests that read a grid (the grid itself is read once).
NR, NT, MX = 169, 197, 5  # The OPAL 2006 table's dimensions.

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


def _values(x) -> str:
    """An input (scalar or array, flattened as Fortran stores it) as one line."""
    return " ".join(_fmt(v) for v in np.ravel(x, order="F"))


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
            after: tuple = (), once: tuple = (), once_values: tuple = ()) -> np.ndarray:
    """Run the Fortran lines of one utility on rows of inputs.

    Parameters
    ----------
    src : str
        The routine's file in yrec/src (rhoofp06.f).
    header : tuple of int, or tuple of tuple of int
        The line range of the routine's head copied before the lines: from its first USE to its SAVE (or several
        ranges, to leave out a DATA statement on a local made an argument).
    body : list of tuple of int
        The line ranges copied, in order.
    args : dict
        {name: (type, dims)} of the routine's locals made the snippet's arguments, as the driver declares them
        (`("REAL*8", "")`, `("INTEGER", "")`); their declarations in the header stand, and names the header does not
        declare are declared after it with these types.
    inputs : list of str
        The names read for each row, in order: arguments and module variables (USE'd by the driver).
    outputs : list of str
        The names written after the lines ran (REAL*8 only, arrays in full).
    rows : list of list
        The input values, one list per row.
    after : tuple of str, optional
        Fortran statements appended after the copied lines (copying integer results into REAL*8 outputs).
    once : tuple of str, optional
        Module variables read once, before the rows (a table's grid).
    once_values : tuple, optional
        Their values, in order.

    Returns
    -------
    np.ndarray, shape: `(len(rows), n_out)`, dtype: ``float64``
        The outputs, row by row (bit patterns read back as doubles).

    """
    # Step 1: Write the snippet and the driver.
    names = list(args)
    ranges = header if isinstance(header[0], tuple) else (header,)
    head_src = sum((_lines(src, *h) for h in ranges), [])
    head = [_wrap("      SUBROUTINE SNIP(", names, ")")] + head_src
    head = [ln for ln in head if ln.strip().upper() != "SAVE"]  # dummies cannot be SAVE'd
    declared = " ".join(ln.upper() for ln in head_src if ln[:1] not in "cC*!")
    extra = [f"      {t} {n}" for n, (t, d) in args.items() if n.upper() not in declared.replace(",", " ").split()
             and not d]
    body_lines = sum((_lines(src, a, b) for a, b in body), [])
    lines = head + extra + body_lines + [f"      {a}" for a in after] + ["      RETURN", "      END"]
    snip = "\n".join(lines) + "\n"
    used = [ln.split()[1] for ln in head_src if ln.strip().upper().startswith("USE ")]
    decl = [f"      {t} {n}" + (f"({d})" if d else "") for n, (t, d) in args.items()]
    main = "\n".join(["      PROGRAM DRIVER"] + [f"      USE {u}" for u in used] + ["      IMPLICIT NONE"]
                     + decl + ["      INTEGER K_, N_"] + [f"      READ(5,*) {n}" for n in once]
                     + ["      READ(5,*) N_", "      DO K_ = 1, N_"]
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
    text = "".join(_values(v) + "\n" for v in once_values)
    text += f"{len(rows)}\n" + "".join("\n".join(_values(x) for x in row) + "\n" for row in rows)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()
    vals = [struct.unpack(">d", bytes.fromhex(h))[0] for h in out]
    return np.array(vals).reshape(len(rows), -1)


def _sides(f, rows) -> tuple:
    """The plain function and its kernel applied to each row: two arrays of results (as float64)."""
    nb = getattr(sys.modules[f.__module__], f"_{f.__name__}_nb")
    plain = np.array([np.ravel(f(*r)) for r in rows], dtype=np.float64)
    numba = np.array([np.ravel(nb(*r)) for r in rows], dtype=np.float64)
    return plain, numba


def _check(fort: np.ndarray, plain: np.ndarray, numba: np.ndarray) -> None:
    """Assert Fortran, plain, and Numba agree to the last bit, naming the first row that does not."""
    assert fort.shape == plain.shape == numba.shape, (fort.shape, plain.shape, numba.shape)
    for side, got in (("plain", plain), ("numba", numba)):
        bad = np.nonzero(np.any(fort.view(np.int64) != got.view(np.int64), axis=1))[0]
        assert not len(bad), (side, int(bad[0]), fort[bad[0]], got[bad[0]], f"{len(bad)} rows differ")


def _t6_grid() -> np.ndarray:
    """A T6LIST(NR, NT) whose row 1 decreases with its index, as the OPAL table's (from 200 to 0.00187)."""
    t6list = np.zeros((NR, NT))
    t6list[0, :] = np.geomspace(200.0, 0.00187, NT)
    return t6list


def _rho_grid() -> np.ndarray:
    """A RHO(NR) increasing with its index, as the OPAL table's (from 1e-14 to 1e7 g/cc)."""
    return np.geomspace(1.0e-14, 1.0e7, NR)


def _near(rng, grid: np.ndarray, n: int) -> list:
    """n values: random within the grid's range, and each kind of edge (grid points, their neighbors, the ends)."""
    lo, hi = float(min(grid)), float(max(grid))
    vals = list(np.exp(rng.uniform(np.log(lo), np.log(hi), n // 2)))
    for g in rng.choice(grid, n // 6):
        vals += [float(g), float(np.nextafter(g, 0.0)), float(np.nextafter(g, np.inf))]
    return vals[:n] + [lo, hi]


# --- radsub06.py and rhoofp06.py -------------------------------------------------------------------------------------

RADSUB06_HEAD = (11, 54)  # radsub06.f: USE EOS06MISC_MOD ... save.
RHOOFP06_HEAD = (12, 43)  # rhoofp06.f: USE AEOS06_MOD ... save.


@needs_gfortran
def test_radsub06_prad() -> None:
    """radsub06_prad against radsub06.f lines 56 and 76 (PR = 4/3 RAT T6**4, RAT = SIGMACC)."""
    rng = np.random.default_rng(RNG_SEED)
    rows = [[t] for t in list(10.0 ** rng.uniform(-3.0, 2.5, N_RANDOM)) + [0.0, 1.0, 200.0, 0.00187]]
    fort = fortran("radsub06.f", RADSUB06_HEAD, [(56, 56), (76, 76)], {"T6": ("REAL*8", ""), "PR": ("REAL*8", "")},
                   ["T6"], ["PR"], rows)
    _check(fort, *_sides(radsub06_m.radsub06_prad, rows))


@needs_gfortran
def test_rhoofp06_prad() -> None:
    """rhoofp06_prad against rhoofp06.f lines 44 and 46 (with IRAD = 1)."""
    rng = np.random.default_rng(RNG_SEED + 1)
    rows = [[t] for t in list(10.0 ** rng.uniform(-3.0, 2.5, N_RANDOM)) + [0.0, 1.0, 200.0, 0.00187]]
    fort = fortran("rhoofp06.f", RHOOFP06_HEAD, [(44, 44), (46, 46)],
                   {"T6": ("REAL*8", ""), "IRAD": ("INTEGER", ""), "PR": ("REAL*8", "")},
                   ["T6", "IRAD"], ["PR"], [[r[0], 1] for r in rows])
    _check(fort, *_sides(rhoofp06_m.rhoofp06_prad, rows))


def _x_values(rng) -> list:
    """X values for the bisections in X: random in [0, 0.85], and each table's X and its neighbors +- XTOL."""
    xs = list(rng.uniform(0.0, 0.85, N_RANDOM))
    for xa in aeos06_mod.xa[1:]:
        for d in (0.0, 1.0e-7, -1.0e-7):
            v = float(xa) + d
            xs += [v, float(np.nextafter(v, 0.0)), float(np.nextafter(v, 1.0))]
    return [x for x in xs if x >= 0.0] + [1.0e-6, float(np.nextafter(1.0e-6, 0.0)), 0.0]


@needs_gfortran
def test_rhoofp06_xindex() -> None:
    """rhoofp06_xindex against rhoofp06.f lines 49–60 (label 8; MLO)."""
    xs = _x_values(np.random.default_rng(RNG_SEED + 2))
    fort = fortran("rhoofp06.f", RHOOFP06_HEAD, [(49, 60)],
                   {"X": ("REAL*8", ""), "MLO": ("INTEGER", ""), "RMLO": ("REAL*8", "")},
                   ["X"], ["RMLO"], [[x] for x in xs], after=("RMLO = MLO",))
    _check(fort, *_sides(rhoofp06_m.rhoofp06_xindex, [[x, aeos06_mod.xa] for x in xs]))


@needs_gfortran
def test_rhoofp06_tindex() -> None:
    """rhoofp06_tindex against rhoofp06.f lines 62–77 (label 11 to 14; KLO), on a T6 grid like the table's."""
    t6list = _t6_grid()
    t6s = _near(np.random.default_rng(RNG_SEED + 3), t6list[0], N_GRID)
    fort = fortran("rhoofp06.f", RHOOFP06_HEAD, [(62, 77)],
                   {"T6": ("REAL*8", ""), "KLO": ("INTEGER", ""), "RKLO": ("REAL*8", "")},
                   ["T6"], ["RKLO"], [[t] for t in t6s], after=("RKLO = KLO",), once=("T6LIST",),
                   once_values=(t6list,))
    py = np.zeros((NR + 1, NT + 1))
    py[1:, 1:] = t6list
    _check(fort, *_sides(rhoofp06_m.rhoofp06_tindex, [[t, py] for t in t6s]))


# --- esac06.py -------------------------------------------------------------------------------------------------------

ESAC06_HEAD = (11, 227)  # esac06.f: USE IOUNITS_MOD ... save.


@needs_gfortran
def test_esac06_xindex() -> None:
    """esac06_xindex against esac06.f lines 269–279 (label 8; I = IHI, and IMD)."""
    xs = _x_values(np.random.default_rng(RNG_SEED + 4))
    fort = fortran("esac06.f", ESAC06_HEAD, [(269, 279)],
                   {"XH": ("REAL*8", ""), "IHI": ("INTEGER", ""), "IMD": ("INTEGER", ""), "R1": ("REAL*8", ""),
                    "R2": ("REAL*8", "")}, ["XH", "IMD"], ["R1", "R2"], [[x, 0] for x in xs],
                   after=("R1 = IHI", "R2 = IMD"))
    _check(fort, *_sides(esac06_m.esac06_xindex, [[x, aeos06_mod.xa, 0] for x in xs]))


@needs_gfortran
def test_esac06_rindex() -> None:
    """esac06_rindex against esac06.f lines 295–310 (label 12 to 13; I = IHI, and IMD), on a rho grid like the
    table's, grid points and their neighbors included."""
    rho = _rho_grid()
    rs = _near(np.random.default_rng(RNG_SEED + 5), rho, N_GRID)
    fort = fortran("esac06.f", ESAC06_HEAD, [(295, 310)],
                   {"SLR": ("REAL*8", ""), "I": ("INTEGER", ""), "IMD": ("INTEGER", ""), "R1": ("REAL*8", ""),
                    "R2": ("REAL*8", "")}, ["SLR", "IMD"], ["R1", "R2"], [[r, 0] for r in rs],
                   after=("R1 = I", "R2 = IMD"), once=("RHO",), once_values=(rho,))
    py = np.concatenate(([0.0], rho))
    _check(fort, *_sides(esac06_m.esac06_rindex, [[r, py, 0] for r in rs]))


@needs_gfortran
def test_esac06_tindex() -> None:
    """esac06_tindex against esac06.f lines 318–333 (label 11 to 14; I = ILO, IHI, and IMD), on a T6 grid like the
    table's."""
    t6list = _t6_grid()
    t6s = _near(np.random.default_rng(RNG_SEED + 6), t6list[0], N_GRID)
    fort = fortran("esac06.f", ESAC06_HEAD, [(318, 333)],
                   {"T6": ("REAL*8", ""), "I": ("INTEGER", ""), "IHI": ("INTEGER", ""), "IMD": ("INTEGER", ""),
                    "R1": ("REAL*8", ""), "R2": ("REAL*8", ""), "R3": ("REAL*8", "")},
                   ["T6", "IMD"], ["R1", "R2", "R3"], [[t, 0] for t in t6s],
                   after=("R1 = I", "R2 = IHI", "R3 = IMD"), once=("T6LIST",), once_values=(t6list,))
    py = np.zeros((NR + 1, NT + 1))
    py[1:, 1:] = t6list
    _check(fort, *_sides(esac06_m.esac06_tindex, [[t, py, 0] for t in t6s]))


# --- eqbound06.py ----------------------------------------------------------------------------------------------------

EQBOUND06_HEAD = (9, 34)  # eqbound06.f: USE AEOS06_MOD ... SAVE.


@needs_gfortran
def test_eqbound06_tsearch() -> None:
    """eqbound06_tsearch against eqbound06.f lines 69–77 (labels 10 and 20), from random starts K3, on a T6 grid like
    the table's (T6A decreasing), grid points and their neighbors included."""
    rng = np.random.default_rng(RNG_SEED + 7)
    t6a = _t6_grid()[0]
    t6s = [t for t in _near(rng, t6a, N_GRID) if t6a[-1] < t <= t6a[0]]
    k3s = [int(k) for k in rng.integers(2, NT + 1, len(t6s))]
    fort = fortran("eqbound06.f", EQBOUND06_HEAD, [(69, 77)], {"T6": ("REAL*8", ""), "RK": ("REAL*8", "")},
                   ["T6", "K3"], ["RK"], [[t, k] for t, k in zip(t6s, k3s)], after=("RK = K",), once=("T6A",),
                   once_values=(t6a,))
    py = np.concatenate(([0.0], t6a))
    _check(fort, *_sides(eqbound06_m.eqbound06_tsearch, [[t, py, k] for t, k in zip(t6s, k3s)]))


@needs_gfortran
def test_eqbound06_rsearch() -> None:
    """eqbound06_rsearch against eqbound06.f lines 80–88 (labels 30 and 40), from random starts L2, on a rho grid
    like the table's."""
    rng = np.random.default_rng(RNG_SEED + 8)
    rho = _rho_grid()
    ds = [d for d in _near(rng, rho, N_GRID) if rho[0] <= d < rho[-1]]
    l2s = [int(k) for k in rng.integers(2, NR + 1, len(ds))]
    fort = fortran("eqbound06.f", EQBOUND06_HEAD, [(80, 88)], {"D": ("REAL*8", ""), "RL": ("REAL*8", "")},
                   ["D", "L2"], ["RL"], [[d, k] for d, k in zip(ds, l2s)], after=("RL = L",), once=("RHO",),
                   once_values=(rho,))
    py = np.concatenate(([0.0], rho))
    _check(fort, *_sides(eqbound06_m.eqbound06_rsearch, [[d, py, k] for d, k in zip(ds, l2s)]))


# --- oeqos06.py ------------------------------------------------------------------------------------------------------

OEQOS06_HEAD = (34, 78)  # oeqos06.f: USE CONSTANTS_MOD ... SAVE.


@needs_gfortran
def test_oeqos06_derivs() -> None:
    """oeqos06_derivs against oeqos06.f lines 111–116, on random EOS(5..9) of the solar run's signs and sizes."""
    rng = np.random.default_rng(RNG_SEED + 9)
    rows = []
    for _ in range(N_RANDOM):
        eos = np.zeros(10)
        eos[4] = 10.0 ** rng.uniform(-1.0, 3.0)        # dE/dT6
        eos[5] = rng.uniform(0.3, 1.2)                 # dlog P/dlog rho
        eos[6] = rng.uniform(0.5, 4.0)                 # dlog P/dlog T6
        eos[7] = rng.uniform(1.1, 1.7)                 # Gamma_1
        eos[8] = rng.uniform(2.0, 4.0)                 # Gamma_2/(Gamma_2 - 1)
        rows.append([eos])
    names = ["QDP", "QDT", "QCP", "DELA"]
    fort = fortran("oeqos06.f", OEQOS06_HEAD, [(111, 116)], {n: ("REAL*8", "") for n in names}, ["EOS"], names, rows)
    _check(fort, *_sides(oeqos06_m.oeqos06_derivs, [[np.concatenate(([0.0], r[0]))] for r in rows]))


@needs_gfortran
def test_oeqos06_beta() -> None:
    """oeqos06_beta against oeqos06.f lines 118–121, over the table's T6 range."""
    rng = np.random.default_rng(RNG_SEED + 10)
    rows = []
    for _ in range(N_RANDOM):
        t6 = 10.0 ** rng.uniform(np.log10(0.00187), np.log10(200.0))
        p12 = 10.0 ** rng.uniform(-6.0, 6.0) * t6 ** 4
        rows.append([t6 * 1.0e6, p12 * 1.0e12, 10.0 ** rng.uniform(-10.0, 3.0), t6, p12])
    names = ["T", "P", "D", "T6", "P12"]
    outs = ["BETA14", "BETA", "BETAI", "RMU"]
    fort = fortran("oeqos06.f", OEQOS06_HEAD, [(118, 121)], {n: ("REAL*8", "") for n in names + outs}, names, outs,
                   rows)
    _check(fort, *_sides(oeqos06_m.oeqos06_beta, rows))


# --- mu.py -----------------------------------------------------------------------------------------------------------

MU_HEAD = (9, 30)  # mu.f: USE COMP_MOD ... SAVE.
XENV, ZENV, AMUENV = 0.7091, 0.0170, 0.7319  # An envelope composition like the solar run's (comp_mod's inputs).


def _comp_rows(rng) -> list:
    """(X, Z) pairs: random around the envelope's, the envelope's itself, and |dX| + |dZ| at the 1e-5 cut."""
    rows = [(XENV + rng.uniform(-0.7, 0.29), ZENV + rng.uniform(-0.016, 0.01)) for _ in range(N_RANDOM // 2)]
    rows += [(XENV + rng.uniform(-2e-5, 2e-5), ZENV + rng.uniform(-1e-5, 1e-5)) for _ in range(N_RANDOM // 2)]
    rows += [(XENV, ZENV), (XENV + 1.0e-5, ZENV), (XENV + 0.5e-5, ZENV - 0.5e-5), (XENV - 1.0e-5, ZENV)]
    return rows


@needs_gfortran
def test_mu_ions() -> None:
    """mu_ions against mu.f lines 33–44, both branches and the cut between them."""
    rows = _comp_rows(np.random.default_rng(RNG_SEED + 11))
    fort = fortran("mu.f", MU_HEAD, [(33, 44)], {"X": ("REAL*8", ""), "Z": ("REAL*8", ""), "AMU": ("REAL*8", "")},
                   ["X", "Z", "XENV", "ZENV", "AMUENV"], ["AMU"], [[x, z, XENV, ZENV, AMUENV] for x, z in rows])
    _check(fort, *_sides(mu_m.mu_ions, [[x, z, XENV, ZENV, AMUENV] for x, z in rows]))


# --- eqsaha.py -------------------------------------------------------------------------------------------------------

EQSAHA_HEAD = ((11, 52), (54, 55))  # eqsaha.f: USE CONSTANTS_MOD ... SAVE, without DATA E,SAHEX1,SAHEX2 (line 53).
CLN = float(np.log(10.0))  # constants_mod's CLN (set by setups; an input here).
CMKH = -0.4772  # A value of constants_mod's CMKH (set by setups; an input here, on both sides).


@needs_gfortran
def test_eqsaha_saha_k() -> None:
    """eqsaha_saha_k against eqsaha.f lines 63–77 (loop 11): neutral, partly, and fully ionized species."""
    rng = np.random.default_rng(RNG_SEED + 12)
    rows = []
    for _ in range(N_RANDOM):
        tl = rng.uniform(3.3, 6.5)
        rows.append([tl, rng.uniform(-2.0, 18.0), 1.0 / 10.0 ** tl, rng.uniform(1.0, 1.5)])
    args = {"TL": ("REAL*8", ""), "PL": ("REAL*8", ""), "TI": ("REAL*8", ""), "BETAI": ("REAL*8", ""),
            "SAHATT": ("REAL*8", "11"), "SAHAK": ("REAL*8", "11"), "STEMP": ("REAL*8", ""), "NZ0": ("INTEGER", ""),
            "NZ1": ("INTEGER", ""), "R0": ("REAL*8", ""), "R1": ("REAL*8", "")}
    inputs = ["TL", "PL", "TI", "BETAI", "CLN", "CMKH", "SAHATT", "SAHAK"]
    fort = fortran("eqsaha.f", EQSAHA_HEAD, [(63, 77)], args, inputs, ["STEMP", "R0", "R1", "SAHATT", "SAHAK"],
                   [r + [CLN, CMKH, np.zeros(11), np.zeros(11)] for r in rows], after=("R0 = NZ0", "R1 = NZ1"))

    def run(f):
        out = []
        for r in rows:
            sahatt, sahak = np.zeros(12), np.zeros(12)
            stemp, nz0, nz1 = f(*r, CLN, CMKH, sahatt, sahak)
            out.append(np.concatenate(([stemp, nz0, nz1], sahatt[1:], sahak[1:])))
        return np.array(out, dtype=np.float64)

    _check(fort, run(eqsaha_m.eqsaha_saha_k), run(eqsaha_m._eqsaha_saha_k_nb))


@needs_gfortran
def test_eqsaha_helium_k() -> None:
    """eqsaha_helium_k against eqsaha.f lines 78–92: no helium, neutral, He+ only, and He++ (labels 13, 14, 15)."""
    rng = np.random.default_rng(RNG_SEED + 13)
    rows = []
    for k in range(N_RANDOM):
        tl = rng.uniform(3.3, 6.5)
        fxhe = 0.0 if k % 10 == 0 else (1.0e-10 if k % 10 == 1 else rng.uniform(0.05, 0.1))
        stemp = 2.5 * tl - rng.uniform(-2.0, 18.0) + CMKH
        rows.append([fxhe, stemp, 10.0 ** tl, rng.uniform(1.0, 1.5), CLN, 0.0, 0.0, rng.uniform(0.0, 1.0),
                     rng.uniform(0.0, 1.0)])
    rows.append([float(np.nextafter(1.0e-10, 0.0)), 1.0, 1.0e5, 1.0, CLN, 0.0, 0.0, 0.5, 0.5])
    names = ["FXHE", "STEMP", "T", "BETAI", "SAHEK0", "SAHEK1", "SAHEX1", "SAHEX2"]
    args = {**{n: ("REAL*8", "") for n in names}, "L0": ("REAL*8", ""), "L1": ("REAL*8", "")}
    fort = fortran("eqsaha.f", EQSAHA_HEAD, [(78, 92)], args, ["FXHE", "STEMP", "T", "BETAI", "CLN", "SAHEK0",
                                                             "SAHEK1", "SAHEX1", "SAHEX2"],
                   ["L0", "L1", "SAHEK0", "SAHEK1", "SAHEX1", "SAHEX2"], rows,
                   after=("L0 = 0D0", "IF (LNOHE) L0 = 1D0", "L1 = 0D0", "IF (LNOHE2) L1 = 1D0"))
    _check(fort, *_sides(eqsaha_m.eqsaha_helium_k, rows))


# --- eqrelv.py -------------------------------------------------------------------------------------------------------

EQRELV_HEAD = (11, 82)  # eqrelv.f: USE DEBHU_MOD ... SAVE.


@needs_gfortran
def test_eqrelv_tcolumns() -> None:
    """eqrelv_tcolumns against eqrelv.f lines 91 and 101–107, across the table's columns and past both ends (the
    forced JT1), the columns' edges and their neighbors included."""
    rng = np.random.default_rng(RNG_SEED + 14)
    tls = list(rng.uniform(3.0, 10.5, N_RANDOM))
    for j in range(-5, 30):
        v = 5.0 + 0.2 * j
        tls += [v, float(np.nextafter(v, 0.0)), float(np.nextafter(v, 99.0))]
    args = {"TL": ("REAL*8", ""), "TL8": ("REAL*8", ""), "TTUD": ("REAL*8", ""), "TTCU": ("REAL*8", ""),
            "TTDCU": ("REAL*8", ""), "R1": ("REAL*8", ""), "R2": ("REAL*8", ""), "R3": ("REAL*8", "")}
    fort = fortran("eqrelv.f", EQRELV_HEAD, [(91, 91), (101, 107)], args, ["TL"],
                   ["R1", "R2", "R3", "TTUD", "TTCU", "TTDCU"], [[t] for t in tls],
                   after=("R1 = JT1", "R2 = JT2", "R3 = JT3"))
    _check(fort, *_sides(eqrelv_m.eqrelv_tcolumns, [[t] for t in tls]))


# --- eqstat2.py ------------------------------------------------------------------------------------------------------

EQSTAT2_HEAD = (12, 81)  # eqstat2.f: USE COMP_MOD ... SAVE.


@needs_gfortran
def test_eqstat2_comp() -> None:
    """eqstat2_comp against eqstat2.f lines 125–151 (no metal diffusion), with and without LSAHA, both branches and
    the cut between them."""
    rng = np.random.default_rng(RNG_SEED + 15)
    fxenv = rng.uniform(0.0, 1.0, 12) * np.array([2e-6, 2e-6, 3e-5, 3e-5, 3e-5, 2e-4, 0.9, 5e-4, 1e-4, 4e-6, 1e-4,
                                                  0.08])
    rows = [[x, z, XENV, ZENV, AMUENV, fxenv, k % 2 == 0, np.zeros(12)]
            for k, (x, z) in enumerate(_comp_rows(rng))]
    args = {"X": ("REAL*8", ""), "Z": ("REAL*8", ""), "LSAHA": ("LOGICAL*4", ""), "FX": ("REAL*8", "12"),
            "AMU": ("REAL*8", "")}
    fort = fortran("eqstat2.f", EQSTAT2_HEAD, [(125, 151)], args, ["X", "Z", "XENV", "ZENV", "AMUENV", "FXENV",
                                                                   "LSAHA", "FX"], ["AMU", "FX"], rows)

    def run(f):
        out = []
        for x, z, xe, ze, ae, fe, ls, _ in rows:
            fx = np.zeros(13)
            amu = f(x, z, xe, ze, ae, np.concatenate(([0.0], fe)), ls, fx)
            out.append(np.concatenate(([amu], fx[1:])))
        return np.array(out, dtype=np.float64)

    _check(fort, run(eqstat2_m.eqstat2_comp), run(eqstat2_m._eqstat2_comp_nb))


@needs_gfortran
def test_eqstat2_step() -> None:
    """eqstat2_step against eqstat2.f lines 273–275, across the transition band (log T within 0.5 of TSCUT)."""
    rng = np.random.default_rng(RNG_SEED + 16)
    rows = [[6.0, t] for t in rng.uniform(5.4, 6.1, N_RANDOM)] + [[6.0, 6.0], [6.0, 5.5], [5.8, 5.3]]
    fort = fortran("eqstat2.f", EQSTAT2_HEAD, [(273, 275)], {"TL": ("REAL*8", ""), "WT0": ("REAL*8", "")},
                   ["TSCUT", "TL"], ["WT0"], rows)
    _check(fort, *_sides(eqstat2_m.eqstat2_step, rows))


# --- setscv.py -------------------------------------------------------------------------------------------------------

SETSCV_HEAD = (7, 35)  # setscv.f: USE SCVEOS_MOD ... SAVE.


@needs_gfortran
def test_setscv_three_point() -> None:
    """setscv_three_point against setscv.f lines 103–109 (I = 1..NTS: both ends and the middle); plain only."""
    nts = setscv_m.NTS
    fort = fortran("setscv.f", SETSCV_HEAD, [(103, 109)], {"I": ("INTEGER", ""), "R1": ("REAL*8", "")}, ["I"],
                   ["R1"], [[i] for i in range(1, nts + 1)], after=("R1 = IDTSCV",))
    plain = np.array([[setscv_m.setscv_three_point(i, nts)] for i in range(1, nts + 1)], dtype=np.float64)
    _check(fort, plain, plain)
