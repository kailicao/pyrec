# The replays of the structure

What is checked: the structure's routines on the solar path (group 3: the coefficients of the structure equations and their solution, the nuclear energy, the convection zones and overshoot, the rezoning, and the spline routines), each replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py and through pyrec (`tests/test_structure.py`); `coefft` also on calls recorded from the solar model to the Sun's age, with the pulsation output. The utilities split out of their routines are unit-tested against the Fortran lines they translate (`tests/test_structure_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from the repository's folder (the recordings in `build/record/` beside it):

```bash
python3 scripts/run_suite.py -j 2 test_structure test_structure_util
python -m pytest tests/test_structure.py -k coefft     # one routine's tests
```

**The latest result:** On every recorded call, every routine of the group agrees with the Fortran to the last bit, or, where state kept between calls makes the recording differ, with the Fortran's own replay; every text agrees. The two files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_structure.py` 35 passed (1 min 42 s, 1.36 GB), before the 4 tests of `coefft`'s pulsation output were added (`-k coefft`: 17 passed); `test_structure_util.py` 8 passed.

## The group

21 routine files (`coefft`, `crrect`, `engeb`, `reduce`, `hsolve`, `hsubp`, `oversh`, `convec`, `physic`, `viscos`, `ovrot`, `hpoint`, `osplin`, `meval`, `slopes`, `search`, `cases`, `choose`, `spline`, `splintd2`, `splinc`) and 14 data modules, in the topic folders of `pyrec/_translated/` (`pyrec/support/layout.py` gives each file's), recorded in `build/record/g3/` (1,506 dumps, 448 MB; the commands in `tests/test_structure.py`'s docstring).

## What the replays fixed

pyrec does what the Fortran does in these places, where a first translation did not:

- **`engeb`'s integer powers and its comparisons with single-precision constants,** as gfortran computes them (it differed in the last bit, up to 3.4e-15 relative, before); `engeb`'s `ZNUC(I)**1.58D0` through libmvec's `pow`.
- **`oversh`'s zone lines,** which end in `[` when fewer than four zones remain.
- **The integer powers of `viscos`, `coefft`, `physic`, `spline`, and `splintd2`** as products; libmvec in `hpoint`'s two `EXP` loops on the rotation path.

## The tests

`tests/test_structure.py`: every recorded call replayed through the f2py-isolated Fortran and pyrec, each routine's calls as one sequence; every routine equal to the Fortran on every call (`coefft` and `crrect` against the f2py replay where state kept between calls makes the recording differ: `ksaha`, and `envint`'s saved step), every text equal. `meval` is tested inside `osplin`.

- **`coefft`'s stops.** `coefft`'s kernel stops at a point it does not cover and resumes after the plain code finishes it; the stops are tested by forcing them at every stage (`test_coefft_resume`, 12 tests).
- **`coefft` with the pulsation output.** `coefft`'s calls from `Test_solarGS98_base`, recorded at models 23, 30, 100, 300, 700, and 1200, two calls each (`scripts/record_calls.py` with `PYREC_CASE=testsuite/Test_solarGS98_base`, set `solar-coefft`), with LPULSE on in every call and 398 to 744 elements of each pulsation array set per call. `test_coefft_pulsation` replays the twelve calls on the Numba path against the f2py-isolated Fortran and the recording, without a stop and with the kernel stopped and resumed at stage 2 (points 1 and 300) and stage 4 (point 300), each in a process of its own (the f2py extension's SAVE'd state cannot be reset after the ZAMS calls). pyrec agrees with the f2py side on every output, which differs from the recording only in `hha` (3.5e-18) and `ksaha`, the state a dump cannot hold, as for the ZAMS calls.
- **`hpoint`.** `-k hpoint` on the 9 recorded calls: f2py, plain, and Numba each 0 differences in 529 to 536 outputs; Numba equal to plain bit for bit.

## The kernels

- **`_coefft_nb`:** the whole loop over the points in one kernel, calling `eqstat2`'s, `getopac`'s, `tpgrad`'s, `engeb`'s, and `reduce`'s kernels, stopping at a point it does not cover and resuming after the plain code finishes it. It stores the seven per-point values of the pulsation output (Fortran lines 489–503: PQED, PQET, PQOD, PQOT, PQCP, and the EOS's RMU and EMU), and PQDP and PQDT at every point.
- **`_engeb_nb`** (its 18 saved scalars in one array), **`_reduce_nb`,** `hsolve`'s, `splinc`'s, `splintd2`'s, and `crrect`'s two loops, and **`osplin`'s chain** (`slopes`, `meval`, `search`, `cases`, `choose`, `spline`).
- **`hpoint`'s rezoning.** `hpoint`'s code from the flags to the variables on the new points (Fortran lines 190–692) is `_rezone_plain`, with a kernel beside it, `_rezone_nb`, doing the same operations (the flags and their sort, CHI, the new points, the X and Z insertions, the deletion of close points, the convection edges and LC, the 32 interpolations through `splinc`'s, `splintd2`'s, and `osplin`'s kernels), and two small kernels (`_transfer_nb`, `_masses_nb`). The kernel hands back to the plain code by its status where the run would stop; the texts are written by the Python wrapper, in the same order. Left plain: the outer points dropped or added, the rotation path, the debug table, the start-of-step physics, and `surfopac`.

## The utilities

`tests/test_structure_util.py` (8 tests): `engeb_comp_sums`, `engeb_fprf`, `engeb_screen`, `engeb_r1`, `spline_piece` (one formula at five labels), `spline_linear`, `crrect_largest`, and `crrect_apply`, against the Fortran lines they translate, to the last bit, plain and Numba. A planted fault (`spline_piece`'s ends swapped) was caught. `engeb`'s reaction-rate fit coefficients (about 150) stay in the Fortran's formulas, since naming them would hide the mapping to its lines.

## Open

- **Paths the recordings do not reach:** the kernels' real stops (`coefft`'s stages but one, `hpoint`'s statuses), `engeb`'s neutrino losses, `coefft` and `hpoint` with rotation (and the libmvec loops there), spots, or numerical EOS derivatives ([replays.md](replays.md), Open).
