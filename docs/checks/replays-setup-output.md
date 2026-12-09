# The replays of setup and output

What is checked: the routines that set a run up and write its files (group 5), each replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py and through pyrec, outputs and every file and screen line written (`tests/test_setup_io.py`), and the helpers that write Fortran's `Ew.d` fields, against gfortran itself (`tests/test_output_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from the repository's folder (the recordings in `build/record/` beside it; `test_output_util.py` compiles a small Fortran program at test time and is skipped without gfortran):

```bash
python3 scripts/run_suite.py -j 2 test_setup_io test_output_util
```

**The latest result:** Every routine of the group agrees with the Fortran on every call, outputs and every file and screen line, and every helper writes gfortran's fields exactly. The two files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_setup_io.py` 10 passed, `test_output_util.py` 14 passed.

## The group

`remap`, `expand_value`, `parmin`, `setups`, `setversion`, `putstore`, `putmodel2`, `wrtlst`, `wrtout`, `wrthead`, and 22 data modules, most in `pyrec/_translated/io/` (`main` is tested by the step test: [replays.md](replays.md)). Recorded in `build/record/g5/` from the commands `scripts/gen_tests.py` writes (236 dumps, 364 MB; the track byte-identical).

## What the replays fixed

All in formatted output; pyrec writes as the Fortran does:

- **`parmin`'s namelist echo,** written as gfortran writes a namelist (420 lines of `.short` differed; the rules from two probe programs compiled with gfortran 13.3.0), and `parmin`'s `Ew.d` without `1P` (formats 370, 591, 595, 596, 598, 604, 605).
- **`print *, ' '`** as two blanks (list-directed output starts with a blank).
- **`version.GIT_HASH`,** `'7be4133'`, as the Makefile passes it.
- **`putstore`'s formats 29 and 30,** whose last `1X` writes nothing.
- **`wrtlst`'s three lines** to units IOWR and ISHORT, not the screen, and its `REWIND`.
- **`wrthead`'s `NMODLS` and `LFIRST`,** read from the right module.

## The tests

`tests/test_setup_io.py` (from the skeleton `scripts/gen_tests.py` writes, 430 of 433 lines kept): every routine equal to the Fortran on every call, outputs and every file and screen line (`putstore` and `wrtout` against the f2py replay where `envint`'s saved step differs from the recording). Also checked: the 298 DATA-initialized variables of the 22 modules, each module's f2py extension freshly imported against the translated module: 0 differ.

## Fortran's E fields without `1P`

Python's `{:w.dE}` is Fortran's `1PEw.d`; YREC writes most of its `E` fields without `1P` (`0.7134E+00`, where Python writes `7.1340E-01`). Every `{…:w.dE}` f-string in pyrec (145 in 38 files) was checked against its Fortran FORMAT and the scale factor in force there. pyrec writes 0P fields with eleven helpers (in `stitch`, `putmodel2`, `starin`, `wrtmod`, `main`, `htimer`, `parmin`, and others), and `putstore.py` (formats 62–64, the `LSTMOD` table), `calcad.py` (format 1504), `envint.py` (the pulsation formats 5001, 6001, 6003), and `readcoeos06.py` (a message) each have their own `_e0p`. `tests/test_output_util.py` (14 tests) checks the eleven 0P helpers against gfortran on 48,204 fields (4,017 values, edge cases included, under 12 `Ew.d` formats, two of them narrow), `wrtout._e` and `putmodel2._e1` under 1P, and `_e0_column` against `_e0`. These tests rule out two faults. Dividing by a power of ten before rounding differed in the last digit for about 12% of values at 16 digits, on a rounding tie, and on −0.0. Writing `*`s where gfortran drops a narrow field's leading 0 differed in narrow fields.

`putmodel2`'s shell table (format 60) is written by a kernel, `_format60_nb`, as bytes. Each field's digits come from exact integer arithmetic (the value's 53-bit integer times a power of 5, in 64-bit limbs, shifted once with ties to even), so they equal Python's `%`-formats digit for digit; what the kernel does not cover (an infinity, a NaN, a field too narrow) goes to the plain path, shell by shell, the rest of the table staying in the kernel; it writes three-digit exponents itself (the helium-burning cases). `test_format60_kernel` (in `tests/test_output_util.py`) tests it against the `%`-formats and the plain helpers on 300,000 values in each of the four field formats (random ones, exact ties, and both sides of each power of ten) and on whole tables, row by row.

## Open

- **Paths the recordings do not reach:** `parmin`'s error and mixture messages, `wrthead`'s other track versions, and `wrtout`'s other output switches ([replays.md](replays.md), Open).
