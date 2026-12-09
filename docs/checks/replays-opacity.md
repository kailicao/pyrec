# The replays of the opacities

What is checked: the opacity routines on the solar path (group 1), each replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py, plain Python, and, for the routines with kernels, Numba (`tests/test_opacity.py`); the utilities split out of their routines are unit-tested against the Fortran lines they translate (`tests/test_opacity_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from a working folder in `build/` beside the repository (`build/test-cwd-g1/`, where `fort.75` is linked to `condall06.d`, below):

```bash
python -m pytest ../../pyrec/tests/test_opacity.py
python ../../pyrec/tests/test_opacity.py [names] [--m150] [--bench]   # as a script: the table below
```

**The latest result:** On every recorded call, every routine of the group agrees with the Fortran to the last bit (the largest difference is 0 everywhere, absolute and relative), and Numba agrees with plain Python bit for bit; the two files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_opacity.py` 28 passed (7 min 13 s), `test_opacity_util.py` 8 passed.

## The group

20 routine files (`getopac`, `condopacpint`, `condopacp` with `cinterp3` and `hunt`, `getalex06`, `alex06tab`, `getopal95`, `op952d`, `op953d`, `interp`, `intrp2`, `inter3`, `surfopac`, and the readers `setupopac`, `readalex06`, `ll95tbl`, `op95xtab`, `op95ztab`, `rdzlaol`, `zsulaol`, `cspline`) and 10 data modules (`alot06_mod`, `alot06all_mod`, `galot06_mod`, `llot95_mod`, `llot95a_mod`, `llot95e_mod`, `newopac_mod`, `op95interp_mod`, `zlaol_mod`, `zslaol_mod`), most in `pyrec/_translated/opacity/` (`interp`, `intrp2`, and `cspline` in `pyrec/_translated/utilities/`).

## The recordings

- **`build/record/g1/`:** the targets listed in the docstring of `tests/test_opacity.py` (every routine of the group, the ten modules as snapshots, `cinterp3` and `hunt` as children of `condopacp`), `--models 0,23,30,60,100,150,200,240,270,289`: 8,227 dumps, 156 MB, the track byte-identical to the reference run's. Calls: the readers once each at model 0 (`cspline` 52 times, `op95xtab` 6), `surfopac` 5, `alex06tab` 4, and at the ten models (with strides that spread them over each model) `getopac` 384, `condopacpint` 378, `condopacp` 384 (with 3,840 `cinterp3` and 1,152 `hunt` inside), `getalex06` 351, `getopal95` 398, `op952d` 403, `op953d` 150, `interp` 368, `intrp2` 156, `inter3` 100. The large tables (`captalex06`, `cappa2`, `cappa`) are dumped only in each model's first call; they do not change after setup (checked against `setupopac`'s output at every model: equal).
- **`build/record/g1/m150/`:** `--set g1/m150 build 'getopac+*@100000~captalex06,cappa2,cappa' 'getalex06+*@100000~captalex06' 'getopal95+*@100000~cappa2,cappa' 'op953d@100000~cappa' 'condopacp@100000' --models 150`: every call of model 150, `getopac` 3,725, `getalex06` 1,537, `getopal95` 2,188, `condopacp` 7,827 (15,277 dumps, 764 MB). Model 150 calls `op953d` not at all (its X is the table's, so `op952d` serves it); `op953d` is tested at the ten models.
- **`condopacpint`'s extension** (`build/f2py/condopacpint/`) is built with `USE IOUNITS_MOD` put after the SUBROUTINE line, since its routine has no USE line; without it the extension's `condopacp` would read its table from unit 0. The test refuses an extension built without it.
- **`condopacp`'s table** is SAVE'd locals read at its first call from unit `IcondOpacP` (75), out of reach of a dump: The test links `fort.75` in its working folder to `condall06.d`, which both gfortran (an unopened unit reads `fort.N`) and the translated `iounits_mod` open.

## What the replays fixed

pyrec does what the Fortran does in three places where a first translation did not:

1. **`readalex06` skips the skipped fields.** `_fields` read the skipped `7X` of FORMAT 10, `(30X,F9.6,7X,F9.6//)`, as a number (`' and Z='`), and the `1X` of FORMAT 30 too (harmless there, being blank). A negative width marks a skipped field. With it, the 143 tables and the text written agree with the Fortran.
2. **`cinterp3`'s integer powers as products.** gfortran computes `xh**3` as `(xh*xh)*xh`; Python's `**` calls `pow`, which differed in the last bit in 954 of the 3,840 recorded calls. All the integer powers in `cinterp3` (`h**2`, `hm**2`, `hp**2`, `xh**2`, `(1-xh)**2`, `xh**3`) are products.
3. **`zsulaol` calls gfortran's vectorized `log10`.** gfortran `-O3` vectorizes `ZOT(IT) = LOG10(ZOT(IT))` and calls glibc's SIMD `log10` (libmvec, `_ZGVbN2v_log10`, two values at a time), whose results differ from the scalar `log10` in the last bit: 9 of the 52 values of `zot` (the pure-Z table's log T grid). pyrec calls the same libmvec function (`pyrec/support/libmvec.py`; checked: all 52 values agree), falling back to `math.log10` without libmvec. For an odd count the last value is assumed to go through the scalar `log10` (gfortran's loop layout for the tail); the recorded table has 52, so that branch is untested.

Every other routine of the group agreed with the Fortran on every recorded call before any change (the suspected-bug paths are kept as they are).

## The tests

`tests/test_opacity.py`: every recorded call replayed through the f2py-isolated Fortran, plain Python, and, for the routines with kernels, Numba; every output compared with the run's, NaN-safe; plain Python and Numba compared to the last bit, output by output; the readers in `record_calls.py`'s sandbox, their texts compared Fortran against pyrec; `hunt` (whose table is an assumed-size argument the recording skips) on `condopacp`'s table, from its recorded guess and from guesses 0, 1, n/2, n, n+1; a check that the large tables are constant; two controls (a NaN in `condopacp`'s table must show in `ck`; the OPAL table times 1 + 10⁻¹² must show in `op953d`). Every recorded call is used. The test names each routine's returns (`RETURNS`) where they are a subset of the scalar arguments.

| Routine | Calls | Fortran (f2py) | Plain Python | Numba |
| --- | --- | --- | --- | --- |
| `setupopac` (all readers, 313 outputs) | 1 | 0 | 0 | (none) |
| `readalex06`, `ll95tbl`, `op95ztab`, `rdzlaol`, `zsulaol` | 1 each | 0 | 0 | (none) |
| `cspline` | 52 | 0 | 0 | (none) |
| `op95xtab` | 6 | 0 | 0 | (none) |
| `surfopac` | 5 | 0 | 0 | (none) |
| `interp` | 368 | 0 | 0 | 0 |
| `intrp2` | 156 | 0 | 0 | 0 |
| `inter3` | 100 | 0 | 0 | (none) |
| `op952d` | 403 | 0 | 0 | 0 |
| `op953d` | 150 | 0 | 0 | 0 |
| `alex06tab` | 4 | 0 | 0 | (none) |
| `getalex06` | 351, and 1,537 (model 150) | 0 | 0 | 0 |
| `getopal95` | 398, and 2,188 (model 150) | 0 | 0 | 0 |
| `cinterp3` | 3,840 | 0 | 0 | 0 |
| `hunt` | 1,152 (× 6 guesses) | 0 | 0 | 0 |
| `condopacp` | 384, and 7,827 (model 150) | 0 | 0 | 0 |
| `condopacpint` | 378 | 0 | 0 | 0 |
| `getopac` | 384, and 3,725 (model 150) | 0 | 0 | 0 |

Every recorded call of `getopac` and `getopal95` takes the kernels' path (`fast_path`, counted: 384 of 384 and 3,725 of 3,725; 398 and 2,188), so the Numba columns test the kernels, not a fallback.

## The kernels

Each routine keeps its plain body and gets a kernel `_<routine>_nb` beside it; module arrays are passed in (changed in place), module scalars passed in small arrays (allocated once per file and reused) and written back by the routine; stops are left to the plain code. Kernels: `_interp_nb`, `_intrp2_nb`, `_op952d_nb`, `_op953d_nb`, `_cinterp3_nb`, `_hunt_nb`, `_condopacp_nb` (the table and HUNT's three guesses passed in; a status for the three stops), `_condopacpint_nb`, `_getalex06_nb` (after `alex06tab`, which the routine calls first, in Python, when X or Z changed), `_getopal95_nb` (the 2D and 3D paths), and `_getopac_nb`, one kernel for the whole chain, which the envelope's and `coefft`'s chains call. `getopac.fast_path()` and `getopal95.fast_path()` send every case the kernels do not cover (a new X or Z for the molecular table, the stops, a T outside the OPAL table, the 4D path forced for the acoustic-depth output, `condopacp`'s table not yet read; the helium-burning and 4D paths are in the kernels otherwise) to the plain code; a stop inside `condopacp` returns a status, and the plain code then runs and stops as the Fortran does. The opacity kernels allocate nothing: Their 5-element local arrays are rows of one work array passed in, `getopal95._wk`, shape (10, 5) (rows 0–2 `getopal95`'s A, B, and C, rows 3–4 the X stencil's, rows 5–9 `op953d`'s or `op952d`'s; `getalex06`'s kernel uses rows 0–6).

## The utilities

`tests/test_opacity_util.py` (8 tests; 3 more in `tests/test_env_util.py`) tests `getopac`'s `getopac_ramp`, `_hubbard_lampe`, and `_add_conductive`, `condopacpint_weights`, `getalex06_stencil`, `getopal95_stencil`, `op952d_extrap`, `op953d_extrap`, `tpgrad_cubic`, `tpgrad_derivs`, and `surfbc_plane` (plain only), against the Fortran lines they translate, to the last bit, plain and Numba; `condopacp_in_rho`, one CINTERP3 call, is tested by the replays. The harness adds statements after the copied lines (to catch a `GOTO` out of them). A planted fault (`getalex06`'s stencil off by one above log T = 3.5) was caught in 942 rows.

## Open

- **Paths the solar run never takes,** untested by these replays: `getopac`'s helium-burning branch (`gtpurz`, Z > 0.1 and log T > 7) and its stops, `getopal95`'s 4D path (`op954d`) and its low-X branch (`LCHK`, X < 0.2 at the table's lowest temperatures), `condopacpint`'s extrapolation below log ρ = −6, and the stops of `condopacp` and `cinterp3`. The test suite's whole runs reach the helium-burning path ([replays.md](replays.md), Open).
- **`zsulaol`'s tail** for an odd table length (assumed scalar, untested).
- **`condopacpint`'s replay alone** fails on pyrec's side ([replays.md](replays.md), Open).
