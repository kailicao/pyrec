# The replays of the equations of state

What is checked: the equations of state on the solar path, each routine replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py and through pyrec, plain and with its Numba kernel. Two blocks: OPAL 2006 (`tests/test_eos06.py`), and `eqstat` with `eqstat2` and the equations of state it calls besides OPAL (`tests/test_eqstat.py`); the utilities split out of their routines are unit-tested against the Fortran lines they translate (`tests/test_eos_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from the repository's folder (the recordings in `build/record/` beside it):

```bash
python3 scripts/run_suite.py -j 3 test_eos06 test_eqstat test_eos_util
python tests/test_eqstat.py --f2py --ten --coverage --bench   # as a script: the table of largest differences
```

**The latest result:** On every recorded call, every routine of both blocks agrees with the Fortran to the last bit, and each kernel with its plain code; the three files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_eos06.py` 15 passed and 7 skipped, `test_eqstat.py` 9 passed and 9 skipped (the skipped tests are the plain Python's, run with `PYREC_PLAIN=1`), `test_eos_util.py` 18 passed. The plain side, last run on Dec 8, 2026 (the tree after that day's fixes, with `PYREC_PLAIN=1`): `test_eos06.py` 33 passed and `test_eqstat.py` 26 passed.

## OPAL 2006

The block: the data modules `aeos06_mod`, `eeeos06_mod`, and `eos06misc_mod`, the routines `esac06` (with `seteos06`), `quadeos06`, `t6rinteos06`, `rhoofp06`, `gmass06`, `radsub06`, and `readcoeos06`, and the two callers in the chain, `oeqos06` and `eqbound06` (both called by `eqstat2`, once per call of the EOS), all in `pyrec/_translated/eos/`.

### The recordings

Models 0 (the setup), 23, 30, 60, 100, 150, 200, 240, 270, and 289: 7,255 dumps (450 MB, compressed), among them the call of `seteos06` that reads the tables, 1,503 calls of `esac06`, 295 of `t6rinteos06` (with the 3,540 calls of `quadeos06` inside them, in order), 377 of `gmass06`, and 378 each of `radsub06`, `rhoofp06`, `oeqos06`, and `eqbound06`, with snapshots of the three data modules at each model. A second recording (`--set step150`) holds every call of `oeqos06` and `eqbound06` in model 150 (3,726 each).

### What the replays fixed

pyrec does what the Fortran does in three places where a first translation did not:

1. **`readcoeos06` skips the skipped fields.** Its fixed-format reader parsed the skipped fields (`3x`, `11x`, `17x`) as numbers, and failed on the first header (`Z=`).
2. **The DO index left in a module variable.** `esac06` and `readcoeos06` loop over `midx`, a variable of `aeos06_mod`, and the Fortran leaves it one past the last value; pyrec sets the module's `midx` as the Fortran leaves it.
3. **`t6**4` by squaring.** In `radsub06` and `rhoofp06`, gfortran computes the integer power as `(t6*t6)*(t6*t6)`, where Python's `**` calls `pow`; the radiation pressure, and so `eos`, differed by one unit in the last place (at most a relative 4 × 10⁻¹⁶). A helper, `_pow4`, squares as gfortran does.

With these, `esac06`, `rhoofp06`, and `oeqos06`, which call the routines fixed, agree too.

### The tests

`tests/test_eos06.py` replays every recorded call, in plain Python and with the Numba kernels, and, with `--f2py`, through each file isolated by f2py: each routine plain and with Numba against the Fortran (`oeqos06` and `eqbound06` also on every call of model 150), the two Python runs against each other and each against the Fortran, two controls that a NaN is caught, and two chains whose last `esac06` call fails (below). All recorded calls are used, none subsampled. The workspaces `esk`, `esk2`, and `epl` are recorded, and so compared, only on the first recorded call of each model: 10 of the 1,503 calls of `esac06`, 10 of the 378 of `rhoofp06` and of `oeqos06`, and on every call of `t6rinteos06`, which reads `esk`.

| Routine | Calls | Outputs compared | Plain Python: largest difference | Numba | f2py |
| --- | --- | --- | --- | --- | --- |
| `seteos06` (with `readcoeos06`) | 1 | 34 | 0 | (not compiled) | 0 |
| `quadeos06` | 3,540, in order | 1 | 0 | 0 | 0 |
| `gmass06` | 377 | 5 | 0 | 0 | 0 |
| `radsub06` | 378 | 20 | 0 | 0 | 0 |
| `t6rinteos06` | 295 | 63 | 0 | 0 | 0 |
| `esac06` | 1,503 | 64 | 0 | 0 | 0 |
| `eqbound06` | 378, and 3,726 (model 150) | 35 | 0 | 0 | 0 |
| `rhoofp06` | 378 | 35 | 0 | 0 | 0 |
| `oeqos06` | 378, and 3,726 (model 150) | 117 | 0 | 0 | 0 |

**A chain whose last call fails.** In `rhoofp06` and `oeqos06`, several `esac06` calls run in one kernel; if the last takes the alternate return, the Fortran keeps what the earlier ones set (at label 65, the last call's indices but an earlier call's `esact`; at label 62, all of an earlier call's). The kernels' write-back keeps a flag for each group of module scalars, set by any call of the chain. The test empties the tables at the density of `rhoofp06`'s second call, so that the first call succeeds and the second ends at label 65, sets the module scalars to a sentinel, and compares plain Python, Numba, and the Fortran (f2py): All agree; a write-back that looked only at the last call's status left Numba's `esact` at the sentinel. The label-62 case follows the same flags but is not tested (the recorded calls never leave the table). As a control, the tables were multiplied by 1 + 10⁻¹² after each call's state was set: Both runs then reported differences (up to 2 × 10⁻¹⁰ relative in `esac06`, the factor compounding over the calls).

**Coverage.** The lines of the translated routines that the plain replays do not run (traced with `sys.settrace`) were checked against the full run's coverage (gcov, with `-b` for the branches of one-line IFs): Each is a branch the Fortran never takes in the whole run (the alternate returns and stops, the stencil moved back in the table's empty region, `esac06`'s single-table case for X below 10⁻⁶, `rhoofp06`'s failures and the clamps of its first guesses, and all of `eqbound06`'s ramps at the table's edges). So the recordings reach every branch the solar run reaches; the branches it never reaches are untested.

Calling `esac06` repeatedly with `IORDER = 1` reproduces, in the Fortran and in pyrec, the growth of `EOS(2)` and `EOS(5)` listed on the site (esac06.f, bug 1).

### The kernels

Each routine keeps its plain body and its signature, and calls its kernel, `_<routine>_nb`, when Numba is on, passing the module arrays and writing back the module scalars the kernel sets (`esac06.finish`: `mf`, `midx`, `l1`–`l4`, `k1`–`k4`, `ip`, `iq`, `esact`, and the SAVE'd `moles`); the kernels leave their messages in a small log (16 rows, with a true count of any beyond them), which the routine writes as the plain code does, and return a status for the alternate returns and stops. Kernels: `quadeos06` (with its cache passed in), `t6rinteos06`, `esac06`, `gmass06`, `radsub06`, `rhoofp06` (calling `esac06`'s kernel), `oeqos06` (one kernel for `rhoofp06`, `esac06`, and the derivatives), and `eqbound06`. All are compiled without Numba's reference counting ([speed.md](../speed.md)).

## `eqstat`, `eqstat2`, and the other equations of state

The block: `eqstat` (the front end, 1.49 × 10⁶ calls in the run), `eqstat2` (the regimes and their blends), and the equations of state it calls besides OPAL 2006: `eqsaha` (Saha, 1.07 × 10⁶ calls), `eqscve` (SCV at the envelope composition, 1.07 × 10⁶) and `eqscvg` (SCV at any composition, 0.92 × 10⁶), `eqrelv` (the fully ionized, relativistic gas, 0.54 × 10⁶), `mu` (called by `oeqos06`), and `setscv` (the setup of the SCV tables, 2 calls). With the solar case's namelist (`LSCV`, `LOPALE06` true; `LDIFZ`, `LNUMDERIV` false; `TSCUT` = 6.0), every `eqstat` call makes one `eqstat2` call, which goes to Saha and SCV below log T = 6, to the relativistic gas above 5.5 (both, blended, between), and then to OPAL 2006 where its table covers the point.

### The recordings

Three recordings (`build/record/eos2/`, `eos2seq/`, `eos2st/`; the track of each instrumented run is byte-identical to the reference); the command is in `tests/test_eqstat.py`'s docstring:

- **`eos2`, ten models** (0, 23, 30, 60, 100, 150, 200, 240, 270, 289; 2,455 dumps, 260 MB): `setscv` (both calls), `eqstat` and `eqstat2` (every 113th call, 50 a model, with the OPAL, SCV, Debye-Hückel, and degenerate-electron modules they reach through their callees, the large tables only in the first call of each model), `eqsaha`, `eqrelv`, `eqscve`, `eqscvg`, and `mu` (each strided over the model, 50 a model), and snapshots of `scveos_mod`, `debhu_mod`, and `ccr_mod`.
- **`eos2seq`, every call from the start of the run** (models 0, the setup; 22, the starting model's pass; 23, the first model: 24,138 calls of `eqsaha`, 26,069 each of `eqstat2` and `eqstat`; about 5.6 GB, mostly stored uncompressed): needed because `eqsaha` keeps its solution between calls (`E`, `SAHEX1`, `SAHEX2`, SAVE'd: the next call's starting guess for the Newton iteration), which a dump cannot hold and f2py cannot reach. On the strided recording, the f2py replay of `eqsaha` differed from the recording exactly as pyrec did (up to 2 × 10⁻⁶ relative in `qat`, one iteration more or less in `ksaha`): The dump missed the starting guess, not pyrec. Replayed in order from the start of the run, from the DATA values (`E` = 0.1), the starting guess is known at every call. Model 22 belongs in it, since its last solution is model 23's first starting guess: Recorded at models 0 and 23 only, the replays of model 23's first two calls differed in the last bits from the recording (up to 8 × 10⁻¹⁴ relative, in `qcpp`) on all three sides, the Fortran's own extension included.
- **`eos2st`, `eqstat` alone, the same calls** (26,069; 2.5 GB, uncompressed), recorded with `+*`: `eqstat` does not use `comp_mod` itself, so a recording with an explicit list of modules leaves out the composition `eqstat2` reads (the f2py replay showed it: 11 outputs off, with `comp_mod` at its defaults). With `eos2st`, all three sides agree, in a fresh process; `eqstat`'s calls on the ten models are not used.

The three take about 8 GB in `build/record/`; with them, `tests/test_eqstat.py` takes about 35 minutes on one core (about 15 minutes before model 22 was recorded).

### What the replays fixed

1. **Squares as products.** gfortran computes `X**2` as `X*X`; Python's `x**2` calls the C library's `pow`, which is not always correctly rounded, and differed in the last bit on two of `setscv`'s 9,576 table entries (`TABLEX(I,J,7)**2`), and so `tablenv` (up to 2 × 10⁻¹² relative), and in `eqrelv`'s second derivatives (up to 1.5 × 10⁻¹⁴ relative). Every `**2` of the block is a product (20 in `setscv`, `eqsaha`, `eqrelv`, `eqscvg`, `eqstat2`; `(T**2)**2` as `(t*t)*(t*t)`).
2. **`eqsaha`'s SAVE'd state in one array,** `eqsaha.sv`, read at the start and set after the iteration, so that the kernel keeps the same state; likewise `eqstat2`'s SAVE'd `QDTT0` … `QAP0` are `eqstat2.sv2`.

The Fortran's behavior on the suspected-bug paths is kept: `eqstat2`'s SCV-derivative block that never runs, `eqsaha`'s order dependence, `eqscvg`'s `log10` of `SMIX`, and the others the site's pages list.

### The tests

`tests/test_eqstat.py`, on the pattern of `tests/test_eos06.py`: each routine plain and with Numba against the Fortran; plain against Numba, bit for bit, for the seven with kernels, and for `eqsaha` and `eqstat2` on the ten models; a NaN control, plain and Numba. The tables a dump leaves out are taken from the first recorded call of the same routine in the same model, set once a model.

| Routine | Recording | Calls | Outputs compared | Plain Python: largest difference | Numba | f2py |
| --- | --- | --- | --- | --- | --- | --- |
| `setscv` | `eos2` | 2 | 48 | 0 | (not compiled) | 0 |
| `mu` | `eos2` | 378 | 42 | 0 | 0 | 0 |
| `eqrelv` | `eos2` | 375 | 317 | 0 | 0 | 0 |
| `eqscvg` | `eos2` | 231 | 47 | 0 | 0 | 0 |
| `eqscve` | `eos2` | 343 | 56 | 0 | 0 | 0 |
| `eqsaha` | `eos2seq`, in order | 24,138 | 76 | 0 | 0 | 0 |
| `eqstat2` | `eos2seq`, in order | 26,069 | 379 | 0 | 0 | 0 |
| `eqstat` | `eos2st`, in order | 26,069 | 379 | 0 | 0 | 0 |

(The f2py side compares a few more outputs: the module variables of the extension's own copy that the translated modules do not hold.) On the ten models, `eqsaha` (343 calls) and `eqstat2` (378) run plain and with Numba from the same starting guess agree bit for bit. A control: NaNs put into the SCV tables make the replay of `eqscvg` fail (plain and Numba).

### The kernels

Beside the plain code, bit-identical to it: `eqsaha` (`_eqsaha_nb`), `eqrelv` (`_eqrelv_nb`), `eqscvg` (`_eqscvg_nb`), `eqscve` (`_eqscve_nb`, which calls `eqscvg`'s; its work arrays passed in, so that it allocates nothing), `mu` (`_mu_nb`), and **`eqstat2` compiled end to end** (`_eqstat2_k`): the composition, radiation, Saha, SCV, the relativistic gas, their blend, and OPAL 2006 (`oeqos06` with `rhoofp06` and `esac06`, `mu`, `eqbound06`) in one kernel. Inside it, `interp`, `kspline`, and `ksplint` run through their own files' kernels (`pyrec/_translated/utilities/`). Each routine's wrapper keeps its Fortran signature, passes the module variables in, writes back the module scalars the kernel sets (`scveos_mod`'s stencil `idtscv`, `idp`; `esac06`'s through `esac06.finish`), and writes the messages in the plain code's order (`BETA` negative, `eqsaha` or `eqrelv` not converging, OPAL's table failing; a `ksplint` stop in `eqscve` reruns the plain `eqscve`, which writes and stops). `eqstat`'s dispatch is a kernel too (`eqstat._eqstat_k`), called from the envelope's chain.

## The utilities

`tests/test_eos_util.py` (18 tests) tests the per-routine utilities, each with a kernel compiled from the same source, against the Fortran lines they translate, to the last bit, plain and Numba: `radsub06_prad`, `rhoofp06_prad`, `_xindex`, `_tindex`, `esac06_xindex`, `_rindex`, `_tindex`, `eqbound06_tsearch`, `_rsearch`, `oeqos06_derivs`, `_beta`, `mu_ions`, `eqsaha_saha_k`, `_helium_k`, `eqrelv_tcolumns`, `setscv_three_point`, `eqstat2_comp`, and `eqstat2_step`. The harness, shared with `tests/test_evolution_util.py`, adds for these integer results copied into REAL*8 outputs, a grid read once before the rows, and a header given as several line ranges. A check of the harness: The T6**4 of `radsub06` through `pow` differs from the Fortran in 1,314 of 3,000 random inputs, by squaring in none. `esac06`'s stencil sums have no utility (a unit test would feed the whole 1.7-million-value table a row).

## Open

- The line coverage of the plain replays (`--coverage`, as OPAL's block checked it against gcov) has not been run for `eqstat2`'s block.
