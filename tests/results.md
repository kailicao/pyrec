# Test results

What has been run to test pyrec against YREC, newest first. The runs' files are in the project folder's `build/` (a cache, out of git); the scripts are in `scripts/`.

## Open

What the tests do not cover yet, or what a run has shown that no change has settled:

- **condopacpint's replay alone.** `python -m pytest tests/test_opacity.py -k condopacpint` fails on pyrec's side when run alone (Nov 20, 2026): The recording does not hold `iounits_mod.icondopacp`, and `ext_of` sets it on the f2py side only, so pyrec's unit is 0; in the whole file, an earlier replay sets it. The fix: `ext_of` sets pyrec's `iounits_mod.icondopacp` too.
- **getopac's helium-burning path in its kernel.** Since Nov 20, 2026, getopac's Numba kernel takes the helium-burning path too, which the test suite's whole runs check but no replay does: `tests/test_ts_heburn.py` replays ytime, gtpurz with xrng4, splint, locate, op954d, and the helium-burning branches of rates, engeb, and eqburn, not getopac. A replay of getopac's helium-burning calls belongs in that file.
- **The copy test on the solar model.** With `PYREC_COPY_AT` set, the solar model's final files differed from the Fortran's (`Csound.dat` line 2, `.full` line 4, `.store` line 900) before and after MIX's restructuring alike, while each copy compared identical with its original; the copy test is reported below on the ZAMS case only. The run has two kind cards and outputs at the final age, so the harness (`pyrec_oop/driver.py`'s copy test) is the first place to look; not looked into yet.
- **Integer powers written with `**`.** gfortran multiplies out an integer power, while Python's `**` calls `pow`, whose result can differ in the last bit. The powers on the paths the test suite's cases reach were rewritten as products (Nov 20, 2026), and all 51 cases are identical; others remain, for example in `pyrec_oop/diffusion/setup_grsett.py` (lines 153, 171, 173, and 213), `pyrec_oop/io/calcad.py` (line 225), `pyrec_oop/io/wrtmil.py` (line 28), and `pyrec_oop/mass_loss/mdot.py` (line 114). `scripts/precheck.py` finds them, and its `--fix --write` rewrites them; the 51 cases are the check.

## Dec 3, 2026: the speed tables on a quiet node

One table for each branch's head, `main` after the move (above) and `legacy`, on Cardinal, with nothing else running on the job's 16 cores but the tables' own runs: 4 pairs at once, each pair the Fortran and pyrec started together on one case, with text output and a warm cache (18:01–18:49 ET). The earlier tables ran beside other work, and the Fortran's own total moved between them (5,738 s and 8,332 s); here it was 5,711 s and 5,692 s.

| | `main` | `legacy` |
|---|---|---|
| All 49 cases together | 5,204 s against 5,711 s: 0.91 | 4,996 s against 5,692 s: 0.88 |
| Median, range | 0.93, 0.78 to 1.75 | 0.90, 0.69 to 1.33 |
| Faster than the Fortran | 32 cases | 39 cases |
| Files | every file identical | every file identical |

- **The repeats, one pair at a time** (18:49–19:01 ET), on four cases: the solar model with the Yale EOS, the 1 M☉ model to the end of the main sequence, a horizontal-branch model at [Fe/H] = −0.75, and the solar model with settling. Each pyrec run took within 3 s of its time at 4 pairs at once, and each Fortran run within 2 s, so the 4 pairs did not slow each other measurably.
- **`main` against `legacy`:** `main` took longer in 46 cases and the same time in 3, a median of 3 s more, from 1 to 4 s in the cases under 30 s to 9 to 18 s in the five longest (208 s, 4%, over the 49). Profiled on three cases (`bench/profile.sh`), the difference is a fixed part and a part per step. At the start, about 1.2 s went to finding the files each generated chain depends on, which parsed the same source files 240 times; parsing each file once, as `gen.py` now does, brings the first `chains()` from 1.16 s to 0.54 s, with the same files found and the 51 cases identical. Per step, the `Model`'s stages and the solver's own Python take more than the plain routines they replace: in the 9 M☉ case to the horizontal branch, 23.1 s against 11.3 s saved, about 2% of its 494 s. In the shortest cases those seconds weigh most: `main`'s highest ratio, 1.75, is a 0.3 M☉ ZAMS case of 7 s against the Fortran's 4 s.
- **The surveys of the two heads** before the tables: 51 identical of 51 on each.

## Dec 3, 2026: `main` standalone, the translation's modules in `pyrec_oop`'s folders

The modules of YREC's files moved from the package `pyrec` into `pyrec_oop`'s folders by topic, unchanged but for their imports (README, The object-oriented version: The layout), and each family's default class into its folder's `default.py`; nothing imports `pyrec` any more, and a run is `python -m pyrec_oop.control.main NML1 NML2`. With it, two changes of the speed search's step 5 (the commit before this one): the generated chains' cache digest over the files they reach, and the step's start State copied in place.

The checks, on Cardinal (Dec 3, 2026, 16:33–17:32 ET), on the moved tree before its last text changes (the README, this file, and `pyproject.toml`):

- **The ZAMS case:** all 7 files identical to the Fortran's (175 s into an empty cache, compiling).
- **YREC's test suite:** 51 identical of 51; the 9 made-up cases identical.
- **The full suite,** on an empty cache: as before the move, 514 passed and 17 skipped in the first pass, in 39 files, the 17 failures in the four replay files whose recordings hold their build folder's path, and those files with that folder, 5 files, 63 passed.
- **The tutorials:** 50 working notebooks of 50, executed from `tutorials/` as above.
- **The scripts that read the code as files** (`compiled_tree.py`, `precheck.py`, `gen_kernel.py`, `gen_tests.py`, `clear_cache.py`, `check_names.py`, `export_names.py`) give the same output as before the move, apart from the modules' new paths, through `scripts/module_paths.py`; `profile_run.py` times a whole run as before (the solar model with the Yale EOS, its 10 files identical).

## Dec 3, 2026: the branch `main`, with MIX restructured and the tutorials

This branch is pyrec after the speed search (below), with three changes. First, MIX and the solver in blocks: YREC's MIX as one sequence of family methods (`pyrec_oop/mixing.py`'s `advance_composition`), called by the composition stage at level 1 and by the solver at levels 3 and 4, and the solver as main.f's blocks (README, The object-oriented version). Second, `main.py`'s neutrino table, which is switched off, reads each shell's composition again, as the Fortran does, where it read shell 0's. Third, `tutorials/`, the 52 notebooks with their YAML files.

The checks, on Cardinal (Dec 3, 2026, 13:09–14:21 ET):

- **The ZAMS case:** all 7 files identical to the Fortran's (191 s into an empty cache, compiling).
- **YREC's test suite:** 51 identical of 51; the 9 made-up cases identical.
- **The full suite,** on an empty cache: 514 passed and 17 skipped in the first pass, in 39 files; the 17 tests that fail there are in the four replay files whose recordings hold the path of the build folder they were made in, and those files with that folder, 5 files, 63 passed.
- **The speed table** (8 pairs at once, on the busiest node of the day: the Fortran's own total 10,948 s against 5,738 s for the table below): every file identical in all 49 runs; 9,569 s against 10,948 s, 0.87 for all cases together (median 0.91, 0.58 to 2.0). Its cases moved both ways against the same table on `legacy` (−0.29 to +0.44), so one of them, the solar model with settling `Test_solarM22M_dif`, at 1.25 here, was profiled alone on each branch (`scripts/profile_run.py`): 121.7 s here against 120.3 s on `legacy`, the kernels taking the same time on both, and the object-oriented stages' 4.6 s offset, all but 1.4 s, by the plain routines they replace.
- **The tutorials,** executed from `tutorials/` with no `TUTORIAL_PYREC`, so that each notebook runs this repository through `pyrec_oop.run`, and each checked by `check_notebook.py`: The 50 notebooks of the cases the Fortran finishes are all working (no cell ended in an error, and every output file compared the same; in four, pyrec's run folder also holds a `.last` file, which the Fortran's run deletes with its private start tree, named but not counted against them), 13:44–14:21 ET. The notebooks of the 2 cases where the Fortran stops were not run.

## Dec 3, 2026: the speed search; pyrec at 0.90 times the Fortran's time

The same computer, compilers, and libraries as the section below (a node of OSC's Cardinal cluster, 16 cores of it), and the same method: the Fortran and pyrec started together on each case, text output, a warm Numba cache, 8 pairs at once.

- **What changed,** in four steps, each byte for byte: (1) `putmodel2`'s table kernel writes an exponent of three digits and goes on after a shell it cannot write, instead of sending the whole table to the slow path (the helium-burning cases); (2) pyrec's kernels are compiled without Numba's test for an index counted from the array's end (`accel.py`, `_index_as_fortran`); (3) the rotation's and the mixing's remaining plain loops are small kernels or whole-array operations (`seculr`, `eq2mod`, `checkj`, `dcoeft`, `mixgrid`, `hpoint`, `getw`, `rotmix`, `mix`, `codiff`, `crrect`, and in `pyrec_oop/` the shear limit, the mean molecular weight, and the solver's copy loops); (4) a kernel's copy inside the module of a kernel that calls it is private to that module, so that LLVM drops unused arguments, passes the rest in registers, and inlines more (`accel.py`, `_private_callees`).
- **Tried and not kept:** kernels compiled for other CPUs, LLVM's level 2, no loop vectorizing (no gain); array arguments marked as not overlapping (no measurable gain, and unchecked for the kernels); forced inlining of the small hot kernels (`forceinline`; within the noise of one run); calls from Python through a C pointer (`cfunc`; 2.7 µs a call against the dispatcher's 2.0 µs).
- **The checks,** on the code with all four steps, an empty Numba cache: the ZAMS case, all 51 cases of YREC's test suite, and the 9 made-up cases identical to the Fortran's; pyrec's full suite with no failing test (510 passed and 17 skipped in the first pass; the five files whose recordings hold another build folder's path, run with that folder, 63 passed); ruff clean. With Numba's bounds check on (`NUMBA_BOUNDSCHECK=1`), the ZAMS case and all 51 cases ran to their ends with identical files, after step 2 alone and after all four: No kernel on these paths indexes outside its array.
- **The ZAMS case alone,** on the node with nothing beside it: 176 s into an empty cache (compiling), then 11 s; the Fortran 21 s in its recorded run.

| | Before (Dec 3, 03:18) | Steps 1 and 2 | All four steps |
| --- | --- | --- | --- |
| pyrec's time over the Fortran's, case by case | 1.06–2.33, median 1.41 | 0.94–2.25, median 1.25 | 0.75–1.38, median 0.91 |
| All 49 cases together | 7,884 s against 5,726 s: 1.38 | 7,312 s against 6,044 s: 1.21 | 5,158 s against 5,738 s: 0.90 |

| Case | Fortran, s | pyrec before, s | pyrec now, s | Ratio now |
| --- | ---: | ---: | ---: | ---: |
| `Test_solarGS98_base` | 98 | 120 | 84 | 0.86 |
| `Test_solarGS98_yaleeos` | 39 | 60 | 39 | 1.00 |
| `Test_solarGS98_dif` | 136 | 170 | 125 | 0.92 |
| `Test_solarM22M_difkur` | 346 | 404 | 313 | 0.90 |
| `Test_solarGS98_difrotmixper18p4d1p0` | 240 | 358 | 235 | 0.98 |
| `Test_m2p0_feh+0p0_vzams150_DRIES2_TAMS` | 99 | 161 | 93 | 0.94 |
| `Test_m0p7feh-0p75_GN93_TAHB` | 173 | 230 | 141 | 0.82 |
| `Test_m9p0feh+0p0GS98_base_TAHB` | 627 | 793 | 502 | 0.80 |
| `Test_m0p3feh+0p0GS98_scv_ZAMS` | 8 | 20 | 11 | 1.38 |

pyrec is faster than the Fortran in 33 of the 49 cases, and every case of 20 s or more is at 1.05 or below. The ratios above 1.05 are in five cases under 12 s, where the start of a run (Python, the imports, loading the cache) weighs most. Python with NumPy and Numba imported takes 0.4 s, and pyrec's whole import 0.6 s; samples of the two shortest cases put about 0.5 s in imports and 0.5 s in loading the cached kernels, so about 1 s of a 4 to 11 s run is start-up. Where the time went, measured with `perf` on the same cases: Before step 4, the equation of state itself was already as fast in pyrec as in the Fortran, and the excess was in the routines that call it, each call writing every array's seven values to the stack.

### The ideas and their sources

The search went idea by idea: tests until no change gave a significant gain, then a search of the web for ideas, then tests again, until every idea that fits had been tried or set aside. Every idea, with its source and outcome, and those that do not fit pyrec but may fit other projects:

#### Every idea

"Tried" means measured in the search (Dec 3, 2026) unless a date says otherwise. An idea from the project itself has "own" as its source.

| # | Idea | Source | Tried? | What it gave, or why not |
| --- | --- | --- | --- | --- |
| 1 | Whole loops inside one compiled function, to cross the boundary between Python and compiled code less often | https://www.kdnuggets.com/3-numba-tricks-for-python-runtime-optimization | yes | pyrec's large loops already are; the profile found the plain loops left, and speed change 3 compiles them |
| 2 | The model file's table: no fallback of the whole table for one field | own (the profile of all cases) | yes: speed change 1 | 229 s to 204 s in a helium-burning case; 23 to 33 ms a table down to about 5 ms |
| 3 | Kernels compiled for another CPU (`NUMBA_CPU_NAME`: generic, x86-64-v2, Haswell, Skylake) | https://numba.readthedocs.io/en/0.56.1/reference/envvars.html | yes | no gain (23 to 24 s against 23 s); not kept |
| 4 | LLVM's level 2 (`NUMBA_OPT=2`) | same page | yes | no gain; not kept |
| 5 | No loop vectorizing (`NUMBA_LOOP_VECTORIZE=0`) | same page | yes | no gain; not kept |
| 6 | No test for a negative index | https://numba.discourse.group/t/how-to-turn-off-wraparound/1607/2 and the pages beside it | yes: speed change 2 | about 8% (the solar model 119 s to 110 s) |
| 7 | Unsigned index variables, the maintainers' suggestion for idea 6 | https://numba.discourse.group/t/uint64-vs-int64-indexing-performance-difference/1500 | no | every index expression of every kernel would change, and unsigned with signed arithmetic gives floating point in Numba; idea 6 reaches the same code without touching the kernels |
| 8 | Fewer cached kernels and signatures, for the loading time at a run's start | https://numba.discourse.group/t/understanding-initial-execution-delay-in-numba-cached-functions/2783 | fits; not tried; left to future work | Loading the cached kernels takes about 0.5 s of a run (measured in the search); fewer kernels would mean fewer files of Numba's cache but the same code to load, and the gain is at most that half second in the five short cases |
| 9 | Avoiding named tuples of arrays as arguments from Python | https://numba.discourse.group/t/passing-namedtuple-to-a-jitted-function-is-slow/1303 | measured only | the Python lines that build and pass them are under 0.1% of the samples; no change |
| 10 | A temporary array avoided in a helper (what halved one user's time against gfortran) | https://numba.discourse.group/t/comparison-between-numba-and-fortran-code/2323 | not applicable so far | pyrec's kernels are compiled without Numba's memory manager (`_nrt=False`), so they allocate nothing |
| 11 | One table of the arrays' addresses instead of 30 array arguments between kernels | own (`perf` by kernel; a small test) | in a small test only | 67 ns a call against 103 ns; in pyrec it would change every kernel's signature: weighed against idea 12 first |
| 12 | Array arguments marked as not overlapping (`noalias`), as a Fortran compiler assumes | https://arxiv.org/pdf/1810.04413, https://numba.discourse.group/t/how-do-i-specify-that-arguments-are-noalias-within-numba/1014 | yes (twice; the first trial, with Intel's SVML on by a mistake in its setup, is void) | files identical on four cases; no gain that stands out of the node's load (38 s against 32 s, 154 against 162, 208 against 226, 253 against 246); not taken, since the assumption is unchecked for pyrec's kernels and a wrong one fails silently |
| 13 | Faster formatting of floats in Python | https://discuss.python.org/t/faster-float-to-string-conversions/107397 | no | pyrec's large tables are written by a kernel of its own since Dec 2; the rest of the formatted output is small |
| 14 | Lazy or fewer imports at a run's start | https://peps.python.org/pep-810/ | no | Measured: about 0.5 s of imports in a run, most of it NumPy and Numba, which every run needs; lazy imports would not remove them |
| 15 | One structure (a StructRef) holding the arrays, in place of many arguments | https://numba.readthedocs.io/en/stable/extending/high-level.html | no | superseded by idea 19, which held (speed change 4) and needs no change of the kernels; in the table below with idea 11 |
| 16 | `fastmath` | https://numba.readthedocs.io/en/0.64.0/user/performance-tips.html | no | it lets the compiler reorder floating-point operations, so the results would no longer be the Fortran's bits (bit for bit with the Fortran, for now) |
| 17 | Intel's SVML for the math functions | same page | no | other values in the last bit than glibc's functions, which the Fortran calls; tried and withdrawn on Nov 20, 2026, for that reason |
| 18 | Kernels compiled ahead of time (`pycc`, PIXIE) | https://numba.readthedocs.io/en/0.62.0/user/pycc.html | no | `pycc` is being retired and does not cover what the chains use; PIXIE's state is unknown; the cache already removes compiling from all runs but the first |
| 19 | Callee kernels linked into a caller made private to it (LLVM's internal linkage), so that LLVM may drop unused arguments, pass the rest in registers, and inline more | own, from Numba's source (its note points to https://github.com/numba/numba/pull/890) | yes: speed change 4 | a 1 M☉ case 19 s against 25 s (the Fortran 16 s), files identical; in a small test, a call with 30 array arguments 114 ns against 177 ns |
| 20 | `forceinline` (LLVM's always-inline) on the small hot kernels | https://numba.readthedocs.io/en/0.65.0/developer/inlining.html | yes | 79 s against 80 s and 118 s against 119 s, files identical: within the noise; not kept |
| 21 | Hot calls from Python through a C pointer (`cfunc`) instead of the dispatcher | https://numba.readthedocs.io/en/stable/user/cfunc.html | yes | 2.7 µs a call against the dispatcher's 2.0 µs; not kept |
| 22 | Ahead-of-time compiling (`numba.pycc`), so that a run need not import Numba or load its cache | https://numba.readthedocs.io/en/0.65.0/reference/aot-compilation.html | no | Marked for deprecation; it builds code for the CPU's family, not its model, and needs every signature given; the generated chains and the families' kernels would have to be compiled for each choice of families |
| 23 | The generated chains' digest over only what a chain reaches | own | yes | an edit elsewhere: 13 s against 101 s for the next run; kept on `main` |
| 24 | The start-of-step State copied in place | own (the profile of `main`) | yes | 273 µs against 1,198 µs a step, about 0.5% of a run; kept on `main` |
| 25 | The chains' reach parsed once a process (`gen._imports_from`), in place of 240 parses of the same files | own (a profile of `main` against `legacy`) | yes | the first `chains()` 0.54 s against 1.16 s, about 0.6 s less at every run's start; files identical; kept on `main` |
| 26 | The bridge's modules and field kinds resolved once a process | own (a cProfile of the solar model on `main`) | yes | the bridge's group 0.44 s against 0.27 s (the solar model) and 1.58 s against 1.02 s (the 9 M☉ case); files identical; kept on `main` |
| 27 | The defaults' map of YREC's names to the State's fields worked out once a process | own (the same cProfile) | yes | the map cost 0.38 s under the profiler before the change; the time after: not measured; files identical; kept on `main` |
| 28 | A warm-up of Numba's cache before the first run, with the signatures of all 51 cases | own | yes | kept as an optional script, `scripts/warmup.py`, on both branches: a warm-up of 81 to 83 s (`main`) or 74 to 75 s (`legacy`) saves 78 to 113 s or 89 to 125 s on each first run, its own time included; files identical |
| 29 | Numba's `error_model` and `boundscheck` settings | the search; https://numba.readthedocs.io/en/0.56.1/reference/envvars.html | already so | pyrec already compiled its kernels with `error_model="numpy"` and `boundscheck=False` at the search's starting point (`pyrec/accel.py`), and still does (`pyrec_oop/accel.py` on `main`); the bounds check was turned on only to check speed change 2 |
| 30 | The envelope's pulsation text, written from Python | own (py-spy; a profile of `main` against `legacy`) | looked at only | 3% of the solar cases in py-spy's samples; shared with `legacy`, which a profile of `main` against `legacy` says the search went through before the split; no change recorded; the gain of a change: not measured |
| 31 | The readers of the text tables | own (a profile of `main` against `legacy`) | looked at only | named in a profile of `main` against `legacy` as Python shared with `legacy` that the search went through before the split; their share of a run and the gain of a change: not measured |

#### Ideas that do not fit pyrec, but may fit other projects

Each idea with its source, why it does not fit here, and where it may fit. pyrec's constraints that rule them out are bit-for-bit agreement with the Fortran, kernels that carry state from one point to the next, and runs that are many and single-threaded.

| Idea | Source | Why not here | Where it may fit |
| --- | --- | --- | --- |
| `fastmath` (row 16) | https://numba.readthedocs.io/en/0.64.0/user/performance-tips.html | It lets the compiler reorder floating-point operations, so the results leave the Fortran's bits. | A code checked against tolerances rather than bits, with long reductions or loops that vectorize. |
| Intel's SVML for the math functions (row 17) | same page | Its values differ in the last bit from glibc's, which the Fortran calls (withdrawn on Nov 20, 2026, for that reason). | A code with many `exp`, `log`, or `pow` calls in vectorizable loops, and no bit-for-bit reference. |
| Array arguments marked as not overlapping, `noalias` (row 12) | https://arxiv.org/pdf/1810.04413, https://numba.discourse.group/t/how-do-i-specify-that-arguments-are-noalias-within-numba/1014 | The assumption is unchecked for pyrec's kernels, a wrong one fails silently, and the trial showed no gain above the node's load. | New kernels written with no overlapping arguments by design, where a Fortran-like vectorizing matters. |
| Unsigned index variables (row 7) | https://numba.discourse.group/t/uint64-vs-int64-indexing-performance-difference/1500 | Every index of every kernel would change, and mixing unsigned and signed integers gives floating point in Numba; leaving out the negative-index test (row 6) reaches the same code. | Kernels written from scratch, whose indices can be unsigned from the start. |
| Parallel loops (`prange`) | https://numba.readthedocs.io/en/stable/user/parallel.html | `coefft`'s points carry the Saha solver's guess from one to the next, so a parallel loop changes the bits. pyrec is also run as many single-threaded runs side by side (README, Single-threaded). | A code whose loop iterations are independent and whose runs are few and long. |
| Kernels compiled ahead of time (`pycc`; rows 18 and 22) | https://numba.readthedocs.io/en/0.62.0/user/pycc.html, https://numba.readthedocs.io/en/0.65.0/reference/aot-compilation.html | Marked for deprecation, it needs every signature given, builds for the CPU's family only, and would have to be redone for each choice of families; the cache already removes compiling from all runs but the first. | A small, fixed library shipped to machines without Numba. |
| One structure (a StructRef) or one table of addresses for the many array arguments (rows 11 and 15) | https://numba.readthedocs.io/en/stable/extending/high-level.html; own (a small test: 67 ns a call against 103 ns) | Every kernel's signature would change, and private callees (row 19) gave the same gain with no change to the kernels. | A new code designed around a few state structures from the start. |
| Faster float formatting in Python (row 13) | https://discuss.python.org/t/faster-float-to-string-conversions/107397 | pyrec's large tables are already written by a kernel; the rest of its text output is small. | A code whose output is mostly formatted text written from Python. |
| Lazy imports at start-up (row 14) | https://peps.python.org/pep-810/ | A run's 0.5 s of imports is mostly NumPy and Numba, which every run needs. | Command-line tools whose subcommands need different heavy modules. |
| Calls from Python through a C pointer (`cfunc`; row 21) | https://numba.readthedocs.io/en/stable/user/cfunc.html | Slower than the dispatcher from Python (2.7 µs against 2.0 µs a call). | Kernels called from C or Fortran libraries as callbacks (an integrator's or a solver's). |
| A temporary array avoided in a helper (row 10) | https://numba.discourse.group/t/comparison-between-numba-and-fortran-code/2323 | pyrec's kernels are compiled without Numba's memory manager (`_nrt=False`), so they allocate nothing. | A Numba code whose helpers allocate temporary arrays inside hot loops (the source's case halved its time against gfortran). |
| Another compiler for the kernels: Pythran | https://arxiv.org/pdf/1807.01775 (Numba's loops slower than Fortran's and Pythran's) | pyrec is designed in Python with Numba, and moving its kernels to another compiler is outside the speed search. | A Python code whose kernels are plain loops over NumPy arrays and whose choice of compiler is still open. |
| Another language: Julia | https://arxiv.org/pdf/2504.17762 (a spectral synthesis code with Numba kernels 2 to 10 times slower than a Julia code) | pyrec is designed in Python with Numba, as a Python version of YREC. | A new code not tied to Python. |

## Nov 20–Dec 2, 2026: YREC's test suite byte for byte on a second computer, and the speed rounds

YREC at 7be4133, gfortran 13.2.0 (-O3), Python 3.12.4, Numba 0.61.2, NumPy 1.26.4, glibc 2.34 (RHEL 9), on a node of OSC's Cardinal cluster (Intel Xeon Max 9470), shared with other users' jobs, so the times are indicative; where the Fortran and pyrec are timed, the two runs of a case start together and see the same load. `bench/` repeats the runs (`bench/README.md`).

### What changed on Nov 20

- **Bit for bit on this computer:** glibc 2.34's libmvec has no vector log10, so gfortran's loops with LOG10 call the scalar function here, and pyrec's do the same. Numba vectorizes loops of log, exp, and pow with Intel's SVML where it is installed, whose results differ from glibc's in the last bits: `pyrec/__init__.py` sets `NUMBA_DISABLE_INTEL_SVML=1` before Numba is imported (Numba's cache does not record the setting, so a cache filled with SVML on must be emptied).
- **The run from YAML:** `pyrec_oop.run(config)`.
- **Replay tests of the test suite's families:** `tests/test_ts_*.py`, 15 files, replay calls recorded from YREC's test-suite cases through the f2py-isolated Fortran and pyrec; every output agreed to the last bit. No case of the suite reaches `getfc` (only with LVFC, which no namelist sets) or `bursmix`, `bsrotmix`, and `liburn2` (only with LBURS, which GETW sets false at every call), so these are not replayed.
- **The test suite's cases,** each made byte-identical: an unguarded EXP in `liburn` and divisions by zero in the Yale EOS and SCV paths (where the Fortran gets an infinity or a NaN and goes on, pyrec reproduces its result, with a comment citing the Fortran's lines); a Fortran number written without its E (`0.94922915-297`) read back; an atmosphere table's 11-column label read as a number; the settling routines compiled, with integer powers as gfortran computes them; `omegas` unset, and the rotation paths (20 files); gfortran's `*****` for a number too wide for its I5 field; gfortran's list-directed number format in EQSTAT2's message.
- **Speed:** starspots, neutrino losses, and the helium-burning opacity in kernels; a faster writer of the model file; the rotation routines in kernels in two rounds (GETROT's and FPFT's chains, VISCOS, and COEFFT's kernel serving rotating runs; then MIXCOM, VCIRC, SETUPV, ROTGRID, MIDMOD's loops, ROTMIX's burning, GETQUA, TRIDIA, GETGRID, and PHYSIC's first step as a chain). The three 3 M☉ giants with rotation went from 13 to 17 times the Fortran (one of them capped unfinished at over 16 times) to 1.4–1.6 times.

### The checks of Dec 2 on that code

- **The ZAMS case** (the guard, run before every other check): all 7 files identical.
- **YREC's test suite:** all 51 cases identical to the Fortran's runs of Nov 20, every file the Fortran wrote (`.short` with the run folders' paths and their padding masked); the 2 cases where the Fortran itself stops stop at the same model with the same exit code and files. Nine made-up cases (namelists written to reach paths the suite does not): all identical.
- **pyrec's full suite** on an empty Numba cache, one test file per process, 8 files at once: 506 passed and 17 skipped (the plain-Python tests) in the first pass, and 17 failed, all in four of the five files whose recordings hold the path of the build folder they were made in (`test_ts_diffusion`, `test_ts_eos`, `test_ts_heburn`, `test_ts_neutrino`, `test_ts_spots`); the five files run again with that folder: 63 passed, none failed. (Two runs of these files at once in the same folder fail on each other's files, as was seen; run alone, they pass.)

### The speed rounds of Dec 2

- **Where the time went** (`scripts/profile_run.py` on four cases, and a py-spy sample of a rotating case with settling): the solar model with the Yale EOS, 85 s: `envint` 31 s, `coefft` 29 s, `putmodel2` 11 s, `crrect` 5 s; a rotating case without settling (`Test_m2p0_feh+0p0_vzams150_NoJNoMix_TAMS`), 106 s: `envint` 58 s, `coefft` 15 s; a rotating case with settling (`Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4cus_TAMS`), 166 s: `envint` 58 s, the settling's routines 45 s, and 36 s in the rotation's routines still in plain Python, none of them more than a few percent.
- **The envelope's pulsation output:** With LPULSE (the 12 solar namelists), `envint`'s two loops ran step by step; now the pulsation file's points are kept inside the two loop kernels and written after them. `crrect`'s copy of the composition is one assignment.
- **The model file's shell table** (`putmodel2`): A kernel, `_format60_nb`, writes format 60's lines as bytes. Each field's digits come from exact integer arithmetic (the value's 53-bit integer times a power of 5, in 64-bit limbs, shifted once with ties to even), so they equal Python's `%`-formats digit for digit; what the kernel does not cover (an infinity, a NaN, a three-digit exponent, a field too narrow) goes to the path used before. All of a model's records are written with one call. Tested against the `%`-formats and the present helpers on 300,000 values in each of the four field formats (random ones, exact ties, and both sides of each power of ten) and on whole tables, row by row (`tests/test_output_util.py`, `test_format60_kernel`).
- **Settling:** `microdiff_etm`'s body as a kernel compiled from the same source, `microdiff_setup`'s two loops over the shells as a kernel (libmvec's exp on the pairs, as gfortran's code), and `microdiff`'s copy loops as slice assignments.
- **Rotation's plain loops** that only copy or evaluate one expression per shell, on whole arrays, the same operations in the same order: in `midmod`, `getw`, `codiff` (LCODM off), and `checkc` (whose scan for an abundance outside [0, 1] is skipped by one test where there is none).
- **`vcirc`'s kernel where IMU = 3** (Dec 3): The meridional circulation's routine had stayed plain Python where IMU = 3, since its CC is then a division by TKHS = 0; the kernel gives the same infinity or NaN as NumPy's values do, so it now serves these cases too (the five 2 M☉ cases with rotation, byte-identical).
- **The cold start, tried and not kept:** Filling Numba's cache in parallel from a warm cache's recorded signatures works (213 signatures, none failed) but took 98.6 s with 8 workers against about 76 s in one process, since the generated chains are one nested tree that every worker compiles again.

### The checks on the final code (Dec 3, an empty Numba cache)

Run twice: on the code before `vcirc`'s change, and again on the code with it, with the same counts both times.

- **The ZAMS case:** all 7 files identical.
- **YREC's test suite:** all 51 cases identical to the Fortran's runs, and the 9 made-up cases.
- **pyrec's full suite,** one test file per process, 8 files at once: 507 passed and 17 skipped in the first pass, and the five files whose recordings hold another build folder's path, run with that folder: 63 passed, none failed. No test fails.
- **ruff:** clean on the whole repository.

### The speed table, before and after the speed rounds of Dec 2

The 49 cases of YREC's test suite that the Fortran finishes, each timed with the Fortran and pyrec (text output, a warm Numba cache) started together, 4 pairs at once on 8 cores; every output file identical in every run. Seconds are whole seconds as the runs report them, so a short case's ratio is coarse.

| | Before (Dec 2, 23:52) | After (Dec 3, 03:18) |
| --- | --- | --- |
| pyrec's time over the Fortran's, case by case | 1.24–2.50, median 1.58 | 1.06–2.33, median 1.41 |
| All 49 cases together | 9,038 s against 5,723 s: 1.58 | 7,884 s against 5,726 s: 1.38 |

| Case | Fortran, s | pyrec before, s | pyrec after, s | Ratio after |
| --- | ---: | ---: | ---: | ---: |
| `Test_solarGS98_base` | 98 | 150 | 120 | 1.22 |
| `Test_solarGS98_yaleeos` | 39 | 85 | 60 | 1.54 |
| `Test_solarGS98_dif` | 137 | 222 | 170 | 1.24 |
| `Test_solarM22M_difkur` | 342 | 513 | 404 | 1.18 |
| `Test_solarGS98_difrotmixper18p4d1p0` | 238 | 444 | 358 | 1.50 |
| `Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4std_TAMS` | 86 | 171 | 139 | 1.62 |
| `Test_m2p0_feh+0p0_vzams150_DRIES2_TAMS` | 99 | 223 | 161 | 1.63 |
| `Test_3Msolar_GS_rot_gray_OPALSCV_SF2_GS98_OP_CF10_RGp2diffrotI0` | 422 | 693 | 655 | 1.55 |
| `Test_m9p0feh+0p0GS98_base_TAHB` | 628 | 827 | 793 | 1.26 |

The Fortran's seconds are those of the run beside the final code (they differ from the earlier run's by up to 3 s). The largest ratios left: the three shortest cases (`Test_m0p3feh+0p0GS98_yaleeos_ZAMS`, 7 s against 3 s; `Test_m0p3feh+0p0GS98_scv_ZAMS`, 20 s against 9 s; `Test_m0p3feh+0p0GS98_allard_ZAMS`, 9 s against 5 s); every other case is at 1.63 or below. A profile of the first, 7.0 s under the profiler: Importing and loading the cache take 1.3 s, `envint` 2.3 s, and `coefft` 1.1 s. Before `vcirc`'s change, `Test_m2p0_feh+0p0_vzams150_DRIES2_TAMS` was at 2.04 (202 s), with about 49 s in `vcirc` as plain Python by a py-spy sample; it is now at 1.63 (161 s), and the other four 2 M☉ cases with rotation at 1.36 to 1.53. The cold start, into an empty cache, adds about 76 s of compiling to a run.

## Nov 19, 2026: inputs and outputs switched apart, and input files opened read-only

YREC at 7be4133, gfortran 13.3.0 (-O3), Numba 0.68.1, on the same machine, shared with other jobs (two runs at once, 1-minute load 0.8–2.5).

- **What changed:** `PYREC_TABLES_IO` (binary tables by default) and `PYREC_OUTPUT_IO` (text output by default) choose the inputs and the outputs apart, and `PYREC_IO` sets both (README, Conventions: The NPY path). A table's parse made with text output keeps its messages in the binary copy and writes them again when the copy is loaded; the copies' key carries a layout version, so copies made before are made again once. A tables folder that cannot be written leaves the run on the text tables, with one warning. A file opened with `STATUS='OLD'` is opened for reading only (no routine writes to such a unit: The five units opened so are only read, skipped, or rewound).
- **The tables before:** The YREC clone's 1,831 input files were unchanged by every run so far (`git status` clean; `condall06.d`'s SHA-256 the same in the clone and in 20 copies of the project folder used for trials).
- **Whole runs,** each against the Fortran's reference: the ZAMS case with the defaults (the copies written: 132 s, the first run after the edit, Numba compiling again; then loaded: 17.8 s), with `PYREC_IO=text` (132 s, compiling), with `PYREC_IO=npy` (14.6 s, then converted by `scripts/npz_to_text.py`: 8,820 events, 1.9 s), and with `PYREC_FAMILIES=0` (79 s, compiling): every output file byte-identical, `.short` and the screen as before. The solar model `Test_solarGS98_base` with the defaults and with `PYREC_IO=text` (171 s each, side by side): every output as the reference.
- **Tests:** `tests/test_npyio.py`, 12 passed (9 new, in 4 test functions: the switches; a parse's messages kept and written again with text output, byte for byte against the text path; a folder that cannot be written; an `OLD` file that cannot be written). The quick suite (`scripts/run_suite.py --quick -j 3`): 293 passed, 16 skipped (the plain-Python tests), none failed, 204 s; again after the comments' and the scripts' changes before the commit (the tree generator, the name export), 293 passed, 16 skipped, 220 s. `ruff check`: no findings. The full suite was not rerun on this code: Its last run is the one below (Nov 19, before this change), and it runs again as the first step on the next computer, with the benchmarks.

## Nov 19, 2026: the solar kernel, and the object-oriented version merged in

YREC at 7be4133, gfortran 13.3.0 (-O3), Numba 0.68.1, on the same machine, shared with other jobs (1-minute load 0.8–5.8), so the times below are indicative. Every check ran one job at a time.

### `coefft`'s kernel with the pulsation output

- **What changed:** `coefft.kernel_ok()` no longer refuses LPULSE, and the kernel stores the seven per-point values of the pulsation output (Fortran lines 489–503: PQED, PQET, PQOD, PQOT, PQCP, and the EOS's RMU and EMU), which only the plain code stored before; PQDP and PQDT were already stored at every point.
- **Its tests:** coefft's calls from `Test_solarGS98_base` recorded at models 23, 30, 100, 300, 700, and 1200, two calls each (`scripts/record_calls.py` with `PYREC_CASE=testsuite/Test_solarGS98_base`, set `solar-coefft`; the whole case, 95 s), with LPULSE on in every call and 398–744 elements of each pulsation array set per call. `tests/test_structure.py`'s new `test_coefft_pulsation` replays the twelve calls on the Numba path against the f2py-isolated Fortran and the recording, without a stop and with the kernel stopped and resumed at stage 2 (points 1 and 300) and stage 4 (point 300), each in a process of its own (the f2py extension's SAVE'd state cannot be reset after the ZAMS calls). pyrec agrees with the f2py side on every output, which differs from the recording only in `hha` (3.5e-18) and `ksaha`, the state a dump cannot hold, as for the ZAMS calls. `-k coefft`: 17 passed (the 13 before and the 4 new).
- **Whole runs, before the merge below,** each as the reference: the ZAMS case; the solar model on the text path and on the NPY path; warm, the solar model in 131.2 s on the text path and 103.7 s on the NPY path (load 1.4), against the Fortran's 85–88 s of Nov 18–19 (8.1 and 7.5 times before the change). The same kernel in a copy, on a quieter machine (Nov 19, load 1.1–1.6), had run in 120–121 s and 95–96 s, 1.44 and 1.07–1.13 times the Fortran timed beside it.

### The object-oriented version merged in

- **What changed:** the package `pyrec_oop` (the families, `Model`, `State`, the driver, the generated chains), `pyrec_oop/families.py` (the hook through which pyrec's chains and its step call the installed families), the routing in 23 of pyrec's modules, and five test files (`tests/test_framework.py`, `test_numerics.py`, `test_atmconv.py`, `test_eos_family.py`, `test_netcomp.py`), merged three ways from the version of Nov 18 (README, The object-oriented version). Only `coefft.py` had changed on both sides; its five conflicts were resolved by keeping both changes (`kernel_ok` is now `not LROT` and the installed families' `serves`; the kernel takes the pulsation tuple and the EOS family's arguments). The scripts `compiled_tree.py`, `export_names.py`, and `check_names.py` came with it.
- **The eight whole runs,** each as the reference: the ZAMS case and the solar model, each with the families and with `PYREC_FAMILIES=0`, each on the text and NPY paths (into an empty cache: the ZAMS case 118.5 s with the families, 67.8 s without, compiling; the solar model 136.8–163.2 s).
- **The copy test** (ZAMS case, `PYREC_COPY_AT` = 1, 100, 200): the copy identical to the original each time, and each run as the reference.
- **The tests:** the OOP tests 54 passed; every test file in the quick tier passed (`PYREC_QUICK=1`; the plain-Python tests skipped); `scripts/check_names.py --check` passed (one descriptive name per variable; the kept symbols `x`, `z`, `beta`, `omega`).
- **The full suite** on an empty cache, one test file per process, as always (the files patch `record_calls.Sandbox` at import and cannot share one): 284 passed, 16 skipped (the plain-Python tests), none failed, in 47.3 min on a busy machine (1-minute load up to 5.8; `test_envelope.py` 18.6 min, `test_eqstat.py` 12.0, `test_opacity.py` 5.9). Of these, 227 are pyrec's own (the 223 of before and the 4 new `coefft` cases), 3 `test_npyio.py`'s, and 54 the object-oriented version's.
- **ruff:** the merged code has 84 findings (unused imports and variables, long comment lines), all from the object-oriented version's routing (coefft's dead lines go with MIX's restructuring); pyrec's own code had none.

## Nov 18–19, 2026: the quiet timings, and the solar model to the Sun's age

YREC at 7be4133, gfortran 13.3.0 (-O3), Numba 0.68.1, on the same machine, one timed job at a time (the 1-minute load 0.9–1.6 during the runs, so the figures are indicative).

### The quiet timings (the ZAMS case)

- **Against the Fortran,** warm, five rounds alternated: medians 9.54 s for the Fortran, 10.35 s for pyrec on the NPY path, 12.52 s on the text path; round by round the NPY path 0.95–1.30 times the Fortran (median 1.06), the text path 1.30–1.60 times (median 1.36); peaks 25 MB, 330 MB, and 253 MB. Every run as the reference.
- **Saha's share of `coefft`:** the 222,381 calls of `eqsaha` inside `coefft`'s chain, recorded from a whole run and replayed through the kernel (each result identical bit for bit), took 0.16 s of `coefft`'s 3.21 s in a profiled warm run: about 5% (1.5% of the run), a lower bound, since the replay keeps the routine hot in the cache.
- **LLVM's settings:** neither `NUMBA_CPU_NAME=generic` nor `NUMBA_OPT=max` changed the warm time (medians 9.64–10.24 s for the default and both settings), every output identical; nothing adopted.
- **Filling the cache in parallel:** from an empty cache, the cold run 84.8 s; the kernels compiled first in 4 processes (62.3 s, 3.2–3.5 times the CPU, about 2 GB), then the run 11.0 s on that cache, which it used whole: 14% less wall time. Not adopted (the large chains share their callees, compiled once per process).
- **The object-oriented version against pyrec** (then in a copy; warm, five rounds alternated on each path): On the wall clock the two cannot be told apart (medians +3.7% on the text path and −0.3% on the NPY path; round by round the ratio 0.91–1.15 on the text path and 0.88–1.22 on the NPY path). In CPU time (user and system), which the machine's other work disturbs less, the object-oriented version took 1.0% more on the text path (11.34 s against 11.23 s) and 3.2% more on the NPY path (9.44 s against 9.15 s), estimates that five rounds do not separate with confidence. In a profiled warm run, its own layer took 0.37 s of 10.24 s, 0.14 s of it the copy of the State at the start of each step. Every run as the reference.
- **Hoisting loads by hand** in `esac06`, `t6rinteos06`, `op952d`, `op953d`, and `coefft`'s kernel, each change byte for byte: none faster beyond the runs' spread (`esac06`'s about 2% in 9 rounds of 10, not confirmed); not merged. Every array a kernel receives in the run is already C-contiguous, except one column of `eqscvg`'s work array.
- **The full suite** on an empty cache: 223 passed, 16 skipped (the plain-Python tests), none failed, 32.9 min; the long replays at Nov 15's times (`test_envelope.py` 11.6 min, `test_eqstat.py` 10.3, `test_opacity.py` 5.3), so their slowdown on Nov 17 and 18 was the machine's load.

### The solar model to 4.568 Gyr

YREC's test-suite case `Test_solarGS98_base` (`testsuite/`; the release paper's solar model, GS98 mixture, base physics): from the deuterium birthline to 4.568 Gyr, 1,199 models (22 to 1220), stopped by its end age. pyrec's `.track`, `.full`, `.last`, `.store`, `.snu`, `.pmod`, `.penv`, `.patm`, and `Csound.dat` are byte-identical to the Fortran's, `.short` and the screen apart from the run folder's path and gfortran's note, on the text path and on the NPY path, on the first run, with no change to pyrec. Beyond the ZAMS case's path, the case reaches one new file, `wrtmod` (the pulsation output, 1,198 calls), and 229 lines not run before in files already on the path (`envint` 55, `starin` 36, `esac06` 11, `coefft` 9, `crrect` 8, others), by gcov of the Fortran.

**Its time:** warm, 697–700 s on the text path and 643–655 s on the NPY path, against the Fortran's 85–88 s (8.1 and 7.5 times; peaks 0.26 and 0.85 GB, the NPY path keeping every pulsation write in memory). The case asks for pulsation output (`LPULSE`), and `coefft`'s kernel leaves that path to the plain code (`coefft.kernel_ok()`), which takes 92% of the time over the first 300 models. In a copy (not merged), the kernel extended to store the seven pulsation values runs the case byte for byte in 120 s on the text path (1.44 times the Fortran) and 95 s on the NPY path (1.07–1.13 times), and keeps the ZAMS case and `coefft`'s 13 tests as before; `coefft`'s tests do not yet cover pulsation output, so the new stores are checked by the whole case only. On the NPY path the output NPZ is 272 MB a run (268,835 events), since the pulsation files `.penv` and `.patm` (92 MB of text) are written at every model and kept as events; recording their values as arrays, as `putmodel2`'s are, or writing the events to disk every few models would bound it (not done).

## Nov 18, 2026: the NPY path, the last reference counts, and the order of `coefft`'s points

YREC at 7be4133, gfortran 13.3.0 (-O3), Numba 0.68.1, on the same machine. The day's changes were made in three copies side by side and merged; every time below was taken on a machine shared with other jobs, so all are indicative (the quiet timings: Nov 18–19 above).

### What changed

1. **The NPY path** (`PYREC_IO=npy`; README, Conventions: The NPY path): the five tables of the solar case read from binary copies, and the output recorded in one NPZ file and converted to YREC's text files afterwards (`scripts/npz_to_text.py`). One profiled warm run each way (load 2.4–3.4): the setup's group from 1.38 s to 0.35 s (`readcoeos06` 0.75 s to 0.04 s), the output's from 2.45 s to 0.08 s (`putmodel2` 2.26 s to 0.02 s); the hashes of the seven table files are kept in an index (0.3 ms a run, against 16 ms to hash them each time); the output NPZ is 30.7 MB a run, converted in 2.3–3.3 s (8,820 events).
2. **No kernel with reference counting:** `_nrt=False` on the once-a-model kernels (mix's burning chain, `rates`, `deutrate`, `kemcom`, `simeqc`, `eqburn`, `dburn`, `hpoint`'s chain with `osplin`, `splinc`, `splintd2`, and `meval`, `liburn`, `lirate88`), `rates`' three arrays per call made rows of one work array. `scripts/numba_audit.py` over a whole run on an empty cache: 0 increments, 0 decrements, and 0 allocations in all 158 overloads (316, 754, and 6 on Nov 17). mix's call fell from 889 µs to 421–615 µs; the others moved within the noise.
3. **Startup:** Numba's BLAS check, which imports SciPy's linear algebra, is skipped at import (`accel._skip_blas_check`; `PYREC_BLAS_CHECK` restores it): 0.09 s (minimum) to 0.19 s (median) a run, ten interleaved pairs. `libmvec` looks up the library once instead of five times (6 ms). A warm run loads one compiled version per kernel from the cache (38 loads, the first 255 ms, mostly Numba's own setup).
4. **Inlined:** the small kernels of the EOS and opacity chains in `quadeos06`, `t6rinteos06`, `gmass06`, `interp`, `intrp2`, `kspline`, `ksplint`, and `condopacp` (`inline='always'`).
5. **`slopes`' kernel** (`_slopes_nb`, called by `osplin`'s) also compiled with `_nrt=False` (21:44 UTC): `tests/test_structure.py`'s `slopes` and `osplin` cases passed on an empty cache, and a whole run into an empty cache (1 min 46 s, 0.87 GB) was as the reference.

### The warm run

Back to back, 12:0x UTC, load 1.5–2.1: the Fortran 11.4–12.4 s; pyrec on the NPY path 11.8–12.4 s (1.00–1.04 times); on the text path 14.5–15.0 s.

### Checks

Each copy's whole runs were as the reference, cold and warm, on both paths (the NPY path's after conversion). The merged code, in the repository (14:30–14:34 UTC): into an empty cache 2 min 19 s and 0.87 GB, warm 18.0 s, on the NPY path 15.5 s (its tables' copies written) and 12.4 s, each as the reference; `tests/test_npyio.py` 3 passed; `tests/test_opacity.py` 28 passed (8 min 44 s, on a cache the runs had filled, beside other jobs). `ruff check` passed on every changed file. The full suite waits for a quiet machine.

### The order of `coefft`'s points

Whether `coefft`'s points could run in parallel and keep the bits: a harness resets, at every point, a chosen part of the state carried from the previous point, and runs the whole case. Resetting the opacities' saved state, `ksaha`, `qdt`, and `qdp`, or the EOS's work arrays keeps every output as the reference; resetting eqsaha's saved Newton guess (`gs.ssv`: E, SAHEX1, SAHEX2, DATA 0.1, 0, 0) does not: The run takes 1,120 calls of `coefft` instead of 1,121. With everything but `gs.ssv` reset at every point, the whole run (40 min under the harness; 642,052 points) is as the reference. The guess is used at the points below TSCUT (54,675 of the 82,200 in the first 150 calls), and Newton's absolute tolerance of 1e-9 lets a different start end at a different iterate. It is a warm start by design (`eqsaha.f` lines 53–55; the question on its map page). A parallel loop that keeps the bits would need a serial pass of the Saha iterations to seed each point; pyrec stays single-threaded (README, Conventions: Numba).

### Open after Nov 18, 2026

- The NPY path's switch lives in `npyio` as module state set at the run's start (read only by plain Python), not passed down as an argument, which would have changed the signatures of `setups`, `setupopac`, `seteos06`, and the table readers.
- `setscv` (0.23–0.33 s, computation on the SCV tables, not parsing) is now the largest setup cost on the NPY path; it could be cached the same way, keyed by the SCV copies, XENV, and ZENV, or compiled.
- The output NPZ keeps every `putmodel2` call (30.7 MB a run, 19.7 MB of it `.last`'s models, each overwritten by the next); dropping superseded calls would bring it to about 1 MB, at the cost of a less literal replay.
- Standard error is not recorded on the NPY path; in the solar run it is empty, but a case that writes to it needs the screen written elsewhere than `stdout.txt`.
- Not on the NPY path (each under about 25 ms): the starting model (`getmodel2`), `condopacp`'s table, the namelists; not on the solar run's path: the atmosphere tables, `alfilein`, `rdzlaol`.

## Nov 17, 2026: the chains without reference counting

YREC at 7be4133, gfortran 13.3.0 (-O3), Numba 0.68.1, on an Intel i7-1165G7 (4 cores, 8 threads). Whole-run timings were taken with the 1-minute load average under 1.5; another job ran on the machine at other times. "As the reference" means: `.track`, `.full`, `.last`, `.store`, `.snu`, and `Csound.dat` byte-identical to the Fortran's run (the reference run: Nov 14, 2026, The reference run), `.short` and the screen identical once the run folder's path, the padding of the quoted strings that hold it, and gfortran's floating-point note are set aside.

### The warm run, step by step

| When | Code | Warm run | Conditions |
| --- | --- | --- | --- |
| Nov 15 | the ZAMS milestone | 39.8 s | one run |
| Nov 15 | after the cache tool and the profile (no change to the package; the final review's E-format fix in `putmodel2` the likely reason, not checked) | 28.7 s | one run, quiet machine |
| Nov 15 | after the output, the evolution's loops, inlining, and `main.step`'s and `gettau`'s kernels | 24.3 s | one run, machine busy |
| Nov 15 | after the EOS kernels without reference counting and `kspline`'s work array | 18.1–18.5 s | three runs, quiet machine |
| Nov 17 | the same code, before the day's changes | 19.7–20.7 s | three runs, load 0.6–0.8 |
| Nov 17 | the envelope's, the opacity's, and `coefft`'s kernels without reference counting | 16.7–19.1 s | three runs, load 1.4–2.0 |
| Nov 17 | no structures built; `readcoeos06`'s fill | 14.0–14.7 s | three runs, load 1.2–1.4 |
| Nov 17 | final (with `readcoeos06`'s rows) | 13.2–14.8 s | six runs; the last three at load 1.5 or under |

The warm run's peak is 0.27–0.29 GB throughout; every run's outputs were as the reference. The final code is 1.3–1.5 times the Fortran's 10 s. Nov 17's baseline ran 1–2 s slower than Nov 15's on the same code; the machine's state was not measured. Cold runs, into an empty cache: 98.8 s at the milestone, 91.0 s after the profile (59.1 s of it compiling), 109.4 s on Nov 17 (0.90 GB). The 57.7 s measured on Nov 15 after the full suite is not a cold run: The suite had filled the cache with most of the kernels.

### Where the time went before the changes

`scripts/profile_run.py`, one warm run, 23.6 s inside Python: `envint`'s two loop kernels 11.18 s (410 calls, 27.3 ms each; the Fortran about 10 ms a call through f2py), `coefft`'s kernel 6.22 s (1,121 calls, 5.55 ms; the Fortran 4.5 ms), `putmodel2` 1.88 s, Numba's cache loading 1.00 s, `readcoeos06` 0.77 s (once), `stitch`, `mix`, `setscv`, `hpoint`, `crrect`, `wrtout`, and `viscos` 1.4 s together, the rest about 1.2 s. `main.step`'s and `gettau`'s own lines (0.84 s and 0.51 s before Nov 15's kernels) were down to 0.07 s and 0.02 s.

`python scripts/numba_audit.py --package pyrec --out FILE -m pyrec_oop.control.main …` (new; the whole run on an empty cache, 2 min 15 s, 0.96 GB; 160 compiled overloads; each kernel's counts include its callees'): The envelope's loop kernels held about 1,200 `NRT_incref` and 2,500–2,700 `NRT_decref` call sites, bsstep's 800–1,000, mmid's 560–660, `_qenv_k` and `_qatm_k` 466 each, `_coefft_nb` 363, `eqstat._eqstat_k` 257: Every call between them passes the chain's context (about 100 arrays in nested tuples), each array counted on entry and released on exit. All 19 allocation sites were in the opacity kernels (a `np.empty(5)` at every call in `getopal95`, its X stencil, `op952d`, `op953d`, and `getalex06`), which also kept the chains from compiling without reference counting. No bounds checks, one division check per envelope loop kernel (`error_model='numpy'` elsewhere), no fused multiply-adds, 26 packed vector instructions in all.

### What changed

1. **The opacity kernels allocate nothing.** Their 5-element local arrays are rows of one work array passed in, `getopal95._wk`, shape (10, 5), the last item of `getopal95.kernel_args()`: rows 0–2 getopal95's A, B, and C, rows 3–4 the X stencil's, rows 5–9 `op953d`'s (or `op952d`'s); `getalex06`'s kernel, called first in getopac's, uses rows 0–6. `qenv.gop_in()`'s tuple grew from 28 to 29 items, and the callers' unpacking in `qenv.py` and `coefft.py` moved by one. `op952d`, `op953d`, and `getalex06` keep their own `_wk` for their Python wrappers. No arithmetic changed.
2. **`_nrt=False` on every kernel of the envelope and opacity chains** (`envint`, `bsstep`, `mmid`, `qenv`, `qatm`, `ratext`, `hra`, `tpgrad`, `eqstat._eqstat_k`, `getopac`, `getalex06`, `getopal95`, `op952d`, `op953d`, `interp`, `intrp2`, `condopacpint`, `condopacp`), and on `_coefft_nb`, `_eos_to_buf`, `engeb._engeb_nb`, and `reduce._reduce_nb`. Every kernel sets it, not only the top ones: A kernel compiled without reference counting compiles a callee that does not set it the same way only if that callee's signature is not yet compiled. On small kernels, a callee first called from Python kept one incref, and none when the caller without reference counting came first; which comes first depends on the order of calls in the process and on the disk cache.
3. **`coefft`'s kernel takes the named tuples** `esac06.eos_tuple()` and `eqstat2.eq2_tuple()` instead of the two structures (the same arrays and field names; its body unchanged).
4. **No structure is built in a run.** The four Python callers that still passed the EOS structures (`esac06` → `_esac06_s`, `oeqos06` → `_oeqos06_s`, `rhoofp06` → `_rhoofp06_s`, `eqstat2._eqstat2_fast` → `_eqstat2_k`, and `scripts/bench_eos.py`) pass the named tuples. A listener on Numba's compile events showed that the only compiling left in a warm run was the two structures' constructors (0.50 s and 0.40 s), which Numba does not cache; now nothing compiles in a warm run (cache loading 0.43 s). `esac06.eos_state()` and `eqstat2._eq2_state` remain defined, unused. `_eqstat2_k`, `_esac06_s`, `_oeqos06_s`, `_rhoofp06_s`, and `eqstat._eqstat_forced` are compiled with `_nrt=False` explicitly, since `_eqstat2_k` is now called from Python with the chains' types (the order effect of item 2).
5. **`readcoeos06`:** The first call's fill of `aeos06_mod.xz` with 1e35 (Fortran lines 79–93), four nested loops over 1.66 million elements, is one slice assignment (0.28 s saved; equal arrays). The 13-field table rows are parsed by `_row_fields`, with the slices computed once (`ROW_WIDTHS`), falling back to `_fields` for a blank field or a D exponent: 0.49 s to 0.34 s on the run's table (120,825 rows), every value equal to the last bit, the edge cases (empty line, blank line, D exponent) equal.

**Measured after items 1–3** (one profiled run, 17.5 s inside Python): `envint` 5.72 s, 14.0 ms a call; `coefft` 4.94 s, 4.41 ms a call. **After items 4–5** (14.0 s): `envint` 4.94 s (12.1 ms a call), `coefft` 4.14 s (3.70 ms a call, under the Fortran's 4.5 ms), `putmodel2` 1.53 s, `readcoeos06` 0.66 s, cache loading 0.43 s, imports 0.29 s, `setscv` 0.22 s, `mix` 0.18 s, `stitch` 0.16 s, `hpoint` 0.15 s, `crrect` 0.14 s, `wrtout` 0.14 s, `viscos` 0.11 s.

**The audit after the changes** (empty cache, 1 min 41 s; 158 overloads): reference counting 316 incref and 754 decref sites in all (from 11,661 and 25,428), allocations 6 (from 338). The envelope's loop kernels, bsstep's, mmid's, qenv's, `coefft`'s, getopac's, and the EOS kernels show none. Reference counting is left in the evolution's once-a-model kernels (`mix._mix_burn_nb`, with rates' 3 allocations; `hpoint._rezone_nb`; `kemcom`'s, `liburn`'s, and `eqburn`'s), about 0.5 s of the run together; not changed.

**Not done:** `inline='always'` on the chains' small callees. The audit shows 52–59 calls left in each chain's top kernel, but a derivative call takes 25–40 µs, where a call's few nanoseconds do not show.

### Tried and not kept

- **Six signatures instead of the named tuples** (the two EOS structures as top-level arguments of `_step_k`, `_bsstep_k`, `_mmid_k`, `_deriv_k`, `_qenv_k`, and `_qatm_k`, the alternative proposed on Nov 15). Not built, settled by the measurements above (an inference, not a measurement of the alternative): A structure's fields cannot be read in a kernel without reference counting, so these six kernels and every EOS kernel reading the structures would keep it; at best they would match the named tuples with reference counting, the day's baseline of 19.7–20.7 s, against 14.0–14.7 s with the chains compiled without it.
- **Parallel loops.** `coefft`'s points are not independent: Below `TCUT(1)`, `engeb` jumps to label 200 and reads the values it saved at the last point above (a suspected bug on its page); getopal95's `LSHIFT` is read before it is set (its saved local; a suspected bug); the stencil guesses of getopal95 (JT, JD), getalex06 (IT, ID), condopacp (IZ, IT, IR), and the EOS (IDTSCV, IDP, K3, L2) start from the previous point's; `ksaha`, `qdt`, and `qdp` pass from point to point in the kernel. A parallel loop would need, for each thread, the serial loop's state at its chunk's start, which is a change of YREC's results (fixing a suspected bug), not of its speed. The envelope's integration is sequential (each step from the last, and each of the 410 calls from `envint`'s saved step), and the rest is serial Python. No other work on the hot path was found independent bit for bit, so pyrec stays single-threaded and sets no thread count. Checked on small kernels, for a later parallel loop: `prange` compiles with `_nrt=False` and loads from the disk cache in a new process, with the thread count changed at run time by `numba.set_num_threads` (4, then 2, the same results); a per-thread work array indexed by `numba.np.ufunc.parallel._get_thread_id()` makes the kernel uncacheable ("uses dynamic globals"), while `numba.get_thread_id()` caches.

### The cache tool, timed

From an edit to the end of the first whole run: `interp.py` (a leaf kernel under the opacity chains) touched, then `scripts/clear_cache.py --changed` (20 modules, 116 files, in 0.67 s): 79.1 s; `readcoeos06.py` (plain Python, no kernels) edited, then `--changed` (17 modules, 132 files): 77.7 s; the whole cache cleared: 107.3 s. `--changed` follows the import graph, not the calls: A leaf such as `interp` is imported, directly or not, by most of the chains' modules, and an edit to a module without kernels clears its importers too. A sharper rule would need the call graph; not built, since every run after `--changed` was as the reference.

### The full suite

On an empty cache, every test file in full (`PYREC_QUICK` and `PYREC_PLAIN` unset), one at a time; the files' walls add to 47.8 min, against 35 min on Nov 15:

| Test file | Result | Wall | Peak |
| --- | --- | ---: | ---: |
| `test_step.py` | 5 passed | 1 min 23 s | 0.93 GB |
| `test_setup_io.py` | 10 passed | 32 s | 0.80 GB |
| `test_evolution.py` | 24 passed | 1 min 31 s | 0.66 GB |
| `test_evolution_util.py` | 19 passed | 19 s | 0.23 GB |
| `test_structure.py` | 35 passed | 1 min 42 s | 1.36 GB |
| `test_structure_util.py` | 8 passed | 10 s | 0.23 GB |
| `test_env_util.py` | 6 passed | 6 s | 0.28 GB |
| `test_envelope.py` | 24 passed | 14 min 58 s | 0.77 GB |
| `test_eos06.py` | 15 passed, 7 skipped | 2 min 41 s | 0.85 GB |
| `test_eos_util.py` | 18 passed | 4 s | 0.19 GB |
| `test_opacity.py` | 28 passed | 7 min 13 s | 0.23 GB |
| `test_opacity_util.py` | 8 passed | 3 s | 0.18 GB |
| `test_eqstat.py` | 9 passed, 9 skipped | 16 min 58 s | 0.39 GB |
| `test_output_util.py` | 14 passed | 6 s | 0.15 GB |

**223 passed, 16 skipped (the plain-Python tests, which need `PYREC_PLAIN=1`), none failed.** Since every kernel compiled there on its first call, this is also the empty-cache test of the kernels without reference counting (a callee that allocates fails to compile only then); the quick tiers of nine files on an empty cache had passed after each group of changes. The slower files are the long replays (`test_envelope.py` 15.0 min against 11.2, `test_eqstat.py` 17.0 against 10.5, `test_opacity.py` 7.2 against 5.2), which call the kernels from Python once per recorded call. Not settled: Other jobs ran on the machine during the suite, and these tests' per-call costs were not measured apart; whether the named tuples' typing from Python (1.1 µs a call against 0.4 µs for four fields as separate arguments, below) adds to them is a guess. The suite is to be rerun on a quiet machine.

## Nov 17, 2026: Numba's options checked

Checked on small kernels, Numba 0.68.1:

| Question | Result |
| --- | --- |
| Is `_nrt` an internal option? | Yes: in `numba.core.cpu.CPUTargetOptions`, not in `numba.jit`'s documentation. |
| Is `math.fma` supported? | No: TypingError. |
| Is `a*b + c` fused without `fastmath`? | Never: no FMA in the assembly of a scalar or a loop kernel; one with `fastmath={'contract'}`. |
| Is SVML in use? | No: "SVML Operational: False" (the library loads; LLVM is not patched). |
| Does `error_model='python'` leave division checks? | Yes: The "division by zero" message is in the IR under 'python', not under 'numpy'. |
| Are bounds checked by default? | No. |
| Threading layers | TBB, OpenMP, and workqueue, in that order; all three import. |
| Does a named tuple passed from Python defeat `cache=True`? | Only for one defined in the script run as `__main__`: recompiled in every new process (0.34 s, a new `.nbc` each time). One defined in an imported module, as pyrec's are, loads from the cache. |
| Does a named tuple cost more a call from Python? | Yes: 1.1 µs against 0.4 µs for the same four fields as separate arguments (100,000 calls). |

pyrec's `accel.njit` already sets `error_model='numpy'` and `boundscheck=False` for every kernel. New: `scripts/numba_audit.py` (README, Numba: Finding what to fix), checked on test kernels (one that allocates and slices shows incref 3, decref 3, alloc 1; one under `error_model='python'` shows its division check; overloads loaded from the disk cache are counted as not inspected).

## Open after Nov 17, 2026

- The full suite on a quiet machine, to settle whether the long replays' slowdown (above) is the machine's load or the code.
- Reference counting left in the evolution's once-a-model kernels (`mix`'s burning chain, `hpoint`'s rezoning, `kemcom`, `liburn`, `eqburn`), about 0.5 s of the run.
- Parallel loops wait on `engeb`'s suspected bug (its stale saved values below `TCUT(1)`) and getopal95's `LSHIFT`.
- `scripts/clear_cache.py --changed` follows imports, not calls, so it clears more than is stale.
- The rest of the warm run is mostly `putmodel2`'s text output (1.5 s) and reading the OPAL table (0.7 s), both plain Python.

## Nov 15, 2026: the speed work after the milestone

The same machine and versions as above (NumPy 2.5.4). The work ran in steps: the cache tool and a profile; the earlier files reorganized; the output, the evolution's loops, and inlining; the EOS kernels; the model iteration; then the full suite and the whole run, timed. Timings within a step were often taken while other jobs ran, so the ratios within one step are what to read; the step-by-step warm run is in the table above.

### The cache tool and the profile

**`scripts/clear_cache.py`** (new) reads the import graph from pyrec's sources (every `import` and `from` naming pyrec, at module level or inside functions, relative forms included; nothing is imported) and deletes the cache entries of the edited modules and of every module that imports them, directly or not. Numba names an entry `<file stem>.<qualname>-<line>.py313.nbi` (the index) or `….<k>.nbc` (one per compiled signature), in a `pyrec_<hash>` folder; the tool assigns each entry to the module named before its first dot. `--changed` selects every module with entries older than its own source or that of any pyrec module it imports; this also catches the case where a run has already recompiled the edited file's own kernels but left its importers' stale entries. Tested on a three-level example (`leaf` called by `mid` called by `top`, and an unrelated module): After `leaf` was edited, `top` still gave the old value (Numba's miss, reproduced); `--changed` selected the three and not the fourth, and after clearing, `top` gave the new value; the same after `leaf`'s own kernel had been recompiled first. On pyrec, `libmvec` selects 24 modules, 7 with entries (`coefft`, `crrect`, `engeb`, `hpoint`, `libmvec`, `mix`, `rates`), as the imports say.

**`scripts/profile_run.py`** (new) runs `pyrec_oop.control.main.main()` in the process, with each Fortran routine's Python function on the solar path (104 routines in 8 groups) replaced, in its own module and in every pyrec module that holds it, by a wrapper timing it with `perf_counter`; Numba's `Dispatcher.compile` is timed too, and Numba's compile events give the seconds spent compiling. Times are exclusive (a call into another group's routine counts for the callee's group), and what runs inside a kernel stays with the routine that called it. The wrapper costs 0.46 µs a call (84,004 calls, about 0.04 s); the timed run's outputs are byte-identical to the reference.

**The warm run, profiled** (28.98 s inside Python; 28.7 s untimed): envelope 10.61 s, structure 8.26 s, output 4.54 s, the evolution 2.16 s, setup 1.07 s, Numba's compiling and loading 0.94 s, main's own lines and unwrapped helpers 0.60 s, import 0.42 s, `hpoint` 0.16 s, the opacity and the EOS called from Python 0.23 s. cProfile had put the output at about 19 s, inflated by its 1.8 million small calls. **The cold run:** 91.0 s, 59.1 s of it compiling; 0.83 GB. **A run after the suite still compiles:** The suite compiles some kernels (eqstat's, qatm's, qenv's, mmid's, bsstep's, envint's loops, eqstat2's, coefft's) for other argument types than the run passes, so the run compiles its own (the final review's whole run, 76 s, was about 40 s of run, 22 s of compiling, and 14 s of waiting for other jobs).

### The earlier files reorganized

The 77 files of the EOS, the opacities, the envelope's start, and the structure (groups 1–3) were brought into the style of Conventions (Inside a file): module docstrings listing their contents, NumPy docstrings with shapes and dtypes, type hints (kernels included), named UPPERCASE constants for fixed values on the run's path (each replacing a literal of the same double), and step comments citing the Fortran's line ranges, in the kernels too. 37 per-routine utilities were made, each with a kernel compiled from the same source, and unit-tested against the Fortran lines they translate, to the last bit, plain and Numba:

- **The EOS** (`tests/test_eos_util.py`, 18 tests): `radsub06_prad`, `rhoofp06_prad`, `_xindex`, `_tindex`, `esac06_xindex`, `_rindex`, `_tindex`, `eqbound06_tsearch`, `_rsearch`, `oeqos06_derivs`, `_beta`, `mu_ions`, `eqsaha_saha_k`, `_helium_k`, `eqrelv_tcolumns`, `setscv_three_point`, `eqstat2_comp`, and `eqstat2_step`. The harness adds to `test_evolution_util.py`'s: integer results copied into REAL*8 outputs, a grid read once before the rows, and a header given as several line ranges. Check of the harness: The T6**4 of radsub06 through `pow` differs from the Fortran in 1,314 of 3,000 random inputs, by squaring in none.
- **The opacities and the envelope's start** (`tests/test_opacity_util.py`, 8 tests; 3 more in `tests/test_env_util.py`): getopac's `getopac_ramp`, `_hubbard_lampe`, and `_add_conductive`, `condopacpint_weights`, `getalex06_stencil`, `getopal95_stencil`, `op952d_extrap`, `op953d_extrap`, `tpgrad_cubic`, `tpgrad_derivs`, and `surfbc_plane` (plain only); `condopacp_in_rho`, one CINTERP3 call, is tested by the replays. The harness adds statements after the copied lines (to catch a `GOTO` out of them). A planted fault (getalex06's stencil off by one above log T = 3.5) was caught in 942 rows.
- **The structure** (`tests/test_structure_util.py`, 8 tests): `engeb_comp_sums`, `engeb_fprf`, `engeb_screen`, `engeb_r1`, `spline_piece` (one formula at five labels), `spline_linear`, `crrect_largest`, and `crrect_apply`. A planted fault (spline_piece's ends swapped) was caught.

Left as they were, and why: engeb's reaction-rate fit coefficients (about 150) stay in the Fortran's formulas, since naming them would hide the mapping to its lines; `dimensions_mod`'s lower-case `json` stays (45 files read it; `JSON = 5000` added); thresholds on branches the solar run does not take stay literals; `esac06`'s stencil sums have no utility (a unit test would feed the whole 1.7-million-value table a row). One change on a path no call reaches: `esac06`'s plain code starts IMD at 0 before the X search, as its kernel did (IMD is read only in a message after the T6 search has set it). Every test file passed in full after the changes.

### The output, the evolution's loops, and inlining

- **`accel.njit` takes options** (`@accel.njit(inline='always')`, `_nrt=False`), an option given overriding the common one of that name.
- **`putmodel2`'s shell table** (format 60) is formatted column by column (`_e0_column`: each distinct nonzero value formatted once; zeros never shared, since 0.0 and −0.0 are equal keys written differently) and written in one call (one truncate and flush instead of one per record): 7.36 to 1.77 s on a loaded machine.
- **`tests/test_output_util.py`** (new, 14 tests): The eleven 0P helpers against gfortran on 48,204 fields (4,017 values, edge cases included, under 12 `Ew.d` formats, two of them narrow; a small Fortran program compiled at test time, skipped without gfortran), `wrtout._e` and `putmodel2._e1` under 1P, and `_e0_column` against `_e0`.
- **The evolution's loops as kernels:** `mixcz` (`mixcz_find_zones`, `_zones_mean`, `_clean`), `ptime` (`ptime_max_changes`), `lirate88` (`lirate88_rates`), `liburn` (loop 50 and loop 120 without accretion as kernels calling ratext's; `liburn_mass_sums`; with accretion the zone runs plain, a path the solar run never takes; convergence failures returned and their format 911 lines written by the plain code in order, checked on 24 forced models with 530 messages equal), and `wrtout`'s moment-of-inertia sums (`_wrtout_inertia_nb`, through libmvec's vector lanes). The evolution went from 2.51 to 0.35 s and `wrtout` from 0.43 to 0.16 s. `htimer`, `massloss`, and `xtime` take 1–3 ms each and stay plain.
- **`inline='always'`** on 18 small kernels of the structure and the evolution (README, Numba). On osplin's chain (4,000 intervals, 32,000 points): 246 µs inlined against 281 µs, bit-identical; less than the 1.6–2.1 times measured with 8 points an interval.

### The EOS kernels' gap to gfortran

**The gap was Numba's reference counting, not the arithmetic.** Every call between kernels that passes an array makes Numba's runtime increment and decrement the array's count, each an atomic instruction; `esac06`'s kernel passes about 30 arrays to `t6rinteos06`, `gmass06`, and `radsub06`, is called with 30, and its LLVM IR held 43 `NRT_incref` and 199 `NRT_decref` call sites. The other suspects were not the cause: The small utilities were already inlined by LLVM, every array is C-contiguous, and bounds checks are off.

`python scripts/bench_eos.py` (new): each kernel called from a compiled loop over the recorded calls against the Fortran routines called by a Fortran driver linked to the -O3 objects, on the same inputs and module state, a checksum showing both did the same work; µs a call, warm, best of several repeats, before and after interleaved:

| Kernel (calls) | Fortran | Before | After | Before / Fortran | After / Fortran |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oeqos06`, 10 models (378) | 3.05–3.20 | 7.75–7.85 | 3.22–3.23 | 2.45–2.47 | 1.05–1.11 |
| `oeqos06` + `eqbound06`, model 150 (3,726) | 2.81–3.00 | 7.95–8.01 | 3.16–3.20 | 2.67–2.83 | 1.08–1.09 |
| `esac06`, 10 models (1,503), through its structure | 0.52–0.55 | 1.20–1.24 | 0.76–0.78 | 2.25–2.28 | 1.42–1.49 |
| `eqstat2`, compiled end to end, model 23's first 3,000 calls | 4.71–5.42 | 12.6–13.1 | 8.27–8.30 | 2.65–2.78 | 1.53–1.73 |

`esac06` keeps 1.4–1.5 times only at its entry from a caller with reference counting; called with its arrays from a loop without it, 0.58 µs against the Fortran's 0.56. What changed:

1. **32 EOS kernels compiled with `_nrt=False`** (`esac06`, `quadeos06`, `t6rinteos06`, `rhoofp06`, `gmass06`, `radsub06`, `oeqos06`, `eqbound06`, eqstat2's utilities, `eqsaha`, `eqrelv`, `eqscvg`, `mu`); those reading a structure's fields kept it until Nov 17.
2. **`eqstat.eos_args()` passes named tuples instead of the two structures** (`esac06.EosTuple`, `eqstat2.Eq2Tuple`, the same arrays and field names, so the kernels' bodies did not change). A structure inside the chain's context tuple defeats Numba's fast fingerprint of the arguments, so the dispatcher typed the whole context in Python, about 0.3 ms a call of `envint`'s loops; a trivial kernel taking `eos_args()` costs 29.2 µs a call with the structures, 7.4 µs with the named tuples.
3. **`kspline`'s work array passed in:** `_kspline_nb(x, y, y2, u)`, `u` a row of `eqscve._ew` (now 26 by 6), the plain `kspline` passing a fresh array; then `eqscve`'s two kernels without reference counting. `eqstat2`'s kernel: 5.32 µs against the Fortran's 4.91 (1.08 times), from 8.3.

**Found on the way:** `_nrt=False` on `eqscve`'s kernels first failed to compile on an empty cache ("Only accept returning of array passed into the function as argument"), since `kspline`'s kernel allocated; the quick tests had passed on a cache that held `kspline`'s earlier compiled code. Hence the rule: Such a change is tested on an empty cache.

### One compiled chain per model iteration, measured and not built

Every call of a kernel from Python was counted and timed during a warm run (`CPUDispatcher.__call__` patched): about 16 crossings a model belong to the iteration (`coefft`'s kernel 4.2, `hsolve`'s and crrect's two loop kernels 3.4 each, envint's loops 2), 17,182 in the whole run. A crossing costs 9.5 µs for `_coefft_nb`, 0.2–0.3 µs for `hsolve`'s and crrect's, and 289–304 µs for envint's two loops (their context typed in Python, item 2 above). The iteration's Python, crossings included, was about 0.5 s of a 32 s run (coefft's wrapper 0.08 s and dispatch 0.01 s, envint's driver 0.09 s and dispatch 0.16 s, crrect's own lines 0.13 s, the rest 0.03 s): `coefft`'s 9.5 ms and envint's 21–31 ms a call were the kernels' own work. A chain over crrect's iteration would have saved at most 1.5% and would have had to compile crrect's and surfbc's text output and envint's stops in a third nesting level, so it was not built. Built instead, where the Python did cost time: `main.step`'s three loops over the shells as utilities with kernels (`step_save_comp`, `step_first_guess`, `step_store_rates`; the first guess keeps the Fortran's own test, `not (not LNEWS or DELTS <= 0)`, so that a NaN takes the same branch), 0.84 s to under 0.05 s; `gettau`'s two copy loops as kernels with libmvec's exp (`_gettau_interior_nb`, `_gettau_envelope_nb`), 0.51 s to 0.02 s. `test_structure.py`, `test_step.py`, and `test_envelope.py` passed in full, and the whole run was as the reference.

### The full suite and the whole run, timed

On a quiet machine, the cache cleared first, every test file in full: **223 passed, 16 skipped (the plain-Python tests), none failed**, 35 min; `test_envelope.py` 11 min 9 s, `test_eqstat.py` 10 min 31 s, `test_opacity.py` 5 min 9 s, the other eleven files 3 s to 1 min 34 s each, peak 1.38 GB (`test_structure.py`). Then the whole run four times: 57.7 s (compiling what the tests do not reach, 0.70 GB), then 18.5, 18.1, and 18.2 s warm (0.29 GB), every output as the reference.

## Nov 15, 2026: the final review and the full suite

After the day's work, a fresh review of the changed files and the whole suite once, on a fresh Numba cache (`build/numba-cache/pyrec_*` deleted first), every test file in full (Numba path; `PYREC_PLAIN` unset), one at a time. YREC at 7be4133, gfortran 13.3.0, Numba 0.68.1.

**Fixed by the review: E formats without `1P`.** Every `{…:w.dE}` f-string in pyrec (145 in 38 files) was checked against its Fortran FORMAT and the scale factor in force there (Python's `{:w.dE}` is `1PEw.d`). Four files wrote 0P fields as 1P, all off the solar path: `putstore.py` (formats 62–64, the `LSTMOD` table), `calcad.py` (format 1504), `envint.py` (the pulsation formats 5001, 6001, 6003), and `readcoeos06.py` (a message); each now has its own `_e0p`. The existing 0P helpers were checked against gfortran itself (48,204 fields: 4,017 values, edge cases included, under 12 widths): Four of them (`stitch`, `putmodel2`, `starin`, `wrtmod`) divided by a power of ten before rounding and differed in the last digit for about 12% of values at 16 digits, on a rounding tie, and on −0.0, and three (`main`, `htimer`, `parmin`) wrote `*`s where gfortran drops a narrow field's leading 0. All eleven now give gfortran's fields exactly. Also: `getalex06`'s PARAMETERs `NUMT` and `NUMD` in upper case, and `precheck.py --globals` taught libmvec's import-time functions (0 flags in 284 modules); `record_calls.py`'s `rename()` fix checked by recording `safedivexp` (10 calls, the f2py replay equal to the recording).

| Test file | Result | Wall | Peak |
| --- | --- | --- | --- |
| `test_step.py` | 5 passed | 52 s | 0.84 GB |
| `test_setup_io.py` | 10 passed | 25 s | 0.78 GB |
| `test_evolution.py` | 24 passed | 46 s | 0.66 GB |
| `test_evolution_util.py` | 19 passed | 10 s | 0.22 GB |
| `test_structure.py` | 35 passed | 1 min 11 s | 1.36 GB |
| `test_env_util.py` | 3 passed | 18 s | 0.29 GB |
| `test_envelope.py` | 24 passed | 11 min 41 s | 0.77 GB |
| `test_eos06.py` | 15 passed, 7 skipped | 1 min 40 s | 0.85 GB |
| `test_opacity.py` | 28 passed | 5 min 38 s | 0.23 GB |
| `test_eqstat.py` | 9 passed, 9 skipped | 11 min 11 s | 0.38 GB |

All 172 tests passed (the 16 skipped need `PYREC_PLAIN=1`), in 34 minutes. The whole run once more after the fixes: the same result as below, every output file byte-identical to the reference (`.short` and the screen up to the folder's path and gfortran's note), and identical to the earlier run; 1 min 16 s and 0.61 GB, with the cache filled only by the tests.

## Nov 15, 2026: the whole solar run

The sample case ran in pyrec with Numba (`python -m pyrec_oop.control.main` through pyrec-map's `bugcheck_run.sh`, from `build/test-cwd-run/`) into an empty cache: 98.8 s and 0.82 GB the first time, then 39.8 s and 0.27 GB with the cache warm (the Fortran takes 10 s, so about 4 times; the compile step costs about 59 s once, and the cache then holds 42 MB). It runs 268 models (22 to 289) and stops at model 289, when the central X, 0.7134, falls below 0.7146, at 0.178 Gyr, as the Fortran does.

Every output file was compared with the reference run (Nov 14, 2026, The reference run). `.track`, `.full`, `.last`, `.store` (both stored models, with the envelope and the atmosphere), `.snu`, and `Csound.dat` are byte-identical. `.short` differs only in the run folder's path, in the echoed namelist (and the padding of the quoted strings that hold it). The screen differs only in the path and in gfortran's runtime note at STOP, `Note: The following floating-point exceptions are signalling: IEEE_UNDERFLOW_FLAG IEEE_DENORMAL`, which comes from the compiler's runtime, not from YREC, and which pyrec does not print. No value differs at any model.

The first run found two screen lines formatted differently: Fortran's `E` descriptor without `1P` (`0.7134E+00`) had been written as Python's `{:12.4E}` (`7.1340E-01`), in htimer's format 100 and main's formats 101–106; both files now have their own helpers. `.store`, which includes the atmosphere, is byte-identical, so `ATMOR(1)` agrees once the run carries its own history of envint's saved `TAUP`, `OP`, and `DP`: The step test's known difference comes from starting from a dump.

**Where the time goes** (cProfile on the warm run, 50.7 s with the profiler; it inflates the many small Python calls, so the output's share is overstated): output formatting and writing about 19 s (`putmodel2`'s per-value E formatting, 1.8 million calls, 5.2 s of it in `round()`; `iounits_mod.write`'s `truncate()` and `flush()` after each of its 165,000 records, 4.5 s), the envelope 11.8 s (projected 6–10 s), the structure with the EOS about 9 s (far under the 18 s + 19 s projected), the evolution about 3.4 s (projected 0.22 s: `liburn`, `lirate88`, and `mixcz` run their loops in plain Python), setup about 5 s, hpoint 0.29 s, and htimer and ptime 0.35 s. Cheap speedups, if wanted (an estimate from the profile, not measured): one `truncate()` per file instead of per write, and `putmodel2`'s E fields without `round()`, together perhaps 5–8 s.

## Nov 15, 2026: the step test

`main.py`'s model loop is now `step(state)` (README, Structure). The old and new `main.py` give byte-identical files and screen on a 5-model run (2 relaxing models and 3 evolving ones, in folders of equal name length).

`record_calls.py build --main-state --models 30,150,285` dumps main.f's 204 locals and the 855 variables of the 85 modules main.f and its callees use, before and after the model loop's pass (three dumps of about 41 MB; the recorded run's track is byte-identical to the reference). `tests/test_step.py` sets pyrec's state from the dump, runs `main.step()` once in the harness's sandbox, and compares all 957 values with the Fortran's after the step (`RTOL = 0`), and the step's screen lines with the recorded run's. All are equal to the last bit at the three models, except `ATMOR(1)` (envint's first step of the atmosphere's optical depth), which comes from envint's saved `TAUP`, `OP`, and `DP` (suspected bug 3 on envint's page), which no dump holds; it feeds only the stitched profile output and is compared apart (`KNOWN`). A control with the last bit of the time step changed fails, as it should. The three models run in one process, so pyrec's saved locals carry from one tested model into the next (a fresh process per model would cost about 3 s each).

`scripts/precheck.py --globals` (new) reads the syntax trees and flags each kernel's reads of run-time module-level names. On Nov 15 it flagged three: `getalex06`'s `numt` and `numd` (PARAMETERs named in lower case, now `NUMT` and `NUMD`) and `rates`' `libmvec.exp_nb` (a function bound at import, a false positive, now known to the check). It now flags none in 284 modules and 101 kernels.

## Nov 15, 2026: hpoint's loops in Numba

`hpoint`'s plain code from the flags to the variables on the new points (Fortran lines 190–692) moved into `_rezone_plain`, with a kernel beside it, `_rezone_nb`, doing the same operations (the flags and their sort, CHI, the new points, the X and Z insertions, the deletion of close points, the convection edges and LC, the 32 interpolations through `splinc`'s, `splintd2`'s, and `osplin`'s kernels), and two small kernels (`_transfer_nb`, `_masses_nb`). The kernel hands back to the plain code by its status where the run would stop; the texts are written by the Python wrapper, in the same order. Left plain: the outer points dropped or added, the rotation path, the debug table, the start-of-step physics, and `surfopac`. `test_structure.py -k hpoint` passes on the 9 recorded calls (f2py, plain, and Numba each 0 differences in 529–536 outputs; Numba equal to plain bit for bit). Per call: 7,735 µs before, 1,025 µs after, against f2py's 586 µs (1.75 times); over the run, 2.07 s to 0.27 s (the Fortran 0.16 s).

## Nov 15, 2026: the envelope compiled end to end

One call of `envint` now runs each of its two integration loops (the atmosphere's and the envelope's) as one kernel call from Python: the loop, bsstep's step, mmid, qatm's or qenv's derivative, eqstat's dispatch (`eqstat._eqstat_k`), eqstat2's chain, getopac's and tpgrad's kernels, with `ratext` and `hra` (`envint.py`: `_atm_loop_k`, `_env_loop_k`; `bsstep.Chain`, the Python driver). Where a step writes output (`LPRT` with `LSTATM` or `LSTENV` and not `LSTCH`, or pulsation output), the loops run step by step through `Chain.step`. A derivative call the kernels do not cover stops the loop at a stage (getopac's fast path not taken; the EOS has a message or a status; getopac's kernel stopped in condopacp; tpgrad sent the call back); the driver writes the module state back, `_qenv_plain` or `_qatm_plain` finishes that call from its stage, and the loop resumes inside or after bsstep's step.

**Found on the way:** In a fresh process the envelope never reads condopacp's table (every envelope point lies below log rho = −6), so the kernels sent every derivative call to the plain code in the tests; the test now reads the table first (`prime_condopacp`), and `test_chain_stops` keeps the unprimed case.

**Tests:** `tests/test_envelope.py` (every recorded call of `envint` 28, `qenv` 576 and 1,738 of model 151, `qatm` 624 and 783, `ratext` 12,158, `hra` 1, and their callers `gettau`, `surfbc`, and `starin`, through the chain) and `test_chain_stops` (envint's first two calls with the n-th derivative call of each chain forced to stop at each stage, and step by step: 15 cases, equal to the last bit); `tests/test_env_util.py` (new: `qenv._opac_ok` against `getopac.fast_path` on 601 log T × 4 Z, `eqstat._eqstat_k` against `eqstat.eqstat` on 40 recorded calls, `hra._hra_nb` against the Fortran on 81 optical depths). Full run on a fresh cache: 27 passed, 13 min, 1.17 GB.

**Speed:** `envint` per call, f2py 9.0–15.3 ms, Numba 31.9–41.8 ms: 2.1–3.6 times, about 3 at the median (before, 9.9 times; a version with one kernel call a step stayed at 8–10 times, its time going to Numba's dispatch of about 30 arrays at each of about 130 steps a call).

**Calls between kernels are not inlined** (measured on osplin's chain, 31,992 evaluations): split as pyrec has them, 145–147 µs; merged by hand, 69–94 µs; split with `inline='always'` on the small functions, 77–78 µs; all bit-identical. In the LLVM IR every kernel-to-kernel call site stays a call. For the envelope this costs little (a derivative call is 25–40 µs); it matters for chains of tiny functions called millions of times (osplin's: 6.1 million calls each of `cases`, `choose`, and `spline`).

**Locating a planted mismatch by bisection:** three last-bit faults planted one at a time in a scratch copy (in `ratext`, `qenv`, and `tpgrad`) were each located from envint's failing test in 1.1–1.7 minutes and 3–4 probes, most of it the first probe's compile. A fault in `ratext` showed in few of its calls, so the quick tier passed where the full replay failed: A probe should run the full replay of the routine it suspects before clearing it.

**Numba's cache misses a callee's change:** A fault planted in `ratext.py` made `ratext`'s own test fail while envint's passed, on the cached kernels that had compiled the old `_ratext_nb` in (README, Numba).

## Nov 15, 2026: setup and output (group 5)

The group: `remap`, `expand_value`, `parmin`, `setups`, `setversion`, `putstore`, `putmodel2`, `wrtlst`, `wrtout`, `wrthead`, and 22 data modules (`main` is tested by the step test). Recorded in `build/record/g5/` from the generated commands, unchanged (236 dumps, 364 MB; the track byte-identical). The first run, before any fix: 4 of 10 routines matched. Fixed, all in formatted output: `parmin`'s namelist echo, written as gfortran writes a namelist (420 lines of `.short` differed; the rules from two probe programs compiled with gfortran 13.3.0); `parmin`'s `Ew.d` without `1P` (formats 370, 591, 595, 596, 598, 604, 605); `print *, ' '` (two blanks); `version.GIT_HASH`, now `'7be4133'`, as the Makefile passes it; `putstore`'s formats 29 and 30, whose last `1X` writes nothing; `wrtlst`'s three lines, which went to the screen instead of units IOWR and ISHORT, and its `REWIND`; `wrthead`'s `NMODLS` and `LFIRST`, read from the wrong module. `tests/test_setup_io.py` (from the generated skeleton, 430 of 433 lines kept): every routine equal to the Fortran on every call, outputs and every file and screen line (`putstore` and `wrtout` against the f2py replay where envint's saved step differs from the recording); 10 passed, 21.7 s, 0.79 GB. Also checked: the 298 DATA-initialized variables of the 22 modules, each module's f2py extension freshly imported against pyrec's module: 0 differ. Group 3's `coefft`, `crrect`, and `physic` extensions were rebuilt with `f2py_open_old`.

## Nov 15, 2026: the evolution (group 4)

The group: `rates`, `deutrate`, `simeqc`, `kemcom`, `eqburn`, `dburn`, `mix`, `mixcz`, `xtime`, `liburn` with `safedivexp`, `lirate88`, `ptime`, `htimer`, `massloss`, and 6 data modules. Recorded in `build/record/g4/` from the generated commands (726 dumps, 1.2 GB; the track byte-identical), without `safedivexp`, which `record_calls.py`'s `rename()` could not then instrument (fixed since). The first run: 13 of 14 routines matched; `mix`'s format 110 differed (with fewer than 12 zones gfortran writes the next group's `(` before it stops, as `oversh`'s zone lines in group 3). Fixed: that line (`mix_zone_line`); `liburn.safedivexp`'s division by an underflowed `EXP`, which raised `ZeroDivisionError` where the Fortran gives Inf or NaN (found by a unit test, on a path no recorded call reaches); and `ZNUC**1.58` in `rates` and `engeb`, now as gfortran computes it (I = 1 folded to 0, I = 2–13 through libmvec's pow; the same bits as before).

**Kernels:** `rates`, `deutrate`, `simeqc`, `kemcom` (calling `simeqc`'s), `eqburn`, `dburn`, and mix's two chains (`_mix_burn_nb`: rates and deutrate at every shell, kemcom, eqburn; `_mix_dburn_nb`), with `mix_zones_mean` and `mix_clean` compiled too. A stop (a zero pivot, KEMMAX reached) returns a status, and the plain code reruns the call, writes the message, and stops; tested by forcing it. `pyrec_oop/utilities/libmvec.py` gained Numba-callable `exp_nb`, `log_nb`, `log10_nb`, `pow_nb`, and `vector_loop_nb` (the same bits as the ctypes functions on 200,000 random arguments of exp and 50,000 of pow), since a kernel that calls a ctypes function cannot be cached. `mix` runs at 0.83 ms a call against f2py's 0.33 ms (2.5 times; 6.5 ms before its loops were compiled); the routines inside its chain run faster than their f2py calls, whose argument overhead dominates.

**Unit tests:** 18 utilities split out of the routines (`rates_screen`, `kemcom_jacobian`, and the like), each tested by `tests/test_evolution_util.py` against the Fortran lines it translates (README, Testing), on 2,000 random rows plus each branch's edges; also kemcom's Jacobian against central differences of its residuals, `mix_zone_line` against gfortran's printed line, and `safedivexp` against liburn's f2py extension. They took about half of the group's 34 minutes and caught one mismatch, `safedivexp`'s, which the replays cannot reach.

`tests/test_evolution.py` (24 tests: 14 routines, 7 controls, 3 stops) and `tests/test_evolution_util.py` (19 tests): 43 passed, 48 s, 0.65 GB.

## Nov 15, 2026: groups 4 and 5 fixed before their tests

Before the replays, `precheck.py --fix` rewrote 49 sites in 10 files (45 integer powers and 4 libmvec loops: `rates`' loop 40, `mix`'s DO 130, and `wrtout`'s two moment-of-inertia sums), and three items were done by hand: `rates`' loop over the 13 nuclei (as `engeb`'s), three long lines reflowed, and `tauintnew`'s `TAUCZ.GT.1.0E20`, a single-precision constant. `main.py`'s `NK` after its kind-card loop is now the Fortran's (`NUMRUN + 1` on completion), for fidelity: No result changes. A fresh reader then checked the 31 changed hunks against gfortran -O3's own output (`-fopt-info-vec`, `nm`, `objdump -dlr`): every one reproduces gfortran's arithmetic, `wrtout`'s sums are in-order reductions and its loop from `JENV` is not peeled, and one comment (the pairing in `rates`' `ZNUC**1.58` loop) was wrong, with the same bits either way (fixed with group 4).

## Nov 15, 2026: the tools for groups 4 and 5

- **`scripts/precheck.py`** (new): before a file's first replay, lists the constructs where translations have differed from gfortran's results (README, Values): integer powers, vectorized libm loops (the file compiled with the Makefile's flags plus `-g`, each `_ZGV` call placed on its line), `.EQV.`/`.NEQV.` precedence, single-precision literals, saved state, formatted and namelist reads, and DO indices read after their loops. On groups 1–3 and the EOS it flags every fix those groups made by hand, except state carried through a callee and `eqstat2`'s saved values set in a branch; it found `tauintnew`'s single-precision constant, which the tests had not. `--report`/`--json` gives each routine's module variables (own and through callees), state kept between calls (a flow analysis, a superset), I/O, Numba verdict, and a kernel's interface; it agreed with the hand-found interfaces of `tpgrad`'s, `engeb`'s, and `coefft`'s kernels. `--fix` writes the mechanical rewrites (gcc's chain for integer powers, checked against gfortran on 20,000 values for n = 2 to 31 and seven negative n; single-precision literals; libmvec loops), where the block comments cite the Fortran lines; on groups 1–3, already fixed by hand, it found nothing to rewrite. `--globals` (above).
- **`scripts/gen_tests.py`** (new): a group's recording commands (tables by shape, sampling from the calls in the run, children for state read before it is set, units, data modules) and a test file's skeleton built on `record_calls.replay_sequence()`. Kept in groups 4 and 5: 20 of 21 recording targets and 3 of 3 commands; 97% and 99% of the skeletons' lines.
- **`scripts/gen_kernel.py`** (new): a kernel's interface stub (the wrapper's gathering of module state, `ssv` for saved scalars, the write-back, and `_<name>_nb` with the plain body copied and `# TODO(numba)` where Numba cannot compile it). It missed nothing of the three hand-written kernels; the generated `rates` stub compiled and matched 251 recorded calls. In group 4 the kernels were restructured around the new utilities, so 43–79% of the stubs' lines were kept.

## Nov 15, 2026: the structure (group 3)

The group: 21 routine files (`coefft`, `crrect`, `engeb`, `reduce`, `hsolve`, `hsubp`, `oversh`, `convec`, `physic`, `viscos`, `ovrot`, `hpoint`, `osplin`, `meval`, `slopes`, `search`, `cases`, `choose`, `spline`, `splintd2`, `splinc`) and 14 data modules, recorded on Nov 14 in `build/record/g3/` (1,506 dumps, 448 MB; the commands in `tests/test_structure.py`'s docstring). Fixed: `engeb`'s integer powers and its comparisons with single-precision constants (it differed in the last bit, up to 3.4e-15 relative, before); `engeb`'s `ZNUC(I)**1.58D0` through libmvec's pow; `oversh`'s zone lines, which end in `[` when fewer than four zones remain; libmvec in `hpoint`'s two `EXP` loops on the rotation path (untested); and the integer powers of `viscos`, `coefft`, `physic`, `spline`, and `splintd2`, now tested.

**Kernels:** `_reduce_nb`; `_engeb_nb` (its 18 saved scalars in one array); `_coefft_nb`, the whole loop over the points in one kernel calling eqstat2's, getopac's, tpgrad's, engeb's, and reduce's kernels, stopping at a point it does not cover and resuming after the plain code finishes it (README, Numba; the stops tested by forcing them at every stage, `test_coefft_resume`, 12 tests); `osplin`'s chain (`slopes`, `meval`, `search`, `cases`, `choose`, `spline`); `hsolve`, `splinc`, `splintd2`, and `crrect`'s two loops.

`tests/test_structure.py` (new): every recorded call replayed through the f2py-isolated Fortran and pyrec, each routine's calls as one sequence; every routine equal to the Fortran on every call (`coefft` and `crrect` against the f2py replay where state kept between calls makes the recording differ: `ksaha`, and envint's saved step), every text equal; 35 passed, 1 min 33 s, 1.34 GB. Speed per call, against f2py: `coefft`'s kernel 2.9 times; `crrect` 4.4 times (before the envelope's chain); `osplin`'s chain 0.8 times; `splintd2` 1.3; `hsolve` 1.2. `meval` is tested inside `osplin` (its f2py build has been fixed since).

## Nov 15, 2026: the cleanups, the harness, and the test tiers

- `zsulaol.py` now uses `pyrec_oop/utilities/libmvec.py`; `eqscve.py` uses `pyrec_oop.utilities.kspline`'s and `pyrec_oop.utilities.ksplint`'s kernels instead of its own copies (the same signatures and operations; checked).
- `scripts/build_f2py.sh`: `meval` builds (its local variable named `END` is renamed in the copies f2py parses); routines with `EXTERNAL` arguments build, with `F2PY_CALLBACKS="deriv=qenv"` where f2py cannot infer the callback; every extension has `f2py_open_old(unit, name)` for input units.
- `scripts/record_calls.py`: `replay_sequence()`, `InitialState`, and `compare_sequences()` (the f2py side in a forked child per sequence, so each starts from the Fortran's DATA values; each call keeping only what it changed, 0.26 GB for 60 calls of `qenv` instead of 3.0 GB); `build --callbacks`; input units never opened for writing, and opened to their files where the run had them open; `run --no-compress`; f2py's optional arguments passed by keyword; `replay(..., returns=[...])`. Later the same day: `build --main-state` (the step test) and `rename()` of a routine's closing `END SUBROUTINE <name>` (checked on Nov 15 by recording `safedivexp`: 10 calls at models 200, 270, and 289, the f2py replay equal to the recording).
- `tests/conftest.py` (new): the quick tier (`PYREC_QUICK=1`) and the optional plain side (`PYREC_PLAIN=1`), in every test file (README, Testing). Measured: `test_eos06.py` full 1 min 41 s (Numba only) against 3 min 12 s with the plain side, quick 10 s; `test_eqstat.py` full with the plain side 24 min 19 s, quick 8 s; `test_opacity.py` full 5 min 31 s, quick 19 s; `test_envelope.py` full 12 min 29 s, quick 1 min 8 s.

## Open after Nov 15, 2026

- **Paths the recording does not reach**, tested only by forcing or not at all: the kernels' real stops (coefft's stages but one, the envelope chain's stages 2–4, hpoint's statuses, kemcom's and simeqc's); the envelope's step-by-step path; `qatm`'s `KTTAU` 1 and 2; `engeb`'s neutrino losses; `coefft` and `hpoint` with rotation (and the libmvec loops there), pulsation output, spots, or numerical EOS derivatives; `mix` at ITLVL > 1, semiconvection, settling, deep mixing, and accretion in `dburn`; `parmin`'s error and mixture messages, `wrthead`'s other track versions, and `wrtout`'s other output switches; `rscale`'s core-mass rescaling.
- **Speed:** the warm run at about 4 times the Fortran. Left plain: `mixcz`, `liburn`, and `lirate88` (about 3 s of the run by the profile), and the output's formatting and writing (the largest part); `inline='always'` on the small kernels of osplin's and mix's chains; the cache tool (deleting the cache entries of every file that imports an edited one).
- **Harness:** `replay_sequence`'s f2py child, when it dies without writing its results, leaves the parent with `FileNotFoundError`; `compare`'s module DATA check is valid only in a process that has replayed nothing; `precheck.py`'s state analyses are supersets (no correlation between branches), and its `dims` for an array declared with an initializer include the initializer; `precheck.py` lists `bsstep` and `mmid` as not compilable (their kernels take the derivative as a flag).
- **Tests:** the step test runs its three models in one process; `ATMOR(1)` is compared apart in it, and confirmed by the whole run only to the precision `.store` prints, at two models.
- gfortran's runtime note on floating-point exceptions is not reproduced (Kaili Cao's call whether pyrec should ever print one).

## Nov 14, 2026: the EOS block

The OPAL 2006 equation of state on the solar case's path, tested against the Fortran on recordings at ten points of the run, fixed in plain Python, then given Numba kernels, and timed. The block: the data modules `aeos06_mod`, `eeeos06_mod`, and `eos06misc_mod`, the routines `esac06` (with `seteos06`), `quadeos06`, `t6rinteos06`, `rhoofp06`, `gmass06`, `radsub06`, and `readcoeos06`, and the two callers in the chain, `oeqos06` and `eqbound06` (both called by `eqstat2`, once per call of the EOS). YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4, Numba 0.68.1. `eqstat2` itself, which also calls the Saha, SCV, and relativistic equations of state, is left for that block.

### The recordings

`scripts/record_calls.py` was extended: A target can carry its own number of calls and a stride (`esac06@200,149`: every 149th call of the model, up to 200, so that the calls recorded spread over the whole model), large variables dumped only in the first recorded call of each model (`~xz,t6list,esk,esk2,epl`: the tables and workspaces, 13 MB per call otherwise), and modules the routine does not use itself (`oeqos06+aeos06_mod+...`: the state of its callees); a routine is found in its file (`seteos06` in `esac06.f`); `--set NAME` keeps a second recording beside the first. Two more of f2py's limits needed workarounds, in the script: The shim for an alternate return can run past column 72, where f2py compiles it as fixed form (`FFLAGS=-ffixed-line-length-none`), and a declaration f2py writes as `real*8 dimension(7)` needs a comma before it compiles.

Models 0 (the setup), 23, 30, 60, 100, 150, 200, 240, 270, and 289: 7,255 dumps (450 MB, compressed), among them the call of `seteos06` that reads the tables, 1,503 calls of `esac06`, 295 of `t6rinteos06` (with the 3,540 calls of `quadeos06` inside them, in order), 377 of `gmass06`, and 378 each of `radsub06`, `rhoofp06`, `oeqos06`, and `eqbound06`, with snapshots of the three data modules at each model. A second recording (`--set step150`) holds every call of `oeqos06` and `eqbound06` in model 150 (3,726 each). The instrumented run's track is identical to the reference, byte for byte.

### The fixes

Each recorded call is replayed through pyrec with its module variables set from the dump, and every output compared with the Fortran's: the value, the alternate return, the scalar arguments set, the arrays changed, and every module variable recorded, an output not recorded as changed being expected to keep its input value (the prototype compared only the outputs that changed, and so missed the second fix below). Three differences were found, each fixed to match the Fortran; with them, `esac06`, `rhoofp06`, and `oeqos06`, which call the routines fixed, agree too:

1. **`readcoeos06` could not read the tables.** Its fixed-format reader parsed the skipped fields (`3x`, `11x`, `17x`) as numbers, and failed on the first header (`Z=`). The fix: Skipped fields are skipped.
2. **The DO index left in a module variable.** `esac06` and `readcoeos06` loop over `midx`, a variable of `aeos06_mod`, and the Fortran leaves it one past the last value; pyrec left the last value. The fix: The module's `midx` is set as the Fortran leaves it.
3. **`t6**4`, one bit off.** In `radsub06` and `rhoofp06`, gfortran computes the integer power by squaring, `(t6*t6)*(t6*t6)`, where Python's `**` calls `pow`; the radiation pressure, and so `eos`, differed by one unit in the last place (at most a relative 4 × 10⁻¹⁶). The fix: a helper, `_pow4`, squares as gfortran does.

### The tests

`tests/test_eos06.py` replays every recorded call, in plain Python and with the Numba kernels, and, with `--f2py`, through each file isolated by f2py; under pytest, 33 tests, skipped when the recordings are absent: each routine plain and with Numba against the Fortran (`oeqos06` and `eqbound06` also on every call of model 150), the two Python runs against each other and each against the Fortran, two controls that a NaN is caught, and two chains whose last `esac06` call fails (below). All recorded calls are used, none subsampled. A NaN on one side only counts as a mismatch (infinite), and NaNs agree only at the same places (`record_calls.py`'s `diff`; before this, a NaN passed unseen). The workspaces `esk`, `esk2`, and `epl` are recorded, and so compared, only on the first recorded call of each model: 10 of the 1,503 calls of `esac06`, 10 of the 378 of `rhoofp06` and of `oeqos06`, and on every call of `t6rinteos06`, which reads `esk`.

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

So the block agrees with the Fortran to the last bit, and the kernels with the plain code, on every recorded call.

**A chain whose last call fails.** In `rhoofp06` and `oeqos06`, several `esac06` calls run in one kernel; if the last takes the alternate return, the Fortran keeps what the earlier ones set (at label 65, the last call's indices but an earlier call's `esact`; at label 62, all of an earlier call's). The first version of the kernels' write-back lost these (it looked only at the last call's status); it now keeps a flag for each group of module scalars, set by any call of the chain. The test empties the tables at the density of `rhoofp06`'s second call, so that the first call succeeds and the second ends at label 65, sets the module scalars to a sentinel, and compares plain Python, Numba, and the Fortran (f2py): All agree; with the first version's write-back, Numba's `esact` stayed at the sentinel. The label-62 case follows the same flags but is not tested (the recorded calls never leave the table). As a control, the tables were multiplied by 1 + 10⁻¹² after each call's state was set: Both runs then reported differences (up to 2 × 10⁻¹⁰ relative in `esac06`, the factor compounding over the calls).

**Coverage.** The lines of pyrec's routines that the plain replays do not run (traced with `sys.settrace`) were checked against the full run's coverage (gcov, with `-b` for the branches of one-line IFs): Each is a branch the Fortran never takes in the whole run (the alternate returns and stops, the stencil moved back in the table's empty region, `esac06`'s single-table case for X below 10⁻⁶, `rhoofp06`'s failures and the clamps of its first guesses, and all of `eqbound06`'s ramps at the table's edges). So the recordings reach every branch the solar run reaches; the branches it never reaches are untested.

### The kernels

The convention (pyrec's README, Conventions: Numba). A kernel cannot write to a module-level array: Numba does not compile it (a TypingError, checked with Numba 0.68.1; the section below says the write is lost, which is corrected here). `pyrec_oop/accel.py` holds the switch (`USE_NUMBA`, true when Numba imports unless `PYREC_NO_NUMBA` is set) and the compiler's options (no fastmath, cached on disk). Each routine keeps its plain body and its signature, and calls its kernel, `_<routine>_nb`, when the switch is on, passing the module arrays (`esac06.eos_arrays()`, 30 of them) and writing back the module scalars the kernel sets (`esac06.finish`: `mf`, `midx`, `l1`–`l4`, `k1`–`k4`, `ip`, `iq`, `esact`, and the SAVE'd `moles`); the kernels leave their messages in a small log (16 rows, with a true count of any beyond them), which the routine writes as the plain code does, and return a status for the alternate returns and stops. Kernels: `quadeos06` (with its cache passed in), `t6rinteos06`, `esac06`, `gmass06`, `radsub06`, `rhoofp06` (calling `esac06`'s kernel), `oeqos06` (one kernel for `rhoofp06`, `esac06`, and the derivatives; `mu`, outside the block, stays in Python), and `eqbound06`. Compiling all of them from an empty cache takes 4.3 s; loading them from the cache, 0.3 s.

### The timings

Per call, on the recorded inputs (`python tests/test_eos06.py --bench`; the Fortran is a driver linked to the `-O3` objects, `build/bench/`; two runs, which varied by up to 20%):

| Inputs | Fortran (`-O3`) | Plain Python | Numba | Numba / Fortran |
| --- | --- | --- | --- | --- |
| `esac06`, 1,503 calls | 0.52–0.61 µs | 160–180 µs | 4.0–4.1 µs | 6.7–7.7 |
| `oeqos06`, 378 calls | 2.9–3.0 µs | 880 µs | 11.7–12.0 µs | 3.9–4.1 |
| `oeqos06` and `eqbound06`, every call of model 150 | 2.8–2.9 µs | 870–900 µs | 12.7–14.1 µs | 4.5–5.1 |

The whole EOS goes through `oeqos06` (1.49 × 10⁶ calls in the run, each followed by `eqbound06`; `esac06`'s 8.1 × 10⁶ calls are made inside it). Projected for the whole solar run: the Fortran's EOS 4.2 s (gprof gave 4.2 s too: 76% of the 5.5 s it sampled), Numba's about 19 s, plain Python's about 22 minutes. Where Numba's time goes, in one call of `oeqos06` (12 µs): the kernel's own work, timed in a compiled loop, 7.4 µs (`esac06`'s kernel alone 1.2 µs, against the Fortran's 0.52–0.61); Numba's dispatch of 44 arguments, about 2.3 µs; the Python around it (the module arrays gathered, the scalars written back, `mu`), about 2 µs.

**The decision.** Numba brings the EOS chain within 4–5 times the Fortran (3.9–4.1 for `oeqos06`, 4.5–5.1 with `eqbound06`), the upper half of the 2–5 range. Two causes, in about equal parts: The compiled kernels themselves are 2–2.5 times slower than gfortran's `-O3` (not yet explained: Candidates are the checks for negative indices Numba adds to every index, and aliasing, since Numba cannot assume, as Fortran does, that the module arrays do not overlap; neither was tested), and each call from Python costs about 4.5 µs, more than the Fortran's whole call. What would bring it to about 2–3 times: a kernel for the caller (`eqstat2`'s OPAL part, with `mu` and `eqbound06`), so that one call from Python covers the chain; the module arrays held in one object passed to the kernels (a Numba structref), so that the dispatch unboxes one argument instead of 44; and then, if the kernels' own work is still twice the Fortran's, a look at the code LLVM generates for `esac06`'s stencil loops. Modern Fortran for the hottest part is not needed for the 2–5 range.

## Nov 14, 2026: the solar case, the path, and the harness

The first step toward reproducing YREC's sample case `sample_cases/lowerMS/SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS` (1 M☉, from the deuterium birthline to the ZAMS, `END_XCEN(2) = 0.714600`) in Python with Numba: the reference run, the files the run reaches, whether each file can be isolated with f2py, and a harness that tests a translation on arrays recorded from the run. YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4 (its f2py), Numba 0.68.1. No pyrec file was changed.

### The reference run

YREC built with its Makefile (`-O3`), out of tree, and run with pyrec-map's `scripts/bugcheck_run.sh`: 10 s wall time, 268 models (models 22 to 289: 2 relaxing the rescaled start model, then 266 evolving), stopping at model 289 (age 0.178 Gyr), when the central hydrogen fraction, 0.7134, fell below 0.7146. The final model (`.last`), the track, and the other outputs are kept as the reference run.

The same case built with `-O0` (for coverage) gives a track that is close but not identical: The largest relative differences over the run are 6e-4 in log R, 8e-5 in log L, and 3e-7 in the central hydrogen fraction. The optimization level alone moves the track by this much, so the whole Python run can be compared with the Fortran only within such a tolerance; single routines can be compared bit for bit (below). The gprof build and the instrumented build of the harness give tracks identical to the reference, byte for byte.

### The path

From gcov on the `-O0 --coverage` build (a table of the run, one row per routine, with its calls, its lines run, its file's, and gprof's self time; a working file of the run, not in the repository):

- **100 routine files** (105 routines, and the main program) and **68 module files**, 168 of YREC's 282 source files; 114 files are not reached. All 68 module files hold data only: None has a line of code that runs.
- 6,381 of the 9,021 lines of code in the 100 files run (71%). The 100 files hold 24,695 lines (53 under 150 lines, 31 from 150 to 400, 16 longer, the longest `parmin.f`, `engeb.f`, `main.f`, and `starin.f`); their pyrec files exist for every one, 18,358 lines in all.
- **Where the time goes** (gprof, 5.5 s sampled of the 10): The OPAL 2006 equation of state takes 76% (`esac06` 32%; `quadeos06` 31%, in 5.6 × 10⁸ calls; `t6rinteos06` 9%; `gmass06`, `rhoofp06`, `oeqos06`, and `eqstat2` the rest), the conductive opacities 5%, the Saha and SCV equations of state 5%, `kspline` and `ksplint` 3%, `engeb` 2%, and `coefft` 1%. 19 routines take at least 0.5% each; 39 are called more than 100,000 times; 25 are called at most twice (setup, reading tables, writing).

### Isolating a file with f2py

`scripts/build_f2py.sh FILE` builds one source file as a Python extension, `<file>_f2py`, linked against the rest of YREC (objects built with `-O3 -fPIC`, in a static library), and exposes the file's routines and the variables of every module it uses, which can be set and read from Python. It was run on three files: `eos06misc_mod.f` (a module holding the EOS interpolation's state), `esac06.f` (the EOS interpolation, numerics-heavy), and `quadeos06.f` (a 42-line leaf, the most-called function). All three build in a few seconds, are called from Python, and give the recorded results bit for bit (below). What f2py chokes on, and the workaround in the script:

1. **Modules in `.f` files are dropped.** f2py reads a `.f` file as strict Fortran 77: A `MODULE` is not recognized, and lines are cut at column 72 (YREC's run to 132). The workaround: The copies f2py reads have as first line `!    -*- fix -*-` (Fortran 90 in fixed form); gfortran still compiles the clone's files.
2. **Alternate returns** (`SUBROUTINE ESAC06(..., *)`) become a broken argument (`e__er`). The workaround: A generated shim, `esac06_alt`, which calls the routine with labels and returns `alt` (0, or which alternate return was taken), as pyrec's `alt1` does. On the path, only `esac06` has one.
3. **Arguments the routine sets are lost.** f2py's default for an argument is `intent(in)`. The workaround: Every scalar argument is made `intent(in,out)` (returned in argument order, after a function's value), and every array argument `intent(inout)` (changed in place; f2py refuses an array of the wrong type or order rather than copying it silently).
4. **SAVE'd locals cannot be reached.** 98 of the 100 routine files on the path have a blanket `SAVE`, so any local can carry state from one call to the next, out of reach of both f2py and a recording. `quadeos06` shows it: Its cache of abscissa factors is filled only when `ic = 0`, and a call with `ic = 1` and new abscissae returns the value for the cached ones (6.25 instead of the new quadratic's value). The workaround: Such routines are recorded and replayed in order, from a call that fills the state (below).
5. **Names Python reserves.** The module variable `INDEX` appears as `index_bn` in f2py's signature but as `index` in the extension; the scripts map the two.
6. **State is per extension.** Each extension links its own copy of every module it uses, so two extensions do not share state; a test sets everything a routine reads in the extension it calls.
7. **File I/O.** A routine writing to a unit that is not open in the Python process (`ISHORT`) writes to standard error or a `fort.N` file, which does no harm. Routines that read tables (`readcoeos06`) are not needed for a test: The tables come from the recording, set as module variables. Character arguments (16 files on the path declare `CHARACTER` variables, mostly locals) and assumed-size arrays (`dimension(*)`; the recording skips them with a warning) were not met in the three files and are untested.

### Recording a routine's inputs and outputs

`scripts/record_calls.py` builds an instrumented copy of YREC (`build/record/`): Each target routine is renamed `<name>_ORIG`, and a generated wrapper of the same name writes, when the call is chosen, its arguments and every variable of the modules it uses to a binary file, calls the original, and writes them again (with a function's value and the alternate return taken); a module file is written whole at the start of each chosen model. The main program sets the model number at the top of its model loop. Calls are chosen by model number (as YREC prints it) and by count within the model, or, for a routine with SAVE'd state, as every call made inside a recorded call of a parent routine (`quadeos06:esac06`), so that the replay starts where the state is filled. The binary files become `.npz` files (`in__<name>`, `out__<name>`, the outputs equal to their inputs left out). The instrumented run takes 12-16 s, and its track is identical to the reference.

The prototype recorded three models: model 30 (age 2 × 10⁴ yr, early pre-main sequence, while deuterium burns), model 150 (1.1 Myr, mid pre-main sequence), and model 285 (84 Myr, near the ZAMS). It wrote 90 dumps (47 MB): the first `esac06` call of each model (each about 16 MB, mostly the EOS tables), the 28 `quadeos06` calls inside each, and a snapshot of `eos06misc_mod` at each model's start.

### The three comparisons

Each dump is replayed (1) through the file's f2py extension, which checks that the dump holds everything the routine reads, and (2) through pyrec, with pyrec's module variables set from the dump (the arrays padded by one element in front of each dimension, pyrec's convention):

| File | Recorded | Outputs compared | f2py: largest difference | pyrec: largest difference |
| --- | --- | --- | --- | --- |
| `esac06.f` | 3 calls (models 30, 150, 285) | 15 (the alternate return and 14 module variables, among them `eos`, `esact`, `esk`, `h`, and `q`) | 0 | 0 |
| `quadeos06.f` | 84 calls, in order | the function's value | 0 | 0 |
| `eos06misc_mod.f` | 3 snapshots, 20 variables | the 3 DATA-initialized arrays (`index`, `nta`, `nra`) | 0 | 0 |

So the three pyrec translations match the Fortran bit for bit on these arrays (pyrec's `esac06` with its own Python callees: `t6rinteos06`, `quadeos06`, `gmass06`, and `radsub06`). As a control, the EOS tables were multiplied by 1 + 10⁻¹² before the pyrec call: The harness then reported six outputs differing, by 1 × 10⁻¹² relative. Calling `esac06` repeatedly with `IORDER = 1` reproduces, in the Fortran and in pyrec, the growth of `EOS(2)` and `EOS(5)` already listed on the site (esac06.f, bug 1).

Run as:

```bash
python scripts/record_calls.py build esac06 quadeos06:esac06 eos06misc_mod --models 30,150,285 --ncalls 1
python scripts/record_calls.py run
python scripts/record_calls.py compare
```

### Numba and pyrec's module variables

pyrec keeps a module's variables as module-level names (`comp_mod.xenv`), and Numba does not see changes to them: A compiled function reads a module-level array or scalar as a constant frozen when it is compiled, and its writes to a module-level array do not reach the module (checked with Numba 0.68.1: After the module's array was changed, the compiled function still read the old value, and its write was lost). The translation's convention must therefore change before Numba is applied: The state passed explicitly (arrays, or a structure per module), at least in the routines that are compiled. In pure Python, `esac06` takes 200 µs a call and `quadeos06` 0.9 µs; with 8.1 × 10⁶ calls of `esac06` in the run, the EOS alone would take about 27 minutes, against the Fortran's 10 s for the whole run.

### The rest of the path

On the path: 100 routine files (105 routines) and 68 data-only module files. The numerics-heavy ones, where speed matters, are the 19 routines with at least 0.5% of the time, nearly all in the equations of state and opacities; the other 81 files matter for correctness, not speed. What translating and testing all of them file by file takes (each file read beside the Fortran, recorded, compared, and fixed):

- 53 short files (under 150 lines), 31 medium files (up to 400 lines), and 16 long files.
- The 68 module files, checked against snapshots in batches.
- The harness extended to what the three files did not need (character arguments, the reading routines, `parmin`'s namelists, the main loop, and a whole-run comparison within the tolerance above).
- The module variables made explicit for Numba, and the 19 hot routines compiled.

## Nov 14, 2026: the harness extended

The harness's two scripts, `scripts/build_f2py.sh` and `scripts/record_calls.py`, extended. YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4, as before. Both scripts parse and pass ruff; their builds ran with `make -j4` at most. `tests/test_eos06.py` passes after every change below: 33 passed, 271 s (run once, from `build/test-cwd/`; the earlier 76 s was for 24 tests).

### What changed in the scripts

**`scripts/build_f2py.sh`.**

- **The two workarounds that were in `record_calls.py` now live here, once.** `build_f2py.sh --decls PYF` prints the plain Fortran declarations of every routine in an f2py signature file (JSON), with the comma f2py leaves out before `dimension` and without f2py's attributes. The shims for alternate returns use it, and `record_calls.py` writes its wrappers from it (`plain_decls`; its own `clean()` is gone). `FFLAGS=-ffixed-line-length-none` is exported by `build_f2py.sh` itself, so a shim past column 72 compiles whoever calls the script.
- **A seventh workaround:** a module array sized by another module's PARAMETER (`acdpth_mod`'s `DIMENSION(JSON)`, `JSON` in `dimensions_mod`) reached f2py's C code as `json` and did not compile (met building `parmin`). Integer PARAMETERs are now put in by value in the signature's `dimension(...)`.
- **Three helpers in every extension,** for routines that write: `f2py_open(unit, name)`, `f2py_close(unit)`, and `f2py_flush(unit)`, so that a test can open a unit to a file, flush the screen, and read what the routine wrote.

**`scripts/record_calls.py`.**

- **Character arguments and variables:** recorded (a string, or an array of strings with its length and shape), passed to f2py and pyrec as `str`, and compared with trailing blanks cut. A file name holding the recorded run's folder or the replay's folder is compared with each replaced by `{RUN}`.
- **Names 64 characters wide in the dumps** (32 before): `nmlbypass_mod.tol_czbase_fine_width` was cut to `..._wi`, and its comparison was wrong (the harness reported a difference of 0.1 that did not exist). New dumps start with `metw`; older ones (`meta`) are still read with 32.
- **`+*` in a target:** every module the routine's callees use, directly or not, and the routine itself does not (from pyrec-map's `callgraph.json`). Without it a callee's module state keeps the extension's or pyrec's defaults in a replay: `wrtlst`'s callee `putmodel2` reads `constants_mod`'s `clsun`, set by `parmin`, and the f2py replay gave `TLUMX` 0.6% off until `wrtlst+*` was recorded.
- **Model ranges** for the main loop's routines (called about once per model): `--models 0,30-289/50` (0, 30, 80, …, 280).
- **The sandbox** (`Sandbox`, used by `compare` unless `--no-io`): Each side's replay of a call runs in a fresh folder, `BUILD/record/<set>/replay/f2py` or `.../pyrc`, made the working directory, with `yrec8.nml1` and `yrec8.nml2` linked to the case's namelists (what `parmin` opens with no command-line arguments, as in an extension or a test), and `YREC_INPUT`, `YREC_START` (a tree of links to the clone's start models, as `bugcheck_run.sh` makes it), and `YREC_OUTPUT` set to it. Every nonzero unit of `iounits_mod` in the dump, and the integer arguments named by `--units NAME=ARG` (`wrtlst=iwrite`), are opened to `unit<N>.txt` there; the screen is captured (the Fortran's at file descriptor 1, Python's `sys.stdout`); after the call every unit is closed and every file read back. The texts of the two sides are compared line by line: The number of lines that differ and the first pair are reported. So the unit files of a replay land in `build/`, never in `pyrec/`.
- **`replay(side, stem, name, dump, ...)`**, a function a test can call for either side, returning the outputs (module variables, arguments, a function's value, the alternate return) and the texts. Two harness bugs fixed on the way: f2py returns only the scalar arguments, but the old `compare` took them by position among all arguments (an IndexError for any routine with an array before a scalar; the EOS block never met it); and pyrec's returned scalars were not compared at all (they are now matched to the scalar arguments: all of them if the counts agree, else those the recording shows changed, else reported as unmatched). LOGICAL arrays are passed to f2py as 4-byte integers.
- **`compare --only NAME,... --max N --units ... --no-io`**; a child target (`X:PARENT`) is left to its own test, in order.

### Tested on one file of each kind

One recording, `--set a4h` (`build/record/a4h/`): `python scripts/record_calls.py --set a4h build 'parmin@1' 'readalex06@1' 'wrtlst+*@1' --models 0,30-289/50`, then `run` (11 s, exit 0, track byte-identical to the reference), then `compare --units 'wrtlst=iwrite'` (4 s). Eight dumps.

| File | Kind | Calls | f2py against the recording | pyrec against the recording | Texts, pyrec against the Fortran |
| --- | --- | --- | --- | --- | --- |
| `parmin.f` | namelists, files opened, 12 character arguments, module state | 1 (model 0) | 164 outputs, 0 differ | 164 outputs, 0 differ | 9 files and the screen; 2 differ |
| `readalex06.f` | a table reader, a character argument | 1 (model 0) | 2 outputs (the two tables), 0 differ | raised `ValueError` | (not compared: pyrec raised) |
| `wrtlst.f` | main loop (once per model), writes three units, a character argument | 6 (models 30, 80, 130, 180, 230, 280) | 0 differ | 0 differ | 27 texts; 2 differ |

The harness's own checks: Before its fixes, the Fortran side differed from the recording twice, both from the harness (the name cut at 32, the callee's module not recorded), which shows that the comparison catches what a dump misses; with the fixes the Fortran side agrees exactly, so the dumps hold everything the three files read.

**Findings in pyrec's files (not changed here):**

1. **`readalex06.py` (group 1) cannot read the table.** Its `_read_header` parses FORMAT 10, `(30X,F9.6,7X,F9.6//)`, as fields of widths 9, 7, 9 from column 31, so the skipped `7X` is read as a number (`'and Z='`). The same fault as `readcoeos06`'s, fixed in the EOS block (above): A skipped field is skipped.
2. **`parmin.py` (group 5): The namelist echo in `.short` differs** (420 lines; `' ATMMIN=  5.0000000000000003E-002,'` from gfortran against `' ATMMIN=0.05,'`). Formatted output byte for byte is one of the README's questions still open for Kaili Cao; the module state, which is what the run uses, agrees. Also `print *, ' '` gives two blanks in gfortran (list-directed output starts with a blank) and one in pyrec.
3. **`wrtlst.py` (group 5) writes the `DUMPED MODEL` line to the screen,** where the Fortran writes it to `ISHORT` (the `.short` file); its docstring says writes to `iowr` and `ishort` are shown as `print()`. The line's text agrees.

### How a file is tested

1. Record: `python scripts/record_calls.py --set <group> build '<routine>+*@N,S' ... --models <list or ranges>`, then `--set <group> run` (check the track against the reference run's with `cmp`). `+*` unless the callees' modules make the dumps too large; `~VAR,...` for the large tables. A routine with SAVE'd state is recorded as a child (`X:PARENT`) and replayed in order by its own test, as `tests/test_eos06.py` does.
2. Compare: `python scripts/record_calls.py --set <group> compare --only <routine> [--units <routine>=<arg>]`. The f2py side must show 0 differences (else the dump misses something the routine reads); then fix pyrec until its side shows 0, and the texts agree or each difference is explained.
3. A test file per group, `tests/test_<group>.py`, built on `record_calls.replay()` and `diff()`, as `test_eos06.py` is on `diff()`.
4. Run tests and recordings one at a time, from `build/test-cwd/` (a Fortran routine writing to a unit no one opened writes `fort.N` in the working folder: `tests/test_eos06.py` writes `fort.20`).

**Limits.** Text is compared between the two replays, not with the recorded run's own output files (the Fortran replay stands for it, since its module state matches the recording). A unit a routine opens itself on a literal number, outside `iounits_mod`, is not closed by the sandbox, so its text may stay in gfortran's buffer. Each call's text is compared alone: A file written over many calls (the `.track`, `.store`) is checked whole only by the whole run. Routines that only write (`wrthead`, `putstore`, `wrtout`), when their text depends on what earlier calls wrote, are marked "compared by the whole run" in their test. SAVE'd locals stay out of reach (as before).

### The queue of the remaining files

The queue (a working table of the runs, not in the repository): 83 routine files (not 91: The 91 still counted the eight files of `eqstat2`'s chain, tested on their own, below) and 65 data modules, in five groups of about equal work, by executable lines and the hot routines' kernels:

| Group | Routine files | Executable lines | Modules | Hot |
| --- | --- | --- | --- | --- |
| 1-opacity | 20 | 903 | 10 | `cinterp3` 4.3%, `getopac`, `condopacp`, `hunt`, `op953d` |
| 2-envelope-start | 18 | 1,786 | 12 | `kspline` 2.0%, `tpgrad`, `ksplint` |
| 3-structure | 21 | 1,891 | 15 | `engeb` 1.8%, `coefft` 1.1%, `reduce` |
| 4-evolution | 14 | 1,363 | 6 | none |
| 5-setup-io | 10 | 1,399 | 22 | none |

The groups cannot be fully disjoint in what they write: Several module variables are set in more than one group (the Debye-Hückel composition in `debhu_mod` before each EOS call, `comp_mod`'s envelope composition, a few `nmlpar_mod` flags `parmin` also sets). Since each test sets every module variable from the dump, these do not make one group wait for another; they matter for the whole run.

### The whole-run harness (a design, not run)

**The driver.** pyrec's `main.py` run on the sample case as YREC is (`python -m pyrec_oop.control.main <nml1> <nml2>`, or `main()` with `sys.argv` set), in a run folder set up as `bugcheck_run.sh` sets one up (`YREC_INPUT`, `YREC_START` a tree of links, `YREC_OUTPUT`), with Numba on; a script, `scripts/run_case.py`, so that the same command runs the Fortran (`build/release/`) and pyrec and leaves both outputs side by side. Wall time and the models reached are logged.

**The comparison.** A script, `scripts/compare_track.py REF NEW [SPREAD]`, reads two `.track` files (one row a model: `Step`, `Shls`, `Age_gyr`, `LogL_lsun`, `LogR_rsun`, `log_Teff`, the central values, …), aligns them by model number, and reports for each column the largest difference over the run and the first model that exceeds its tolerance. The tolerance is the spread the optimization level alone gives: the `-O0` track against the `-O3` reference, column by column and model by model (6e-4 in log R, 8e-5 in log L, 3e-7 in central X at their largest). pyrec passes if, at every model, each column is within twice that spread of the reference (or within the `-O0` track's own envelope, if Kaili Cao prefers that), and if it stops at the same model (289) for the same reason (central X below 0.7146). The `.last` model (every shell's variables) is compared the same way at the end; `.short` and `.store` are compared as text, with the differences in formatting listed, not counted as failures, until Kaili Cao decides the format question. Integer columns (`Step`, `Shls`) must agree exactly: A different number of shells means the rezoning took another branch, and the first such model is where to look.

**Finding where it parts.** A run that drifts is cut into single models: The recording harness snapshots every module (68 module targets) and main's own state at the top of chosen models (main's locals, `HCOMP`, `HD`, `HL`, …, need one more generated hook in `main.f`, beside the model number it already sets), and pyrec's main loop is started from a snapshot to compute one model, compared with the next snapshot within the same tolerance. This needs pyrec's model loop body as a function of that state (it is inline in `main()` now, `main.py` lines 348–731); that refactoring stays within the README's "no structural change" only if it is a mechanical split, which is Kaili Cao's to allow. Without it, the fallback is the per-routine replays at the models where the track parts.

**Order.** The whole run comes after the five groups. Before it, a cheap check per group: Each group's test replays its routines at the ten models of the EOS recording, so a group that passes is known to agree at those points, and the whole run tests only how errors grow from model to model.

## Nov 14, 2026: `eqstat2`'s chain, and the call overhead

YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4, Numba 0.68.1, as before. The recording made before the harness changed (above) was made again with the new harness (names in the dumps 64 characters wide).

### The block

`eqstat` (the front end, 1.49 × 10⁶ calls in the run), `eqstat2` (the regimes and their blends), and the equations of state it calls besides OPAL 2006: `eqsaha` (Saha, 1.07 × 10⁶ calls), `eqscve` (SCV at the envelope composition, 1.07 × 10⁶) and `eqscvg` (SCV at any composition, 0.92 × 10⁶), `eqrelv` (the fully ionized, relativistic gas, 0.54 × 10⁶), `mu` (called by `oeqos06`), and `setscv` (the setup of the SCV tables, 2 calls). With the solar case's namelist (`LSCV`, `LOPALE06` true; `LDIFZ`, `LNUMDERIV` false; `TSCUT` = 6.0), every `eqstat` call makes one `eqstat2` call, which goes to Saha and SCV below log T = 6, to the relativistic gas above 5.5 (both, blended, between), and then to OPAL 2006 where its table covers the point.

### The recordings

Two recordings, from pyrec's folder (`build/record/eos2/`, `build/record/eos2seq/`; the track of each instrumented run is byte-identical to the reference):

- **`eos2`, ten models** (0, 23, 30, 60, 100, 150, 200, 240, 270, 289; 2,455 dumps, 260 MB): `setscv` (both calls), `eqstat` and `eqstat2` (every 113th call, 50 a model, with the OPAL, SCV, Debye-Hückel, and degenerate-electron modules they reach through their callees: `+aeos06_mod+eeeos06_mod+eos06misc_mod+scveos_mod+debhu_mod+ccr_mod`, the large tables only in the first call of each model), `eqsaha`, `eqrelv`, `eqscve`, `eqscvg`, and `mu` (each strided over the model, 50 a model), and snapshots of `scveos_mod`, `debhu_mod`, and `ccr_mod`. The command is in `tests/test_eqstat.py`'s docstring.
- **`eos2seq`, every call from the start of the run** (the setup, model 0, and the first model, 23: 9,610 calls of `eqsaha`, 10,660 each of `eqstat2` and `eqstat`; about 4 GB, mostly stored uncompressed): needed because **`eqsaha` keeps its solution between calls** (`E`, `SAHEX1`, `SAHEX2`, SAVE'd: the next call's starting guess for the Newton iteration), which a dump cannot hold and f2py cannot reach. On the strided recording, the f2py replay of `eqsaha` differed from the recording exactly as pyrec did (up to 2 × 10⁻⁶ relative in `qat`, one iteration more or less in `ksaha`): The dump missed the starting guess, not pyrec. Replayed in order from the start of the run, from the DATA values (`E` = 0.1), the starting guess is known at every call. A recording from the start is the only way without changing the harness: Model 150 in full would start from an unknown guess (its first call's), so the setup and model 23 stand for it.
- **`eos2st`, `eqstat` alone, the same calls** (10,660; 1.3 GB, uncompressed), recorded with `+*` (every module its callees use): `eqstat` does not use `comp_mod` itself, so the recordings above, made with an explicit list of modules, left out the composition `eqstat2` reads. The f2py replay showed it (11 outputs off, the Fortran writing 3,900 Saha failures, with `comp_mod` at its defaults); pyrec had agreed only because an earlier replay in the same process had left `comp_mod` set. With `eos2st`, all three sides agree, in a fresh process. (`eqstat`'s calls on the ten models are therefore not used.)

The harness was used as it is. One limit met: The harness's `run` converts the dumps to compressed `.npz` one by one, and for 30,930 dumps of `eqstat2`-sized records that took longer than the run (about 4,000 in 5 minutes); the conversion was finished with `read_bin` and uncompressed `np.savez` (a one-off script, not kept). A `--no-compress` option, or converting in parallel, would help the next large recording (for the harness's owner).

### The fixes

Each recorded call replayed through pyrec (module variables set from the dump) and through the f2py-isolated Fortran, every output compared (the NaN-safe `diff`; an output not recorded as changed must keep its input value). The f2py side agreed with the recording on every call of every routine, so the dumps hold what the routines read (with `eqsaha`'s starting guess, above). Two differences in pyrec, both fixed to match the Fortran:

1. **Squares by `**2`.** gfortran computes `X**2` as `X*X`; Python's `x**2` calls the C library's `pow`, which is not always correctly rounded, and differed in the last bit on two of `setscv`'s 9,576 table entries (`TABLEX(I,J,7)**2`; checked: `x*x` gives the Fortran's value, `pow` the other), and so `tablenv` (up to 2 × 10⁻¹² relative), and in `eqrelv`'s second derivatives (up to 1.5 × 10⁻¹⁴ relative, `qcpt`, `qat`, `qap`, `qdtt`, `qcpp`). Every `**2` of the block was written as a product (20 in `setscv`, `eqsaha`, `eqrelv`, `eqscvg`, `eqstat2`; `(T**2)**2` as `(t*t)*(t*t)`): the README's rule for integer powers (Values), now applied to squares too.
2. **`eqsaha`'s SAVE'd state in one array.** The plain code kept `E`, `SAHEX1`, `SAHEX2` as module globals; they are now `eqsaha.sv` (an array), read at the start and set after the iteration, so that the kernel keeps the same state; no change in the results. Likewise `eqstat2`'s SAVE'd `QDTT0` … `QAP0` are `eqstat2.sv2` (their old values are never used: Each is set before it is read when `LDERIV`).

No difference in `mu`, `eqscve`, `eqscvg`, `eqstat2`, or `eqstat` once these were fixed. The Fortran's behavior on the suspected-bug paths is kept: `eqstat2`'s SCV-derivative block that never runs, `eqsaha`'s order dependence (itself the reason for the ordered recording), `eqscvg`'s `log10` of `SMIX`, and the others the pages list.

### The tests

`tests/test_eqstat.py` (new), on the pattern of `tests/test_eos06.py` (whose helpers it imports): under pytest, 26 tests, skipped when the recordings are absent (each routine plain and with Numba against the Fortran; plain against Numba, bit for bit, for the seven with kernels, and for `eqsaha` and `eqstat2` on the ten models; a NaN control, plain and Numba): 26 passed, 2,082 s (35 minutes; most of it reading the ordered recordings' dumps), peak memory 0.47 GB, run once from `build/test-cwd/`; run as a script, a table of the largest differences (`--f2py` adds the Fortran side, `--ten` the ten-model recording for `eqsaha` and `eqstat2`, `--coverage` the lines not run, `--bench` the timings). The tables a dump leaves out are taken from the first recorded call of the same routine in the same model, set once a model.

| Routine | Recording | Calls | Outputs compared | Plain Python: largest difference | Numba | f2py |
| --- | --- | --- | --- | --- | --- | --- |
| `setscv` | `eos2` | 2 | 48 | 0 | (not compiled) | 0 |
| `mu` | `eos2` | 378 | 42 | 0 | 0 | 0 |
| `eqrelv` | `eos2` | 375 | 317 | 0 | 0 | 0 |
| `eqscvg` | `eos2` | 231 | 47 | 0 | 0 | 0 |
| `eqscve` | `eos2` | 343 | 56 | 0 | 0 | 0 |
| `eqsaha` | `eos2seq`, in order | 9,610 | 76 | 0 | 0 | 0 |
| `eqstat2` | `eos2seq`, in order | 10,660 | 379 | 0 | 0 | 0 |
| `eqstat` | `eos2st`, in order | 10,660 | 379 | 0 | 0 | 0 |

(The f2py side compares a few more outputs: the module variables of the extension's own copy that pyrec's modules do not hold.) On the ten models, `eqsaha` (343 calls) and `eqstat2` (378) run plain and with Numba from the same starting guess agree bit for bit. All recorded calls are used; the large tables are compared only in the first call of each model, where they are recorded.

So the block agrees with the Fortran to the last bit on every recorded call, and the kernels with the plain code. A control: NaNs put into the SCV tables make the replay of `eqscvg` fail (plain and Numba).

The line coverage of the plain replays (`--coverage`, as the EOS block checked it against gcov) was not run for this block.

### The kernels

Kernels, beside the plain code as the README's convention says, bit-identical to it: `eqsaha` (`_eqsaha_nb`), `eqrelv` (`_eqrelv_nb`), `eqscvg` (`_eqscvg_nb`), `eqscve` (`_eqscve_nb`, which calls `eqscvg`'s; its work arrays passed in, so that it allocates nothing), `mu` (`_mu_nb`), and **`eqstat2` compiled end to end** (`_eqstat2_k`): the composition, radiation, Saha, SCV, the relativistic gas, their blend, and OPAL 2006 (`oeqos06` with `rhoofp06` and `esac06`, `mu`, `eqbound06`) in one kernel, so that one `eqstat` call costs one call from Python. `eqstat` stays plain Python (no time of its own; it calls `eqstat2` once in this case). Each routine's wrapper keeps its Fortran signature, passes the module variables in, writes back the module scalars the kernel sets (`scveos_mod`'s stencil `idtscv`, `idp`; `esac06`'s through `esac06.finish`), and writes the messages in the plain code's order (`BETA` negative, `eqsaha` or `eqrelv` not converging, OPAL's table failing; a `ksplint` stop in `eqscve` reruns the plain `eqscve`, which writes and stops).

Three routines of other groups are called inside these kernels: `interp` through group 1's kernel (`interp._interp_nb`, imported), and `kspline` and `ksplint` through compiled copies in `eqscve.py` (`_kspline_nb`, `_ksplint_nb`), to be replaced by imports when group 2 gives their files kernels. The copy of `ksplint` computes `A**3` and `H**2` as gfortran does (`(a*a)*a`, `h*h`), where `ksplint.py` calls `pow`; they agree on every recorded call, but **`ksplint.py` should use products** (for group 2: the same rule as fix 1).

**The state as one structure.** A kernel cannot read module variables (Numba freezes them), so each took the module arrays as arguments: 44 for `oeqos06`, and `eqstat2`'s kernel would need about 75. Measured (`numba` 0.68.1, a trivial kernel, 2 × 10⁵ calls): 40 array arguments cost 4.0 µs a call; a tuple of the same arrays 5.1 µs (Numba types a tuple element by element, in Python); a `jitclass` holding them 0.8 µs; a `structref` 1.2 µs; one float argument 0.2 µs. The jitclass is fastest but its kernels cannot be cached on disk (its type carries an address, so every process recompiles them: checked, a cache miss on every run); the structref's are cached. So: **a structref**, `esac06.EosState` (the 32 OPAL arrays: `eos_arrays()`, then `nra`, `nta`) and `eqstat2.Eq2State` (14 module arrays of `comp_mod`, `ccr_mod`, `debhu_mod`, `scveos_mod`, then 15 work arrays and SAVE'd states of the block's files). The structure holds the arrays themselves, so a change made in place on either side is seen by both; `accel.State` rebuilds it when a module name has been bound to another array (as a test may do), by comparing the arrays' identities at each call (about 1 µs for 30 arrays; the files' own work arrays, which no module name holds, are not checked). The module scalars stay arguments (about 0.08 µs each, from the measurement below). `esac06`, `rhoofp06`, and `oeqos06` now call their kernels through `EosState` (`_esac06_s`, `_rhoofp06_s`, `_oeqos06_s`, thin compiled wrappers of the existing kernels, which are unchanged); a field named `st` clashes with the name structref's generated constructor uses, so `esac06.st` is the field `sti`. `tests/test_eos06.py` (unchanged) still passes: 33 passed, 288 s, run from `build/test-cwd/`.

### The timings

Measured while other tests ran on the same machine: Absolute times varied by up to a factor 2 between runs (the Fortran's `esac06` took 1.02 µs a call against the EOS block's 0.52–0.61), so the ratios, each measured within one run, are what to read.

**`eqstat2` on the 8,963 calls of model 23, in order** (the module state of model 23; a one-off script on `eos2seq`, not kept; `tests/test_eqstat.py --bench` times the plain and Numba `eqstat2`):

| | µs a call | / Fortran |
| --- | --- | --- |
| Fortran, `oeqos06` (`-O3`, the EOS block's driver) on the same points | 4.76 | 1 |
| Fortran, `eqstat2` (inferred: `oeqos06` plus about 0.3 µs, the Saha, SCV, and relativistic part's average over the run from gprof) | about 5.1 | |
| Numba, `oeqos06`'s kernel alone (a compiled loop) | 10.70 | 2.2 (of `oeqos06`) |
| Numba, `eqstat2`'s kernel alone (a compiled loop: no Python between calls) | 13.14 | about 2.6 |
| Numba, `eqstat2` called from Python | 25.0 | about 4.9 |
| Numba, `eqstat` called from Python | 27.7 | about 5.4 |
| plain Python, `eqstat2` | 2,411 | about 470 |

The 12 µs between the kernel and the call from Python: Calling a kernel with this signature (57 scalars and the two structures, 28 values returned) costs 4.6 µs even with an empty body (measured); the two structures' identity checks 1.0–2.0 and 0.7–0.9 µs; `esac06.finish` (the module scalars written back) 0.8–0.9 µs; the rest, Python's calls and unpacking. Removing the SCV kernels' array allocations (`np.zeros` in every spline: about 100 a call of `eqscve`) took the kernel from 17.3 to 13.6 µs on the same points; the kernels now allocate nothing.

**The EOS block's benchmark, rerun** (`python tests/test_eos06.py --bench`, the standalone wrappers, now through `EosState`): `esac06` 7.3 times the Fortran (the EOS block: 6.7–7.7), `oeqos06` 4.4 (3.9–4.1), `oeqos06` and `eqbound06` 4.1 (4.5–5.1). The structure saves about 1 µs a standalone call (44 arguments, 2.3 µs, against one structure, 1.2 µs, and its check, about 1 µs), within this run's noise. Numba's first call: 8.5 s from an empty cache (all the kernels of the two blocks), 1.0 s from the cache (the EOS block: 4.3 and 0.3; the structures' constructors are compiled in every process).

**Projected for the solar run.** The Fortran's EOS, `eqstat2` with everything it calls: 4.61 s (gprof: self and children, 1.49 × 10⁶ calls, 3.1 µs a call on average). By the ratios at model 23: Numba called from Python about 23 s (through `eqstat`, about 25 s); with the callers compiled (the kernel alone), about 12 s; plain Python about 36 minutes. A model step at model 23 (8,963 calls): the Fortran about 46 ms, Numba from Python 224 ms (through `eqstat` 248 ms), the kernel alone 118 ms, plain Python 21.6 s; an average model makes 5,563 calls.

**The decision.** Called from Python, the EOS runs at about 5 times the Fortran (4.9 for `eqstat2`, 5.4 through `eqstat`): within the 2–5 range of the EOS block, not within 2–3. Compiled end to end, the kernel alone is at about 2.6 times: within 2–3. What is left is the Python boundary, 12 µs a call, of which the kernel call itself is 4.6 µs; no packing of the arguments brings it near the Fortran's whole call (about 5 µs here). So 2–3 times needs the callers of `eqstat` (`physic`, `envint`, `coefft`, `sconvec`, …: groups 2–3) to call `eqstat2`'s kernel from their own kernels, as group 1 found for the opacities; then the remaining gap is the kernels' own, 2.2 times gfortran's for OPAL (as in the EOS block, not explained).

### Open

- `eqstat`'s and the callers' kernels: The routine `eqstat` stays plain Python until its callers (groups 2–3) are compiled; then `_eqstat2_k` is called from their kernels with `esac06.eos_state()` and `eqstat2._eq2_state.get()` (and `eqstat`'s numerical-derivative branch, unused here, would need a kernel).
- `ksplint.py` (group 2) computes `A**3` and `H**2` with `pow`; gfortran multiplies. `eqscve.py`'s compiled copies of `kspline` and `ksplint` go when group 2's kernels exist.
- The kernels' own speed: OPAL's 2.2 times gfortran's (the EOS block's open question: bounds and aliasing, not tested).
- The harness: `run`'s compressed conversion is slow for large recordings (a `--no-compress` option); a routine with SAVE'd state needs its recording to start at the run's start (`eqsaha`), which the documentation could say.
- Not run: the line coverage of the plain replays (`--coverage`).
- The recordings take about 7 GB in `build/record/` (`eos2`, `eos2seq`, `eos2st`); the replays of the ordered ones take about 6 minutes each, most of it reading the dumps.

## Nov 14, 2026: the opacities (group 1)

YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4, Numba 0.68.1, as before. The group: 20 routine files (`getopac`, `condopacpint`, `condopacp` with `cinterp3` and `hunt`, `getalex06`, `alex06tab`, `getopal95`, `op952d`, `op953d`, `interp`, `intrp2`, `inter3`, `surfopac`, and the readers `setupopac`, `readalex06`, `ll95tbl`, `op95xtab`, `op95ztab`, `rdzlaol`, `zsulaol`, `cspline`) and 10 data modules (`alot06_mod`, `alot06all_mod`, `galot06_mod`, `llot95_mod`, `llot95a_mod`, `llot95e_mod`, `newopac_mod`, `op95interp_mod`, `zlaol_mod`, `zslaol_mod`). `scripts/record_calls.py` and `scripts/build_f2py.sh` were used unchanged.

### The recordings

- `build/record/g1/` (from `build/test-cwd-g1/`): `python ../../pyrec/scripts/record_calls.py --set g1 build ...` with the targets listed in the docstring of `tests/test_opacity.py` (every routine of the group, the ten modules as snapshots, `cinterp3` and `hunt` as children of `condopacp`), `--models 0,23,30,60,100,150,200,240,270,289`; then `--set g1 run`: exit 0, track byte-identical to the reference run's; 8,227 dumps, 156 MB. Calls: the readers once each at model 0 (`cspline` 52 times, `op95xtab` 6), `surfopac` 5, `alex06tab` 4, and at the ten models (with strides that spread them over each model) `getopac` 384, `condopacpint` 378, `condopacp` 384 (with 3,840 `cinterp3` and 1,152 `hunt` inside), `getalex06` 351, `getopal95` 398, `op952d` 403, `op953d` 150, `interp` 368, `intrp2` 156, `inter3` 100. The large tables (`captalex06`, `cappa2`, `cappa`) are dumped only in each model's first call; they do not change after setup (checked against `setupopac`'s output at every model: equal).
- `build/record/g1/m150/`: `--set g1/m150 build 'getopac+*@100000~captalex06,cappa2,cappa' 'getalex06+*@100000~captalex06' 'getopal95+*@100000~cappa2,cappa' 'op953d@100000~cappa' 'condopacp@100000' --models 150`, then `run`: track byte-identical; every call of model 150: `getopac` 3,725, `getalex06` 1,537, `getopal95` 2,188, `condopacp` 7,827 (15,277 dumps, 764 MB). Model 150 calls `op953d` not at all (its X is the table's, so `op952d` serves it); `op953d` is tested at the ten models.
- `build/f2py/condopacpint/` was rebuilt by hand to expose `iounits_mod` (its routine has no USE line, so `record_calls.build_ext` could not add one): the same steps as `build_ext`, with `USE IOUNITS_MOD` put after the SUBROUTINE line in the parse tree's copy. Without it the extension's `condopacp` would read its table from unit 0.
- `condopacp`'s table is SAVE'd locals read at its first call from unit `IcondOpacP` (75), out of reach of a dump: the test links `build/test-cwd-g1/fort.75` to `condall06.d`, which both gfortran (an unopened unit reads `fort.N`) and pyrec's `iounits_mod` open. (`f2py_open` opens with `STATUS='REPLACE'` and must never be used on an input file.)

### The fixes in pyrec

1. **`readalex06` could not read its table** (the known bug): `_fields` read the skipped `7X` of FORMAT 10, `(30X,F9.6,7X,F9.6//)`, as a number (`' and Z='`), and the `1X` of FORMAT 30 too (harmless there, being blank). A negative width now marks a skipped field. With it, the 143 tables and the text written agree with the Fortran.
2. **`cinterp3`: `xh**3` by squaring.** gfortran computes the integer power as `(xh*xh)*xh`; Python's `**` calls `pow`, which differs in the last bit in 954 of the 3,840 recorded calls. All the integer powers in `cinterp3` (`h**2`, `hm**2`, `hp**2`, `xh**2`, `(1-xh)**2`, `xh**3`) are now written as products.
3. **`zsulaol`: gfortran's vectorized `log10`.** gfortran -O3 vectorizes `ZOT(IT) = LOG10(ZOT(IT))` and calls glibc's SIMD `log10` (libmvec, `_ZGVbN2v_log10`, two values at a time), whose results differ from the scalar `log10` in the last bit: 9 of the 52 values of `zot` (the pure-Z table's log T grid). pyrec now calls the same libmvec function through ctypes (a SIMD lane comes in and goes out in `xmm0`, where a double does, and the lanes are computed independently; checked: all 52 values agree), falling back to `math.log10` without libmvec. For an odd count the last value is assumed to go through the scalar `log10` (gfortran's loop layout for the tail); the recorded table has 52, so that branch is untested.

The vectorized libm calls are not only `zsulaol`'s: in the `-O3` objects, 28 files call libmvec (`nm`: `_ZGVbN2v_exp`, `_log`, `_log10`, `_ZGVbN2vv_pow`), ten of them on the solar path: `engeb` (pow), `hpoint` (exp) in group 3; `gettau`, `stitch` (exp), `rscale` (exp, log10), `starin` (pow) in group 2; `mix` (exp), `rates` (exp, pow) in group 4; `wrtout` (exp) in group 5; `zsulaol` (log10). Each such loop in pyrec must call the libmvec function on the values gfortran vectorizes to agree to the last bit. Proposed: a shared helper in `pyrec_oop/accel.py` (`accel.vector_libm("log10")` returning the ctypes function, or None), which `zsulaol.py` would then use instead of its own `_vector_log10`; and a line in the README (Conventions, Values). A Numba kernel cannot call these through ctypes in the same way; if one of the ten loops lands in a kernel, the alternatives are a `numba.types.ExternalFunction` declared on the vector symbol (untested), or keeping that loop in Python.

No other difference was found: Every other routine of the group agreed with the Fortran on every recorded call before any change (the suspected-bug paths are kept as they were).

### The tests

`tests/test_opacity.py` (new): every recorded call replayed through the f2py-isolated Fortran, plain Python, and, for the routines with kernels, Numba; every output compared with the run's (scalars set, arrays changed, every module variable recorded, an output not recorded as changed expected to keep its input), NaN-safe (`record_calls.diff`); plain Python and Numba compared to the last bit, output by output; the readers in `record_calls.py`'s sandbox, their texts compared Fortran against pyrec; `hunt` (whose table is an assumed-size argument the recording skips) on condopacp's table, from its recorded guess and from guesses 0, 1, n/2, n, n+1; a check that the large tables are constant; two controls (a NaN in condopacp's table must show in `ck`; the OPAL table times 1 + 10⁻¹² must show in `op953d`). Every recorded call is used. Run as `python -m pytest tests/test_opacity.py` from `build/test-cwd-g1/` (29 passed, 8 min 14 s, peak memory 230 MB; run with a 30th test, `op953d` on model 150, which skipped for want of calls and has since been removed), or `python tests/test_opacity.py [names] [--m150] [--bench]` for the table below.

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

The largest difference is 0 everywhere (absolute and relative), and Numba agrees with plain Python bit for bit on every call. Every recorded call of `getopac` and `getopal95` takes the kernels' path (`fast_path`, counted: 384 of 384 and 3,725 of 3,725; 398 and 2,188), so the Numba columns test the kernels, not a fallback. Untested, since the solar run never takes them: `getopac`'s helium-burning branch (`gtpurz`, Z > 0.1 and log T > 7) and its stops, `getopal95`'s 4D path (`op954d`) and its low-X branch (`LCHK`, X < 0.2 at the table's lowest temperatures), `condopacpint`'s extrapolation below log ρ = −6, and the stops of `condopacp` and `cinterp3`.

### The kernels

As the README's convention says: Each routine keeps its plain body and gets a kernel `_<routine>_nb` beside it, run when `accel.USE_NUMBA` is true; module arrays passed in (changed in place), module scalars passed in small arrays and written back by the routine; stops left to the plain code. Kernels: `_interp_nb`, `_intrp2_nb`, `_op952d_nb`, `_op953d_nb`, `_cinterp3_nb`, `_hunt_nb`, `_condopacp_nb` (the table and HUNT's three guesses passed in; a status for the three stops), `_condopacpint_nb`, `_getalex06_nb` (after `alex06tab`, which the routine calls first, in Python, when X or Z changed), `_getopal95_nb` (the 2D and 3D paths), and `_getopac_nb`, one kernel for the whole chain, so that a call of `getopac` costs one call from Python. `getopac.fast_path()` and `getopal95.fast_path()` send every case the kernels do not cover (a new X or Z for the molecular table, the helium-burning and 4D paths, a T outside the OPAL table, condopacp's table not yet read) to the plain code; a stop inside `condopacp` returns a status, and the plain code then runs and stops as the Fortran does. The small arrays for the module scalars are allocated once per file and reused (building four new arrays each call cost 4.3 µs, more than the kernel's work).

### The timings

Per call (`python tests/test_opacity.py --bench`; the Fortran through a generated driver linked to the `-O3` objects, `build/bench-g1/`, which reads the module state of the first recorded call and calls the routine on every recorded input; one run, the Numba time the best of three):

| Routine (inputs) | Fortran | Plain Python | Numba | Numba / Fortran |
| --- | --- | --- | --- | --- |
| `getopac` (every call of model 150, 3,725) | 0.54 µs | 200 µs | 7.8 µs | 14.5 |
| `condopacp` (every call of model 150, 7,827) | 0.18 µs | 51 µs | 2.2 µs | 12 |
| `op953d` (one recorded state, 1,000 times) | 0.091 µs | 59 µs | 1.7 µs | 18 |
| `cinterp3` (3,840 recorded calls) | 0.020 µs | 2.8 µs | 0.79 µs | 40 |
| `hunt` (1,152 recorded calls) | 0.014 µs | 3.2 µs | 0.50 µs | 37 |

The projected opacity time of the solar run (1,490,409 calls of `getopac`): the Fortran 0.8 s at model 150's mix of calls (gprof's self times of the chain over the whole run sum to 0.44 s of the 5.5 s it sampled; the difference, model 150's mix of calls or gprof's sampling, was not looked into), Numba 11.7 s, plain Python about 5 minutes. Where Numba's 7.8 µs go (one call, measured with `timeit`): `getopac`'s kernel alone, in a compiled loop over all 3,725 inputs, 1.55 µs (2.9 times the Fortran, near the EOS kernels' 2–2.5); Numba's dispatch of the kernel's 37 arguments, about 3 µs; the Python around it (the path check 1.2 µs, the module scalars in and out), the rest. `cinterp3` and `hunt` are timed alone for the record, but in the Numba path they run inside `condopacp`'s kernel and are never called from Python.

**What would bring it near the Fortran:** `getopac` is called from `qatm`, `qenv`, and `envint` (group 2), `coefft` and `physic` (group 3), and `starin`. When their hot loops become kernels, they should call `_getopac_nb` directly (its arguments are the module arrays and three small state arrays, all available to a caller's kernel), so that the opacity costs its kernel's 1.55 µs a call, about 2.3 s for the run, and no Python. Until then, the per-call overhead (6 µs) dominates; one structure for the module arrays (the EOS block's proposal) would reduce the dispatch.

### For `record_calls.py` (not changed here)

1. **Adjustable-size arrays** (`DIMENSION X(N)`): f2py makes `N` an optional last argument (`cspline(x, y, yp1, ypn, y2, [n])`), and `replay()` passes the arguments by position, so the f2py side fails (`(shape(x, 0) == n) failed`). The test calls `cspline` by keyword. A fix: pass every argument by keyword (f2py accepts the Fortran names).
2. **Returns that are a subset of the scalars:** `map_returns` matches pyrec's tuple to all the scalar arguments, or to those the recording shows changed; for `cinterp3`, `condopacp`, and `condopacpint` neither count agrees in some calls (an output equal to its input value), and the harness reports "cannot be matched." The test names the returns (`RETURNS`), as `test_eos06.py` does. A fix: a per-routine list of returns, or the names read from the pyrec function's annotations.
3. **`build_ext` with `+MODULE` on a file without a USE line** fails (`StopIteration`): put the USE after the routine's first line instead.
4. **Assumed-size arrays** (`hunt`'s table) are skipped by the recording, so such a routine cannot be replayed by `replay()`; the test supplies the table itself.

### Open

- The per-call overhead of `getopac` from Python (above): settled only when groups 2 and 3 call `_getopac_nb` from their kernels.
- The libmvec finding for groups 2–5 (ten files on the path), and whether the helper goes into `accel.py`.
- The untested paths listed under The tests.
- `zsulaol`'s tail for an odd table length (assumed scalar, untested).
- Two kernels of `interp` now exist: `interp.py`'s `_interp_nb` (this group; `interp()` and `intrp2()` now run their kernels when `accel.USE_NUMBA` is on, bit-identical to the plain code) and `eqscvg.py`'s own `_interp_nb` (from the `eqstat2` block). They do not clash; one may be kept.

## Nov 14, 2026: the envelope and the starting model (group 2)

YREC at 7be4133, gfortran 13.3.0, NumPy 2.5.4, Numba 0.68.1, as before. The group: 18 routine files (`envint`, `qatm`, `qenv`, `hra`, `bsstep`, `mmid`, `ratext`, `gettau`, `tauintnew`, `kspline`, `ksplint`, `surfbc`, `stitch`, `tpgrad`, `starin`, `getmodel2`, `rscale`, `findsh`) and 12 data modules (`alatm05_mod`, `atmprt_mod`, `atmstruct_mod`, `comp2_mod`, `comp_mod`, `envprt_mod`, `envstruct_mod`, `ovrtrn_mod`, `pualpha_mod`, `pulse2_mod`, `qenvmix_mod`, `temp2_mod`). `scripts/record_calls.py` and `scripts/build_f2py.sh` were used unchanged.

### The recordings

- **Where the envelope runs.** `qenv` is called only in the models where the envelope is integrated again, about 110 of the 268 (found by a print in a copy of the instrumented build: none in models 0 or 150, 1,300 to 7,600 calls in the others). So the ten models of groups 1 and the EOS block would have recorded no call of `qenv`: this group's are 0, 22, 23, 59, 120, 149, 151, 200, 239, 270, 289, and model 151 stands for model 150 in the recording of every call.
- `build/record/g2/` (from `build/test-cwd-g2/`): the command in the docstring of `tests/test_envelope.py` (every routine except `bsstep` and `mmid`, `ratext` as a child of `envint`, the twelve modules as snapshots; the EOS and opacity tables, `~xz,t6list,esk,esk2,epl,captalex06,cappa2,cappa,tablex,tabley,tablez,tablenv`, dumped only in each model's first call), then `run`: exit 0, track byte-identical to the reference run's; 17,224 dumps (120 of them module snapshots), 917 MB. Calls: `kspline` and `ksplint` 807 each, `tpgrad` 2,050, `qatm` 624, `qenv` 576, `envint` 28 (with 12,158 `ratext` calls inside), `gettau`, `tauintnew`, and `findsh` 12 each, `surfbc` 11, `stitch` 2 (model 289, `putstore`), `starin` 2 (model 0), `getmodel2`, `rscale`, and `hra` 1 each.
- `build/record/g2/m151/`: `--set g2/m151 build 'kspline@100000' 'ksplint@100000' 'tpgrad@100000' "qenv+*@100000$L" "qatm+*@100000,4$L" --models 151`, then `run`: track byte-identical; every call of model 151 of `tpgrad` (3,926), `qenv` (1,738), `kspline` and `ksplint` (3 each), and every fourth of `qatm` (783); 6,453 dumps, 861 MB. `kspline` and `ksplint` are called almost only by `eqscve` (the SCV EOS of `eqstat2`'s chain), in the early models (the 7.3 million calls of the run fall in models 0 to about 60), so the ten models' 807 calls stand for them.
- **`bsstep` and `mmid` are not recorded on their own:** they take the derivative routine as an argument (`EXTERNAL DERIV`), and f2py cannot build their extension without a callback signature (`unknown type name 'deriv_t'`), which `record_calls.py build` needs. They are tested inside `envint`, which calls them on every step of each recorded call.

### The fixes in pyrec

1. **`starin`: Fortran's `.NEQV.` binds less tightly than `.OR.`.** `IF(.NOT.LMIXL .OR. LEXCOM0.NEQV.LEXCOM)` is `(.NOT.LMIXL .OR. LEXCOM0) .NEQV. LEXCOM`; pyrec read it as `not lmixl or lexcom0 != lexcom` and wrote the warning "ERROR IN SUBROUTINE STARIN ... USER PARAMETERS OF WRONG TYPE" (to `.short` and the screen) that YREC does not write in the solar run (the start model's mixing length is 1.853, the run's 1.708: `LMIXL` is false, both `LEXCOM`s true; checked by a print in a copy of the build: the block is not entered, at `-O3` and in the `-O0` run). pyrec now follows the Fortran's precedence, with a `# Suspected bug` comment (the intent is probably `.NOT.LMIXL .OR. (LEXCOM0 .NEQV. LEXCOM)`); for the site's list of suspected bugs. It is the only `.EQV.`/`.NEQV.` mixed with `.OR.` or `.AND.` in YREC's source (grep).
2. **`getmodel2`: numbers read in one correctly rounded conversion.** `_fields` took the mantissa and multiplied it by `10.0 ** exponent`, which differs from gfortran's read in the last bit (6 of the start model's arrays: `hl`, `hcomp`, `cfenv`, `tlumx`, `ddage`, `wmax`, up to 2e-16 relative). The field is now converted whole (`float("<mantissa>E<exponent>")`, the implied decimals moved into the exponent). `getyrec7.py` has the same code (not on the solar path, not changed: for its owner).
3. **gfortran's vectorized libm (libmvec), shared helper `pyrec_oop/utilities/libmvec.py` (new).** Found with `gfortran -O3 -fopt-info-vec` on each file of the group, and `nm` for `_ZGV` symbols: `gettau` (two loops, `EXP`, Fortran lines 144 and 166), `stitch` (`DEXP`, line 179), `rscale` (`EXP` and `LOG10` in loop 90, line 366), `starin` (`10.0D0**(2.0D0*HR(J))`, line 833, `_ZGVbN2vv_pow`). Each now calls libmvec's function for the iterations gfortran sends through it (all but an odd last one: `libmvec.vector_loop(first, last, i)`). libmvec's `exp` differs from the scalar `exp` in the last bit for 43% of random arguments (measured, 100,000 values in [-50, 50]). The loops of `rscale` and `starin` do not run in the solar run (the core-mass rescaling, `RESCAL(4)`; rotation): their libmvec use is untested; `gettau`'s and `stitch`'s run and agree.
4. **Integer powers by squaring, as gfortran computes them:** `ksplint` (`A**3`, `B**3`, `H**2`), `tpgrad` (`T**3`, `CMIXL**2`), `bsstep` (`(H/NSEQ(I))**2`), `envint` (`T**3`, `(T**2)**2`, `CHT**2`, five places), `stitch` (`OMEGA(I)**2`, `R0(I)**3`). Each agreed on the recorded calls already (pow is nearly always correctly rounded), but not by construction.

Not fixed (another group's file): **`viscos` (group 3) differs in the last bit** in `temp_mod.thdif` and `visc` (up to 3.3e-16 relative), seen through `starin`, which calls `physic`, which calls `viscos`. Checked: a copy of `viscos.py` with its integer powers as products (`t**2`, `rho**2`, `zf**2`, `Z[i]**2`, `Z[j]**2`, `Z[i]**4`), patched in for one run of the `starin` test, makes `starin` agree with the Fortran in every output. Group 3 has since made that change in `viscos.py` (seen at 21:48, Nov 14): `starin` now agrees in the final test run.

### The tests

`tests/test_envelope.py` (new): every recorded call replayed through the f2py-isolated Fortran and through pyrec; every output compared with the run's (scalars set, arrays changed, every module variable recorded, an output not recorded as changed expected to keep its input), NaN-safe (`record_calls.diff`); pyrec against the f2py replay, output by output; the routines that write (`envint`, `gettau`, `surfbc`, `stitch`, `rscale`, `getmodel2`, `starin`) in `record_calls.py`'s sandbox, their texts compared Fortran against pyrec.

**Which path was tested how** (Numba first; plain Python only where the results do not match). The routines whose Numba path runs (their own kernel: `kspline`, `ksplint`, `tpgrad`; their callees' EOS and opacity kernels: `qatm`, `qenv`, `envint`, `gettau`, `surfbc`) are tested by default on the Numba path against the f2py Fortran; the others (`hra`, `ratext`, `findsh`, `tauintnew`, `stitch`, `getmodel2`, `rscale`, `starin`: few calls, file I/O, or strings) on the plain path. (As on Nov 14; since then `hra` and `ratext` have kernels of their own and are tested on the Numba path, and `qatm` and `qenv` have their own kernels: `test_envelope.py`'s `KERNELS` and `NUMBA_SIDE`.) `--plain` adds the plain path where Numba runs, and the comparison of the two to the last bit. Before the decision every routine was also run with all three paths (the table below, from those runs: plain against f2py and Numba against plain, bit-identical wherever both ran); the fixes above were found on the plain path, before the decision.

**The tables a dump leaves out are not all constant.** `scveos_mod`'s `tablex`, `tabley`, and `tablenv` (the SCV EOS tables, recomputed for the envelope's composition) change between models, and `esk` and `epl` are the EOS's work arrays: the test fills each dump from the first recorded call of the same routine in the same model (which holds them all; checked by a test), not from one call for the whole run. (The first runs filled them from model 0's; the results agreed all the same, f2py and pyrec reading the same tables.)

**State a dump cannot hold, and how the test handles it.** `eqsaha` keeps its last solution as the next call's starting guess (SAVE; `tests/test_eqstat.py`), `envint` keeps `TAUP`, `OP`, and `DP` from its last step (the atmosphere's first step reads them: `atmstruct_mod.atmor(1)`, the optical-depth step), and `ratext` its tableau between the calls of one step. So each side replays a routine's calls as one sequence, in the recorded order: the f2py extension from its initial state, pyrec from its own (every SAVE'd local of `eqsaha`, `envint`, `qatm`, `ratext`, `mmid`, `gettau`, `surfbc`, `stitch`, `starin` reset to its value at import before each side). Where the hidden state matters, the f2py side differs from the recording, and pyrec must then agree with the f2py side exactly; everywhere else, with the recording. The test asserts both.

**The sandbox and the files read.** In the sandbox (a fresh folder per call), `condopacp`'s first call would find no table (its unit `IcondOpacP`, read once into SAVE'd locals) and `getmodel2` no start model on `IFIRST` (which the run's `parmin` opened), and the sandbox would open both units for writing: the test's `Sandbox` (a subclass of `record_calls.Sandbox`, set as `rc.Sandbox`) leaves those two units closed and links `fort.75` and `fort.12` in the folder to the table and the start model (gfortran and pyrec's `iounits_mod` read an unopened unit N from `fort.N`). For `record_calls.py`'s owner: a list of input units the sandbox leaves closed and links (proposed).

| Routine | Calls | f2py against the run | Plain against the run | Plain against f2py | Numba |
| --- | --- | --- | --- | --- | --- |
| `kspline` | 807 (+3, model 151) | 0 | 0 | 0 | 0, bit-identical |
| `ksplint` | 807 (+3) | 0 | 0 | 0 | 0, bit-identical |
| `hra` | 1 | 0 | 0 | 0 | (none) |
| `ratext` | 12,158 | 0 | 0 | 0 | (none) |
| `tpgrad` | 2,050 (+3,926) | 0 | 0 | 0 | 0, bit-identical |
| `findsh` | 12 | 0 | 0 | 0 | (none) |
| `tauintnew` | 12 | 0 | 0 | 0 | (none) |
| `qatm` | 624 (+783) | 2 outputs differ (hidden state) | the same 2, equal to f2py's | 0 | bit-identical |
| `qenv` | 576 (+1,738) | 1 output differs (hidden state) | the same 1 | 0 | bit-identical |
| `envint` (with `bsstep`, `mmid`, `ratext`, `qatm`, `qenv`) | 28 | 2 outputs differ (hidden state) | the same 2 | 0 | bit-identical |
| `gettau` | 12 | 2 (hidden state) | the same 2 | 0 | bit-identical |
| `surfbc` | 11 | 2 (hidden state) | the same 2 | 0 | bit-identical |
| `stitch` | 2 | 1 (hidden state) | the same 1 | 0 | (none) |
| `getmodel2` | 1 | 0 | 0 (after fix 2) | 0 | (none) |
| `rscale` | 1 | 0 | 0 | 0 | (none) |
| `starin` | 2 | 1 (hidden state) | the same 1 (and `viscos`'s 2 before group 3's fix) | 0 after group 3's fix | (none) |

The outputs that differ from the recording on both sides: `ksaha` (the count of Saha iterations, from `eqsaha`'s starting guess), `atmprt_mod.afxion` (3e-10 absolute: the ionization fractions, the same), `atmstruct_mod.atmor` (the atmosphere's first optical-depth step, from `envint`'s SAVE'd `TAUP` and `OP`), and in `gettau`'s calls `envstruct_mod.envr(1)` (one element, 1.4e-10 in the run against 0 in both replays, also from `envint`'s SAVE'd state; not traced further). Texts: every file and the screen agree, Fortran against pyrec, on every call (after fix 1). The twelve modules hold no DATA initializers to compare (`record_calls.py compare` on their snapshots: 0 compared); their variables are compared as the routines' inputs and outputs.

### The kernels

`_kspline_nb` (`kspline.py`), `_ksplint_nb` (`ksplint.py`; returns `(y, stop)`, the plain code writing the message and stopping), and `_tpgrad_nb` (`tpgrad.py`; the module scalars passed in, `pualpha_mod`'s three zeros written by the wrapper; the spots, `SPOTF` ≠ 0, the negative square root's stop, and the cubic's non-convergence sent to the plain code, by a status), each beside its plain body and run when `accel.USE_NUMBA` is true, all three callable from other kernels. Numba agrees with plain Python bit for bit on every recorded call. `eqscve.py` (which `eqstat` and `eqstat2` call) carries its own copies of the first two, the same operations; it may import these.

### The timings

Per call (`python tests/test_envelope.py --bench [--m151] NAMES`). The Fortran: for `kspline`, `ksplint`, and `tpgrad`, a generated driver linked to the `-O3` objects (`build/bench-g2/`), calling the routine on every recorded input in a Fortran loop; for `qenv`, `qatm`, and `envint`, the f2py extension's call from Python (an upper bound: f2py's own overhead, about 1 µs, included; gprof gives `qenv` and `qatm` 3.4 µs a call with their children). Python: the module state of the first recorded call set once (the calls of one model), or for `envint` each call's own state set before it (not timed); each side run once before it is timed.

| Routine (inputs) | Fortran | Plain Python | Numba | Numba / Fortran |
| --- | --- | --- | --- | --- |
| `kspline` (807 recorded calls) | 0.015 µs | 5.7 µs | 0.70 µs | 47 |
| `ksplint` (807) | 0.008 µs | 1.8 µs | 0.39 µs | 46 |
| `tpgrad` (every call of model 151, 3,926) | 0.12 µs | 3.0 µs | 2.6 µs | 23 |
| `qenv` (every call of model 151, 1,738) | 8.9 µs (f2py) | 2,020 µs | 89 µs | 10 |
| `qatm` (every fourth of model 151, 783) | 5.9 µs (f2py) | 1,985 µs | 51 µs | 8.6 |
| `envint` (28 recorded calls) | 15.2 ms (f2py) | 4.7 s | 151 ms | 9.9 |

**From Python, the small kernels gain little:** `tpgrad`'s kernel takes 40 arguments, and Numba's dispatch of them costs about what the plain body does (2.6 µs against 3.0 µs); `kspline` and `ksplint` gain 8 and 4.5 times, still 46 times the Fortran. Their kernels pay off only when called from other kernels (`eqscve`'s chain calls `_kspline_nb` and `_ksplint_nb` already; `qenv`'s would call `_tpgrad_nb`).

**The projection for the solar run.** gprof gives the envelope (`envint` with all it calls, 410 calls) 2.9 s of the 5.5 s it sampled, 53% of the Fortran run; at `envint`'s measured 9.9 times the Fortran, pyrec's envelope with today's kernels would take about 29 s, and as plain Python about 15 minutes (`envint`'s plain/Fortran ratio, 310). By call counts and the per-call times above: `qatm` 31 s and `qenv` 22 s with Numba (3.6 s and 2.2 s through f2py), `tpgrad` 2.3 s, `kspline` and `ksplint` 8 s together (0.2 s in the Fortran), which overlap (the derivative calls are inside `envint`; `kspline` inside `eqstat2`'s chain). Of a derivative call's 51–89 µs with Numba, the equation of state takes the most (`eqstat`'s plain wrapper and `eqstat2`'s kernel, the other chain), the opacity about 8 µs (`getopac`'s kernel from Python, group 1), `tpgrad` 2.6 µs, and the Python of `qenv`, `qatm`, `mmid`, `bsstep`, and `ratext` the rest.

**What would bring the envelope near the Fortran: one compiled chain, not done here.** The step of the integration, `bsstep` → `mmid` → `qatm` or `qenv` → `eqstat` → `eqstat2` (and `getopac`, `tpgrad`), with `ratext`, would become kernels calling each other: `_qenv_k` and `_qatm_k` calling an `_eqstat_k` (eqstat's dispatch, its numerical derivatives when `LNumDeriv`, over the `eqstat2` block's `_eqstat2_k`), `getopac.py`'s `_getopac_nb`, and `tpgrad.py`'s `_tpgrad_nb`; `_mmid_k` and `_bsstep_k` taking the derivative as a flag (atmosphere or envelope; Numba does not pass Python functions cheaply), `ratext`'s tableau (`x`, `d`, `fx`) passed in; `envint` calling `_bsstep_k` once a step. What the wrappers would write back after each step: the last derivative call's module scalars (`atmprt_mod`, `envprt_mod`, `pulse2_mod`), `esac06.finish` of the last EOS call, `scveos_mod`'s `idtscv` and `idp`, and the messages, in order (eqstat2's flags, collected per call). The EOS side now exists: The `eqstat2` block's chain runs compiled end to end as `_eqstat2_k` in `eqstat2.py`, its module state in Numba structrefs (`esac06.EosState`, `eqstat2.Eq2State`; above, Nov 14, 2026: `eqstat2`'s chain, and the call overhead), which `_qenv_k` and `_qatm_k` would call (through `eqstat`'s dispatch); it was finished only as this group ended, so the chain is left for a next step; at the EOS kernels' 2–3 times gfortran, the envelope would cost about 6–9 s of the run instead of 29 s (an estimate from gprof's 2.9 s, not measured).

### How the tests were run

`python -m pytest tests/test_envelope.py` from `build/test-cwd-g2/` (Numba path by default where it runs, as above): 24 passed, 9 min 42 s, peak memory 0.7 GB (the 16 routines on the ten models, the 5 of model 151 each in a subprocess, the per-model tables, and the two controls). The earlier three-path runs (f2py, plain, Numba) took about 34 minutes. `python tests/test_envelope.py [names] [--m151]` prints the table of differences above, side by side.

### For `record_calls.py` (not changed here)

1. **Adjustable-size arrays** (group 1's finding 1, met again): f2py makes `NV` of `ratext` an optional last argument, so `replay()`'s positional call fails (`(shape(yest, 0) == nv) failed`); the test calls `ratext` by keyword.
2. **Routines with an `EXTERNAL` argument** (`bsstep`, `mmid`) cannot be built by `build_f2py.sh` (f2py needs a callback signature); `record_calls.py build` then fails for them. A fix: give f2py a `use <stem>__user__routines` block for the callback (the derivative routine's signature), or record such routines without their f2py extension (the recording is the reference; f2py only checks the dump).
3. **The sandbox opens every `iounits_mod` unit for writing,** including the units a routine reads (`IcondOpacP`, `IFIRST`); the test's subclass is described above.
4. **Hidden state across calls** (`eqsaha`, `envint`): a replay of a single call cannot match the run where SAVE'd locals carry over; the sequence comparison above (f2py and pyrec each from their initial state, the same calls in order) is one answer, worth a helper in `record_calls.py`.

### Open

- The envelope integration as one compiled chain (below, under the timings), not done.
- `bsstep` and `mmid` tested only inside `envint`.
- Untested paths: `tpgrad`'s spots (`SPOTF` ≠ 0, which the kernel sends to the plain code) and its two stops; `qatm`'s `KTTAU` 1 and 2; `rscale`'s core-mass rescaling and `starin`'s rotation (the libmvec loops there); `getyrec7` (the YREC7 model format).
- `getyrec7.py` has `getmodel2.py`'s former number reading (fix 2), not fixed here.
- **`eqscve.py` should switch to this group's kernels:** replace its own `_kspline_nb` and `_ksplint_nb` by `from pyrec_oop.utilities.kspline import _kspline_nb` and `from pyrec_oop.utilities.ksplint import _ksplint_nb` (the same signatures, `(x, y, y2)` and `(xa, ya, y2a, x) -> (y, stop)`, and the same operations, the powers by products; not edited here, the file being in the `eqstat2` block).
