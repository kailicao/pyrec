# Speed

What is measured: pyrec's time on YREC's test-suite cases against the Fortran's, each case run by both, started together so that both see the same load, every output file checked identical. The tools are in `bench/` ([bench/README.md](../bench/README.md)); from the repository's folder, after a survey (a run of every case against the Fortran's, `bench/survey.sh`) has filled Numba's cache, and with nothing else running:

```bash
bench/timing.sh                          # the speed table: the 49 cases the Fortran finishes
bench/profile.sh Test_solarGS98_yaleeos  # where one case's time goes, by routine group
```

**The latest result** (Dec 3, 2026, on a node of OSC's Cardinal cluster with nothing else running on the job's 16 cores but the table's own runs: 4 pairs at once, each pair the Fortran and pyrec started together on one case, text output, a warm cache): Over the 49 cases the Fortran finishes, pyrec took 5,204 s against the Fortran's 5,711 s, 0.91 of its time; case by case 0.78 to 1.75 (median 0.93), faster than the Fortran in 32 cases, with every file identical. A run into an empty cache first compiles for about 76 s.

## The speed table

| | pyrec | the translation alone |
|---|---|---|
| All 49 cases together | 5,204 s against 5,711 s: 0.91 | 4,996 s against 5,692 s: 0.88 |
| Median, range | 0.93, 0.78 to 1.75 | 0.90, 0.69 to 1.33 |
| Faster than the Fortran | 32 cases | 39 cases |
| Files | every file identical | every file identical |

pyrec is the package as this repository holds it; the translation alone is the translated routines run file for file, without the families, timed beside it in the same conditions. The Fortran's own total moves with the node's load (5,738 s and 8,332 s in runs beside other work); here it was 5,711 s and 5,692 s, and seconds are whole seconds as the runs report them, so a short case's ratio is coarse.

- **The repeats, one pair at a time,** on four cases: the solar model with the Yale EOS, the 1 M☉ model to the end of the main sequence, a horizontal-branch model at [Fe/H] = −0.75, and the solar model with settling. Each pyrec run took within 3 s of its time at 4 pairs at once, and each Fortran run within 2 s, so the 4 pairs did not slow each other measurably.
- **What the families cost.** pyrec took longer than the translation alone in 46 cases and the same time in 3, a median of 3 s more, from 1 to 4 s in the cases under 30 s to 9 to 18 s in the five longest (208 s, 4%, over the 49). Profiled on three cases (`bench/profile.sh`), the difference is a fixed part and a part per step. At the start, finding the files each generated chain depends on parsed the same source files 240 times; `gen.py` parses each file once, which brings the first `chains()` from 1.16 s to 0.54 s. Per step, the `Model`'s stages and the solver's own Python take more than the plain routines they correspond to: in the 9 M☉ case to the horizontal branch, 23.1 s against 11.3 s, about 2% of its 494 s. In the shortest cases those seconds weigh most: pyrec's highest ratio, 1.75, is a 0.3 M☉ ZAMS case of 7 s against the Fortran's 4 s.
- **The start of a run.** Python with NumPy and Numba imported takes 0.4 s, and pyrec's whole import 0.6 s; samples of the two shortest cases put about 0.5 s in imports and 0.5 s in loading the cached kernels, so about 1 s of a 4 to 11 s run is start-up. Every case of 20 s or more is at 1.05 or below at the speed search's end (below).
- **The ZAMS case alone,** on the node with nothing beside it: 176 s into an empty cache (compiling), then 11 s; the Fortran 21 s in its recorded run.

The sections below record the speed work, for developers: the search, then the measurements behind the design.

## The speed search

The search went idea by idea: tests until no change gave a significant gain, then a search of the web for ideas, then tests again, until every idea that fits had been tried or set aside. Its rule: Whether it is done is defined by whether everything that fits has been tried, not by whether Python beats the Fortran; what does not fit pyrec but may fit other projects is listed apart. The same computer and method as the table above, but 8 pairs at once.

**What it changed,** in four changes, each byte for byte:

1. `putmodel2`'s table kernel writes an exponent of three digits and goes on after a shell it cannot write, instead of sending the whole table to the slow path (the helium-burning cases).
2. pyrec's kernels are compiled without Numba's test for an index counted from the array's end (`pyrec/support/accel.py`, `_index_as_fortran`).
3. The rotation's and the mixing's remaining plain loops are small kernels or whole-array operations (`seculr`, `eq2mod`, `checkj`, `dcoeft`, `mixgrid`, `hpoint`, `getw`, `rotmix`, `mix`, `codiff`, `crrect`, and in the package the shear limit, the mean molecular weight, and the solver's copy loops).
4. A kernel's copy inside the module of a kernel that calls it is private to that module, so that LLVM drops unused arguments, passes the rest in registers, and inlines more (`pyrec/support/accel.py`, `_private_callees`).

| | Before | Changes 1 and 2 | All four changes |
| --- | --- | --- | --- |
| pyrec's time over the Fortran's, case by case | 1.06–2.33, median 1.41 | 0.94–2.25, median 1.25 | 0.75–1.38, median 0.91 |
| All 49 cases together | 7,884 s against 5,726 s: 1.38 | 7,312 s against 6,044 s: 1.21 | 5,158 s against 5,738 s: 0.90 |

| Case | Fortran, s | pyrec before, s | pyrec after, s | Ratio after |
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

At the search's end, pyrec was faster than the Fortran in 33 of the 49 cases, and every case of 20 s or more was at 1.05 or below; the ratios above 1.05 were in five cases under 12 s, where the start of a run weighs most. Where the time went, measured with `perf` on the same cases: Before change 4, the equation of state itself was already as fast in pyrec as in the Fortran, and the excess was in the routines that call it, each call writing every array's seven values to the stack. After the changes, the generated chains' cache digest covers only the files a chain reaches, the start-of-step State is copied in place, and the start of a run was cut further (ideas 23 to 27 below).

**The checks of the search's code** (an empty Numba cache): the ZAMS case, all 51 cases of YREC's test suite, and the 9 made-up cases identical to the Fortran's; the full test suite with no failing test; `ruff` clean. With Numba's bounds check on (`NUMBA_BOUNDSCHECK=1`), the ZAMS case and all 51 cases ran to their ends with identical files, after change 2 alone and after all four: No kernel on these paths indexes outside its array.

### Before the search

The rounds before it, on the same computer, gave pyrec the kernels the search started from:

- **Starspots, neutrino losses, and the helium-burning opacity in kernels; a faster writer of the model file; the rotation routines in kernels in two rounds** (GETROT's and FPFT's chains, VISCOS, and COEFFT's kernel serving rotating runs; then MIXCOM, VCIRC, SETUPV, ROTGRID, MIDMOD's loops, ROTMIX's burning, GETQUA, TRIDIA, GETGRID, and PHYSIC's first step as a chain). The three 3 M☉ giants with rotation went from 13 to 17 times the Fortran (one of them capped unfinished at over 16 times) to 1.4 to 1.6 times.
- **The envelope's pulsation output** kept inside `envint`'s two loop kernels and written after them (with LPULSE, the 12 solar namelists, the loops had run step by step); `crrect`'s copy of the composition as one assignment.
- **The model file's shell table** written by a kernel, `_format60_nb`, as bytes, all of a model's records with one call ([checks/replays-setup-output.md](checks/replays-setup-output.md)).
- **Settling:** `microdiff_etm`'s body as a kernel compiled from the same source, `microdiff_setup`'s two loops over the shells as a kernel (libmvec's `exp` on the pairs, as gfortran's code), and `microdiff`'s copy loops as slice assignments.
- **Rotation's plain loops** that only copy or evaluate one expression per shell, on whole arrays, the same operations in the same order: in `midmod`, `getw`, `codiff` (LCODM off), and `checkc` (whose scan for an abundance outside [0, 1] is skipped by one test where there is none).
- **`vcirc`'s kernel where IMU = 3:** `vcirc` had stayed plain Python there, since its CC is then a division by TKHS = 0; the kernel gives the same infinity or NaN as NumPy's values do. `Test_m2p0_feh+0p0_vzams150_DRIES2_TAMS` went from 2.04 (202 s, with about 49 s in `vcirc` by a py-spy sample) to 1.63 (161 s).

Over the 49 cases, these rounds' last part took pyrec from 9,038 s against 5,723 s (1.58; case by case 1.24 to 2.50, median 1.58) to 7,884 s against 5,726 s (1.38), the "Before" of the search.

### Every idea

An idea from the project itself has "own" as its source.

| # | Idea | Source | Tried? | What it gave, or why not |
| --- | --- | --- | --- | --- |
| 1 | Whole loops inside one compiled function, to cross the boundary between Python and compiled code less often | https://www.kdnuggets.com/3-numba-tricks-for-python-runtime-optimization | yes | pyrec's large loops already are; the profile found the plain loops left, and change 3 above compiles them |
| 2 | The model file's table: no fallback of the whole table for one field | own (the profile of all cases) | yes: change 1 above | 229 s to 204 s in a helium-burning case; 23 to 33 ms a table down to about 5 ms |
| 3 | Kernels compiled for another CPU (`NUMBA_CPU_NAME`: generic, x86-64-v2, Haswell, Skylake) | https://numba.readthedocs.io/en/0.56.1/reference/envvars.html | yes | no gain (23 to 24 s against 23 s); not kept |
| 4 | LLVM's level 2 (`NUMBA_OPT=2`) | same page | yes | no gain; not kept |
| 5 | No loop vectorizing (`NUMBA_LOOP_VECTORIZE=0`) | same page | yes | no gain; not kept |
| 6 | No test for a negative index | https://numba.discourse.group/t/how-to-turn-off-wraparound/1607/2 and the pages beside it | yes: change 2 above | about 8% (the solar model 119 s to 110 s) |
| 7 | Unsigned index variables, the maintainers' suggestion for idea 6 | https://numba.discourse.group/t/uint64-vs-int64-indexing-performance-difference/1500 | no | every index expression of every kernel would change, and unsigned with signed arithmetic gives floating point in Numba; idea 6 reaches the same code without touching the kernels |
| 8 | Fewer cached kernels and signatures, for the loading time at a run's start | https://numba.discourse.group/t/understanding-initial-execution-delay-in-numba-cached-functions/2783 | fits; not tried; left to future work | Loading the cached kernels takes about 0.5 s of a run; fewer kernels would mean fewer files of Numba's cache but the same code to load, and the gain is at most that half second in the five short cases |
| 9 | Avoiding named tuples of arrays as arguments from Python | https://numba.discourse.group/t/passing-namedtuple-to-a-jitted-function-is-slow/1303 | measured only | the Python lines that build and pass them are under 0.1% of the samples; no change |
| 10 | A temporary array avoided in a helper (what halved one user's time against gfortran) | https://numba.discourse.group/t/comparison-between-numba-and-fortran-code/2323 | not applicable so far | pyrec's kernels are compiled without Numba's memory manager (`_nrt=False`), so they allocate nothing |
| 11 | One table of the arrays' addresses instead of 30 array arguments between kernels | own (`perf` by kernel; a small test) | in a small test only | 67 ns a call against 103 ns; in pyrec it would change every kernel's signature: weighed against idea 12 first |
| 12 | Array arguments marked as not overlapping (`noalias`), as a Fortran compiler assumes | https://arxiv.org/pdf/1810.04413, https://numba.discourse.group/t/how-do-i-specify-that-arguments-are-noalias-within-numba/1014 | yes (twice; the first trial, with Intel's SVML on by a mistake in its setup, is void) | files identical on four cases; no gain that stands out of the node's load (38 s against 32 s, 154 against 162, 208 against 226, 253 against 246); not taken, since the assumption is unchecked for pyrec's kernels and a wrong one fails silently |
| 13 | Faster formatting of floats in Python | https://discuss.python.org/t/faster-float-to-string-conversions/107397 | no | pyrec's large tables are written by a kernel of its own; the rest of the formatted output is small |
| 14 | Lazy or fewer imports at a run's start | https://peps.python.org/pep-810/ | no | Measured: about 0.5 s of imports in a run, most of it NumPy and Numba, which every run needs; lazy imports would not remove them |
| 15 | One structure (a StructRef) holding the arrays, in place of many arguments | https://numba.readthedocs.io/en/stable/extending/high-level.html | no | superseded by idea 19, which held (change 4 above) and needs no change of the kernels; in the table below with idea 11 |
| 16 | `fastmath` | https://numba.readthedocs.io/en/0.64.0/user/performance-tips.html | no | it lets the compiler reorder floating-point operations, so the results would no longer be the Fortran's bits (bit for bit with the Fortran, for now) |
| 17 | Intel's SVML for the math functions | same page | no | other values in the last bit than glibc's functions, which the Fortran calls; tried and withdrawn for that reason |
| 18 | Kernels compiled ahead of time (`pycc`, PIXIE) | https://numba.readthedocs.io/en/0.62.0/user/pycc.html | no | `pycc` is being retired and does not cover what the chains use; PIXIE's state is unknown; the cache already removes compiling from all runs but the first |
| 19 | Callee kernels linked into a caller made private to it (LLVM's internal linkage), so that LLVM may drop unused arguments, pass the rest in registers, and inline more | own, from Numba's source (its note points to https://github.com/numba/numba/pull/890) | yes: change 4 above | a 1 M☉ case 19 s against 25 s (the Fortran 16 s), files identical; in a small test, a call with 30 array arguments 114 ns against 177 ns |
| 20 | `forceinline` (LLVM's always-inline) on the small hot kernels | https://numba.readthedocs.io/en/0.65.0/developer/inlining.html | yes | 79 s against 80 s and 118 s against 119 s, files identical: within the noise; not kept |
| 21 | Hot calls from Python through a C pointer (`cfunc`) instead of the dispatcher | https://numba.readthedocs.io/en/stable/user/cfunc.html | yes | 2.7 µs a call against the dispatcher's 2.0 µs; not kept |
| 22 | Ahead-of-time compiling (`numba.pycc`), so that a run need not import Numba or load its cache | https://numba.readthedocs.io/en/0.65.0/reference/aot-compilation.html | no | Marked for deprecation; it builds code for the CPU's family, not its model, and needs every signature given; the generated chains and the families' kernels would have to be compiled for each choice of families |
| 23 | The generated chains' digest over only what a chain reaches | own | yes | an edit elsewhere: 13 s against 101 s for the next run; kept |
| 24 | The start-of-step State copied in place | own (the profile of the package) | yes | 273 µs against 1,198 µs a step, about 0.5% of a run; kept |
| 25 | The chains' reach parsed once a process (`gen._imports_from`), in place of 240 parses of the same files | own (a profile of the package) | yes | the first `chains()` 0.54 s against 1.16 s, about 0.6 s less at every run's start; files identical; kept |
| 26 | The bridge's modules and field kinds resolved once a process | own (a cProfile of the solar model) | yes | the bridge's group 0.44 s against 0.27 s (the solar model) and 1.58 s against 1.02 s (the 9 M☉ case); files identical; kept |
| 27 | The defaults' map of YREC's names to the State's fields worked out once a process | own (the same cProfile) | yes | the map cost 0.38 s under the profiler before the change; the time after: not measured; files identical; kept |
| 28 | A warm-up of Numba's cache before the first run, with the signatures of all 51 cases | own | yes | kept as an optional script, `scripts/warmup.py`, for both: a warm-up of 81 to 83 s (pyrec) or 74 to 75 s (the translation alone) saves 78 to 113 s or 89 to 125 s on each first run, its own time included; files identical |
| 29 | Numba's `error_model` and `boundscheck` settings | the search; https://numba.readthedocs.io/en/0.56.1/reference/envvars.html | already so | pyrec compiles its kernels with `error_model="numpy"` and `boundscheck=False` (`pyrec/support/accel.py`); the bounds check was turned on only to check change 2 above |
| 30 | The envelope's pulsation text, written from Python | own (py-spy) | looked at only | 3% of the solar cases in py-spy's samples; no change; the gain of a change: not measured |
| 31 | The readers of the text tables | own (a profile of the package) | looked at only | their share of a run and the gain of a change: not measured |

### Ideas that do not fit pyrec, but may fit other projects

Each idea with its source, why it does not fit here, and where it may fit. pyrec's constraints that rule them out are bit-for-bit agreement with the Fortran, kernels that carry state from one point to the next, and runs that are many and single-threaded.

| Idea | Source | Why not here | Where it may fit |
| --- | --- | --- | --- |
| `fastmath` (row 16) | https://numba.readthedocs.io/en/0.64.0/user/performance-tips.html | It lets the compiler reorder floating-point operations, so the results leave the Fortran's bits. | A code checked against tolerances rather than bits, with long reductions or loops that vectorize. |
| Intel's SVML for the math functions (row 17) | same page | Its values differ in the last bit from glibc's, which the Fortran calls. | A code with many `exp`, `log`, or `pow` calls in vectorizable loops, and no bit-for-bit reference. |
| Array arguments marked as not overlapping, `noalias` (row 12) | https://arxiv.org/pdf/1810.04413, https://numba.discourse.group/t/how-do-i-specify-that-arguments-are-noalias-within-numba/1014 | The assumption is unchecked for pyrec's kernels, a wrong one fails silently, and the trial showed no gain above the node's load. | New kernels written with no overlapping arguments by design, where a Fortran-like vectorizing matters. |
| Unsigned index variables (row 7) | https://numba.discourse.group/t/uint64-vs-int64-indexing-performance-difference/1500 | Every index of every kernel would change, and mixing unsigned and signed integers gives floating point in Numba; leaving out the negative-index test (row 6) reaches the same code. | Kernels written from scratch, whose indices can be unsigned from the start. |
| Parallel loops (`prange`) | https://numba.readthedocs.io/en/stable/user/parallel.html | `coefft`'s points carry the Saha solver's guess from one to the next, so a parallel loop changes the bits (below). pyrec is also run as many single-threaded runs side by side. | A code whose loop iterations are independent and whose runs are few and long. |
| Kernels compiled ahead of time (`pycc`; rows 18 and 22) | https://numba.readthedocs.io/en/0.62.0/user/pycc.html, https://numba.readthedocs.io/en/0.65.0/reference/aot-compilation.html | Marked for deprecation, it needs every signature given, builds for the CPU's family only, and would have to be redone for each choice of families; the cache already removes compiling from all runs but the first. | A small, fixed library shipped to machines without Numba. |
| One structure (a StructRef) or one table of addresses for the many array arguments (rows 11 and 15) | https://numba.readthedocs.io/en/stable/extending/high-level.html; own (a small test: 67 ns a call against 103 ns) | Every kernel's signature would change, and private callees (row 19) gave the same gain with no change to the kernels. | A new code designed around a few state structures from the start. |
| Faster float formatting in Python (row 13) | https://discuss.python.org/t/faster-float-to-string-conversions/107397 | pyrec's large tables are already written by a kernel; the rest of its text output is small. | A code whose output is mostly formatted text written from Python. |
| Lazy imports at start-up (row 14) | https://peps.python.org/pep-810/ | A run's 0.5 s of imports is mostly NumPy and Numba, which every run needs. | Command-line tools whose subcommands need different heavy modules. |
| Calls from Python through a C pointer (`cfunc`; row 21) | https://numba.readthedocs.io/en/stable/user/cfunc.html | Slower than the dispatcher from Python (2.7 µs against 2.0 µs a call). | Kernels called from C or Fortran libraries as callbacks (an integrator's or a solver's). |
| A temporary array avoided in a helper (row 10) | https://numba.discourse.group/t/comparison-between-numba-and-fortran-code/2323 | pyrec's kernels are compiled without Numba's memory manager (`_nrt=False`), so they allocate nothing. | A Numba code whose helpers allocate temporary arrays inside hot loops (the source's case halved its time against gfortran). |
| Another compiler for the kernels: Pythran | https://arxiv.org/pdf/1807.01775 (Numba's loops slower than Fortran's and Pythran's) | pyrec is designed in Python with Numba, and moving its kernels to another compiler is outside the speed search. | A Python code whose kernels are plain loops over NumPy arrays and whose choice of compiler is still open. |
| Another language: Julia | https://arxiv.org/pdf/2504.17762 (a spectral synthesis code with Numba kernels 2 to 10 times slower than a Julia code) | pyrec is designed in Python with Numba, as a Python version of YREC. | A new code not tied to Python. |

## The measurements behind the design

These were measured on the first computer (an Intel i7-1165G7, gfortran 13.3.0, Numba 0.68.1; [checks/whole-runs.md](checks/whole-runs.md), The computers), mostly on the ZAMS case or on calls recorded from it, often while other jobs ran, so the ratios within one measurement are what to read. Each is kept because a design choice rests on it.

### The compiled chains

**A call from Python costs more than the Fortran's whole call,** so the hot paths are chains of kernels compiled end to end, each called once from Python for a whole loop. Measured on the first kernels, each called from Python on its own:

| Routine | Fortran | Numba, the kernel alone (a compiled loop) | Numba, called from Python |
| --- | --- | --- | --- |
| `eqstat2`, the 8,963 calls of model 23 | about 5.1 µs (inferred from `oeqos06`'s 4.76 µs and gprof) | 13.14 µs | 25.0 µs (27.7 µs through `eqstat`) |
| `getopac`, every call of model 150 | 0.54 µs | 1.55 µs | 7.8 µs |

A kernel with `eqstat2`'s signature (57 scalars and two structures, 28 values returned) cost 4.6 µs a call with an empty body. `tpgrad`'s kernel took 40 arguments, whose dispatch cost about what the plain body did (2.6 µs against 3.0 µs). The envelope shows the gain: `envint` called each step's derivative from Python at 9.9 times the Fortran; with one kernel call a step it stayed at 8 to 10 times, its time going to Numba's dispatch of about 30 arrays at each of about 130 steps a call; with each integration loop one kernel call, 2.1 to 3.6 times (about 3 at the median), and 12.1 ms a call after the work on reference counting (below), against 9.0 to 15.3 ms for the Fortran called through f2py.

**How the arguments are passed,** measured on a trivial kernel (2 × 10⁵ calls): 40 array arguments cost 4.0 µs a call; a tuple of the same arrays 5.1 µs (Numba types a tuple element by element, in Python); a `jitclass` holding them 0.8 µs, but its kernels cannot be cached on disk (its type carries an address, so every process recompiles them); a `structref` 1.2 µs; one float argument 0.2 µs. A structure inside the chain's context tuple defeats Numba's fast fingerprint of the arguments, so the dispatcher typed the whole context in Python: A trivial kernel taking the EOS's arguments cost 29.2 µs a call with the structures, 7.4 µs with named tuples. A structure's fields cannot be read in a kernel without reference counting, either. So the EOS chain's state is passed as named tuples (`esac06.EosTuple`, `eqstat2.Eq2Tuple`, the same arrays and field names as the structures they followed), and no structure is built in a run: The structures' constructors (0.50 s and 0.40 s) were the only compiling left in a warm run, since Numba does not cache them. A named tuple defined in an imported module, as pyrec's are, loads from the cache; one defined in the script run as `__main__` is recompiled in every new process. A named tuple costs more a call from Python (1.1 µs against 0.4 µs for the same four fields as separate arguments, 100,000 calls).

**One compiled chain per model iteration, measured and not built.** Every call of a kernel from Python was counted and timed during a warm run: about 16 crossings a model belong to the iteration (`coefft`'s kernel 4.2, `hsolve`'s and `crrect`'s two loop kernels 3.4 each, `envint`'s loops 2), 17,182 in the whole run. A crossing cost 9.5 µs for `_coefft_nb`, 0.2 to 0.3 µs for `hsolve`'s and `crrect`'s, and 289 to 304 µs for `envint`'s two loops (their context typed in Python, before the named tuples). The iteration's Python, crossings included, was about 0.5 s of a 32 s run. A chain over `crrect`'s iteration would have saved at most 1.5% and would have had to compile `crrect`'s and `surfbc`'s text output and `envint`'s stops in a third nesting level, so it was not built. Built instead, where the Python did cost time: `main.step`'s three loops over the shells as utilities with kernels (`step_save_comp`, `step_first_guess`, `step_store_rates`; the first guess keeps the Fortran's own test, `not (not LNEWS or DELTS <= 0)`, so that a NaN takes the same branch), 0.84 s to under 0.05 s; `gettau`'s two copy loops as kernels with libmvec's `exp`, 0.51 s to 0.02 s.

**Calls between kernels,** measured on `osplin`'s chain (31,992 evaluations): split as pyrec has them, 145 to 147 µs; merged by hand, 69 to 94 µs; split with `inline='always'` on the small functions, 77 to 78 µs; all bit-identical. In the LLVM IR every kernel-to-kernel call site stays a call. For the envelope this costs little (a derivative call is 25 to 40 µs); it matters for chains of tiny functions called millions of times (`osplin`'s: 6.1 million calls each of `cases`, `choose`, and `spline`). So `inline='always'` is set on the small kernels of the structure, the evolution, and the EOS and opacity chains (`quadeos06`, `t6rinteos06`, `gmass06`, `interp`, `intrp2`, `kspline`, `ksplint`, `condopacp`, and others). On `osplin`'s chain with 4,000 intervals (32,000 points): 246 µs inlined against 281 µs, less than the 1.6 to 2.1 times measured with 8 points an interval. Not set on the chains' other callees: A derivative call takes 25 to 40 µs, where a call's few nanoseconds do not show.

**COEFFT's calls at each point, measured again (Dec 17, 2026).** COEFFT's kernel makes one EOS and one opacity call a point, with nothing computed twice. On 200 models of the 9 Msun TAHB case (`Test_m9p0feh+0p0GS98_base_TAHB`, about 1,000 points, 4.9 ms a call), a run with the EOS family calling YREC's EOS twice at each point, and one with the opacity family doing the same, measure the families' share. The EOS is about 3.1 ms of the 4.9 (62%, about 3.1 µs a point), the opacity 0.8 ms (17%, 0.8 µs a point), and the rest of the kernel 1.0 ms. The EOS's 3.1 µs is below the Fortran's 5.1 µs a call in the table above, which was measured on other points (the solar case's model 23). The opacity's 0.8 µs is above the Fortran's 0.54 µs. The changes that would keep the bits leave little:

- The table searches start from the previous point's indices (the EOS's `opal_k3`, `opal_l2`; condopacp's HUNT guesses).
- condopacp's interpolation weights in ρ are the same in its 24 calls a point, but the helpers are pure and compiled into the kernel, where LLVM's common-subexpression pass computes identical arithmetic once.

So the gain would be under 2% of COEFFT. A change to the interpolations' order of operations would change the bits. In the examples' three slowest cases, COEFFT is 69% to 72% of the run, and pyrec takes 0.85 to 0.87 of the Fortran's time (444, 480, and 524 s against 512, 563, and 613 s).

### Reference counting

**The EOS kernels' gap to gfortran was Numba's reference counting, not the arithmetic.** Every call between kernels that passes an array makes Numba's runtime increment and decrement the array's count, each an atomic instruction; `esac06`'s kernel passes about 30 arrays to `t6rinteos06`, `gmass06`, and `radsub06`, is called with 30, and its LLVM IR held 43 `NRT_incref` and 199 `NRT_decref` call sites. The other suspects were not the cause: The small utilities were already inlined by LLVM, every array is C-contiguous, and bounds checks are off.

`python scripts/bench_eos.py`: each kernel called from a compiled loop over the recorded calls against the Fortran routines called by a Fortran driver linked to the `-O3` objects, on the same inputs and module state, a checksum showing both did the same work; µs a call, warm, best of several repeats, before and after interleaved:

| Kernel (calls) | Fortran | With reference counting | Without | With / Fortran | Without / Fortran |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oeqos06`, 10 models (378) | 3.05–3.20 | 7.75–7.85 | 3.22–3.23 | 2.45–2.47 | 1.05–1.11 |
| `oeqos06` + `eqbound06`, model 150 (3,726) | 2.81–3.00 | 7.95–8.01 | 3.16–3.20 | 2.67–2.83 | 1.08–1.09 |
| `esac06`, 10 models (1,503), through its structure | 0.52–0.55 | 1.20–1.24 | 0.76–0.78 | 2.25–2.28 | 1.42–1.49 |
| `eqstat2`, compiled end to end, model 23's first 3,000 calls | 4.71–5.42 | 12.6–13.1 | 8.27–8.30 | 2.65–2.78 | 1.53–1.73 |

`esac06` kept 1.4 to 1.5 times only at its entry from a caller with reference counting; called with its arrays from a loop without it, 0.58 µs against the Fortran's 0.56. With `kspline`'s work array passed in, `eqstat2`'s kernel took 5.32 µs against the Fortran's 4.91 (1.08 times).

So every kernel is compiled without reference counting (`_nrt=False`), which a kernel allows only if nothing in it allocates: Work arrays are passed in (the opacity kernels' rows of `getopal95._wk`, `kspline`'s row of `eqscve._ew`, `rates`' three arrays per call as rows of one work array). Every kernel sets it, not only the top ones: A kernel compiled without reference counting compiles a callee that does not set it the same way only if that callee's signature is not yet compiled. On small kernels, a callee first called from Python kept one increment, and none when the caller without reference counting came first; which comes first depends on the order of calls in the process and on the disk cache. Such a change is tested on an empty cache: `_nrt=False` on `eqscve`'s kernels first failed to compile on an empty cache ("Only accept returning of array passed into the function as argument"), since `kspline`'s kernel allocated, while the quick tests had passed on a cache that held `kspline`'s earlier compiled code.

**The audit** (`scripts/numba_audit.py` over a whole run on an empty cache): Reference counting went from 11,661 increment and 25,428 decrement sites (and 338 allocations) to 316, 754, and 6 once the envelope's, the opacity's, `coefft`'s, and the EOS kernels were compiled without it, and then to 0, 0, and 0 in all 158 overloads once the once-a-model kernels followed (`mix`'s burning chain, `rates`, `deutrate`, `kemcom`, `simeqc`, `eqburn`, `dburn`, `hpoint`'s chain, `liburn`, `lirate88`). Before, every call between the envelope's kernels passed the chain's context (about 100 arrays in nested tuples), each array counted on entry and released on exit. On the warm ZAMS run, `envint`'s loops went from 27.3 ms to 12.1 ms a call and `coefft`'s kernel from 5.55 ms to 3.70 ms (under the Fortran's 4.5 ms); `mix`'s call fell from 889 µs to 421 to 615 µs.

**Six signatures instead of the named tuples** (the two EOS structures as top-level arguments of `_step_k`, `_bsstep_k`, `_mmid_k`, `_deriv_k`, `_qenv_k`, and `_qatm_k`) were not built, settled by the measurements above (an inference, not a measurement of the alternative): These kernels and every EOS kernel reading the structures would keep reference counting, and at best match the named tuples with it, 19.7 to 20.7 s for the warm run against 14.0 to 14.7 s with the chains compiled without it.

### Numba's options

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

pyrec's `accel.njit` sets `error_model='numpy'` and `boundscheck=False` for every kernel, takes options (`@accel.njit(inline='always')`, `_nrt=False`), an option given overriding the common one of that name, and caches on disk. A kernel cannot read or write a module-level array: Numba freezes a module-level name as a constant when it compiles, and does not compile a write to one (a TypingError), so the module state is passed in and written back by the routine. On the first computer, neither `NUMBA_CPU_NAME=generic` nor `NUMBA_OPT=max` changed the warm time of the ZAMS case (medians 9.64 to 10.24 s for the default and both settings), every output identical. Hoisting loads by hand in `esac06`, `t6rinteos06`, `op952d`, `op953d`, and `coefft`'s kernel, each change byte for byte, was no faster beyond the runs' spread (`esac06`'s about 2% in 9 rounds of 10, not confirmed); every array a kernel receives in the run is already C-contiguous, except one column of `eqscvg`'s work array.

### One thread

**`coefft`'s points are not independent,** so pyrec runs on one thread, as YREC does, and sets no thread count. A harness reset, at every point, a chosen part of the state carried from the previous point, and ran the whole ZAMS case. Resetting the opacities' saved state, `ksaha`, `qdt`, and `qdp`, or the EOS's work arrays keeps every output as the reference; resetting `eqsaha`'s saved Newton guess (`gs.ssv`: E, SAHEX1, SAHEX2, DATA 0.1, 0, 0) does not: The run takes 1,120 calls of `coefft` instead of 1,121. With everything but `gs.ssv` reset at every point, the whole run (40 min under the harness; 642,052 points) is as the reference. The guess is used at the points below TSCUT (54,675 of the 82,200 in the first 150 calls), and Newton's absolute tolerance of 1e-9 lets a different start end at a different iterate. It is a warm start by design (`eqsaha.f` lines 53–55; the question on its map page). A parallel loop that keeps the bits would need a serial pass of the Saha iterations to seed each point. Beside it, the code carries other state from point to point: Below `TCUT(1)`, `engeb` reads the values it saved at the last point above (a suspected bug on its page); `getopal95`'s `LSHIFT` is read before it is set (a suspected bug); the stencil guesses of `getopal95`, `getalex06`, `condopacp`, and the EOS start from the previous point's. The envelope's integration is sequential (each step from the last, and each of the 410 calls from `envint`'s saved step).

Checked on small kernels, for a later parallel loop: `prange` compiles with `_nrt=False` and loads from the disk cache in a new process, with the thread count changed at run time by `numba.set_num_threads` (4, then 2, the same results); a per-thread work array indexed by `numba.np.ufunc.parallel._get_thread_id()` makes the kernel uncacheable ("uses dynamic globals"), while `numba.get_thread_id()` caches. Saha's share of `coefft`, for scale: The 222,381 calls of `eqsaha` inside `coefft`'s chain, recorded from a whole run and replayed through the kernel (each result identical bit for bit), took 0.16 s of `coefft`'s 3.21 s in a profiled warm run, about 5% (1.5% of the run), a lower bound, since the replay keeps the routine hot in the cache.

### The warm run

The ZAMS case on the first computer, with a warm cache, as each part of the design came in (one or a few runs each, the machine's load noted where it was measured):

| Code | Warm run | Conditions |
| --- | --- | --- |
| the first whole run with Numba | 39.8 s | one run |
| the output's table formatted column by column and written in one call; the evolution's loops, inlining, and `main.step`'s and `gettau`'s kernels | 24.3 s | one run, machine busy |
| the EOS kernels without reference counting, `kspline`'s work array | 18.1–18.5 s | three runs, quiet machine |
| the envelope's, the opacity's, and `coefft`'s kernels without reference counting | 16.7–19.1 s | three runs, load 1.4–2.0 |
| no structures built; `readcoeos06`'s fill | 14.0–14.7 s | three runs, load 1.2–1.4 |
| `readcoeos06`'s rows | 13.2–14.8 s | six runs; the last three at load 1.5 or under |

The warm run's peak was 0.27 to 0.29 GB throughout, and every run's outputs were as the reference. Where its 14.0 s went (`scripts/profile_run.py`): `envint` 4.94 s (12.1 ms a call), `coefft` 4.14 s (3.70 ms a call), `putmodel2` 1.53 s, `readcoeos06` 0.66 s, cache loading 0.43 s, imports 0.29 s, `setscv` 0.22 s, `mix` 0.18 s, `stitch` 0.16 s, `hpoint` 0.15 s, `crrect` 0.14 s, `wrtout` 0.14 s, `viscos` 0.11 s.

**With binary tables and recorded output** (`PYREC_IO=npy`), one profiled warm run each way: the setup's group from 1.38 s to 0.35 s (`readcoeos06` 0.75 s to 0.04 s), the output's from 2.45 s to 0.08 s (`putmodel2` 2.26 s to 0.02 s); the hashes of the seven table files are kept in an index (0.3 ms a run, against 16 ms to hash them each time); the output NPZ is 30.7 MB a run, converted in 2.3 to 3.3 s (8,820 events). On the quiet machine, five rounds alternated: medians 9.54 s for the Fortran, 10.35 s for pyrec with binary input and output, 12.52 s with text; round by round the binary path 0.95 to 1.30 times the Fortran (median 1.06), the text path 1.30 to 1.60 times (median 1.36); peaks 25 MB, 330 MB, and 253 MB. Binary tables and text output are the defaults.

**At start-up:** Numba's BLAS check, which imports SciPy's linear algebra, is skipped at import (`accel._skip_blas_check`; `PYREC_BLAS_CHECK` restores it): 0.09 s (minimum) to 0.19 s (median) a run, ten interleaved pairs. `libmvec` looks up the library once instead of five times (6 ms). A warm run loads one compiled version per kernel from the cache, and nothing compiles.

**`readcoeos06`:** The first call's fill of `aeos06_mod.xz` with 1e35 (Fortran lines 79–93), four nested loops over 1.66 million elements, is one slice assignment (0.28 s saved); the 13-field table rows are parsed by `_row_fields`, with the slices computed once (`ROW_WIDTHS`), falling back to `_fields` for a blank field or a D exponent: 0.49 s to 0.34 s on the run's table (120,825 rows), every value equal to the last bit.

### The cold run, and filling the cache

How long a first run compiles depends on what the case reaches and on pyrec's version (76 s here, 181 s for the installed package's check on Dec 17, 2026). A run into an empty cache compiled for about 76 s first on the second computer; on the first, the ZAMS case's cold run took 84.8 s. Two ways to fill the cache before a run:

- **In parallel, not adopted.** From a warm cache's recorded signatures, filling the cache in parallel works (213 signatures, none failed) but took 98.6 s with 8 workers against about 76 s in one process on the second computer, since the generated chains are one nested tree that every worker compiles again. On the first computer, the kernels compiled first in 4 processes (62.3 s, 3.2 to 3.5 times the CPU, about 2 GB), then the run 11.0 s on that cache: 14% less wall time than the cold run.
- **A warm-up, kept as an optional script,** `scripts/warmup.py`, with the signatures of all 51 cases (idea 28 above).

A run after the test suite still compiles: The suite compiles some kernels for other argument types than a run passes, so the run compiles its own.

### The tools

- **`scripts/profile_run.py`** runs a case in the process, with each Fortran routine's Python function on the run's path replaced, in its own module and in every module that holds it, by a wrapper timing it with `perf_counter`; Numba's `Dispatcher.compile` is timed too, and Numba's compile events give the seconds spent compiling. Times are exclusive (a call into another group's routine counts for the callee's group), and what runs inside a kernel stays with the routine that called it. The wrapper costs 0.46 µs a call (84,004 calls, about 0.04 s on the ZAMS case); the timed run's outputs are byte-identical to the reference. cProfile, by contrast, inflates the many small Python calls: On the ZAMS case's warm run it put the output at about 19 s, where the wrappers gave 4.54 s.
- **`scripts/numba_audit.py`** (`python scripts/numba_audit.py --package pyrec --out audit.md -m pyrec NML1 NML2`, a whole run on an empty cache) counts, in each compiled overload and its callees, the reference-counting calls, the allocations, bounds checks, division checks, fused multiply-adds, and packed vector instructions. Checked on test kernels: One that allocates and slices shows increment 3, decrement 3, allocation 1; one under `error_model='python'` shows its division check; overloads loaded from the disk cache are counted as not inspected.
- **`scripts/clear_cache.py`** reads the import graph from pyrec's sources (every `import` and `from` naming the package, at module level or inside functions, relative forms included; nothing is imported) and deletes the cache entries of the edited modules and of every module that imports them, directly or not, since **Numba's cache misses a callee's change:** A fault planted in `ratext.py` made `ratext`'s own test fail while `envint`'s passed, on the cached kernels that had compiled the old `_ratext_nb` in. Numba names an entry `<file stem>.<qualname>-<line>.py313.nbi` (for Python 3.13) (the index) or `….<k>.nbc` (one per compiled signature); the tool assigns each entry to the module named before its first dot. `--changed` selects every module with entries older than its own source or that of any module it imports; this also catches the case where a run has already recompiled the edited file's own kernels but left its importers' stale entries. Tested on a three-level example (`leaf` called by `mid` called by `top`, and an unrelated module): After `leaf` was edited, `top` still gave the old value (Numba's miss, reproduced); `--changed` selected the three and not the fourth, and after clearing, `top` gave the new value. Timed on the ZAMS case, from an edit to the end of the first whole run: `interp.py` (a leaf kernel under the opacity chains) touched, then `--changed` (20 modules, 116 files, in 0.67 s): 79.1 s; `readcoeos06.py` (plain Python, no kernels) edited, then `--changed` (17 modules, 132 files): 77.7 s; the whole cache cleared: 107.3 s.

## Open

- **Binary input:** `setscv` (0.23 to 0.33 s, computation on the SCV tables, not parsing) is the largest setup cost with binary tables; it could be cached the same way, keyed by the SCV copies, XENV, and ZENV, or compiled. Not on the binary path (each under about 25 ms): the starting model (`getmodel2`), `condopacp`'s table, the namelists; not on the solar run's path: the atmosphere tables, `alfilein`, `rdzlaol`. The binary switch lives in `npyio` as module state set at the run's start (read only by plain Python), not passed down as an argument, which would change the signatures of `setups`, `setupopac`, `seteos06`, and the table readers.
- **Binary output:** The output NPZ keeps every `putmodel2` call (30.7 MB a run on the ZAMS case, 19.7 MB of it `.last`'s models, each overwritten by the next); dropping superseded calls would bring it to about 1 MB, at the cost of a less literal replay. On the solar model it is 272 MB a run (268,835 events), since the pulsation files `.penv` and `.patm` (92 MB of text) are written at every model and kept as events; recording their values as arrays, as `putmodel2`'s are, or writing the events to disk every few models would bound it.
- **`scripts/clear_cache.py --changed`** follows the import graph, not the calls, so it clears more than is stale: A leaf such as `interp` is imported, directly or not, by most of the chains' modules, and an edit to a module without kernels clears its importers too. A sharper rule would need the call graph.
- **Fewer cached kernels** (idea 8), for the half second of loading at a run's start: left to future work.

## From the status and the conventions

The measurements behind the [status](status.md) and the [conventions](conventions.md), each under the convention it supports.

- **What made the speed** (Nov 15–17, 2026, from 39.8 s for the first whole run with Numba): the chains compiled end to end; kernels compiled without Numba's reference counting wherever nothing allocates (the OPAL EOS kernels went from 2.2–2.8 times gfortran's time a call to 1.05–1.1, and `envint`'s loops from 27.3 to 12.1 ms a call); work arrays passed in rather than allocated at each call; `inline='always'` on small functions called millions of times; the EOS block's state passed as named tuples, which Numba types quickly from Python and reads without reference counting. The output's shell table is also formatted column by column and written in one call. On Nov 18, 2026: no kernel left with reference counting, nine more small kernels inlined, binary tables and recorded output (the NPY path: the setup's parsing from 1.3 s to 0.35 s and the output's formatting from 2.4 s to 0.1 s), and Numba's BLAS check skipped at import (0.1–0.2 s). Where the warm run's time goes (Nov 17, `scripts/profile_run.py`, 14.0 s in all): `envint`'s kernels 4.9 s, `coefft`'s 4.1 s, `putmodel2`'s text output 1.5 s, reading the OPAL table 0.7 s, loading Numba's cache 0.4 s, imports 0.3 s, and every other routine under 0.25 s. The run is single-threaded, as YREC is: `coefft`'s points carry state from one to the next, so a parallel loop over them would change the results ([One thread](#one-thread), above).
- **Numba's BLAS check skipped at import.** The check for BLAS that Numba runs at import cost about 0.1–0.2 s a run (Nov 18, 2026).
- **Named tuples, not structures.** A structure inside a tuple made Numba's dispatcher type the whole tuple in Python at every call: about 0.3 ms a call of `envint`'s loops, against 9.5 µs for `coefft`'s kernel; the structures' constructors, which Numba does not cache, compiled again in every run, about 0.9 s (Nov 17, 2026).
- **Kernels without reference counting.** `scripts/numba_audit.py` on the solar run: 0 of 158 overloads keep reference counting or allocate (Nov 18, 2026), from 316 increments, 754 decrements, and 6 allocations on Nov 17.
- **Small hot functions inlined.** On osplin's chain, inlining is 1.14 times faster on the run's intervals, 1.6–2.1 times with 8 points an interval, bit-identical.
- **A first run, warmed.** `scripts/warmup.py` on 16 of Cardinal's cores took 81 to 83 s for 194 kernels (Dec 3, 2026), after which a first run took 39 s on the solar model with the Yale EOS against 202 s from an empty cache, and 231 s against 427 s on a rotating solar model, with every file identical; over four cases the warm-up saved 78 to 113 s on the first run, its own time included.
- **The cache tool.** `scripts/clear_cache.py --changed` follows imports, not calls, so it clears more than is stale: After an edit to a leaf kernel such as `interp`, the first run took 79 s, against 107 s after a full clear.
- **One compiled chain per model iteration.** On Nov 15, 2026, the model iteration's Python, with its calls into kernels, was about 0.5 s of a 32 s run, so one compiled chain over the whole iteration was not built.
