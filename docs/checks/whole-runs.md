# Whole runs against the Fortran

What is checked: Every file pyrec writes, running a case from start to end, is compared with the file YREC's Fortran writes for the same case, byte for byte. The cases are YREC's test suite (51 cases at 7be4133, 56 at 9568e13), nine made-up cases that reach paths the suite does not, and YREC's 1 M☉ sample case to the ZAMS, which guards every other check.

How to run it, from the repository's folder (the tools and what they need: [bench/README.md](../../bench/README.md)):

```bash
BENCH_CASES=$YREC/sample_cases/lowerMS bench/survey.sh SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS   # the ZAMS case
bench/survey.sh                                      # YREC's test-suite cases (56 at 9568e13)
BENCH_CASES=/path/to/pyrec-map/bugs/namelists bench/survey.sh   # the nine made-up cases (pyrec-map's bugs/namelists/)
BENCH_CASES=$YREC/examples/run_from_zahb_to_tahb bench/survey.sh   # one folder of YREC's examples (each so; the class exercises by exercise_2/ and exercise_4/)
```

**The latest result** (Dec 3, 2026, on OSC's Cardinal cluster, on the code committed that day, before its last changes of text): The ZAMS case wrote all 7 of its files identical to the Fortran's (175 s into an empty Numba cache, compiling); all 51 cases of YREC's test suite were identical, and the 9 made-up cases too. In the 2 cases where the Fortran itself stops, pyrec stops at the same model with the same exit code and files. The 50 notebooks of `tutorials/` for the cases the Fortran finishes all ran as working notebooks (below).

## What "identical" means

Every file the Fortran writes is compared whole: `.track`, `.full`, `.last`, `.store`, `.snu`, `.pmod`, `.penv`, `.patm`, `Csound.dat`, and the others a case asks for. Two kinds of difference are set aside, and only these:

- **The run folder's path.** `.short` echoes the namelists, which hold the run folder's path, so the path and the padding of the quoted strings that hold it are masked.
- **gfortran's runtime note at STOP** on the screen (`Note: The following floating-point exceptions are signalling: IEEE_UNDERFLOW_FLAG IEEE_DENORMAL`), which comes from the compiler's runtime, not from YREC, and which pyrec does not print.

The reference is the Fortran built on the same computer with YREC's Makefile (`-O3`). A build at another optimization level gives another track: The same ZAMS case built with `-O0` differs from the `-O3` run by up to 6e-4 in log R, 8e-5 in log L, and 3e-7 in the central hydrogen fraction over the run. So a whole run is compared only with the Fortran built as YREC builds it, on the computer where pyrec runs; a build with gprof or with the recording harness's wrappers gives a track identical to the reference, byte for byte.

## The cases

The results below are of Dec 3, 2026, against YREC at 7be4133. Against 7be4133 with the pull requests' fixes, on Dec 8, 2026, the 51 test-suite cases and the nine made-up cases are identical too, every file, from an empty Numba cache. Against YREC's development branch at 9568e13 (Dec 17, 2026), which holds the fixes, the 56 cases of its test suite, the nine made-up cases, and its 260 example cases are identical, every file, on both branches.

- **YREC's 51 test-suite cases** (`testsuite/` in YREC's clone): all 51 identical, every file the Fortran wrote. The Fortran finishes 49 of them; in the other 2 it stops, and pyrec stops at the same model with the same exit code and files.
- **YREC's example cases** (`examples/` in YREC's clone; Dec 17, 2026, against the merged Fortran, on `main` and `legacy`): all 260 identical, every file: 82, 79, 48, and 28 in the four runs from a seed to the end of core helium burning, 6 and 8 in the class exercises 2 and 4 (the only ones with cases), 3 in the giant's differential rotation, and 2 each in the rotation to the red giants, the standard solar model, and the nuclear reaction rates. Ten of the class exercises' 14 cases stop at a file they cannot open, in both codes alike (exit status 2, with gfortran's message): each names a path where YREC's clone holds no file, though it holds the file at another: exercise 2's six name a table by a path relative to a class's own folder, and exercise 4's four of 1 and 2 M☉ name their start models under `input/models/dbl_grid/`, which the clone holds under `startmodels/dbl_grid/`; exercise 4's 4 and 8 M☉ cases run to their ends. `rotevol/` is a program of its own, not cases of YREC's.
- **The nine made-up cases,** namelists written to reach paths the suite does not, kept with the suspected bugs they test in pyrec-map's `bugs/namelists/`: all identical.
- **More made-up pairs** (Dec 22, 2026, against YREC at 9568e13): 29 further ones, written to try suspected bugs and coarse opacity grids, several of them runs that YREC ends with an error. Every file is identical and every exit code the same, after seven differences were mended: values that are not finite ended pyrec's run where YREC writes `NaN`, and messages and exit codes on the way to a stop. `LACOUT`, the acoustic depth's switch, is in none of YREC's namelists, so its output is not compared.
- **The ZAMS case,** YREC's sample case `sample_cases/lowerMS/SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS` (1 M☉, from the deuterium birthline to the ZAMS, `END_XCEN(2) = 0.714600`): 268 models (22 to 289: 2 relaxing the rescaled start model, then 266 evolving), stopping at model 289, at 0.178 Gyr, when the central hydrogen fraction, 0.7134, falls below 0.7146, as the Fortran does. All 7 files identical. It runs first, before every other check, as a guard.
- **The solar model to the Sun's age,** the test-suite case `Test_solarGS98_base` (the release paper's solar model, GS98 mixture, base physics): from the deuterium birthline to 4.568 Gyr, 1,199 models (22 to 1220), stopped by its end age. Its `.track`, `.full`, `.last`, `.store`, `.snu`, `.pmod`, `.penv`, `.patm`, and `Csound.dat` are byte-identical to the Fortran's, with input and output on text and on binary files alike (below). Beyond the ZAMS case's path it reaches one more file, `wrtmod` (the pulsation output, 1,198 calls), and 229 lines not run before in files already on the path (`envint` 55, `starin` 36, `esac06` 11, `coefft` 9, `crrect` 8, others), by gcov of the Fortran.

## The tutorials

`tutorials/` holds a notebook for each of the 56 test-suite cases, for the ZAMS case, and for seven of YREC's examples (E.1 to E.7), 64 in all, each with its YAML file, which holds the settings of YREC's namelists at 9568e13 (checked member by member, Dec 17, 2026). Each notebook runs the repository's package through `pyrec.run` and is checked by `tutorials/check_notebook.py`: A notebook is working when no cell ended in an error and every output file compared the same as the Fortran's. The 50 notebooks of the cases the Fortran at 7be4133 finishes are all working (Dec 3, 2026). In four of them, pyrec's run folder also holds a `.last` file, which the Fortran's run deletes with its private start tree; it is named but not counted against them. The notebooks of the 2 cases where the Fortran stops are not run. The seven examples' notebooks (Dec 16, 2026) are all working. Against the Fortran at 9568e13 (Dec 17, 2026), the five new cases' notebooks and the eleven whose YAML files followed 7be4133's namelists until then are all working: five of the examples' (E.1, E.2, E.3, E.5, and E.7), and 10.1 to 10.3 and the three GN93 TAHB cases, in which 9568e13 turned core overshoot on.

## The switches

Each of these runs gives the same files as the reference (the ZAMS case; the solar model where named), on the first computer below:

- **Inputs and outputs** (`PYREC_TABLES_IO`, binary tables by default; `PYREC_OUTPUT_IO`, text output by default; `PYREC_IO` sets both): the ZAMS case with the defaults, with `PYREC_IO=text`, and with `PYREC_IO=npy` (the output recorded in one NPZ file and converted to YREC's text files by `scripts/npz_to_text.py`: 8,820 events, 1.9 s); the solar model with the defaults and with `PYREC_IO=text`. A table's parse made with text output keeps its messages in the binary copy and writes them again when the copy is loaded; the copies' key carries a layout version, so copies made before are made again once. A tables folder that cannot be written leaves the run on the text tables, with one warning. A file opened with `STATUS='OLD'` is opened for reading only (the five units opened so are only read, skipped, or rewound), and no run has changed YREC's input files: The clone's 1,831 input files were unchanged by every run (`git status` clean; `condall06.d`'s SHA-256 the same in the clone and in 20 copies of the project folder used for trials).
- **The translated routines' own bindings** (`PYREC_FAMILIES=0`: the translated model loop, with the equation of state, opacity, atmosphere, and convection bound as in the translation; the network, diffusion, rotation, and mass loss run their defaults either way): the ZAMS case and the solar model, each on text and on binary inputs and outputs.
- **The copy test** (`PYREC_COPY_AT`, the steps after which the driver copies the model; `pyrec/driver.py`): on the ZAMS case at steps 1, 100, and 200, the copy is identical to the original each time, and the run's files are those of the reference. On the solar model (Dec 16, 2026), copies after steps 1, 300, 600, and 1000 are each identical to the original, and the run's files are those of the reference: The copy had inherited the pulsation and sound-speed output flags (LPULSE, SOUND's LSOUND) that the original sets at its last model, and wrote that output at every model after the copy; both are now State's. On the rotating solar model with diffusion (`Test_solarGS98_difrotmixper18p4d1p0`, Dec 16, 2026), copies after steps 300, 700, and 1000 are each identical to the original at its end (step 1204), and the run's files are those of the reference: A copy after step 700 had ended a model early, since COEFFT leaves each shell's gradients and energy terms in SCRTCH_MOD (SDEL, SESUM, and SEG), and the next step reads them (ROTMIX, MICRODIFF, and LIBURN the gradients, HPOINT the energy terms) before COEFFT sets them again; the three are now State's. They were found by halving: With a span (`PYREC_COPY_SPAN`, the steps the original runs past a copy), the driver lists the translated modules' values that binding the copy does not put back, and puts back those `PYREC_COPY_RESTORE` names (prefixes, or `all`); the three together, and no smaller set of SCRTCH_MOD's arrays, made the copy the original.
- **Numba's bounds check** (`NUMBA_BOUNDSCHECK=1`, with a Numba cache of its own): The ZAMS case and all 51 cases ran to their ends with identical files, so no kernel on these paths indexes outside its array.

## Bit for bit on every computer

pyrec is held to the Fortran's bits on every computer it is checked on: Where the two differ in the last bit on a new computer, pyrec is changed to agree there too, and the check is not loosened. What that takes, beyond translating each routine's arithmetic in the Fortran's order:

- **Integer powers as gfortran computes them.** gfortran multiplies out an integer power (`X**2` as `X*X`, `T**4` as `(T*T)*(T*T)`), while Python's `**` calls the C library's `pow`, whose result can differ in the last bit. pyrec writes such powers as products. `scripts/precheck.py` finds the ones left (see Open).
- **gfortran's vectorized math functions.** gfortran `-O3` sends some loops of `EXP`, `LOG`, `LOG10`, and `**` through glibc's vector library, libmvec, whose results differ from the scalar functions' in the last bit (libmvec's `exp` for 43% of 100,000 random arguments in [−50, 50]). pyrec calls the same libmvec functions for the iterations gfortran sends through them (`pyrec/support/libmvec.py`, callable from Python and from kernels). glibc 2.34 (RHEL 9) has no vector `log10`, so gfortran's loops with `LOG10` call the scalar function there, and pyrec's do the same.
- **No Intel SVML.** Numba vectorizes loops of `log`, `exp`, and `pow` with Intel's SVML where it is installed, whose results differ from glibc's: `pyrec/__init__.py` sets `NUMBA_DISABLE_INTEL_SVML=1` before Numba is imported. Numba's cache does not record the setting, so a cache filled with SVML on must be emptied.
- **No `fastmath`,** so that the compiler does not reorder floating-point operations.
- **Infinities and NaNs as the Fortran's.** Where the Fortran gets an infinity or a NaN and goes on (an unguarded `EXP` in `liburn`, divisions by zero in the Yale EOS and SCV paths, `vcirc` where IMU = 3), pyrec reproduces its result, on every path these cases reach, with a comment citing the Fortran's lines.
- **gfortran's formatted input and output.** pyrec writes `Ew.d` without `1P` as gfortran does, `*****` for a number too wide for its field, gfortran's list-directed number format, its namelist echo, and `print *, ' '` as two blanks; it reads back a Fortran number written without its E (`0.94922915-297`), and an atmosphere table's 11-column label as a number. Each number is read in one correctly rounded conversion, as gfortran's read is.

## The computers

| | The first computer | The second computer |
| --- | --- | --- |
| Machine | Intel i7-1165G7 (4 cores, 8 threads) | a node of OSC's Cardinal cluster (Intel Xeon Max 9470), 16 cores of it, shared with other users' jobs |
| YREC | 7be4133 | 7be4133 |
| Fortran | gfortran 13.3.0 (`-O3`) | gfortran 13.2.0 (`-O3`) |
| Python | NumPy 2.5.4, Numba 0.68.1 | Python 3.12.4, NumPy 1.26.4, Numba 0.61.2, glibc 2.34 (RHEL 9) |
| What ran there | the ZAMS case and the solar model to the Sun's age, the switches, and the replays of the solar path | YREC's 51 test-suite cases, the made-up cases, the bounds check, the tutorials, the speed tables, and the full test suite |

The latest checks ran on the second computer; the switches above were last run on the first.

## Open

- **Integer powers written with `**`.** The powers on the paths the test suite's cases reach are written as products, and all 51 cases are identical; others remain, for example in `pyrec/_translated/io/calcad.py` (line 225), `pyrec/_translated/io/wrtmil.py` (line 28), and `pyrec/_translated/mass_loss/mdot.py` (line 114). `scripts/precheck.py` finds them, and its `--fix --write` rewrites them; the 51 cases are the check.
- **Standard error on binary output.** With binary output, standard error is not recorded; in the solar run it is empty, but a case that writes to it needs the screen written elsewhere than `stdout.txt`.
- **gfortran's runtime note** on floating-point exceptions is not reproduced; whether pyrec should ever print one is open.
