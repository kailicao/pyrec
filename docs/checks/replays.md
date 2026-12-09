# The replays: each routine against the Fortran

What is checked: each routine that a run reaches, replayed on the inputs and outputs recorded from the Fortran's own run, through the Fortran file isolated as a Python extension with f2py and through pyrec, plain and with its Numba kernel where it has one. Every output is compared to the last bit. The whole runs ([whole-runs.md](whole-runs.md)) check that the routines add up to YREC; the replays say which routine, and on which call, parts from it.

How to run them, from the repository's folder (the recordings are made with the Fortran and kept outside the repository, in `build/record/` beside it; a test whose recording is absent is skipped):

```bash
python3 scripts/run_suite.py -j <cores>           # every test file, one file per process
python3 scripts/run_suite.py --quick -j <cores>   # the quick tier (PYREC_QUICK=1)
python3 scripts/run_suite.py --quick -j 2 test_npyio test_eos_util   # some files
```

**The latest result** (Dec 3, 2026, on OSC's Cardinal cluster, on the code committed that day, an empty Numba cache): in the first pass, in 39 test files, 514 passed, 17 were skipped (the plain-Python tests, below), and 17 failed, all in four of the five replay files whose recordings hold the path of the build folder they were made in (`test_ts_diffusion`, `test_ts_eos`, `test_ts_heburn`, `test_ts_neutrino`, `test_ts_spots`). Those five files, run again with that folder, passed, 63 tests, so no test fails. `ruff` is clean on the whole repository.

## How a routine is replayed

### Recording a routine's calls

`scripts/record_calls.py` builds an instrumented copy of YREC (`build/record/`): Each target routine is renamed `<name>_ORIG`, and a generated wrapper of the same name writes, when the call is chosen, its arguments and every variable of the modules it uses to a binary file, calls the original, and writes them again (with a function's value and the alternate return taken); a module file is written whole at the start of each chosen model. The main program sets the model number at the top of its model loop. The binary files become `.npz` files (`in__<name>`, `out__<name>`, the outputs equal to their inputs left out). The instrumented run's track is identical to the reference, byte for byte, which every recording checks.

What a target can say:

- **Which calls:** by model number (as YREC prints it; `--models 0,30-289/50` gives 0, 30, 80, …, 280) and by count within the model, with a stride so that the calls recorded spread over the model (`esac06@200,149`: every 149th call, up to 200).
- **A child** (`quadeos06:esac06`): every call made inside a recorded call of a parent routine, for a routine with SAVE'd state, so that the replay starts where the state is filled.
- **Large variables only in the first recorded call of each model** (`~xz,t6list,esk,esk2,epl`: tables and workspaces, 13 MB a call otherwise).
- **Modules the routine does not use itself** (`oeqos06+aeos06_mod+...`), or `+*`, every module the routine's callees use, directly or not (from pyrec-map's `callgraph.json`). Without it a callee's module state keeps the defaults in a replay: `wrtlst`'s callee `putmodel2` reads `constants_mod`'s `clsun`, set by `parmin`, and the f2py replay gave `TLUMX` 0.6% off until `wrtlst+*` was recorded.
- `--set NAME` keeps a recording beside the others; `run --no-compress` stores the dumps uncompressed, for large recordings; `build --main-state` dumps `main`'s locals and every module of its callees (the step test, below); `build --callbacks` builds routines with `EXTERNAL` arguments.

Character arguments and variables are recorded (a string, or an array of strings with its length and shape) and compared with trailing blanks cut; a file name holding the recorded run's folder or the replay's folder is compared with each replaced by `{RUN}`. Names are 64 characters wide in the dumps. Arrays of assumed size (`dimension(*)`) are skipped with a warning, so such a routine is replayed with the array supplied by its test (`hunt`'s table).

### Isolating a file with f2py

`scripts/build_f2py.sh FILE` builds one source file as a Python extension, `<file>_f2py`, linked against the rest of YREC (objects built with `-O3 -fPIC`, in a static library), and exposes the file's routines and the variables of every module it uses, which can be set and read from Python. What f2py chokes on, and the workaround in the script:

1. **Modules in `.f` files are dropped.** f2py reads a `.f` file as strict Fortran 77: A `MODULE` is not recognized, and lines are cut at column 72 (YREC's run to 132). The copies f2py reads have as first line `!    -*- fix -*-` (Fortran 90 in fixed form); gfortran still compiles the clone's files.
2. **Alternate returns** (`SUBROUTINE ESAC06(..., *)`) become a broken argument. A generated shim, `esac06_alt`, calls the routine with labels and returns `alt` (0, or which alternate return was taken). The shim can run past column 72, so the script exports `FFLAGS=-ffixed-line-length-none`.
3. **Arguments the routine sets are lost** (f2py's default is `intent(in)`). Every scalar argument is made `intent(in,out)` (returned in argument order, after a function's value), and every array argument `intent(inout)` (changed in place; f2py refuses an array of the wrong type or order rather than copying it silently).
4. **SAVE'd locals cannot be reached.** 98 of the 100 routine files on the ZAMS case's path have a blanket `SAVE`, so any local can carry state from one call to the next, out of reach of both f2py and a recording. Such routines are recorded and replayed in order, from a call that fills the state (below).
5. **Names Python reserves.** The module variable `INDEX` appears as `index_bn` in f2py's signature but as `index` in the extension; the scripts map the two.
6. **State is per extension.** Each extension links its own copy of every module it uses, so two extensions do not share state; a test sets everything a routine reads in the extension it calls.
7. **A module array sized by another module's PARAMETER** (`acdpth_mod`'s `DIMENSION(JSON)`) did not compile; integer PARAMETERs are put in by value in the signature's `dimension(...)`.

Also: `build_f2py.sh --decls PYF` prints the plain Fortran declarations of every routine in an f2py signature file (with the comma f2py leaves out before `dimension`), from which the shims and `record_calls.py`'s wrappers are written; every extension has `f2py_open(unit, name)`, `f2py_open_old(unit, name)` for input units, `f2py_close(unit)`, and `f2py_flush(unit)`, so that a test can open a unit to a file and read what the routine wrote (`f2py_open` opens with `STATUS='REPLACE'` and is never used on an input file); `meval` builds (its local variable named `END` is renamed in the copies f2py parses); routines with `EXTERNAL` arguments build, with `F2PY_CALLBACKS="deriv=qenv"` where f2py cannot infer the callback. A routine writing to a unit that is not open in the Python process writes to standard error or a `fort.N` file, which does no harm.

### The three comparisons

Each recorded call is replayed (1) through the file's f2py extension, which checks that the dump holds everything the routine reads, and (2) through the translated routine, with the translated modules' variables set from the dump (the arrays padded by one element in front of each dimension, the translated code's convention), on the plain code and on the kernel. The comparisons are the Fortran's replay against the recording, the translated routine's against the recording, and its plain code against its kernel, bit for bit. Compared are the value, the alternate return, the scalar arguments set, the arrays changed, and every module variable recorded; an output not recorded as changed must keep its input value. A NaN on one side only counts as a mismatch, and NaNs agree only at the same places (`record_calls.diff`).

The f2py side must show 0 differences, or the dump misses something the routine reads: the harness's own check. It caught a name cut at 32 characters and a callee's module not recorded, and, in the EOS chain, a composition the explicit list of modules left out. As controls, the tests plant faults that must show: tables multiplied by 1 + 10⁻¹², NaNs in a table.

Run on one recording:

```bash
python scripts/record_calls.py build esac06 quadeos06:esac06 eos06misc_mod --models 30,150,285 --ncalls 1
python scripts/record_calls.py run
python scripts/record_calls.py compare
```

### Texts, and the sandbox

Each side's replay of a call runs in a fresh folder, `build/record/<set>/replay/f2py` or `.../pyrc`, made the working directory, with `yrec8.nml1` and `yrec8.nml2` linked to the case's namelists, and `YREC_INPUT`, `YREC_START` (a tree of links to the clone's start models), and `YREC_OUTPUT` set to it (`Sandbox`, used by `compare` unless `--no-io`). Every nonzero unit of `iounits_mod` in the dump, and the integer arguments named by `--units NAME=ARG` (`wrtlst=iwrite`), are opened to `unit<N>.txt` there; input units are never opened for writing, and are opened to their files where the run had them open. The screen is captured (the Fortran's at file descriptor 1, Python's `sys.stdout`); after the call every unit is closed and every file read back, and the texts of the two sides are compared line by line. So a replay's files land in `build/`, never in the repository.

### Sequences, and state a dump cannot hold

A routine with SAVE'd state cannot be replayed from a single call: `eqsaha` keeps its last solution as the next call's starting guess, `envint` keeps `TAUP`, `OP`, and `DP` from its last step, `ratext` its tableau between the calls of one step, and `quadeos06` its cache of abscissa factors. `record_calls.replay_sequence()` replays a routine's calls as one sequence, in the recorded order: the f2py side in a forked child per sequence, so that each starts from the Fortran's DATA values, pyrec from its own (every SAVE'd local reset to its value at import). Each call keeps only what it changed (0.26 GB for 60 calls of `qenv` instead of 3.0 GB). Where the hidden state matters, the f2py side differs from the recording, and pyrec must then agree with the f2py side exactly; everywhere else, with the recording. A routine whose state is filled from the run's start (`eqsaha`) needs its recording to start at the run's start too.

### How a file is tested

1. Record: `python scripts/record_calls.py --set <group> build '<routine>+*@N,S' ... --models <list or ranges>`, then `--set <group> run`, and check the track against the reference run's with `cmp`.
2. Compare: `python scripts/record_calls.py --set <group> compare --only <routine> [--units <routine>=<arg>]`. The f2py side must show 0 differences; then pyrec is fixed until its side shows 0, and the texts agree or each difference is explained.
3. A test file per group, `tests/test_<group>.py`, built on `record_calls.replay()`, `replay_sequence()`, and `diff()`.
4. Tests and recordings run from a working folder in `build/` (a Fortran routine writing to a unit no one opened writes `fort.N` in the working folder).

Three scripts prepare a new file:

- **`scripts/precheck.py`** lists, before a file's first replay, the constructs where translations have differed from gfortran's results: integer powers, vectorized libm loops (the file compiled with the Makefile's flags plus `-g`, each `_ZGV` call placed on its line), `.EQV.`/`.NEQV.` precedence, single-precision literals, saved state, formatted and namelist reads, and DO indices read after their loops. On the groups below it flags every fix they made by hand, except state carried through a callee and `eqstat2`'s saved values set in a branch. `--report`/`--json` gives each routine's module variables (own and through callees), state kept between calls (a flow analysis, a superset), I/O, Numba verdict, and a kernel's interface. `--fix` writes the mechanical rewrites (gcc's chain for integer powers, checked against gfortran on 20,000 values for n = 2 to 31 and seven negative n; single-precision literals; libmvec loops). `--globals` flags each kernel's reads of run-time module-level names: none in 284 modules and 101 kernels.
- **`scripts/gen_tests.py`** writes a group's recording commands and a test file's skeleton built on `replay_sequence()`.
- **`scripts/gen_kernel.py`** writes a kernel's interface stub: the wrapper's gathering of module state, `ssv` for saved scalars, the write-back, and `_<name>_nb` with the plain body copied and `# TODO(numba)` where Numba cannot compile it.

### Limits

Text is compared between the two replays, not with the recorded run's own output files (the Fortran replay stands for it, since its module state matches the recording). A unit a routine opens itself on a literal number, outside `iounits_mod`, is not closed by the sandbox, so its text may stay in gfortran's buffer. Each call's text is compared alone: A file written over many calls (the `.track`, `.store`) is checked whole only by the whole run. Routines that only write, when their text depends on what earlier calls wrote, are marked "compared by the whole run" in their test.

## The tiers, and how the suite runs

- **The quick tier** (`PYREC_QUICK=1`) replays a sample of each file's calls; **the plain side** (`PYREC_PLAIN=1`) adds the plain Python beside the kernels, and its tests are skipped otherwise (the 17 skipped above). Both are set in `tests/conftest.py`. Measured on the first computer: `test_eos06.py` full 1 min 41 s (Numba only) against 3 min 12 s with the plain side, quick 10 s; `test_eqstat.py` full with the plain side 24 min 19 s, quick 8 s; `test_opacity.py` full 5 min 31 s, quick 19 s; `test_envelope.py` full 12 min 29 s, quick 1 min 8 s.
- **One test file per process** (`scripts/run_suite.py`): The files patch `record_calls.Sandbox` at import and cannot share one.
- **Two runs of the replay files at once in the same build folder** fail on each other's files; run alone, they pass.
- **A change of a kernel's compile options is tested on an empty cache:** A callee compiled earlier can stay in the cache and hide a kernel that no longer compiles.
- **A probe runs the full replay of the routine it suspects before clearing it:** A last-bit fault planted in `ratext` showed in few of its calls, so the quick tier passed where the full replay failed. Three such faults (in `ratext`, `qenv`, and `tpgrad`) were each located from `envint`'s failing test by bisection in 1.1 to 1.7 minutes and 3 to 4 probes.

## The replays of the solar path, by group

The ZAMS case reaches 100 routine files (105 routines, and the main program) and 68 module files, 168 of YREC's 282 source files; the module files hold data only. Each group was recorded at about ten models of that run and replayed; on every recorded call every routine agrees with the Fortran to the last bit, and each kernel with its plain code.

| Group | Page | Test files |
| --- | --- | --- |
| The equations of state | [replays-eos.md](replays-eos.md) | `test_eos06.py`, `test_eqstat.py`, `test_eos_util.py` |
| The opacities | [replays-opacity.md](replays-opacity.md) | `test_opacity.py`, `test_opacity_util.py` |
| The envelope and the starting model | [replays-envelope.md](replays-envelope.md) | `test_envelope.py`, `test_env_util.py` |
| The structure | [replays-structure.md](replays-structure.md) | `test_structure.py`, `test_structure_util.py` |
| The evolution | [replays-evolution.md](replays-evolution.md) | `test_evolution.py`, `test_evolution_util.py` |
| Setup and output | [replays-setup-output.md](replays-setup-output.md) | `test_setup_io.py`, `test_output_util.py` |

## The replays of the test suite's families

`tests/test_ts_*.py`, 15 files (`allard`, `core`, `diffusion`, `eos`, `heburn`, `kurucz`, `neutrino`, `nolstch`, `phase`, `pulse`, `rescale`, `rotation`, `rotwind`, `spots`, `triangle`), replay calls recorded from YREC's test-suite cases, beyond the solar path, through the f2py-isolated Fortran and pyrec; every output agrees to the last bit. No case of the suite reaches `getfc` (only with LVFC, which no namelist sets) or `bursmix`, `bsrotmix`, and `liburn2` (only with LBURS, which GETW sets false at every call), so these are not replayed. Five of these files (`test_ts_diffusion`, `test_ts_eos`, `test_ts_heburn`, `test_ts_neutrino`, `test_ts_spots`) pass only when run with the build folder their recordings were made in, since the recordings hold its path.

## The step test

`main.step(s)` is one pass of the model loop, on `s`, a `main.MainLocals` (main()'s working variables). `record_calls.py build --main-state --models 30,150,285` dumps `main.f`'s 204 locals and the 855 variables of the 85 modules `main.f` and its callees use, before and after the model loop's pass (three dumps of about 41 MB; the recorded run's track is byte-identical to the reference). `tests/test_step.py` sets the translated code's state (main's locals and the modules' variables) from the dump, runs `main.step()` once in the harness's sandbox, and compares all 957 values with the Fortran's after the step (`RTOL = 0`), and the step's screen lines with the recorded run's. All are equal to the last bit at the three models, except `ATMOR(1)` (`envint`'s first step of the atmosphere's optical depth), which comes from `envint`'s saved `TAUP`, `OP`, and `DP` (suspected bug 3 on `envint`'s page), which no dump holds; it feeds only the stitched profile output and is compared apart (`KNOWN`). In the whole run, where `envint` carries its own history, `.store`, which includes the atmosphere, is byte-identical. A control with the last bit of the time step changed fails, as it should. The three models run in one process, so main's saved locals carry from one tested model into the next (a fresh process per model would cost about 3 s each).

## The families' tests

The package's own layer is tested without the Fortran: `tests/test_framework.py`, `test_numerics.py`, `test_atmconv.py`, `test_eos_family.py`, and `test_netcomp.py` (the families, `Model`, `State`, the driver), with `test_composition_split.py`, `test_small_kernels.py`, `test_accel_compile.py`, and `test_run_config.py`. `tests/test_npyio.py` tests the input and output switches: the switches themselves; a parse's messages kept and written again with text output, byte for byte against the text path; a folder that cannot be written; an `OLD` file that cannot be written. `scripts/check_names.py --check` checks one descriptive name per variable (the kept symbols `x`, `z`, `beta`, `omega`). These files are part of the suite's result above.

## Open

- **`getopac`'s helium-burning path in its kernel.** `getopac`'s Numba kernel takes the helium-burning path too, which the test suite's whole runs check but no replay does: `tests/test_ts_heburn.py` replays `ytime`, `gtpurz` with `xrng4`, `splint`, `locate`, `op954d`, and the helium-burning branches of `rates`, `engeb`, and `eqburn`, not `getopac`. A replay of `getopac`'s helium-burning calls belongs in that file.
- **Paths the solar path's recordings do not reach,** tested in those replays only by forcing or not at all: the kernels' real stops (`coefft`'s stages but one, the envelope chain's stages 2 to 4, `hpoint`'s statuses, `kemcom`'s and `simeqc`'s); the envelope's step-by-step path; `qatm`'s `KTTAU` 1 and 2; `engeb`'s neutrino losses; `coefft` and `hpoint` with rotation (and the libmvec loops there), spots, or numerical EOS derivatives; `mix` at ITLVL > 1, semiconvection, settling, deep mixing, and accretion in `dburn`; `parmin`'s error and mixture messages, `wrthead`'s other track versions, and `wrtout`'s other output switches; `rscale`'s core-mass rescaling. The test suite's whole runs and its families' replays reach some of these.
- **The harness:** `replay_sequence`'s f2py child, when it dies without writing its results, leaves the parent with `FileNotFoundError`; `compare`'s module DATA check is valid only in a process that has replayed nothing; `precheck.py`'s state analyses are supersets (no correlation between branches), and its `dims` for an array declared with an initializer include the initializer; `precheck.py` lists `bsstep` and `mmid` as not compilable (their kernels take the derivative as a flag).
- **The step test** runs its three models in one process; `ATMOR(1)` is compared apart in it, and confirmed by the whole run only to the precision `.store` prints, at two models.
