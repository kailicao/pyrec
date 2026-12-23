# PyREC: the Yale Rotating Evolution Code in Python

**This repository is under development and contains unvetted AI-generated code. It is not part of YREC; please refer to the [YREC documentation](https://yrec.readthedocs.io/en/latest/).**

PyREC (the package `pyrec`) is a Python version of [YREC](https://github.com/yreclab/yrec), the Yale Rotating Evolution Code, written by Kaili Cao with AI (Claude) as scaffolding for overhauling the code. It evolves one star step by step from a case's settings, a starting model, and YREC's input tables, and writes YREC's output files byte for byte as the Fortran does: YREC at 7be4133 with the fixes of three pull requests to YREC's development branch ([#76](https://github.com/yreclab/yrec/pull/76), [#77](https://github.com/yreclab/yrec/pull/77), and [#78](https://github.com/yreclab/yrec/pull/78): 38 suspected bugs, and a step retry; [the differences](docs/differences.md)). Its documentation site, [pyrec-map](https://github.com/kailicao/pyrec-map), maps YREC file by file, each routine's Python beside its Fortran.

**Words used here.** A *kind card* is one segment of a YREC run, with its own settings and end condition (YREC's cases mostly have two: the starting model rescaled, in two models, then the evolution to the end condition); settings given per kind card are lists, one value per card. A *family* is one piece of physics or numerics, a class whose instance fills one slot of a run ([writing a family](docs/families.md)). A *kernel* is a family's compiled hot path, and a *chain* one of YREC's hot loops compiled end to end, calling the installed families' kernels; *plain* is the same code run as Python, without Numba. The *NPY path* reads YREC's tables from binary copies and records the output, converted to YREC's text files afterwards (`PYREC_IO=npy`; [Conventions](docs/conventions.md#the-npy-path)). The *made-up cases* are nine namelist pairs written to reach paths the test suite does not ([whole runs](docs/checks/whole-runs.md)). *The merged Fortran* is YREC at 7be4133 with the three pull requests merged (above), whose code YREC's development branch holds since 9568e13. A *rebaseline* is YREC's renewal of its test suite's reference outputs. In a YAML configuration, the settings the schema names are grouped by family, and every other namelist member sits under *`unmapped`*, by YREC's name in lower case.

## Install

```bash
pip install "pyrec[yaml] @ git+https://github.com/kailicao/pyrec"    # from GitHub, the branch main
pip install -e ".[yaml]"                                         # or from a clone's folder, editable
```

**The branches.** `main` is the package, which this page and the documents describe, and `legacy` the translation alone, one module per Fortran file, without the families. The command above installs `main`; `@BRANCH` at the URL's end installs another branch on GitHub.

The `yaml` group is for the YAML configurations. The installed package holds the code, the command `pyrec`, and the check after an install; the tutorials, the tests, the benchmarks, and the documents are in the repository, so clone it for them (`git clone https://github.com/kailicao/pyrec`).

pyrec holds no tables of its own: YREC's tables and starting models stay in a clone of YREC, found through `YREC_INPUT` and `YREC_START`. The tables take about 3 GB, and no Fortran compiler is needed, unless you compare with YREC:

```bash
git clone https://github.com/yreclab/yrec && git -C yrec checkout 9568e13    # its development branch, Dec 11, 2026
```

**MESA's physics (optional).** The families that call MESA's own modules (`pyrec/mesa/`; [writing a family](docs/families.md)) need a MESA installation and a small library built against it, both outside pyrec. Unpack MESA r26.04.1 and its SDK 26.3.2 (Zenodo records 19722306 and 19210930), set `PYREC_MESA_DIR` to the MESA and `PYREC_MESA_SDK` to the SDK, and run `bash pyrec/mesa/install.sh` (in a clone of pyrec, or in the installed package's folder), which builds MESA's modules through `atm` as shared libraries (it sets `USE_SHARED = YES` in the installation's `utils/makefile_header` and rebuilds each module from clean), then `bash pyrec/mesa/build.sh OUT`, which builds the library in `OUT`. A run with a MESA family needs `PYREC_MESA_DIR` and `PYREC_MESA_LIB`, the folder `OUT`; then, after `from pyrec.mesa.families import MesaOpacity`, `families={"opacity": MesaOpacity()}` in `pyrec.run`, for one, takes MESA's opacity.

pyrec agrees with the Fortran to the last bit on Linux on x86-64 with glibc, whose vector math gfortran's optimized code calls (`support/libmvec.py`); elsewhere it runs, and the last digits may differ. It needs Python 3.12 or later. The first run compiles first (the check below took 181 s into empty caches and 8.5 s again from them, on a node of OSC's Cardinal cluster, Dec 17, 2026; a case that reaches other routines compiles those on its first run), and later runs start at once from the caches: the tables' binary copies (`~/.cache/pyrec/tables`, or `PYREC_TABLES`), the generated chains (`~/.cache/pyrec/generated`), and Numba's cache (beside the installed modules), about 50 MB in all; with `NUMBA_CACHE_DIR` set, Numba's cache and the chains go there.

The tests, the benchmarks, and the notebooks find YREC's clone as `yrec/` beside this repository (`YREC` names another place). The tests work in a folder beside both, `build/` (or `BUILD`, which the notebooks read too, as a folder of earlier runs to search; [tests](tests/README.md)); the benchmarks write their runs under `$BENCH_OUT` ([bench](bench/README.md)), and the notebooks into `tutorials/runs/` (or `TUTORIAL_RUNS`; [tutorials](tutorials/README.md)). The notebooks and the benchmarks run the Fortran named by `YREC_EXE`, else `$YREC/src/yrec`.

**The Fortran to compare with** is YREC's development branch at 9568e13 (its rebaseline of Dec 11, 2026), which holds the three pull requests: Its `src/` is that of 7be4133 with them merged, which is what pyrec translates (its comments cite 7be4133's lines), and its test suite has five cases more, 56. A clone's `development` at 7be4133 gives the unfixed code, which differs where the fixes change results. In a clone of YREC:

```bash
git checkout 9568e13
make -C src release REPO_HASH=7be4133   # src/yrec (gfortran), its version line naming 7be4133 as pyrec's does
```

Built so with gfortran 13.2 on Cardinal, the executable is byte for byte the one the checks ran (Dec 17, 2026), and the same as 7be4133's with the three pull requests merged; without `REPO_HASH`, the build writes the clone's own commit into the output files' version line, the one line that then differs from pyrec's.

## One run

A case runs from the same inputs as YREC, its two namelist files (YREC's `testsuite/` holds 56 cases). As in YREC, a run also writes into the starting models' folder, so point `YREC_START` at a copy of YREC's `startmodels/`, not at the clone's own:

```bash
export YREC=/path/to/yrec          # YREC's clone
cp -r $YREC/startmodels start && export YREC_INPUT=$YREC/input YREC_START=$PWD/start YREC_OUTPUT=out
pyrec --check                      # first, after an install: one short case against a frozen reference
python -m pyrec NML1 NML2          # a case's control and physics files (.nml1, .nml2); or: python -m pyrec CONFIG.yaml (python -m pyrec CONFIG.yaml --help: its options)
```

`pyrec --check` runs a 0.3 M☉ star to the main sequence against a frozen reference; it writes nothing into the clone. The reference is the track that the merged Fortran and pyrec both wrote on glibc 2.34 (RHEL 9). On another glibc, the Fortran's own last bits can differ (from glibc 2.35 on, gfortran's loops of `LOG10` call the vector function, and pyrec follows them), so it has not been checked whether the frozen track holds there; after a mismatch, in a clone of pyrec run `BENCH_CASES=pyrec/check bench/survey.sh` with `YREC_EXE` set to YREC built on that computer, which runs the case by both and compares every file, as the check's message says. Then, for example, `python -m pyrec $YREC/testsuite/Test_solarGS98_base.nml1 $YREC/testsuite/Test_solarGS98_base.nml2` runs the standard solar model to the Sun's age; installed, the package's command `pyrec` takes the same arguments. The namelists name their files as `{YREC_INPUT}/…`, `{YREC_START}/…`, and `{YREC_OUTPUT}/…`, each filled from the environment variable of that name (by default `../../input`, `../../startmodels`, and `output`, from the working folder, as in YREC); `bench/run_case.sh` makes a private copy of the starting models for each case, and a run from YAML makes one by default.

From Python, a case runs from a YAML configuration (the 56 test-suite cases, YREC's sample case, and seven of YREC's examples are in `tutorials/yaml/`), with a private copy of the starting models by default:

```python
import pyrec
model = pyrec.run("tutorials/yaml/Test_solarGS98_base.yaml", "out",
                  yrec_input="/path/to/yrec/input", yrec_start="/path/to/yrec/startmodels")
model.history["log_teff"]    # the run's track, one value per step
```

`pyrec.history.DESCRIPTIONS` and `UNITS` say what each column of the history holds (its `step_years` is the next step's length, not the row's), `model.state` is the last model, and `model.files` names YREC's output files. When YREC's rules stop a run (a step that does not converge, a star outside a table), `pyrec.run` raises a `RuntimeError` and returns no model; the files up to the stop, and the message in `screen.txt`, are in the run's folder.

**Changing a run, and grids.** A setting given per kind card is a list with one value a card, and one list level more makes a grid:

```python
from pyrec.config import Config
from pyrec.user_families import ScaledOpacity

folders = dict(yrec_input="/path/to/yrec/input", yrec_start="/path/to/yrec/startmodels")
c = Config.load("tutorials/yaml/Test_solarGS98_base.yaml")
c.settings["convection"]["mixing_length"] = [1.9, 1.9]              # this case has two kind cards
c.settings["unmapped"]["rsclm"] = [1.1]                             # RSCLM: the starting model rescaled to 1.1 Msun
model = pyrec.run(c, "out_a", **folders)
model = pyrec.run(c, "out_b", families={"opacity": ScaledOpacity(1.1)}, **folders)    # 1.1 times YREC's opacity

c.settings["convection"]["mixing_length"] = [[1.7, 1.7], [1.8, 1.8], [1.9, 1.9]]
c.settings["unmapped"]["rsclm"] = {"axis": [[1.0], [1.1]]}          # a member under `unmapped` is marked as an axis
grid = pyrec.run(c, "grid", processes=6, **folders)                 # six runs, grid/point_000 to point_005
```

A mass far from the starting model's needs another starting model (`unmapped.ffirst`; YREC's `startmodels/dbl/` has a set), and a new Z reaches several settings and the equation of state's table at once. A calibration, of the mixing length and X on the Sun, for one, is `pyrec.grid.Grid.calibrate`; the docstring of `pyrec.grid.case_runs` has an example. [Options](docs/options.md) says how to turn on overshoot, a wind, and thermohaline mixing, and how to get the giant branch's columns and the period spacing.

The 64 notebooks in `tutorials/` run these cases so, one per notebook, and plot what each case teaches ([`tutorials/README.md`](tutorials/README.md)).

## What it does not do

- One star at a time: no binaries, and no hydrodynamics.
- No evolution through the helium flash, as in YREC: A red-giant run ends near the tip, and a horizontal-branch case starts from a model of its own ([status](docs/status.md): the handoff between the two).
- YREC's reactions only. Other rates, screening, and energy terms can be put on them ([families](docs/families.md)), not a larger network.
- One family a slot: Two changes to one piece of physics need a class that holds both.
- One case run a process: `pyrec.run` starts a new process for every run after the first.
- Agreement with the Fortran to the last bit has been checked on Linux on x86-64, on two computers, not elsewhere.

## The parts

- **The run** (the package's top): the command, the job (`driver.py`), the calibrations, and runs from YAML (`runner.py`, `config.py`) or over a grid (`grid.py`).
- **One step and the star** (`model.py`, `state.py`): a `Model` advances its `State`, the star at one moment (161 named fields), through the stages of YREC's step in YREC's order.
- **The families**, each a base class to subclass and YREC's default ([writing a family](docs/families.md)): the physics (`physics/`: the equation of state, opacity, atmosphere, nuclear network, convection, diffusion, rotation, and mass loss) and the numerics (`numerics/`: the solver, the time step, and the rezoner).
- **Where the families meet YREC's loops** (`support/`): the State's fields copied to the translated routines' variables and back, and the compiled chains (YREC's hot loops compiled end to end with Numba), generated so that they call the installed families' methods (through `support/hook.py`).
- **YREC's routines** (`_translated/`): one module per Fortran file, under its name, in folders by topic, the hot loops compiled with Numba. The default families call these routines unchanged, which keeps the outputs byte for byte the Fortran's.

[The design](docs/design.md) describes each part; [Conventions](docs/conventions.md) gives how the translation is written; [Where the Python differs from the Fortran](docs/differences.md) says which Fortran it follows and lists the five paths where it differs from it.

## Checks and speed

pyrec runs all 56 cases of YREC's test suite and YREC's 260 example cases with every output file byte-identical to the Fortran's (Dec 17, 2026, against YREC's development branch at 9568e13, which holds the three pull requests; in two of the suite's cases YREC stops by design, and in ten of the examples' class exercises at a path where the clone holds no file, though it holds each file at another path, and pyrec stops with it each time), and each routine on the runs' path agrees with the Fortran to the last bit on calls recorded from it ([the checks](docs/checks/README.md); [what runs today](docs/status.md)). With a warm Numba cache, it took 0.78 to 1.75 times the Fortran's time on the 49 cases the Fortran finishes (median 0.93; Dec 3, 2026, against 7be4133 before the fixes; [speed](docs/speed.md)). The tools are in `scripts/` ([`scripts/README.md`](scripts/README.md)) and `bench/` ([`bench/README.md`](bench/README.md)).

## Citing

[`CITATION.cff`](CITATION.cff) gives pyrec's citation, with YREC's paper beside it. A run is pinned by the commit of pyrec it used and the YREC commit it translates (7be4133, with the fixes of three pull requests to YREC's development branch); `pyrec --version` prints both, from a clone or from an install from GitHub (`pip install git+https://…`, whose commit pip records); an install from a folder or an archive records no commit, and a run's own output names only YREC's.

## Licensing

Not decided yet: The repository has no license file yet, and its license is to follow YREC's, which has none yet. Some of YREC's routines, and so their translations here, follow *Numerical Recipes* (Press et al.), whose license restricts redistributing its code: SPLINE and SPLINT (`cspline.py`, `splint.py`, `splintd2.py`, `kspline.py`, `ksplint.py`), LUDCMP and LUBKSB (`ludcmp.py`, `lubksb.py`), POLINT (`polint.py`), RZEXTR (`ratext.py`), the modified midpoint step of the Bulirsch-Stoer method (`mmid.py`), TRAPZD (`trapzd.py`), HUNT (in `condopacp.py`), Shell's sort (in `alfilein.py`), and the tridiagonal (Thomas) solve in `getqua.py` and `ctridi.py` (TRIDAG); each file names its source.
