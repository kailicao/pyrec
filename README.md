# PyREC: the Yale Rotating Evolution Code in Python

**This repository is under development and contains unvetted AI-generated code. It is not part of YREC; please refer to the [YREC documentation](https://yrec.readthedocs.io/en/latest/).**

PyREC (the package `pyrec`) is a Python version of [YREC](https://github.com/yreclab/yrec), the Yale Rotating Evolution Code, written by Kaili Cao with AI (Claude) as scaffolding for overhauling the code. It evolves one star step by step from a case's settings, a starting model, and YREC's input tables, and writes YREC's output files byte for byte as the Fortran does: YREC at 7be4133 with the fixes of three pull requests to YREC's development branch (38 suspected bugs, and a step retry; [the differences](docs/differences.md)). Its documentation site, [pyrec-map](https://github.com/kailicao/pyrec-map), maps YREC file by file, each routine's Python beside its Fortran.

## Install

```bash
pip install "pyrec[yaml] @ git+https://github.com/kailicao/pyrec"    # from GitHub, the branch main
pip install -e ".[yaml]"                                         # or from a clone's folder, editable
```

The `yaml` group is for the YAML configurations. The installed package holds the code, the command `pyrec`, and the check after an install; the tutorials, the tests, the benchmarks, and the documents are in the repository, so clone it for them (`git clone https://github.com/kailicao/pyrec`).

pyrec holds no tables of its own: YREC's tables and starting models stay in a clone of YREC, found through `YREC_INPUT` and `YREC_START`.

pyrec agrees with the Fortran to the last bit on Linux on x86-64 with glibc, whose vector math gfortran's optimized code calls (`support/libmvec.py`); elsewhere it runs, and the last digits may differ. It needs Python 3.12 or later. The first run compiles for a few minutes (the check below, about three), and later runs start at once from the caches: the tables' binary copies (`~/.cache/pyrec/tables`, or `PYREC_TABLES`), the generated chains (`~/.cache/pyrec/generated`), and Numba's cache (beside the installed modules), about 50 MB in all; with `NUMBA_CACHE_DIR` set, Numba's cache and the chains go there.

The tests, the benchmarks, and the notebooks find YREC's clone as `yrec/` beside this repository, in a project folder that also holds their working folder, `build/`; `YREC` and `BUILD` name other places ([tests](tests/README.md)). The notebooks and the benchmarks run the Fortran named by `YREC_EXE`; without it, the notebooks take `$BUILD/release/yrec` and the benchmarks `$YREC/src/yrec` (`make` in YREC's `src/` builds it).

## One run

A case runs from the same inputs as YREC, its two namelist files (YREC's `testsuite/` holds 51 cases). As in YREC, a run also writes into the starting models' folder, so point `YREC_START` at a copy of YREC's `startmodels/`, not at the clone's own:

```bash
export YREC=/path/to/yrec          # YREC's clone
cp -r $YREC/startmodels start && export YREC_INPUT=$YREC/input YREC_START=$PWD/start YREC_OUTPUT=out
pyrec --check                      # first, after an install: one short case against a frozen reference
python -m pyrec NML1 NML2          # or: python -m pyrec CONFIG.yaml (a YAML configuration; --help lists the options)
```

`pyrec --check` runs a 0.3 M☉ star to the main sequence against a frozen reference; it writes nothing into the clone. Then, for example, `python -m pyrec $YREC/testsuite/Test_solarGS98_base.nml1 $YREC/testsuite/Test_solarGS98_base.nml2` runs the standard solar model to the Sun's age; installed, the package's command `pyrec` takes the same arguments. The namelists name their files as `{YREC_INPUT}/…`, `{YREC_START}/…`, and `{YREC_OUTPUT}/…`, each filled from the environment variable of that name (by default `../../input`, `../../startmodels`, and `output`, from the working folder, as in YREC); `bench/run_case.sh` makes a private copy of the starting models for each case, and a run from YAML makes one by default.

From Python, a case runs from a YAML configuration (the 51 test-suite cases and YREC's sample case are in `tutorials/yaml/`), with a private copy of the starting models by default:

```python
import pyrec
model = pyrec.run("tutorials/yaml/Test_solarGS98_base.yaml", "out",
                  yrec_input="/path/to/yrec/input", yrec_start="/path/to/yrec/startmodels")
model.history["log_teff"]    # the run's track, one value per step
```

The notebooks in `tutorials/` run these 52 cases so, one per notebook, and plot what each case teaches ([`tutorials/README.md`](tutorials/README.md)).

## The parts

- **The run** (the package's top): the command, the job (`driver.py`), the calibrations, and runs from YAML (`runner.py`, `config.py`) or over a grid (`grid.py`).
- **One step and the star** (`model.py`, `state.py`): a `Model` advances its `State`, the star at one moment (156 named fields), through the stages of YREC's step in YREC's order.
- **The families**, each a base class to subclass and YREC's default: the physics (`physics/`: the equation of state, opacity, atmosphere, nuclear network, convection, diffusion, rotation, and mass loss) and the numerics (`numerics/`: the solver, the time step, and the rezoner).
- **Where the families meet YREC's loops** (`support/`): the State's fields copied to the translated routines' variables and back, and the compiled chains (YREC's hot loops compiled end to end with Numba), generated so that they call the installed families' methods (through `support/hook.py`).
- **YREC's routines** (`_translated/`): one module per Fortran file, under its name, in folders by topic, the hot loops compiled with Numba. The default families call these routines unchanged, which keeps the outputs byte for byte the Fortran's.

[The design](docs/design.md) describes each part; [Conventions](docs/conventions.md) gives how the translation is written; [Where the Python differs from the Fortran](docs/differences.md) says which Fortran it follows and lists the five paths where it differs from it.

## Checks and speed

pyrec runs all 51 cases of YREC's test suite with every output file byte-identical to the Fortran's, and each routine on the runs' path agrees with the Fortran to the last bit on calls recorded from it ([the checks](docs/checks/README.md); [what runs today](docs/status.md)). With a warm Numba cache, it takes 0.78 to 1.75 times the Fortran's time on the 49 cases the Fortran finishes (median 0.93; [speed](docs/speed.md)). The tools are in `scripts/` ([`scripts/README.md`](scripts/README.md)) and `bench/` ([`bench/README.md`](bench/README.md)).

## Licensing

Open: The repository has no license file yet, and its license is to follow YREC's, which has none yet. Some of YREC's routines, and so their translations here, follow *Numerical Recipes* (Press et al.), whose license restricts redistributing its code: SPLINE and SPLINT (`cspline.py`, `splint.py`, `splintd2.py`, `kspline.py`, `ksplint.py`), LUDCMP and LUBKSB (`ludcmp.py`, `lubksb.py`), POLINT (`polint.py`), RZEXTR (`ratext.py`), the modified midpoint step of the Bulirsch-Stoer method (`mmid.py`), TRAPZD (`trapzd.py`), HUNT (in `condopacp.py`), Shell's sort (in `alfilein.py`), and the tridiagonal (Thomas) solve in `getqua.py` and `ctridi.py` (TRIDAG); each file names its source.
