# bench: pyrec against YREC's Fortran

The tools that check pyrec against YREC, the same inputs giving the same outputs, and time it. Each runs a case through the Fortran and through pyrec, from this repository, with the same namelists. It then compares every file the Fortran wrote with pyrec's, byte for byte. pyrec's tests (`tests/`, run by `scripts/run_suite.py`) check pieces of the code; these tools check whole runs.

## What they need

None of these is in the repository:

- **YREC's clone,** for its cases, tables, and start models: `$YREC`, or `../yrec` beside this repository.
- **YREC built,** for the reference runs and the timing: `$YREC_EXE`, or `$YREC/src/yrec`: YREC with the three pull requests merged, built as the [README](../README.md) gives it (The Fortran to compare with); a clone at 7be4133 builds the unfixed code, and today's `development` holds later changes pyrec has not been checked against. Bit-for-bit agreement holds for the compiler and libraries pyrec was checked with ([`docs/checks/whole-runs.md`](../docs/checks/whole-runs.md)).
- **The Fortran's reference runs:** made by the tools themselves, once per case, into `$BENCH_REF` (default `$BENCH_OUT/ref`), and reused. The first survey therefore also runs the Fortran.
- **A folder for the runs,** outside the repository: `$BENCH_OUT`, default `${TMPDIR:-/tmp}/pyrec-bench`. A survey of the 51 cases wrote 4.1 GB of pyrec's runs and 1.8 GB of references on Cardinal.
- For `fortran_profile.sh` only: YREC built with `-pg` (`$YREC_PG_EXE`) and `gprof`.

`BENCH_JOBS` sets how many runs go at once (default: the cores the process may use), and `PYREC_CAP` each pyrec run's limit in seconds (default 7200). Every other setting in the environment reaches pyrec's runs unchanged (`PYREC_IO`, `PYREC_TABLES`, `NUMBA_CACHE_DIR`, and the rest).

## The tools

All run from anywhere; each script's opening comment says more.

| Tool | What it does | Results in `$BENCH_OUT` |
|---|---|---|
| `survey.sh [CASE ...]` | pyrec on YREC's test-suite cases (56 at 9568e13), or on any folder of cases (`BENCH_CASES`), each against the Fortran: the exit code and every file. Resumable. | `survey/results.tsv`, `survey/<case>.txt` |
| `timing.sh [CASE ...]` | The speed table: the Fortran and pyrec started together on each case, so that both see the same load; the longest cases first. Run it after a survey (Numba's cache warm) and with nothing else running. | `timing/times.tsv` |
| `profile.sh CASE ...` | Where a pyrec run's time goes, by routine group (`scripts/profile_run.py`), with the run's files checked against the Fortran's. | `profile/<case>.md` |
| `fortran_profile.sh [CASE ...]` | The Fortran's own profile of each case, by gprof, to read beside `profile.sh`'s. | `fortran_profile/<case>.txt` |
| `prof_sum.py PROFILE_DIR [TIMES_TSV] [N]` | `profile.sh`'s tables summed over the cases: the groups, the N routines that take the most time, and a line a case. | its output |
| `fprof_cmp.py FPROF_DIR PROFILE_DIR TIMES_TSV` | The Fortran's seconds in each main routine (from gprof's shares and the timing table) beside pyrec's, case by case. | its output |
| `run_case.sh EXE NML1 NML2 OUTDIR` | One run, by the Fortran or by pyrec, in a folder of its own with a private copy of the start models, so that no run writes into the clone. The others call it. | `OUTDIR` |
| `compare.py FORTRAN_DIR PYREC_DIR` | Every file of a Fortran run against pyrec's: `same`, `DIFFERS`, or `MISSING`. | its output |
| `coverage.sh [CASE ...]` | What of YREC's code the cases run: YREC built with gcov's counters, the cases run by it, the counts summed (`counts.py coverage`). Resumable. | `coverage/coverage.md`, `coverage/coverage.csv` |
| `counts.py runs SURVEY.tsv ...` | The whole runs counted from surveys' results, set by set and in all; `counts.py coverage BUILD` counts the routines and lines run, from a coverage build. | its output |

## Common checks

```bash
bench/survey.sh                       # YREC's 56 test-suite cases at 9568e13; "56 identical of 56" is the target
BENCH_CASES=$YREC/sample_cases/lowerMS bench/survey.sh SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS   # the ZAMS case alone, a quick check
BENCH_CASES=../bugs/namelists bench/survey.sh   # the made-up cases of pyrec-map's suspected bugs (in its bugs/namelists/: clone https://github.com/kailicao/pyrec-map, and this repository inside its folder)
BENCH_OUT=$TMPDIR/bench-bc NUMBA_BOUNDSCHECK=1 NUMBA_CACHE_DIR=$TMPDIR/numba-bc PYREC_CAP=14400 bench/survey.sh   # Numba's bounds check on
bench/timing.sh                       # after a survey, alone on the machine
bench/profile.sh Test_solarGS98_yaleeos
```

- **The made-up cases.** They are kept with the suspected bugs they test, in pyrec-map's `bugs/namelists/` (the site's repository). The third line runs them; its path holds when this repository sits in pyrec-map's folder, as on the project's computers.
- **The bounds check.** It is slower and compiles other code, so it takes a Numba cache of its own and a longer limit.
- **A pass of its own.** A survey after a code change takes another `BENCH_OUT`, and a Numba cache of its own when kernels in other files changed (Numba does not recompile a kernel's callers in other files). The references can stay shared through `BENCH_REF`.
