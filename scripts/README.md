# Scripts

In `scripts/`, run from the repository's folder unless the script's docstring says otherwise (`run_suite.py` runs from a working folder under `build/`, as [tests/README.md](../tests/README.md) gives it; each script's docstring gives its options):

- **Running and testing:** `run_suite.py` (the test suite, every test file in a process of its own, several at once, resumable; [Conventions, Testing](../docs/conventions.md#testing)), `record_calls.py` (records what YREC's routines take and give at chosen models of a run, and replays the Python translations on the same arrays), `build_f2py.sh` (one of YREC's source files isolated as a Python extension with f2py, for those replays), `gen_tests.py` (a group's recording commands and its test file's skeleton), `clear_cache.py` (deletes the Numba cache entries an edit has made stale), and `warmup.py` (fills the cache before a first run; [Conventions, Numba](../docs/conventions.md#numba)).
- **Translating and compiling:** `precheck.py` (a static check of a Fortran file and its translation before the file's first replay), `gen_kernel.py` (a Numba kernel's interface stub for a routine, from `precheck.py`'s report), and `numba_audit.py` (what Numba left in the compiled kernels: reference counting, error checks, calls, and vector instructions).
- **Speed:** `profile_run.py` (a whole run timed by routine group, without a profiler's inflation of Python-heavy code) and `bench_eos.py` (the OPAL 2006 EOS kernels against gfortran's code, warm, on the recorded calls).
- **The NPY path:** `tables_to_npy.py` (the binary copies of the text tables a case reads, or a check of them against the text), `tables_set.py` (a set of the copies and the text files no copy replaces, with a manifest of checksums, for a run without YREC's tables: built from cases, fetched from a URL, or checked) and `npz_to_text.py` (YREC's text files written from a run whose output was recorded).
- **The families:** `compiled_tree.py`, `export_names.py`, and `check_names.py` (below).
- **Shared by the scripts:** `module_paths.py` (each of the package's modules by its file name, for the scripts that read the code as files).

In `bench/`, the tools that check pyrec against YREC's Fortran on whole runs: the survey of the 51 test-suite cases or of any folder of cases, the speed table, and the profiles of both codes. They need YREC's clone and a Fortran build; [`bench/README.md`](../bench/README.md) says how to run them.

## The families' scripts

- `python scripts/compiled_tree.py --package pyrec --out OUT` (`--package`: the package, whose families' compiled methods the chains call) writes the trees of what is compiled and what falls back to plain Python when a family is plain (`--plain FAMILY`), read from the code with `ast` (the stages from the `Model`'s code, the translated routines each default calls from its `WRAPS` table), with YREC's call graph (the map site's `callgraph.json`) and the run's path (`--path-csv`, a coverage table of the solar run, not in the repositories);
- `python scripts/export_names.py --out OUT` writes the State's and the families' name tables for the design pages;
- `python scripts/check_names.py --check` checks that each of YREC's variables has one descriptive name, in each module and across them (exit status 1 if not).
