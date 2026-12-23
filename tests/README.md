# pyrec's tests

The suite runs one test file per process, several at once, from a working folder under `build/` (or the folder `BUILD` names):

```bash
python3 ../pyrec/scripts/run_suite.py -j 4      # from build/ in the project folder; --quick for the quick tier
```

What a test needs decides whether it runs or skips, so the suite can be run with any part of what follows ([conventions](../docs/conventions.md), Testing, and What the tests need beyond the repository):

- **pyrec and YREC's clone** (`YREC`, else `yrec/` beside this repository): the tests of the framework, the configurations and the command, the compiled kernels, the binary tables, and the numerics, and the check after an install (`test_run_config.py`, a full run of a 0.3 M☉ case). With these alone, 158 tests pass and the other 393 skip, in about three minutes on four cores (Dec 8, 2026).
- **gfortran** adds the unit tests that compile YREC's lines and compare them with the translation (the `*_util.py` files, `test_netcomp.py`'s neutrino kernel). They copy the lines by number from the clone, which must then hold the pull requests' fixes ([differences](../docs/differences.md)).
- **The f2py extensions and the recordings** under `BUILD` (`scripts/build_f2py.sh`, `scripts/record_calls.py`; 20 GB with the test suite's sets recorded at YREC's 9568e13, Dec 17, 2026) add the replays: each routine against the Fortran on the calls recorded from YREC's runs ([replays](../docs/checks/replays.md)).
