# Where the Python differs from the Fortran

The Fortran the Python reproduces is YREC at 7be4133 with the fixes of three pull requests to YREC's development branch: 38 suspected bugs fixed, and a step that fails to converge retried from its start with its time step halved, up to five times (`main.f`, `stepsave.f`, `crrect.f`, `coefft.f`), as the `Model` does (`pyrec/model.py`; `run.retry_failed_step`, on by default). Each fixed line carries a comment `YREC's fix of <file>.f bug N`, whose write-up is on the site's page of that file. The byte-for-byte checks compare with that Fortran; results dated before Dec 8, 2026 ([status](status.md), [speed](speed.md), [checks](checks/README.md)) were measured against 7be4133 without the fixes. The 31 files the fixes change, `stepsave.f` among them, are translated as fixed: Their modules' headers and `Translates:` lines say "7be4133 with its pull requests' fixes," and their Fortran line citations are the fixed files' lines (the pull requests' branches `kc-wrong-output`, `kc-wrong-results`, and `kc-step-retry`, merged). The other 252 files are as at 7be4133, the commit the site maps.

On five paths where the Fortran has a suspected bug, its behavior is undefined (a read or write outside an array) or IEEE-specific (NaN, overflow), and the Python does not yet reproduce it; the site's page of each file gives the bug.

- `calcad.py` can raise `ZeroDivisionError` where the Fortran gives an infinity or a NaN (calcad.f, bug 7, on a path that cannot be reached at 7be4133).
- `hpoint.py` sizes `nflag` with 102 elements, so it stays in bounds where the Fortran writes past `NFLAG(101)` (hpoint.f, bug 2).
- `liburn2.py` reads `hro[0]` as 0 where the Fortran reads outside its array (liburn2.f, bug 4).
- `microdiff_run.py` prints 0 where the Fortran prints values left from an earlier call.
- `meval.py` reads `xval[0]`, and would raise `IndexError` at `xval[nume+1]`, where the Fortran reads outside its array (meval.f, bug 1).

`version.GIT_HASH` is the translated commit's hash (`7be4133`), as the Makefile's build gives it.

Where IEEE arithmetic defines the Fortran's result (an infinity or a NaN, from a division by zero or an overflow), pyrec reproduces it (`liburn.safedivexp`, `liburn.exp_ieee`, and NumPy's floats), as on every path the test suite's cases reach, and in `wtime.py`'s 0/0 (wtime.f, bug 1); the `ZeroDivisionError` of `calcad.py` above is on a path that cannot be reached at 7be4133. The undefined reads are marked as such, since no translation can match them.
