"""Settings shared by pyrec's tests (pytest reads this file first; the test files import quick_subset from it).

The quick tier (Nov 15, 2026): with the environment variable PYREC_QUICK=1, each test replays a subset of the
recorded calls, about 50 per routine, instead of every call; unset (or 0), every call is replayed, as before. The
subset is chosen by quick_subset():

    from conftest import QUICK, quick_subset
    files = quick_subset(dumps_of(name))                 # calls independent of each other: a spread
    files = quick_subset(dumps_of(name), prefix=True)    # a sequence (SAVE'd state carries over): a prefix

    PYREC_QUICK=1 python -m pytest tests/test_eqstat.py  # from a working folder under build/, as always
    PYREC_PLAIN=1 python -m pytest tests/test_eqstat.py  # adds the plain path (see PLAIN below)

A spread keeps the order and always holds the first calls, the first call of each recorded model (where a dump
holds the large tables recorded with ~VAR, which later calls of the model take from it), and calls spread evenly over
the rest. A sequence replayed from the initial state (eqsaha's starting guess, envint's last step, a child target's
window) is truncated to its first n calls instead, so that it still starts where the run started. The quick tier is
for iterating on a fix; a file is confirmed with every call (PYREC_QUICK unset).

The suite runs one test file per process: the files cannot share one, since test_envelope.py and test_structure.py
subclass and reassign record_calls.Sandbox at import (run together, the files fail on each other's sandboxes, with
FileExistsError on the fort.N links). scripts/run_suite.py runs every file in its own process, several at once:

    python3 scripts/run_suite.py -j <cores>              # the full suite, from a working folder under build/
    python3 scripts/run_suite.py --quick -j <cores>      # the quick tests (PYREC_QUICK=1)
"""

import os
import re

QUICK = os.environ.get("PYREC_QUICK", "").strip() not in ("", "0")

# The plain path: by default a routine with a Numba kernel is tested
# on its Numba path only, against the f2py-isolated Fortran and the recording; routines without a kernel run plain,
# their only path. PYREC_PLAIN=1 adds the plain path and the comparison of plain and Numba to the last bit, to locate
# a mismatch (as test_structure.py's and test_envelope.py's --plain).
PLAIN = os.environ.get("PYREC_PLAIN", "").strip() not in ("", "0")


def quick_subset(seq, n=50, first=5, prefix=False):
    """seq as a list, or in the quick tier (PYREC_QUICK=1) a subset of about n items in their order: with prefix, the
    first n; otherwise the first `first`, the first item of each model (dump names ..._m<model>_<call>.npz), and an
    even spread over the rest, n in all (more only where there are more models than n - first)."""
    seq = list(seq)
    if not QUICK or len(seq) <= n:
        return seq
    if prefix:
        return seq[:n]
    keep = set(range(min(first, len(seq))))
    seen = set()
    for i, x in enumerate(seq):
        m = re.search(r"_m(\d+)_", os.path.basename(str(x)))
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            keep.add(i)
    rest = [i for i in range(len(seq)) if i not in keep]
    k = max(0, n - len(keep))
    if k and rest:
        step = len(rest) / k
        keep |= {rest[int(j * step)] for j in range(min(k, len(rest)))}
    return [seq[i] for i in sorted(keep)]
