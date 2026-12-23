"""Tests of the Allard atmospheres at three more metallicities: tests/test_ts_allard.py's routines, replayed as there,
on arrays recorded from the three test-suite cases YREC's development branch added with its new grid of starting
models (Dec 2026): Test_m0p3feh+0p5GS98_Allard_ZAMS, Test_m0p3feh-0p5GS98_Allard_ZAMS, and
Test_m0p3feh-1p0GS98_Allard_ZAMS (0.3 Msun to the ZAMS, KTTAU = 4, at [Fe/H] = +0.5, -0.5, and -1.0, with the OPAL
2006 EOS table of each Z).

The replays are test_ts_allard.py's own (its ORDER, check(), and the rest): for each set, this file points that
module's set paths (GROUP, DUMPS, WORK) and record_calls' sandbox and case (rc.REC, rc.CASE) at the set, runs its
check(), and puts them back. Each set skips without its recordings.

    python -m pytest tests/test_ts_allard_feh.py          # skips without recordings

The recordings (on OSC's Cardinal: 139, 144, and 142 dumps), each from build/test-cwd-<set>/, with test_ts_allard.py's
targets and its case in PYREC_CASE (the models spread over each run as there):
    export PYREC_CASE=testsuite/Test_m0p3feh+0p5GS98_Allard_ZAMS
    L='~esk,esk2,t6list,xz,captalex06,epl,cappa2,cappa,tablenv,tablex,tabley,tablez'
    python ../../pyrec/scripts/record_calls.py --set ts-allard-p05 build 'sort_shell@3' 'alprint@3' 'altabinit@3' \\
        'alfilein+*@3' 'locate@3' 'polint@3' 'alsurfp@3' "surfbc+*@3$L" "setups+*@3$L" alatm01_mod alatm02_mod \\
        --models 0,42,43,44,51,71,101,141,191,241,271,276,280
    python ../../pyrec/scripts/record_calls.py --set ts-allard-p05 run
and likewise ts-allard-m05 (Test_m0p3feh-0p5GS98_Allard_ZAMS; --models 0,61,62,63,70,90,120,160,210,250,275,282,286)
and ts-allard-m10 (Test_m0p3feh-1p0GS98_Allard_ZAMS; --models 0,64,65,66,73,93,123,163,213,253,280,287,291).
The runs end at models 281, 287, and 292.

Functions
---------
have_dumps : Whether a set's recordings are present.
use_set : Point test_ts_allard.py and record_calls at a set, and back.

Tests
-----
test_against_fortran : Each routine of test_ts_allard.ORDER, for each set, against its recording and the Fortran.

"""

import glob
import os
import sys
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_ts_allard as base  # noqa: E402
from test_ts_allard import rc  # noqa: E402

# The recording sets (BUILD/record/<set>) and their cases (PYREC_CASE).
CASES = {
    "ts-allard-p05": "testsuite/Test_m0p3feh+0p5GS98_Allard_ZAMS",
    "ts-allard-m05": "testsuite/Test_m0p3feh-0p5GS98_Allard_ZAMS",
    "ts-allard-m10": "testsuite/Test_m0p3feh-1p0GS98_Allard_ZAMS",
}


def have_dumps(name: str) -> bool:
    """Whether a set's recordings are present.

    Parameters
    ----------
    name : str
        The set.

    Returns
    -------
    bool
        True if BUILD/record/<set>/dumps holds any dump.

    """
    return bool(glob.glob(os.path.join(base.BUILD, "record", name, "dumps", "*_m*.npz")))


@contextmanager
def use_set(name: str):
    """Point test_ts_allard.py's set paths and record_calls' sandbox and case at a set, and back after.

    Parameters
    ----------
    name : str
        The set.

    """
    saved = (base.GROUP, base.DUMPS, base.WORK, rc.REC, rc.CASE)
    base.GROUP = os.path.join(base.BUILD, "record", name)
    base.DUMPS = os.path.join(base.GROUP, "dumps")
    base.WORK = os.path.join(base.BUILD, f"test-cwd-{name}")
    rc.REC, rc.CASE = base.GROUP, CASES[name]
    try:
        yield
    finally:
        base.GROUP, base.DUMPS, base.WORK, rc.REC, rc.CASE = saved


try:
    import pytest

    @pytest.mark.parametrize("name", base.ORDER)
    @pytest.mark.parametrize("set_name", list(CASES))
    def test_against_fortran(set_name: str, name: str) -> None:
        """Each routine of test_ts_allard.ORDER, for each set, against its recording and the f2py-isolated Fortran."""
        if not have_dumps(set_name):
            pytest.skip(f"no recordings in BUILD/record/{set_name}/dumps (record_calls.py)")
        with use_set(set_name):
            base.check(name)
except ImportError:  # run as a script without pytest
    pass
