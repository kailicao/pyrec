"""Tests of the EOS family: names, State's saha_guess, the hook, and the default family against the translated eqstat
bit for bit, without a whole run (the translated modules' state set from the recorded qenv calls of
tests/test_envelope.py, tables included).

Functions
---------
test_names : EOSBase is the base class (no class Eos); NAMES maps every argument and result.
test_state_saha_guess : State.saha_guess starts at YREC's DATA, copies deeply, survives the NPZ round trip.
test_hook : hook.py's EOS binding: the default family, the translated routines' own binding, the plain calls routed.
test_pyrec_binding : eqstat2._eos_point (the guess an argument) against eqstat2._eqstat2_k (gs.ssv), on recorded calls.
test_family_vs_eqstat : EOS() and a plain-Python subclass on a small grid around recorded calls, against the translated
    eqstat point by point (the guess carried alike).

Run from the repository (the kernels compile on first use; BUILD as for tests/test_envelope.py):

    PYTHONPATH=. NUMBA_CACHE_DIR=<cache> python -m pytest -q tests/test_eos_family.py

"""

import os
import sys
import warnings

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
sys.path.insert(0, PYREC)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PYREC, "scripts"))

import record_calls as rc  # noqa: E402
import test_envelope as te  # noqa: E402

from pyrec._translated.eos import eos06misc_mod, eqsaha, eqstat, eqstat2, esac06, scveos_mod  # noqa: E402
from pyrec.support import hook as families  # noqa: E402
from pyrec import physics  # noqa: E402
from pyrec.physics.eos import EOS, NAMES  # noqa: E402
from pyrec.family import PlainFamilyWarning  # noqa: E402
from pyrec.state import State, name_table  # noqa: E402

CALLS = (0, 7, 23, 51)        # recorded qenv calls (several models)
needs_dumps = pytest.mark.skipif(not te.dumps_of("qenv"),
                                 reason="no recordings in build/record/g2/dumps (record_calls.py)")


@pytest.fixture(autouse=True, scope="module")
def _pyrec_modules_restored():
    """With the other test files in one process: the recorded calls set pyrec's module state (settings, tables);
    put every pyrec module's variables back after this file, so that later test files see pyrec's defaults."""
    saved = {}
    for name, mod in list(sys.modules.items()):
        if name.startswith("pyrec.") and mod is not None:
            saved[name] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(mod).items()
                           if not k.startswith("__")}
    yield
    for name, values in saved.items():
        mod = sys.modules[name]
        for k, v in values.items():
            cur = getattr(mod, k, None)
            if isinstance(v, np.ndarray) and isinstance(cur, np.ndarray) and cur.shape == v.shape \
                    and cur.dtype == v.dtype:
                cur[...] = v          # in place: kernels' tuples share these arrays
            else:
                setattr(mod, k, v)


class PlainEOS(EOS):
    """The default with its static methods as plain Python."""

    point = staticmethod(EOS.point.py_func)
    update_hints = staticmethod(EOS.update_hints.py_func)


def _set_from(i):
    """The translated modules' state of recorded qenv call i (tables included); returns (tl, pl, x, z)."""
    d = te.fill(te.load(te.dumps_of("qenv")[i]), "qenv")
    rc.set_pyrec(d)
    y = d["in__y"]
    return float(y[1]), float(d["in__x0"]), float(d["in__x"]), float(d["in__z"])


class _Snapshot:
    """The EOS's module state, saved and restored (as eval_eos.py's)."""

    def __init__(self):
        self.arrays = [(a, a.copy()) for t in (esac06.eos_tuple(), eqstat2.eq2_tuple()) for a in t
                       if isinstance(a, np.ndarray)]
        self.scalars = (scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3, eos06misc_mod.l2)

    def restore(self, guess):
        for a, c in self.arrays:
            a[...] = c
        eqsaha.sv[...] = (0.1, 0.0, 0.0)
        guess[...] = (0.1, 0.0, 0.0)
        scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3, eos06misc_mod.l2 = self.scalars


def _reference(PL, TL, x, z):
    out = np.full((21,) + PL.shape, np.nan)
    ion = np.full((3,) + PL.shape, np.nan)
    ksaha = 0
    for idx in np.ndindex(PL.shape):
        f = np.zeros(4)
        v = eqstat.eqstat(float(TL[idx]), 0.0, float(PL[idx]), 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, ksaha)
        out[(slice(None),) + idx] = [float(t) for t in v[:21]]
        ion[(slice(None),) + idx] = f[1:4]
        ksaha = int(v[21])
    return out, ion


def test_names():
    assert hasattr(physics, "EOSBase") and not hasattr(physics, "Eos")
    assert physics.Physics.__dataclass_fields__["eos"].default_factory is physics.EOSBase
    assert issubclass(EOS, physics.EOSBase)
    args = EOS.point.py_func.__code__.co_varnames[:EOS.point.py_func.__code__.co_argcount]
    missing = [n for n in (*args[:-1], *physics.EOS_POINT_FIELDS) if n not in NAMES]
    assert not missing, missing


def test_state_saha_guess(tmp_path):
    s = State(jmax=3)
    assert s.saha_guess.tolist() == [0.1, 0.0, 0.0]
    c = s.copy()
    c.saha_guess[0] = 0.2
    assert s.saha_guess[0] == 0.1 and "saha_guess" in s.differences(c)
    row = [r for r in name_table() if r["name"] == "saha_guess"][0]
    assert row["yrec"] == "e, sahex1, sahex2" and row["role"] == "carried"
    s.saha_guess[...] = (0.14, 0.31, 0.025)
    p = tmp_path / "s.npz"
    s.to_npz(p)
    assert State.from_npz(p).equals(s)


@needs_dumps
def test_hook():
    old = dict(families._installed)
    try:
        families._installed.pop("eos", None)
        assert type(families.eos()) is EOS                   # the default when pyrec imports
        assert families.PyrecEOS.point is eqstat2._eos_point
        ea = families.eos_chain_args()
        assert len(ea) == 4 and ea[2] is eqsaha.sv and len(ea[1]) == len(eqstat.eos_args()) and ea[3].shape == (16,)
        calls = []

        class Counting(EOS):
            def plain(self, *args):
                calls.append(args[0])
                return super().plain(*args)

        families.install(eos=Counting())
        from pyrec._translated.solver import physic                     # their eqstat is families.eqstat now
        from pyrec._translated.convection import sconvec                     # their eqstat is families.eqstat now
        assert physic.eqstat is families.eqstat and sconvec.eqstat is families.eqstat
        _set_from(0)
        f = np.zeros(4)
        families.eqstat(5.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.7, 0.02, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, 0)
        assert calls == [5.0]
    finally:
        families._installed.clear()
        families._installed.update(old)
        families._chains = None


@needs_dumps
def test_pyrec_binding():
    for i in CALLS:
        tl, pl, x, z = _set_from(i)
        snap = _Snapshot()
        ea = eqstat.eos_args()
        res = []
        for which in (0, 1):
            g = np.zeros(3)
            snap.restore(g)
            f = np.zeros(4)
            if which == 0:
                v = eqstat2._eqstat2_k(tl, 0.0, pl, 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0,
                                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, 0, *ea[:19],
                                       scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3, eos06misc_mod.l2, *ea[19:])
            else:
                v = eqstat2._eos_point(tl, pl, 0.0, x, z, np.zeros(16), f, 0.0, 0.0, 0.0, 0.0, True, False, 0, ea[16],
                                       ea[17], ea[18], scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3,
                                       eos06misc_mod.l2, eqsaha.sv, ea)
            res.append((np.array([float(t) for t in v]).tobytes(), f.tobytes(), eqsaha.sv.tobytes()))
        assert res[0] == res[1], i


@needs_dumps
@pytest.mark.parametrize("i", CALLS)
def test_family_vs_eqstat(i):
    tl, pl, x, z = _set_from(i)
    TL, PL = np.meshgrid(tl + np.linspace(-0.3, 0.3, 7), pl + np.linspace(-0.5, 0.5, 9), indexing="ij")
    snap = _Snapshot()
    guess = State(jmax=1).saha_guess
    snap.restore(guess)
    a = EOS()(PL, TL, x, z, saha_guess=guess)
    g_a = guess.copy()
    snap.restore(guess)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = PlainEOS()(PL, TL, x, z, saha_guess=guess)
    assert any(issubclass(m.category, PlainFamilyWarning) for m in w)
    snap.restore(guess)
    ref, ref_ion = _reference(PL, TL, x, z)
    va, vb = np.stack(a[:21]), np.stack(b[:21])
    assert va.tobytes() == vb.tobytes() and a.ionization.tobytes() == b.ionization.tobytes()
    assert va.tobytes() == ref.tobytes()
    assert a.ionization.tobytes() == ref_ion.tobytes()
    assert g_a.tobytes() == eqsaha.sv.tobytes()            # the State's guess ends where eqsaha's does
    # A full composition passed in (as coefft passes the shell's column): the default reads X and Z only.
    comp = np.zeros((16,) + PL.shape)
    comp[1], comp[2], comp[3], comp[4] = x, 1.0 - x - z - 1e-5, z, 1e-5
    snap.restore(guess)
    c = EOS()(PL, TL, x, z, saha_guess=guess, composition=comp)
    assert np.stack(c[:21]).tobytes() == va.tobytes()
