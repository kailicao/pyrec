"""Fast tests of the network family (no whole run): the network's evaluation without a model against the translated
engeb point by point, bit for bit; the composition and shear modules; the stage methods' mapping of State's fields onto
the translated routines; the names. The bits of composition and shear against physic on a real model are checked on
whole runs (which set the tables), not here.

Run from the repository (it compiles the network's grid chain on a cold cache):
    PYTHONPATH=. NUMBA_CACHE_DIR=<cache> python -m pytest -q tests/test_netcomp.py
"""

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import warnings

import numpy as np
import pytest

from pyrec.support import accel, hook as families
from pyrec._translated.io import constants_mod, nmlpar_mod
from pyrec._translated.network import cross_mod, engeb
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.network import neutrino as neutrino_m
from pyrec._translated.convection import mix as pmix
from pyrec.physics import composition, shear
from pyrec import physics
from pyrec.physics.diffusion import Diffusion
from pyrec.family import PlainFamilyWarning
from pyrec.physics.mass_loss import MassLoss
from pyrec.physics.network import NAMES as NET_NAMES
from pyrec.physics.network import Network
from pyrec.physics.rotation import Rotation
from pyrec.state import State

JMAX = 40


@pytest.fixture
def physics_constants(monkeypatch):
    """The constants and cross sections the translated setup would set (setups, remap), for a run-free evaluation."""
    monkeypatch.setattr(constants_mod, "cln", math.log(10.0))
    monkeypatch.setattr(constants_mod, "cc13", 1.0 / 3.0)
    monkeypatch.setattr(constants_mod, "cc23", 2.0 / 3.0)
    monkeypatch.setattr(constants_mod, "cavog", 6.0221367e23)
    monkeypatch.setattr(cross_mod, "fo16", 1.0)
    monkeypatch.setattr(cross_mod, "fc12", 1.0)
    monkeypatch.setattr(cross_mod, "qs0e", np.full(9, 1.0e-3))
    monkeypatch.setattr(cross_mod, "qqs0ee", np.full(9, 1.0e-4))


def _grid():
    tl = np.repeat(np.linspace(5.2, 7.3, 15), 6)          # below TCUT(1) = 6.5 (the default) too
    dl = np.tile(np.linspace(-2.0, 2.5, 6), 15)
    comp = np.zeros((16, tl.size))
    comp[1], comp[2], comp[3], comp[4] = 0.70, 0.28, 0.02, 1.0e-4
    comp[5], comp[6], comp[7], comp[9], comp[11], comp[12] = 3e-3, 4e-5, 1e-3, 9e-3, 2e-5, 2e-5
    return dl, tl, comp


def _reference(dl, tl, comp):
    rates = tuple(np.zeros(dl.size + 1) for _ in range(15))
    out = np.empty((11, dl.size))
    ab = comp[list(physics.NETWORK_SPECIES)]
    for i in range(dl.size):
        out[:, i] = engeb.engeb(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(dl[i]), float(tl[i]),
                                *(float(v) for v in ab[:, i]), i + 1, *rates, 0.0, 0.0, 0.0)
    return out, np.stack([r[1:] for r in rates])


def _stack(res):
    return np.stack([getattr(res, k) for k in physics._POINT_ORDER]), res.rates


def test_network_on_arrays_matches_engeb_point_by_point(physics_constants, monkeypatch):
    monkeypatch.setattr(ovrtrn_mod, "taucz", 0.0)
    dl, tl, comp = _grid()
    keep = engeb.state_in().copy()
    res = Network()(dl, tl, comp)
    assert engeb.state_in().tobytes() == keep.tobytes()       # the evaluation leaves the saved scalars as found
    ref, ref_rates = _reference(dl, tl, comp)
    a, ar = _stack(res)
    assert np.isfinite(a).all()
    assert a.tobytes() == ref.tobytes()
    assert ar.tobytes() == ref_rates.tobytes()
    assert (res.epsilon[tl > 6.6] > 0).all()


def test_plain_network_warns_and_matches(physics_constants, monkeypatch):
    monkeypatch.setattr(ovrtrn_mod, "taucz", 0.0)

    class PlainNetwork(Network):
        point = staticmethod(Network.point.py_func)
        serves = staticmethod(Network.serves.py_func)

    dl, tl, comp = _grid()
    fam = PlainNetwork()
    assert not fam.is_compiled and Network().is_compiled
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = fam(dl, tl, comp)
    assert any(issubclass(x.category, PlainFamilyWarning) for x in w)
    a, ar = _stack(res)
    b, br = _stack(Network()(dl, tl, comp))
    assert a.tobytes() == b.tobytes() and ar.tobytes() == br.tobytes()


def test_network_serves_and_saved_state(physics_constants):
    d = Network().kernel_args()
    # The kernel computes the neutrino losses above TCUT(5): it serves every point.
    assert Network.serves(float(d.tcut[5]), d) and Network.serves(float(d.tcut[5]) + 0.01, d)
    s = State(jmax=JMAX)
    s.network_saved[:] = np.arange(18.0)
    d2 = Network().kernel_args(saved=s.network_saved)
    assert d2.ssv is s.network_saved
    assert d2._fields == engeb.ENGEB_FIELDS


def test_composition_mean_molecular_weight():
    rng = np.random.default_rng(1)
    h = np.zeros((16, JMAX + 1))
    h[1, 1:] = rng.uniform(0.0, 0.75, JMAX)
    h[4, 1:] = rng.uniform(0.0, 1e-4, JMAX)
    h[3, 1:] = 0.02
    h[2, 1:] = 1.0 - h[1, 1:] - h[3, 1:] - h[4, 1:]
    xe, ye, ze, y3e = 0.72, 0.26, 0.02, 3e-5
    w = composition.ATOMIC_WEIGHT
    amuenv = xe / w[1] + ye / w[2] + ze / w[3] + y3e / w[4]
    mu = composition.mean_molecular_weight(h, JMAX, xe, ye, ze, y3e, amuenv)
    inv_i = h[1] / w[1] + h[2] / w[2] + h[3] / w[3] + h[4] / w[4]
    inv_e = h[1] / w[1] + 2.0 * (h[4] / w[4] + h[2] / w[2]) + 0.5 * h[3]
    np.testing.assert_allclose(mu[1:], 1.0 / (inv_i[1:] + inv_e[1:]), rtol=1e-13)
    assert mu[0] == 0.0


def test_shear_limit(monkeypatch):
    monkeypatch.setattr(constants_mod, "cln", math.log(10.0))
    n = JMAX
    hs = np.zeros(n + 1)
    hs[1:] = np.linspace(30.0, 33.3, n)
    hp = np.zeros(n + 1)
    hp[1:] = np.linspace(17.0, 5.0, n)
    hd = np.zeros(n + 1)
    hd[1:] = np.linspace(2.0, -6.0, n)
    hg = np.zeros(n + 1)
    hg[1:] = 1.0e4
    lc = np.zeros(n + 1, dtype=bool)
    lc[30:] = True
    nab = np.full(n + 1, 0.25)
    nad = np.full(n + 1, 0.4)
    q = shear.stability_limit(hs, hp, hd, hg, lc, nab, nad, n)
    assert (q[31:] == 0.0).all() and (q[2:30] > 0.0).all()
    # Linear profiles: the four-point interpolation is exact, so the limit is the formula at the midpoint.
    im = 10
    mid = lambda a: 0.5 * (a[im] + a[im - 1])                                      # noqa: E731
    expect = 2.0 * math.sqrt(10.0 ** (mid(hd) - mid(hp)) * 0.15 * 1.0e8)
    assert q[im] == pytest.approx(expect, rel=1e-10)


def _recorder(log):
    def rec(name, ret=None):
        def f(*args):
            log.append((name, args))
            return ret
        return f
    return rec


def test_stage_methods_map_state_fields(monkeypatch):
    import pyrec.physics.mass_loss as mlm
    import pyrec.physics.network as netm
    import pyrec.physics.rotation as rotm
    from pyrec._translated.io import nmlpar_mod

    log = []
    rec = _recorder(log)
    monkeypatch.setattr(pmix, "mix_burn", rec("mix_burn"))
    monkeypatch.setattr(pmix, "mix_dburn", rec("mix_dburn"))
    monkeypatch.setattr(pmix, "mix_settle", rec("mix_settle"))
    monkeypatch.setattr(netm._lirate88, "lirate88", rec("lirate88"))
    monkeypatch.setattr(netm._liburn, "liburn", rec("liburn"))
    monkeypatch.setattr(mlm, "massloss", rec("massloss", (1.5, 33.0, True, 1.1, -0.5, False)))
    monkeypatch.setattr(rotm, "getw", rec("getw", (0.1, 0.2, True, 7)))
    monkeypatch.setattr(rotm, "fpft", rec("fpft"))
    monkeypatch.setattr(constants_mod, "csecyr", 3.15576e7)
    monkeypatch.setattr(nmlpar_mod, "ldify", True)
    monkeypatch.setattr(nmlpar_mod, "lexcom", True)       # the light elements at the start: with LEXCOM
    monkeypatch.setattr(nmlpar_mod, "lovste", False)
    s = State(jmax=JMAX)
    (s.n_shells, s.n_radiative_zones, s.n_mixed_zones, s.envelope_base_shell,
     s.envelope_base_shell_start) = 30, 2, 1, 25, 24
    s.radiative_zones[1] = (0, 1, 20)
    s.settling_on = True
    net = Network()
    net.burn(s, None, 3.15576e13, level=3)
    net.burn_deuterium(s, None, 3.15576e13)
    net.light_elements_start(s)
    net.light_elements(s, None, 2.0)
    Diffusion()(s, None, 2.0)
    dt = MassLoss()(s, 2.0)
    Rotation()(s, None, 2.0)
    calls = dict((k, a) for k, a in log)
    b = calls["mix_burn"]
    assert b[0] is s.composition and b[1] is s.log_density and b[2] is s.log_temperature
    assert b[3] is s.mass_between_centers and b[4:6] == (30, 3) and b[6] == pytest.approx(1.0e6)
    assert b[9] is s.mixed_zones
    assert pmix.mrzone[1].tolist() == [0, 1, 20]                     # the State's radiative zones copied in
    assert calls["mix_dburn"][4] == pytest.approx(1.0e6)
    assert [a[4] for k, a in log if k == "lirate88"] == [2, 1]
    assert s.overshoot_start == 0.0 and s.cz_base_radius_start == 0.0   # PSCAL0 (no LOVSTE), RBASE0
    assert calls["liburn"][6:] == (25, 25, 30) and calls["liburn"][2] is s.log_radius   # JENV0 set at the start
    assert calls["mix_settle"][0] == 2.0 and calls["mix_settle"][9] is s.convective
    assert calls["mix_settle"][10] is pmix.lcc and calls["mix_settle"][12] == 25   # MIX's LCC; JENV from the State
    assert dt == 1.5 and (s.log_total_mass, s.new_envelope, s.mass, s.envelope_fit_mass_old) == (33.0, True, 1.1, -0.5)
    assert (s.log_luminosity, s.max_omega_change, s.envelope_base_shell_start) == (0.1, 0.2, 7)
    assert calls["fpft"][4] is s.omega


def test_names_and_families():
    for base, cls in ((physics.NetworkBase, Network), (physics.DiffusionBase, Diffusion),
                      (physics.RotationBase, Rotation), (physics.MassLossBase, MassLoss)):
        assert issubclass(cls, base) and base.__name__ == cls.__name__ + "Base"
    fields = {n for n, _ in State.fields()}
    assert {"network_saved", "mean_molecular_weight", "thermal_diffusivity", "viscosity", "shear_limit"} <= fields
    assert set(NET_NAMES.values()) and all(isinstance(v, str) for v in NET_NAMES.values())
    assert type(families.stage("network")).__name__ == "Network"
    assert type(families.stage("mass_loss")).__name__ == "MassLoss"
    assert families.KERNELS["network_serves"] == ("network", "serves")


def test_network_size_is_data():
    assert Network.species == physics.NETWORK_SPECIES and len(Network.rate_names) == 15
    with pytest.raises(NotImplementedError):
        Rotation().torque(State(jmax=JMAX))
    with pytest.raises(NotImplementedError):
        MassLoss().rate(State(jmax=JMAX))
    with pytest.raises(NotImplementedError):
        Diffusion()(State(jmax=JMAX), None, 1.0, mixing=np.zeros(JMAX + 1))


# --- The neutrino losses above TCUT(5) in engeb's kernel -------------------------------------------------------------

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NU_FILES = ("neutrino", "nulosses", "sneut", "ifermi12", "zfermim12")


def _hot_grid():
    """Points above TCUT(5) = 7.5 (the default): log T 7.55-9.3, log rho -1 to 6.5."""
    tl = np.repeat(np.linspace(7.55, 9.3, 12), 8)
    dl = np.tile(np.linspace(-1.0, 6.5, 8), 12)
    comp = np.zeros((16, tl.size))
    comp[1], comp[2], comp[3], comp[4] = 0.30, 0.68, 0.02, 1.0e-6
    comp[5], comp[6], comp[7], comp[9], comp[11], comp[12] = 2e-4, 4e-6, 1.2e-2, 6e-3, 1e-6, 0.0
    return dl, tl, comp


@pytest.mark.parametrize("lnulos1", [False, True])
def test_network_above_tcut5_matches_plain_engeb(physics_constants, monkeypatch, lnulos1):
    """engeb's kernel above TCUT(5) against engeb's plain code, bit for bit, both neutrino-loss branches. With LNULOS1
    the plain code's NEUTRINO is the kernel's (_neutrino_nb, checked against the Fortran below): this interpreter's
    math.sin and math.cos need not be the C library's that gfortran and Numba call."""
    monkeypatch.setattr(ovrtrn_mod, "taucz", 0.0)
    monkeypatch.setattr(nmlpar_mod, "lnulos1", lnulos1)
    monkeypatch.setattr(engeb, "neutrino", lambda t, d, x, y, zc, zo, *_: neutrino_m._neutrino_nb(t, d, x, y, zc, zo))
    dl, tl, comp = _hot_grid()
    keep = engeb.state_in().copy()
    a, ar = _stack(Network()(dl, tl, comp))
    engeb.state_out(keep)
    monkeypatch.setattr(accel, "USE_NUMBA", False)
    ref, ref_rates = _reference(dl, tl, comp)
    engeb.state_out(keep)
    assert np.isfinite(a).all() and (a[10] < 0).all()           # ENU, the losses, negative everywhere here
    assert a.tobytes() == ref.tobytes()
    assert ar.tobytes() == ref_rates.tobytes()


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran not found")
def test_neutrino_kernel_matches_fortran():
    """neutrino._neutrino_nb against YREC's NEUTRINO (with NULOSSES, SNEUT, IFERMI12, ZFERMIM12), compiled with
    gfortran -O3 as the Makefile's release build, on random points, bit for bit."""
    src = [os.path.join(os.environ.get("YREC", os.path.join(_PROJ, "yrec")), "src", f + ".f") for f in _NU_FILES]
    if not all(os.path.isfile(f) for f in src):
        pytest.skip("YREC's sources not beside the repository")
    key = hashlib.sha1(b"".join(open(f, "rb").read() for f in src)).hexdigest()[:12]
    out = os.path.join(os.environ.get("BUILD", os.path.join(_PROJ, "build")), "test-cwd-netcomp", f"libnu-{key}.so")
    if not os.path.isfile(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        flags = ["-ffixed-line-length-132", "-cpp", "-O3", "-w", "-fPIC", "-shared"]
        subprocess.run(["gfortran", *flags, "-o", out, *src], check=True)
    lib = ctypes.CDLL(out)
    rng = np.random.default_rng(20261120)
    bad = 0
    for _ in range(2000):
        t = 10.0 ** rng.uniform(7.0, 9.8)
        d = 10.0 ** rng.uniform(-3.0, 9.0)
        x = rng.uniform(0.0, 0.75)
        zc = rng.uniform(0.0, 0.01)
        zo = rng.uniform(0.0, 0.01)
        y = 1.0 - x - zc - zo - 0.002
        v = [ctypes.c_double(u) for u in (t, d, x, y, zc, zo, 0.0, 0.0, 0.0)]
        lib.neutrino_(*[ctypes.byref(u) for u in v])
        f = np.array([v[6].value, v[7].value, v[8].value])
        k = np.array(neutrino_m._neutrino_nb(t, d, x, y, zc, zo))
        bad += f.tobytes() != k.tobytes()
    assert bad == 0
