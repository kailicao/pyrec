"""Tests of the atmosphere and convection families: fast, no whole run.

Run from the repository (they compile a few small kernels):

    PYTHONPATH=. NUMBA_CACHE_DIR=<cache> python -m pytest -q tests/test_atmconv.py

Tests
-----
test_names : The base and default classes' names, and the NAMES tables.
test_convection_grid_bits : Convection()(...) on random points against the translated tpgrad point by point, bit for
    bit, with and without the derivatives, through the compiled loop and a plain subclass (with its warning).
test_convection_plain_fallback : A point the kernel leaves (the cubic's stop) goes to `plain`, as in the translated
    tpgrad.
test_generated_member_bindings : The chains generated for the default families: the integrands bound to their
    generated copies in mmid, the convection's and opacity's kernels bound in qenv and coefft (no compile).
test_families_switch : PYREC_FAMILIES=0 gives the translated routines' own bindings; otherwise the families'
    defaults.
test_output_interior_lines : pyrec.output.stitch against pyrec._translated.io.stitch.stitch, the interior lines' blocks,
    bit for bit (no envelope, no atmosphere: no integration).
test_mix_zones_stage : Convection.mix_zones on a State against the translated mixcz on the same arrays.

"""

import math
import os
import sys
import warnings

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # the repository, for the package pyrec

from pyrec._translated.io import constants_mod, nmlpar_mod  # noqa: E402
from pyrec._translated.convection import dpmix_mod  # noqa: E402
from pyrec.support import hook as families  # noqa: E402
from pyrec._translated.convection import tpgrad as tpgrad_m  # noqa: E402
from pyrec.physics import atmosphere as atm_m  # noqa: E402
from pyrec.physics import convection as conv_m  # noqa: E402
from pyrec import physics  # noqa: E402
from pyrec.family import PlainFamilyWarning  # noqa: E402

RNG = np.random.default_rng(20261118)


@pytest.fixture
def constants():
    """constants_mod's values as setups sets them (the CGS values the translated setups uses; any values serve, since
    both sides read the same), restored after."""
    c = constants_mod
    names = ("cln", "clsunl", "cgl", "cdelrl", "cmixl2", "cmixl3", "cc13")
    old = {n: getattr(c, n) for n in names}
    c.cln = math.log(10.0)
    c.clsunl = math.log10(3.8515e33)
    c.cgl = math.log10(6.6726e-8)
    c.cdelrl = math.log10(3.0 / (64.0 * math.pi * 5.67051e-5))
    c.cmixl2 = 2.0 / 9.0
    c.cmixl3 = 24.0 * 5.67051e-5 * math.sqrt(2.0)
    c.cc13 = 1.0 / 3.0
    old_tgcut, old_ladov, old_iov = nmlpar_mod.tgcut, nmlpar_mod.ladov, dpmix_mod.iovim
    nmlpar_mod.tgcut, nmlpar_mod.ladov = 6.9, False
    yield
    for n, v in old.items():
        setattr(c, n, v)
    nmlpar_mod.tgcut, nmlpar_mod.ladov, dpmix_mod.iovim = old_tgcut, old_ladov, old_iov


def _points(n: int) -> dict:
    """Random envelope-like points: log T 3.7-7.2, the EOS's values made up but of the right signs, L 0.5-2 L_sun,
    so that radiative, convective (MLT), and core (above TGCUT) points all occur."""
    tl = RNG.uniform(3.7, 7.2, n)
    dl = RNG.uniform(-9.0, 1.0, n)
    pl = tl + dl + 8.1
    return dict(log_temperature=tl, temperature=10.0 ** tl, log_pressure=pl, pressure=10.0 ** pl,
                density=10.0 ** dl, log_radius=RNG.uniform(10.5, 10.85, n), log_mass=np.full(n, 33.2986),
                luminosity=RNG.uniform(0.5, 2.0, n), kappa=10.0 ** RNG.uniform(-0.5, 4.0, n),
                dlnrho_dlnt=-RNG.uniform(0.5, 30.0, n), dlnrho_dlnp=RNG.uniform(0.5, 1.5, n),
                dlnkappa_dlnt=RNG.uniform(-4.0, 8.0, n), dlnkappa_dlnrho=RNG.uniform(0.0, 1.0, n),
                cp=10.0 ** RNG.uniform(8.0, 10.0, n), nabla_ad=RNG.uniform(0.08, 0.4, n),
                d2lnrho_dlnt2=RNG.normal(size=n), d2lnrho_dlnt_dlnp=RNG.normal(size=n),
                dnabla_ad_dlnt=RNG.normal(size=n) * 0.1, dnabla_ad_dlnp=RNG.normal(size=n) * 0.1,
                dcp_dlnt=RNG.normal(size=n), dcp_dlnp=RNG.normal(size=n))


def _pyrec_tpgrad(p: dict, lderiv: bool, cmixl: float) -> np.ndarray:
    n = p["log_temperature"].size
    ref = np.zeros((7, n))
    dpmix_mod.iovim = -1
    for i in range(n):
        g = tpgrad_m.tpgrad(*(p[k][i] for k in ("log_temperature", "temperature", "log_pressure", "pressure",
                                                "density", "log_radius", "log_mass", "luminosity", "kappa",
                                                "dlnrho_dlnt", "dlnrho_dlnp", "dlnkappa_dlnt", "dlnkappa_dlnrho",
                                                "cp")),
                            0.0, 0.0, p["nabla_ad"][i], p["d2lnrho_dlnt2"][i], p["d2lnrho_dlnt_dlnp"][i],
                            p["dnabla_ad_dlnt"][i], p["dnabla_ad_dlnp"][i], 0.0, 0.0, 0.0, p["dcp_dlnt"][i],
                            p["dcp_dlnp"][i], 0.0, lderiv, False, 1.0, 1.0, 0.0, cmixl)
        ref[:6, i] = g[:6]
        ref[6, i] = 1.0 if g[6] else 0.0
    return ref


def _stack(r) -> np.ndarray:
    return np.stack([r.nabla, r.nabla_rad, r.dnabla_dlnt, r.dnabla_dlnp, r.dnabla_dlnr, r.convective_velocity,
                     r.convective.astype(np.float64)])


def test_names():
    assert issubclass(atm_m.Atmosphere, physics.AtmosphereBase)
    assert issubclass(conv_m.Convection, physics.ConvectionBase)
    # Each default is defined once, in its own module; the folder gives it by name, loaded on first use.
    assert physics.Atmosphere is atm_m.Atmosphere and physics.Convection is conv_m.Convection
    assert atm_m.Atmosphere.envelope_point is atm_m._qenv._qenv_k
    for name in physics.CONVECTION_INPUTS[:19]:
        assert name in conv_m.NAMES, name
    assert conv_m.NAMES["nabla"] == "DEL" and conv_m.NAMES["overshoot_point"] == "IOVIM"


@pytest.mark.parametrize("lderiv", [True, False])
def test_convection_grid_bits(constants, lderiv):
    p = _points(400)
    fam = conv_m.Convection()
    r = fam(want_derivatives=lderiv, mixing_length=1.9, overshoot_point=-1, **p)
    ref = _pyrec_tpgrad(p, lderiv, 1.9)
    assert _stack(r).tobytes() == ref.tobytes()
    assert 0 < int(r.convective.sum()) < r.convective.size        # both kinds of point occur

    class PlainConvection(conv_m.Convection):
        point = staticmethod(conv_m.Convection.point.py_func)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rp = PlainConvection()(want_derivatives=lderiv, mixing_length=1.9, overshoot_point=-1, **p)
    assert any(issubclass(x.category, PlainFamilyWarning) for x in w)
    assert _stack(rp).tobytes() == ref.tobytes()


def test_convection_plain_fallback(constants):
    """A convective point with a positive dlnrho_dlnt (QDT): the kernel's status 1; the translated plain tpgrad then
    stops (SystemExit, a negative square root), so the family's result is NaN there, as an unserved point."""
    p = {k: v[:3] for k, v in _points(3).items()}
    p["log_temperature"] = np.full(3, 4.0)
    p["temperature"] = np.full(3, 1.0e4)
    p["kappa"] = np.full(3, 1.0e4)
    p["dlnrho_dlnt"] = np.array([5.0, -5.0, -5.0])
    r = conv_m.Convection()(want_derivatives=True, mixing_length=1.9, **p)
    assert r.status.tolist()[0] == 1 and np.isnan(r.nabla[0])
    assert r.status.tolist()[1:] == [0, 0]


def test_generated_member_bindings(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    from pyrec.support.gen import make_chains
    from pyrec.physics.opacity import Opacity
    a, cv = atm_m.Atmosphere(), conv_m.Convection()
    ns = make_chains(families.CHAINS, {"opacity_point": Opacity.point, "convection_point": cv.point,
                                       "atmosphere_point": a.atmosphere_point, "envelope_point": a.envelope_point})
    g = ns._deriv_k.py_func.__globals__
    assert g["envelope_point"] is ns._qenv_k and g["atmosphere_point"] is ns._qatm_k
    assert ns._qenv_k.py_func.__globals__["convection_point"] is conv_m.Convection.point
    assert ns._coefft_nb.py_func.__globals__["convection_point"] is conv_m.Convection.point
    assert ns._qenv_k.py_func.__globals__["opacity_point"] is Opacity.point
    assert ns._qenv_k is not atm_m._qenv._qenv_k              # the generated copy, not the translated one


def test_families_switch(monkeypatch):
    monkeypatch.setenv("PYREC_FAMILIES", "0")
    assert isinstance(families._default("convection"), families.PyrecConvection)
    pa = families._default("atmosphere")
    assert isinstance(pa, families.PyrecAtmosphere)
    for name in ("kernel_args", "atmosphere_point", "envelope_point", "atmosphere_plain", "envelope_plain"):
        assert hasattr(pa, name), name                         # what bsstep, envint, and mmid use
    assert hasattr(families._default("convection"), "kernel_args") and hasattr(families._default("convection"),
                                                                               "plain")
    from pyrec._translated.io.stitch import stitch as pyrec_stitch
    assert families.stitch() is pyrec_stitch
    monkeypatch.setenv("PYREC_FAMILIES", "1")
    assert type(families._default("convection")) is conv_m.Convection
    assert type(families._default("atmosphere")) is atm_m.Atmosphere
    from pyrec.output import stitch as output_stitch
    assert families.stitch() is output_stitch


def test_output_interior_lines(monkeypatch, constants):
    from pyrec._translated.io import stitch as stitch_m
    from pyrec import output
    m = 30
    n1 = m + 2
    arr = lambda: RNG.uniform(0.1, 1.0, n1)                   # noqa: E731
    hcomp = RNG.uniform(0.0, 0.7, (16, n1))
    args = (hcomp, arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(), arr(),
            3.76, 33.3, 0.0, m, RNG.uniform(size=n1) > 0.5, 7, 1.9)
    blocks = []
    monkeypatch.setattr(stitch_m.StitchLines, "write",
                        lambda self, unit: blocks.append((self.ints.copy(), self.f62.copy(), self.flags.copy(),
                                                          self.comp.copy(), self.f63.copy(), self.f64.copy())))
    for flag in ("lstenv", "lstatm", "lrot"):
        monkeypatch.setattr(nmlpar_mod, flag, False)
    stitch_m.stitch(*args)
    output.stitch(*args)
    assert len(blocks) == 2
    for a, b in zip(*blocks):
        assert a.tobytes() == b.tobytes()


def test_mix_zones_stage():
    from pyrec._translated.convection import mixcz as mixcz_m
    from pyrec.state import State
    m = 40
    s = State(jmax=60)
    s.n_shells = m
    s.composition[1:12, 1:m + 1] = RNG.uniform(0.0, 0.1, (11, m))
    s.composition[1, 1:m + 1] = RNG.uniform(0.6, 0.7, m)
    s.mass_between_centers[1:m + 1] = RNG.uniform(1e30, 2e30, m)
    s.convective[1:m + 1] = np.r_[np.ones(10, bool), np.zeros(15, bool), np.ones(15, bool)]
    ref = s.composition.copy()
    lc = np.zeros(s.convective.size + 1, bool)
    lc[:s.convective.size] = s.convective
    mixcz_m.mixcz(ref, s.mass_between_centers, lc, m)
    conv_m.Convection().mix_zones(s)
    assert s.composition.tobytes() == ref.tobytes()
    assert np.all(ref[1, 1:11] == ref[1, 1]) and np.all(ref[1, 26:41] == ref[1, 26])     # the two zones mixed
