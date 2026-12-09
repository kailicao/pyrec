"""The small kernels of the rotation's and the mixing's loops against their plain Python bodies, bit for bit, on
random profiles: each pair is the same source, compiled and not (accel.py)."""
import numpy as np
import pytest

from pyrec.support import accel
from pyrec._translated.rotation import checkj, eq2mod, getw, mixgrid, rotmix, seculr
from pyrec._translated.rezoner import hpoint
from pyrec._translated.convection import mix
from pyrec.physics import composition, shear

pytestmark = pytest.mark.skipif(not accel.HAVE_NUMBA, reason="Numba is not installed")

M = 257  # odd, so that the vectorized loops have a scalar last iteration, and even from 2


def _profiles(seed: int):
    """Random smooth-enough profiles by shell (index 0 unused): log r, log m, log rho, log P, Omega, and a positive
    array, each of M + 1 elements."""
    rng = np.random.default_rng(seed)
    hr = np.concatenate(([0.0], np.sort(rng.uniform(8.0, 11.0, M))))
    hs = np.concatenate(([0.0], np.sort(rng.uniform(30.0, 33.3, M))))
    hd = np.concatenate(([0.0], rng.uniform(-7.0, 2.0, M)))
    hp = np.concatenate(([0.0], rng.uniform(4.0, 17.0, M)))
    omega = np.concatenate(([0.0], rng.uniform(1.0e-6, 1.0e-4, M)))
    pos = np.concatenate(([1.0], rng.uniform(0.5, 2.0, M)))
    return hr, hs, hd, hp, omega, pos


def _same(run, outputs):
    """run(kernel?) fills the arrays `outputs()` returns: both ways, compared by bytes."""
    got = []
    for compiled in (False, True):
        value = run(compiled)
        got.append((value, [a.copy() for a in outputs()]))
    assert got[0][0] == got[1][0]
    for a, b in zip(got[0][1], got[1][1]):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_small_kernels(seed):
    hr, hs, hd, hp, omega, pos = _profiles(seed)
    rng = np.random.default_rng(seed + 100)
    cln, cgl, cc23, c4pi = 2.302585092994046, -7.175, 2.0 / 3.0, 12.566370614359172
    out = [np.zeros(M + 1) for _ in range(3)]

    def pick(compiled, plain, kernel):
        return kernel if compiled else plain

    # seculr: the angular velocity gradients.
    rm = np.concatenate(([1.0], 10.0 ** (0.5 * (hr[1:] + np.roll(hr[1:], 1)))))
    rm[1] = 10.0 ** (hr[1] - 0.01)
    _same(lambda k: pick(k, seculr._gradients, seculr._gradients_nb)(2, M, rm, hr, omega, out[0], cln),
          lambda: out[:1])
    # eq2mod: the change applied, and its sums.
    yval = rng.uniform(-1.0e-3, 1.0e-3, M + 1)

    def apply(k):
        hjm = pos.copy()
        r = pick(k, eq2mod._apply, eq2mod._apply_nb)(3, 10, 200, 230, 191, hjm, pos, yval)
        out[0][:] = hjm
        return r
    _same(apply, lambda: out[:1])
    # checkj: the largest fractional change.

    def largest(k):
        hjmp = pos.copy()
        r = pick(k, checkj._largest_change, checkj._largest_change_nb)(M, pos * (1.0 + yval), hjmp)
        out[0][:] = hjmp
        return r
    _same(largest, lambda: out[:1])
    # hpoint: the moments of inertia, and the rates for Omega's evolution.
    _same(lambda k: pick(k, hpoint._inertia, hpoint._inertia_nb)(M, pos, hr, out[0], cc23, cln), lambda: out[:1])
    _same(lambda k: pick(k, hpoint._omega_rates, hpoint._omega_rates_nb)(M, hr, hs, omega, out[0], out[1], cln, cgl),
          lambda: out[:2])
    # getw: the gradient in r.
    _same(lambda k: pick(k, getw._mid_rates, getw._mid_rates_nb)(M, omega, hr, pos, out[0], out[1], out[2]),
          lambda: out)
    # mix and rotmix: d ln P/dr.
    for mod in (mix, rotmix):
        _same(lambda k, mod=mod: pick(k, mod._pressure_gradient, mod._pressure_gradient_nb)(M, hd, hs, hr, hp, out[0],
                                                                                         cln, cgl), lambda: out[:1])
    # mixgrid: the factors at the model points, and the scaling.
    _same(lambda k: pick(k, mixgrid._factors, mixgrid._factors_nb)(5, 200, hr, hd, hr, hs, pos, hp, pos, out[0],
                                                                  out[1], c4pi, cln, cgl, 0.01, 1.0e33, 0.02),
          lambda: out[:2])

    def scale(k):
        e = pos.copy()
        pick(k, mixgrid._scale, mixgrid._scale_nb)(M, e, yval * 1.0e3, cln)
        out[0][:] = e
    _same(scale, lambda: out[:1])
    # pyrec.physics: the mean molecular weight and the shear-stability limit.
    h = rng.uniform(0.0, 0.5, (16, M + 1))
    _same(lambda k: pick(k, composition._mu_loop, composition._mu_loop_nb)(h, M, 0.7, 0.28, 0.02, 3.0e-5, 0.6, out[0],
                                                                          composition.ATOMIC_WEIGHT), lambda: out[:1])
    lc = rng.uniform(size=M + 1) < 0.3
    nab, nad = rng.uniform(0.1, 0.4, M + 1), rng.uniform(0.2, 0.4, M + 1)
    _same(lambda k: pick(k, shear._stability_loop, shear._stability_loop_nb)(hs, hp, hd, pos * 1.0e4, lc, nab, nad, M,
                                                                            out[0], cln, np.zeros(5), np.zeros(5)),
          lambda: out[:1])
