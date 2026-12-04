"""accel.py's two changes to how Numba compiles pyrec's kernels (Dec 3, 2026): a kernel of a pyrec module still
reads a negative constant index as Python does, and a kernel called by another gives its plain result."""
import numpy as np
import pytest

from pyrec_oop import accel

pytestmark = pytest.mark.skipif(not accel.HAVE_NUMBA, reason="Numba is not installed")


def _last_plus(a, i):
    return a[i] + a[-1]


def _callee(a, b, c, i):
    s = 0.0
    for k in range(3):
        s += a[i + k] * b[i] - c[i + k]
    return s


def _caller(a, b, c, n):
    s = 0.0
    for r in range(n):
        s += _callee_nb(a, b, c, r % 5)
    return s


_last_plus_nb = accel.njit(cache=False)(_last_plus)
_callee_nb = accel.njit(cache=False, _nrt=False)(_callee)
_caller_nb = accel.njit(cache=False, _nrt=False)(_caller)


def test_constant_negative_index():
    a = np.arange(10.0)
    assert _last_plus_nb(a, 3) == _last_plus(a, 3) == 12.0
    # This test's module is not pyrec's, so its kernels keep Numba's test; the pattern for pyrec's own is checked.
    assert accel._OWN_KERNEL.match("_ZN5pyrec6esac0610_esac06_nbB2v1")
    assert accel._OWN_KERNEL.match("_ZN9pyrec_oop5shear18_stability_loop_nbB2v1")
    assert accel._OWN_KERNEL.match("_ZN22_gen_coefft__abcdef0123")
    assert not accel._OWN_KERNEL.match("_ZN6pyrecx3foo1fB2v1")
    assert not accel._OWN_KERNEL.match("_ZN7cpython5pyrec6esac0610_esac06_nbB2v1")
    assert not accel._OWN_KERNEL.match("_ZN5numba2np8arrayobj11ol_np_zeros")


def test_kernel_calling_kernel():
    rng = np.random.default_rng(7)
    a, b, c = (rng.random(16) for _ in range(3))
    n = 1000
    plain = 0.0
    for r in range(n):
        plain += _callee(a, b, c, r % 5)
    assert _caller_nb(a, b, c, n) == plain
