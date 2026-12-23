"""The generated chains' cache on disk: a kernel of the user's own that was edited is compiled again.

    python -m pytest tests/test_gen_cache.py     # from a working folder under build/

"""

import os
import subprocess
import sys

_KERNEL = """
from {helper} import SCALE, shift
from pyrec.support import accel


@accel.njit(inline='always')
def kernel(x):
    return SCALE * x + shift(x)
"""
_CONST = "SCALE = {scale}\n"
_HELPER = """
from my_const import SCALE
from pyrec.support import accel


@accel.njit{inline}
def shift(x):
    return {shift}
"""
_RUN = """
from my_kernel import kernel
from pyrec.support import gen


def body(point, x):
    return point(x)


print(gen.make_chain(body, {'point': kernel})(2.0))
"""


def _value(folder, scale, shift, inline=True):
    """The chain's value at 2 in a new process, with the constant and the helper as given."""

    (folder / 'my_const.py').write_text(_CONST.format(scale=scale))
    (folder / 'my_helper.py').write_text(_HELPER.format(shift=shift, inline="(inline='always')" if inline else ''))
    (folder / 'my_kernel.py').write_text(_KERNEL.format(helper='my_helper'))
    (folder / 'run_chain.py').write_text('import run_body\n')
    (folder / 'run_body.py').write_text(_RUN)
    done = subprocess.run([sys.executable, 'run_chain.py'], cwd=folder, capture_output=True, text=True, timeout=600,
                          check=False, env={**os.environ, 'NUMBA_CACHE_DIR': str(folder / 'numba'),
                                            'PYTHONDONTWRITEBYTECODE': '1'})
    assert done.returncode == 0, done.stderr[-2000:]
    return float(done.stdout)


def test_an_edited_kernel_is_compiled_again(tmp_path):
    """A constant, then a function, that the user's kernel takes from another module of the user's is edited."""

    assert _value(tmp_path, 3.0, 'x') == 8.0
    assert _value(tmp_path, 5.0, 'x') == 12.0
    assert _value(tmp_path, 5.0, 'x + 1.0') == 13.0


def test_an_edited_constant_reaches_a_helper_compiled_on_its_own(tmp_path):
    """The kernel calls a compiled function that is not inlined, and that function reads the edited constant: Numba's
    own cache follows the function's file alone, which did not change."""

    assert _value(tmp_path, 3.0, 'SCALE * x', inline=False) == 12.0
    assert _value(tmp_path, 5.0, 'SCALE * x', inline=False) == 20.0
