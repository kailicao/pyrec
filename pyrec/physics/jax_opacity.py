"""A differentiable opacity family in JAX, an option (one of the directions from MESA, docs/design.md, Room to grow):
YREC's default opacity tabulated once on a grid in log T, log R, X, and Z, and interpolated by a JAX function, so that
log kappa and its derivatives come from JAX's differentiation, with respect to the point (rho, T) and to the table
itself, as a gradient-based fit of a star's parameters needs.

The table is the default family's (`pyrec.physics.opacity.Opacity`, YREC's getopac with the tables a configuration
names, loaded by `pyrec.setup`), evaluated at the grid's nodes by `tabulate`; log R = log rho - 3 log T + 18, as in
the OPAL tables. Interpolation: cubic in log T and log R (Catmull-Rom on the uniform axes: C1, exact on quadratics,
the table's own values at its nodes), linear in X and Z; a point outside an axis takes the axis's end (no
extrapolation). The derivatives dlnkappa_dlnrho and dlnkappa_dlnt are the interpolant's, d log kappa / d log rho at
fixed T and d log kappa / d log T at fixed rho, from jax.grad; they are continuous in log T and log R and follow the
default's own derivatives (QOD, QOT) to the accuracy the grid gives, which `tests/test_jax_opacity.py` measures.

JAX is optional (pyrec's optional group `jax`): the module imports without it, and the family's constructor imports it.
JAX's 64-bit mode is turned on there (`jax_enable_x64`), for the whole process. `point` is a plain Python function
(JAX cannot be called from Numba's compiled chains), so a run with this family warns once (PlainFamilyWarning) and
runs its chains as plain Python, many times slower; its uses are evaluations and gradients outside a run
(`JaxOpacity.evaluate`, `log_kappa_function`), and short runs.

Classes
-------
OpacityGrid : The tabulated opacity (log10 kappa on log T, log R, X, Z), with NPY save and load.
JaxOpacity : The family: the grid interpolated in JAX.

Functions
---------
tabulate : An OpacityGrid from an opacity family (YREC's default unless another is given), after pyrec.setup.
log_kappa_function : The pure JAX function f(table, log_density, log_temperature, x, z) -> log10 kappa.

"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np

from pyrec.physics import OpacityBase


class OpacityGrid(NamedTuple):
    """log10 kappa (cm^2 g^-1) on a grid: log_kappa has shape (nZ, nX, nR, nT); log_t and log_r are uniform
    (increasing, at least two nodes), x and z increasing."""

    log_t: np.ndarray
    log_r: np.ndarray
    x: np.ndarray
    z: np.ndarray
    log_kappa: np.ndarray

    def save(self, folder: str | Path) -> Path:
        """One NPY file per field in `folder` (a family loads its own NPY tables)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in zip(self._fields, self):
            np.save(folder / f'{name}.npy', np.ascontiguousarray(value, dtype=np.float64))
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> OpacityGrid:
        folder = Path(folder)
        return cls(*(np.load(folder / f'{name}.npy') for name in cls._fields))


# The default grid: the OPAL tables' log R range, log T from the molecular tables' range to the interior tables' end,
# X across the interior tables' values, and three metallicities around the Sun's.
LOG_T = np.round(np.arange(3.50, 8.70 + 1e-9, 0.05), 10)
LOG_R = np.round(np.arange(-8.0, 1.0 + 1e-9, 0.25), 10)
X = np.array([0.0, 0.1, 0.2, 0.35, 0.5, 0.6, 0.7, 0.75, 0.8])
Z = np.array([0.01, 0.02, 0.03])


def tabulate(opacity=None, log_t=LOG_T, log_r=LOG_R, x=X, z=Z) -> OpacityGrid:
    """log10 kappa of `opacity` (an opacity family; default YREC's, `Opacity()`) at every node of the grid. The
    family's tables must be loaded first (pyrec.setup with a configuration that names them)."""
    if opacity is None:
        from pyrec.physics.opacity import Opacity
        opacity = Opacity()
    log_t, log_r = np.asarray(log_t, float), np.asarray(log_r, float)
    x, z = np.asarray(x, float), np.asarray(z, float)
    for name, axis in (('log_t', log_t), ('log_r', log_r)):
        steps = np.diff(axis)
        if axis.size < 2 or np.any(steps <= 0) or np.ptp(steps) > 1e-9 * abs(steps[0]):
            raise ValueError(f'tabulate: {name} must be uniform and increasing, with two nodes or more')
    rr, tt = np.meshgrid(log_r, log_t, indexing='ij')
    table = np.empty((z.size, x.size, log_r.size, log_t.size))
    for iz, zz in enumerate(z):
        for ix, xx in enumerate(x):
            result = opacity(rr.ravel() + 3.0 * tt.ravel() - 18.0, tt.ravel(), xx, zz)
            table[iz, ix] = np.asarray(result.log_kappa).reshape(rr.shape)
    return OpacityGrid(log_t, log_r, x, z, table)


def _jax():
    try:
        import jax
    except ImportError as e:            # pragma: no cover - only without JAX
        raise ImportError("pyrec.physics.jax_opacity needs JAX (pip install jax, or pyrec's group [jax])") from e
    jax.config.update('jax_enable_x64', True)
    return jax


def log_kappa_function(grid: OpacityGrid):
    """The pure JAX function f(table, log_density, log_temperature, x, z) -> log10 kappa, for `grid`'s axes (the
    table, of grid.log_kappa's shape, is an argument, so that jax.grad can take derivatives with respect to it)."""
    jax = _jax()
    jnp = jax.numpy
    t0, ht, nt = float(grid.log_t[0]), float(grid.log_t[1] - grid.log_t[0]), grid.log_t.size
    r0, hr, nr = float(grid.log_r[0]), float(grid.log_r[1] - grid.log_r[0]), grid.log_r.size
    xs, zs = jnp.asarray(grid.x, dtype=jnp.float64), jnp.asarray(grid.z, dtype=jnp.float64)

    def cubic(v, v0, h, n):
        """The four nodes around v on a uniform axis (clamped at the ends) and their Catmull-Rom weights."""
        u = jnp.clip((v - v0) / h, 0.0, n - 1.0)
        i = jnp.clip(jnp.floor(u), 0, n - 2).astype(jnp.int32)
        t = u - i
        t2, t3 = t * t, t * t * t
        w = jnp.stack([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0,
                       -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2])
        return jnp.clip(i + jnp.arange(-1, 3), 0, n - 1), w

    def linear(v, nodes):
        """The two nodes around v (clamped at the ends) and their linear weights."""
        n = nodes.size
        if n == 1:
            return jnp.zeros(2, dtype=jnp.int32), jnp.array([1.0, 0.0])
        v = jnp.clip(v, nodes[0], nodes[-1])
        i = jnp.clip(jnp.searchsorted(nodes, v, side='right') - 1, 0, n - 2)
        a = (v - nodes[i]) / (nodes[i + 1] - nodes[i])
        return jnp.stack([i, i + 1]), jnp.stack([1.0 - a, a])

    def f(table, log_density, log_temperature, x, z):
        log_r = log_density - 3.0 * log_temperature + 18.0
        it, wt = cubic(log_temperature, t0, ht, nt)
        ir, wr = cubic(log_r, r0, hr, nr)
        ix, wx = linear(x, xs)
        iz, wz = linear(z, zs)
        sub = table[iz[:, None, None, None], ix[None, :, None, None], ir[None, None, :, None], it[None, None, None, :]]
        return jnp.einsum('zxrt,z,x,r,t->', sub, wz, wx, wr, wt)

    return f


class JaxOpacity(OpacityBase):
    """An opacity family in JAX: an OpacityGrid (YREC's default tabulated, `tabulate`) interpolated with JAX, its
    derivatives JAX's (the module's docstring). A plain family: the chains of a run that installs it run as plain
    Python.

    Parameters
    ----------
    grid : OpacityGrid
        The tabulated opacity.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {}

    def __init__(self, grid: OpacityGrid):
        jax = _jax()
        jnp = jax.numpy
        self.grid = grid
        self.table = jnp.asarray(grid.log_kappa, dtype=jnp.float64)
        f = log_kappa_function(grid)
        self.function = f
        table = self.table
        value_and_grad = jax.value_and_grad(lambda d, t, x, z: f(table, d, t, x, z), argnums=(0, 1))
        self._point = jax.jit(value_and_grad)
        self._many = jax.jit(jax.vmap(value_and_grad, in_axes=(0, 0, 0, 0)))

    def __getstate__(self) -> dict:
        """The grid alone: the jitted functions close over local functions, which do not pickle, so a run's child
        process (pyrec.run's process='child') builds them again from the grid (__setstate__).

        """

        return {'grid': self.grid}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state['grid'])

    @staticmethod
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        """(kappa, log_kappa, dlnkappa_dlnrho, dlnkappa_dlnt, 0) from the JAX interpolant (data: its jitted value
        and gradient)."""
        (value_and_grad,) = data
        lk, (d_rho, d_t) = value_and_grad(log_density, log_temperature, x, z)
        lk = float(lk)
        return 10.0 ** lk, lk, float(d_rho), float(d_t), 0

    def kernel_args(self) -> tuple:
        return (self._point,)

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        return type(self).point(log_density, log_temperature, x, z, composition, ionization,
                                self.kernel_args())[:4]

    def evaluate(self, log_density, log_temperature, x, z):
        """log10 kappa, dlnkappa_dlnrho, and dlnkappa_dlnt on arrays (broadcast together), by one vectorized JAX
        call; NumPy arrays of float64."""
        d, t, xx, zz = (np.ravel(a).astype(float) for a in np.broadcast_arrays(log_density, log_temperature, x, z))
        lk, (d_rho, d_t) = self._many(d, t, xx, zz)
        shape = np.broadcast(log_density, log_temperature, x, z).shape
        return tuple(np.asarray(a).reshape(shape) for a in (lk, d_rho, d_t))
