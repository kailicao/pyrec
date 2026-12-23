"""ÆSOPUS low-temperature opacities as an opacity family: the tables in the layout MESA reads (its `kap` module's
AESOPUS files, HDF5), over seven dimensions (log T, log R, X, Z, and three factors for C, N, and O), in place of
YREC's molecular tables (Ferguson et al. 2005, YREC's ALEX06) below YREC's own ramp to the interior tables.

The layout and the composition factors follow MESA's reader (`kap/private/kap_aesopus.f90`, read on MESA's main
branch on Dec 16, 2026, and checked against r26.04.1 and its `AESOPUS_AGSS09.h5` on Dec 17, 2026):

- the file's root holds `logTs`, `logRs`, `Zs`, and the scalars `fCO_ref`, `fC_ref`, `fN_ref` (and `Zsun`, unused);
- one group per Z, named by Z in Fortran's F8.6 (`0.020000`), holds `Xs`, `fCOs`, `fCs`, `fNs`, and `kap`, log10
  kappa indexed (fN, fC, fCO, X, logR, logT) in Fortran's order (h5py's shape is the reverse; both are taken); each
  Z has its own fCO, fC, and fN axes (MESA's AGSS09 file: the same sizes, other values), and each table is
  interpolated on its own, as MESA's reader does;
- log R = log rho - 3 log T + 18;
- fCO = log10(X_C / X_O) - fCO_ref, fC = log10(X_C / Z) - fC_ref, fN = log10(X_N / Z) - fN_ref, with Z the table's
  (MESA's code; its comments give log10 X_C and log10 X_N without the Z), and here X_C = C12 + C13, X_N = N14 + N15,
  X_O = O16 + O17 + O18 from the point's composition.

Interpolation: linear in X, fCO, fC, and fN, clipped at each axis's ends (as MESA); in log R and log T, cubic (a
local cubic Hermite, its slopes from three points, C1 and exact on quadratics; MESA builds a bicubic spline) or
linear (`interpolation='linear'`); in log Z, linear between the two tables around Z, clipped at the ends (MESA
combines three tables). A point outside the table's log R or log T takes YREC's opacity. The table is read at the
point's Z; MESA's kap reads it at its control Zbase instead, whatever the point's Z.

On MESA's own `AESOPUS_AGSS09.h5` (r26.04.1), at a table's Z and X, the reference C, N, O, and nodes of log R and
log T, the values are MESA's kap_get's to the file's float32 precision (`tests/test_mesa_families.py`); between the
nodes the two interpolations differ by up to about 0.006 dex in log R and log T, and by about 0.01 dex between the
Z tables (Dec 17, 2026).

Classes
-------
AesopusTable : The tables as arrays (read from MESA's HDF5 with `read_h5`, or from NPY files with `load`; `save`).
AesopusOpacity : The family: YREC's opacity with the ÆSOPUS table below YREC's ramp to the interior tables.

Functions
---------
read_h5 : An AesopusTable from a MESA AESOPUS file.
composition_factors : fCO, fC, fN of a composition at a table's Z.
evaluate : The table's log10 kappa and its derivatives in log R and log T at one point (compiled).

"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np

from pyrec.physics.opacity import Opacity
from pyrec.support import accel

_default_point = Opacity.point       # the default's kernel, by a module-level name (the chains copy the globals)

_TINY = 1.0e-99                      # the floor of a mass fraction under a logarithm


class AesopusTable(NamedTuple):
    """The tables, every Z on the same X, log R, and log T, each Z on its own fCO, fC, and fN axes.

    f_co, f_c, f_n have shape (nZ, nCO), (nZ, nC), (nZ, nN) (`per_z` makes them so from one axis for every Z); kap is
    log10 kappa (cm^2 g^-1), shape (nZ, nN, nC, nCO, nX, nR, nT); refs is (fCO_ref, fC_ref, fN_ref).
    """

    log_t: np.ndarray
    log_r: np.ndarray
    z: np.ndarray
    x: np.ndarray
    f_co: np.ndarray
    f_c: np.ndarray
    f_n: np.ndarray
    refs: np.ndarray
    kap: np.ndarray

    def save(self, folder: str | Path) -> Path:
        """One NPY file per field in `folder` (a family loads its own NPY tables)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in zip(self._fields, self):
            np.save(folder / f'{name}.npy', np.ascontiguousarray(value, dtype=np.float64))
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> AesopusTable:
        folder = Path(folder)
        return cls(*(np.load(folder / f'{name}.npy') for name in cls._fields)).per_z()

    def per_z(self) -> AesopusTable:
        """The table with fCO, fC, fN axes per Z: an axis given once (1-D) repeated for every Z."""
        nz = len(self.z)
        rows = (np.tile(a, (nz, 1)) if np.ndim(a) == 1 else np.asarray(a) for a in (self.f_co, self.f_c, self.f_n))
        return self._replace(**dict(zip(('f_co', 'f_c', 'f_n'), rows)))


def read_h5(path: str | Path) -> AesopusTable:
    """An AesopusTable from a MESA AESOPUS file (layout: the module's docstring; needs h5py).

    Raises
    ------
    ValueError
        When the Z groups differ in their X axis or in the sizes of their f axes, or kap's shape matches neither index
        order.

    """
    import h5py
    with h5py.File(path, 'r') as f:
        log_t = np.asarray(f['logTs'][()], dtype=np.float64).ravel()
        log_r = np.asarray(f['logRs'][()], dtype=np.float64).ravel()
        zs = np.asarray(f['Zs'][()], dtype=np.float64).ravel()
        refs = np.array([float(np.asarray(f[k][()]).ravel()[0]) for k in ('fCO_ref', 'fC_ref', 'fN_ref')])
        axes, f_axes, kaps = None, [], []
        for z in zs:
            g = f[f'{z:8.6f}'.strip()]
            these = tuple(np.asarray(g[k][()], dtype=np.float64).ravel() for k in ('Xs', 'fCOs', 'fCs', 'fNs'))
            if axes is None:
                axes = these
            elif not np.array_equal(axes[0], these[0]) or any(a.shape != b.shape for a, b in zip(axes, these)):
                raise ValueError(f'{path}: the group of Z = {z} has another X axis, or f axes of other sizes, '
                                 'than the first')
            f_axes.append(these[1:])
            kap = np.asarray(g['kap'][()], dtype=np.float64)
            fortran = (len(axes[3]), len(axes[2]), len(axes[1]), len(axes[0]), len(log_r), len(log_t))
            if kap.shape == fortran[::-1]:
                kap = kap.transpose()                 # h5py's order, the reverse of Fortran's
            elif kap.shape != fortran:
                raise ValueError(f'{path}: kap of Z = {z} has shape {kap.shape}, not {fortran} or its reverse')
            kaps.append(kap)
    f_co, f_c, f_n = (np.stack([a[k] for a in f_axes]) for k in range(3))
    return AesopusTable(log_t, log_r, zs, axes[0], f_co, f_c, f_n, refs, np.ascontiguousarray(np.stack(kaps)))


def composition_factors(composition: np.ndarray, z: float, refs: np.ndarray) -> tuple[float, float, float]:
    """fCO, fC, fN of a composition (HCOMP's layout) at a table's Z (the module's docstring)."""
    return _factors(np.asarray(composition, dtype=np.float64), float(z), refs)


@accel.njit(_nrt=False)
def _factors(comp, z, refs):
    xc = max(comp[5] + comp[6], _TINY)
    xn = max(comp[7] + comp[8], _TINY)
    xo = max(comp[9] + comp[10] + comp[11], _TINY)
    return (np.log10(xc / xo) - refs[0], np.log10(xc / z) - refs[1], np.log10(xn / z) - refs[2])


@accel.njit(_nrt=False)
def _linear(axis, v):
    """(i, w): v between axis[i] and axis[i + 1] with weight w on axis[i + 1], clipped to the ends."""
    n = axis.shape[0]
    if n == 1 or v <= axis[0]:
        return 0, 0.0
    if v >= axis[n - 1]:
        return n - 2, 1.0
    i = 0
    while axis[i + 1] < v:
        i += 1
    return i, (v - axis[i]) / (axis[i + 1] - axis[i])


@accel.njit(_nrt=False)
def _linear_row(axes, k, v):
    """_linear on row k of a 2-D array of axes (a Z's own f axis)."""
    n = axes.shape[1]
    if n == 1 or v <= axes[k, 0]:
        return 0, 0.0
    if v >= axes[k, n - 1]:
        return n - 2, 1.0
    i = 0
    while axes[k, i + 1] < v:
        i += 1
    return i, (v - axes[k, i]) / (axes[k, i + 1] - axes[k, i])


@accel.njit(_nrt=False)
def _bracket(axis, v):
    """The interval i of v (axis[i] <= v <= axis[i + 1]), or -1 outside the axis."""
    n = axis.shape[0]
    if v < axis[0] or v > axis[n - 1] or n < 2:
        return -1
    i = 0
    while i < n - 2 and axis[i + 1] < v:
        i += 1
    return i


@accel.njit(_nrt=False)
def _d3(xa, xb, xc, fa, fb, fc, x):
    """d/dx at x of the parabola through three points."""
    return (fa * (2.0 * x - xb - xc) / ((xa - xb) * (xa - xc)) + fb * (2.0 * x - xa - xc) / ((xb - xa) * (xb - xc))
            + fc * (2.0 * x - xa - xb) / ((xc - xa) * (xc - xb)))


@accel.njit(_nrt=False)
def _slope(axis, f, j):
    """df/dx at node j of f on axis: three points inside (exact on quadratics), one-sided three at the ends."""
    n = axis.shape[0]
    if n == 2:
        return (f[1] - f[0]) / (axis[1] - axis[0])
    a = min(max(j - 1, 0), n - 3)
    return _d3(axis[a], axis[a + 1], axis[a + 2], f[a], f[a + 1], f[a + 2], axis[j])


@accel.njit(_nrt=False)
def _hermite(x0, x1, f0, f1, s0, s1, v):
    """The cubic Hermite through (x0, f0, s0), (x1, f1, s1) at v: (f, df/dx)."""
    h = x1 - x0
    t = (v - x0) / h
    t2 = t * t
    t3 = t2 * t
    f = (2 * t3 - 3 * t2 + 1) * f0 + (t3 - 2 * t2 + t) * h * s0 + (-2 * t3 + 3 * t2) * f1 + (t3 - t2) * h * s1
    d = ((6 * t2 - 6 * t) * f0 + (3 * t2 - 4 * t + 1) * h * s0 + (-6 * t2 + 6 * t) * f1 + (3 * t2 - 2 * t) * h * s1) / h
    return f, d


@accel.njit(_nrt=False)
def _in_t(kap2, log_t, k, it, lt):
    """The cubic Hermite in log T along log R's node k: (log10 kappa, d/dlogT)."""
    col = kap2[k]
    return _hermite(log_t[it], log_t[it + 1], col[it], col[it + 1], _slope(log_t, col, it),
                    _slope(log_t, col, it + 1), lt)


@accel.njit(_nrt=False)
def _plane(kap2, log_r, log_t, ir, it, lr, lt, cubic):
    """log10 kappa and its derivatives in log R and log T on one (log R, log T) plane (kap2[R, T]), in the cell
    (ir, it): bilinear, or the cubic Hermite in log T at log R's nodes ir - 1 .. ir + 2 (those inside), then in log R
    through them (the log-T derivative likewise)."""
    if not cubic:
        u = (lr - log_r[ir]) / (log_r[ir + 1] - log_r[ir])
        w = (lt - log_t[it]) / (log_t[it + 1] - log_t[it])
        f00, f10, f01, f11 = kap2[ir, it], kap2[ir + 1, it], kap2[ir, it + 1], kap2[ir + 1, it + 1]
        f = (1 - u) * (1 - w) * f00 + u * (1 - w) * f10 + (1 - u) * w * f01 + u * w * f11
        dr = ((1 - w) * (f10 - f00) + w * (f11 - f01)) / (log_r[ir + 1] - log_r[ir])
        dt = ((1 - u) * (f01 - f00) + u * (f11 - f10)) / (log_t[it + 1] - log_t[it])
        return f, dr, dt
    nr = log_r.shape[0]
    f1, d1 = _in_t(kap2, log_t, ir, it, lt)
    f2, d2 = _in_t(kap2, log_t, ir + 1, it, lt)
    x1, x2 = log_r[ir], log_r[ir + 1]
    if nr == 2:
        s1 = s2 = (f2 - f1) / (x2 - x1)
        q1 = q2 = (d2 - d1) / (x2 - x1)
    else:
        has0 = ir > 0
        has3 = ir + 2 < nr
        if has0:
            f0, d0 = _in_t(kap2, log_t, ir - 1, it, lt)
            x0 = log_r[ir - 1]
        if has3:
            f3, d3 = _in_t(kap2, log_t, ir + 2, it, lt)
            x3 = log_r[ir + 2]
        if has0:                                              # node ir: centered; else one-sided (ir, ir+1, ir+2)
            s1 = _d3(x0, x1, x2, f0, f1, f2, x1)
            q1 = _d3(x0, x1, x2, d0, d1, d2, x1)
        else:
            s1 = _d3(x1, x2, x3, f1, f2, f3, x1)
            q1 = _d3(x1, x2, x3, d1, d2, d3, x1)
        if has3:                                              # node ir+1: centered; else one-sided (ir-1, ir, ir+1)
            s2 = _d3(x1, x2, x3, f1, f2, f3, x2)
            q2 = _d3(x1, x2, x3, d1, d2, d3, x2)
        else:
            s2 = _d3(x0, x1, x2, f0, f1, f2, x2)
            q2 = _d3(x0, x1, x2, d0, d1, d2, x2)
    f, dr = _hermite(x1, x2, f1, f2, s1, s2, lr)
    dt, _ = _hermite(x1, x2, d1, d2, q1, q2, lr)
    return f, dr, dt


@accel.njit(_nrt=False)
def _one_z(t, iz, lr, lt, x, comp, ir, it, cubic):
    """log10 kappa, d/dlogR, d/dlogT on the table of Z = t.z[iz], linear over X and over that table's own fCO, fC,
    fN."""
    log_t, log_r, zs, xs, f_co, f_c, f_n, refs, kap = t
    fco, fc, fn = _factors(comp, zs[iz], refs)
    ix, wx = _linear(xs, x)
    ico, wco = _linear_row(f_co, iz, fco)
    ic, wc = _linear_row(f_c, iz, fc)
    i_n, wn = _linear_row(f_n, iz, fn)
    f = 0.0
    dr = 0.0
    dt = 0.0
    for a in range(2):
        wa = wn if a else 1.0 - wn
        if wa == 0.0:
            continue
        for b in range(2):
            wb = wc if b else 1.0 - wc
            if wb == 0.0:
                continue
            for c in range(2):
                wcc = wco if c else 1.0 - wco
                if wcc == 0.0:
                    continue
                for e in range(2):
                    we = wx if e else 1.0 - wx
                    if we == 0.0:
                        continue
                    w = wa * wb * wcc * we
                    pf, pr, pt = _plane(kap[iz, i_n + a, ic + b, ico + c, ix + e], log_r, log_t, ir, it, lr, lt,
                                        cubic)
                    f += w * pf
                    dr += w * pr
                    dt += w * pt
    return f, dr, dt


@accel.njit(_nrt=False)
def evaluate(table, log_density, log_temperature, x, z, composition, cubic):
    """The table's (log10 kappa, dlogkappa/dlogR, dlogkappa/dlogT, inside) at one point; inside is False (and the
    rest 0) when log R or log T is outside the table."""
    log_t, log_r, zs = table[0], table[1], table[2]
    lr = log_density - 3.0 * log_temperature + 18.0
    ir = _bracket(log_r, lr)
    it = _bracket(log_t, log_temperature)
    if ir < 0 or it < 0:
        return 0.0, 0.0, 0.0, False
    nz = zs.shape[0]
    if nz == 1 or z <= zs[0]:
        f, dr, dt = _one_z(table, 0, lr, log_temperature, x, composition, ir, it, cubic)
        return f, dr, dt, True
    if z >= zs[nz - 1]:
        f, dr, dt = _one_z(table, nz - 1, lr, log_temperature, x, composition, ir, it, cubic)
        return f, dr, dt, True
    iz = 0
    while zs[iz + 1] < z:
        iz += 1
    w = (np.log10(z) - np.log10(zs[iz])) / (np.log10(zs[iz + 1]) - np.log10(zs[iz]))
    f0, r0, t0 = _one_z(table, iz, lr, log_temperature, x, composition, ir, it, cubic)
    f1, r1, t1 = _one_z(table, iz + 1, lr, log_temperature, x, composition, ir, it, cubic)
    return (1 - w) * f0 + w * f1, (1 - w) * r0 + w * r1, (1 - w) * t0 + w * t1, True


@accel.njit(_nrt=False)
def _combine(tab_f, tab_r, tab_t, inside, yrec, log_temperature, t_low, t_high):
    """The family's result from the table's and YREC's: the table below t_low, YREC's above t_high, between YREC's
    own ramp (getopac's GETOPAC_RAMP: kappa and its derivatives weighted linearly in log T, the weight
    (log T - t_low) / (t_high - t_low) on YREC's); YREC's where the table does not reach."""
    kap_y, logk_y, qod_y, qot_y = yrec
    if not inside or log_temperature >= t_high:
        return kap_y, logk_y, qod_y, qot_y
    sqod = tab_r                                  # dlnk/dlnrho = dlogk/dlogR at fixed T
    sqot = tab_t - 3.0 * tab_r                    # dlnk/dlnT = dlogk/dlogT - 3 dlogk/dlogR
    so = 10.0 ** tab_f
    if log_temperature < t_low:
        return so, tab_f, sqod, sqot
    w = (log_temperature - t_low) / (t_high - t_low)
    o = w * kap_y + (1.0 - w) * so
    return o, np.log10(o), w * qod_y + (1.0 - w) * sqod, w * qot_y + (1.0 - w) * sqot


class AesopusOpacity(Opacity):
    """YREC's opacity with an ÆSOPUS table at low temperature (the module's docstring for the table).

    Below t_low (default YREC's TMOLMIN, where YREC's opacity is its molecular table alone) the opacity is the
    table's; above t_high (default TMOLMAX, where YREC's is OPAL's alone) it is YREC's; between, YREC's own ramp
    from its molecular tables to OPAL's (kappa linear in log T), with the table in place of the molecular one and
    YREC's whole opacity at the other end. Where the point's log R or
    log T is outside the table, YREC's opacity. The family keeps the default's `serves`, so that the compiled
    chains send it the points YREC's kernel serves, and `plain` the others.

    Parameters
    ----------
    table : AesopusTable, or a path to a MESA AESOPUS file (.h5) or to a folder of the table's NPY files.
    t_low, t_high : float, optional
        The ramp's ends in log10 T (K); default YREC's TMOLMIN and TMOLMAX.
    interpolation : 'cubic' or 'linear'
        In log R and log T (the module's docstring).

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("getopac.f:getopac",), "plain": ("getopac.f:getopac",)}

    def __init__(self, table, t_low: float | None = None, t_high: float | None = None, interpolation: str = 'cubic'):
        super().__init__()
        if not isinstance(table, AesopusTable):
            p = Path(table)
            table = AesopusTable.load(p) if p.is_dir() else read_h5(p)
        if interpolation not in ('cubic', 'linear'):
            raise ValueError(f"interpolation: 'cubic' or 'linear', not {interpolation!r}")
        self.table = AesopusTable(*(np.ascontiguousarray(a, dtype=np.float64) for a in AesopusTable(*table).per_z()))
        self.t_low, self.t_high, self.interpolation = t_low, t_high, interpolation

    def _ramp(self) -> tuple[float, float]:
        from pyrec._translated.io import nmlpar_mod
        lo = nmlpar_mod.tmolmin if self.t_low is None else self.t_low
        hi = nmlpar_mod.tmolmax if self.t_high is None else self.t_high
        return float(lo), float(hi)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        d, table, par = data
        kap, logk, qod, qot, status = _default_point(log_density, log_temperature, x, z, composition, ionization, d)
        if status != 0 or log_temperature >= par[1]:
            return kap, logk, qod, qot, status
        f, r, t, inside = evaluate(table, log_density, log_temperature, x, z, composition, par[2] > 0.5)
        kap, logk, qod, qot = _combine(f, r, t, inside, (kap, logk, qod, qot), log_temperature, par[0], par[1])
        return kap, logk, qod, qot, status

    def kernel_args(self):
        lo, hi = self._ramp()
        par = np.array([lo, hi, 1.0 if self.interpolation == 'cubic' else 0.0])
        return (super().kernel_args(), tuple(self.table), par)

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        yrec = tuple(float(v) for v in super().plain(log_density, log_temperature, x, z, composition, ionization))
        lo, hi = self._ramp()
        if log_temperature >= hi:
            return yrec
        f, r, t, inside = evaluate(tuple(self.table), float(log_density), float(log_temperature), float(x), float(z),
                                   np.ascontiguousarray(composition, dtype=np.float64), self.interpolation == 'cubic')
        return tuple(float(v) for v in _combine(f, r, t, inside, yrec, float(log_temperature), lo, hi))
