"""A model for GYRE, the oscillation code: a model of the .store file (YREC's STITCH profile: the interior shells, the
envelope, and the atmosphere) written in GYRE's MESA-format text file, with the Brunt-Vaisala frequency.

The file (GYRE's "MESA" model format, as GYRE's documentation describes it; version 1.00, written 100): a first line
with the number of points, M (g), R (cm), L (erg/s), and the version; then one line per point, center to surface:

    k, r (cm), m (g), L (erg/s), P (dyn cm^-2), T (K), rho (g cm^-3), nabla, N^2 (s^-2), Gamma_1, nabla_ad, delta,
    kappa (cm^2 g^-1), kappa kappa_T, kappa kappa_rho, eps (erg g^-1 s^-1), eps eps_T, eps eps_rho, Omega (rad s^-1)

Taken from the .store's columns: RADIUS, MASS (log10), LUMINOSITY (L_sun), PRESSURE, TEMPERATURE, DENSITY (log10),
DEL, GAM1, DELAD, DLNRHODLNT (delta = -d ln rho / d ln T), OPACITY, E_NUC + E_NEU, OMEGA; g = G m / r^2. The .store
holds no derivatives of the opacity or of the energy generation, so kappa_T, kappa_rho, eps_T, and eps_rho are written
as 0: The file serves GYRE's adiabatic calculations, not its nonadiabatic ones. The parts overlap at their seams, so the
envelope's points are kept outside the interior's last, and the atmosphere's outside both (`points`).

N^2 = g (d ln P / dr / Gamma_1 - d ln rho / dr), the derivatives by second-order differences on the points (numpy's
gradient on the uneven radii): Its composition gradients come with it, and it is noisy where the profile is (in a
convection zone it scatters about 0, and at the seams); a smoother N^2 would take the Ledoux form with the composition
term, which the .store does not hold.

The layout is checked against pygyre 1.5, the reader that GYRE's authors publish: Each column comes back under the name
of what is written there (tests/test_gyre.py, Dec 22, 2026). No GYRE run has been made on such a file.

Functions
---------
read_store : The models of a .store file, each as a dict of its columns.
points : The indices of a model's points, in the file's order.
brunt_vaisala : N^2 from a model's columns.
period_spacing : The asymptotic period spacing of the gravity modes of a degree, from a model's columns.
write_gyre : One model written as a GYRE file.

"""

from __future__ import annotations

import numpy as np

from pyrec._translated.io.iounits_mod import fortran_real

L_SUN = 3.8515e33         # erg/s: YREC's (constants_mod.clsun's initializer; the PHYSICS namelist may change it)
G = 10.0 ** -7.17571      # cm^3 g^-1 s^-2: YREC's (setups.f: log G = -7.17571, G = 6.67259e-8)


def read_store(path) -> list[dict]:
    """The models of a .store file: each a dict of numpy arrays by the header's column names (floats; the flags as
    bools), in the file's order of points, one per model number (a header may stand over several models' lines).
    ValueError for a file with no such models: YREC writes them with LSTORE and LSTCH (`unmapped.lstore`, `lstch`; its
    points in the envelope and the atmosphere with `lstenv` and `lstatm`), every NPRTMOD-th model and each kind card's
    last."""
    models, names, rows = [], None, []

    def close():
        if not (names and rows):
            return
        groups: dict = {}                      # a header may stand over more than one model: split by MODEL
        for row in rows:
            groups.setdefault(row[0], []).append(row)
        for group in groups.values():
            cols = {}
            for i, n in enumerate(names):
                v = [r[i] for r in group]
                if v[0] in ('T', 'F'):
                    cols[n] = np.array([x == 'T' for x in v])
                else:
                    # As gfortran reads them: an E format writes a three-digit exponent without its letter
                    # (0.10000000-100).
                    cols[n] = np.array([fortran_real(x) for x in v])
            models.append(cols)

    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            words = line.split()
            if not words:
                continue
            if words[0] == 'MODEL':
                close()
                names, rows = words, []
                continue
            if names and len(words) == len(names):
                rows.append(words)
    close()
    if not models:
        raise ValueError(f'{path}: no models under a header of columns; the run needs LSTORE and LSTCH on '
                         '(unmapped.lstore, unmapped.lstch)')
    return models


def points(m: dict) -> np.ndarray:
    """The indices of a model's points as write_gyre writes them: the interior's, the envelope's outside the interior's
    last, the atmosphere's outside both (the parts overlap at their seams), sorted by radius, a point at the radius of
    the one before it dropped."""
    r = 10.0 ** m['RADIUS']
    env = m.get('ENV_PT', np.zeros(r.size, dtype=bool))
    atm = m.get('ATM_PT', np.zeros(r.size, dtype=bool))
    interior = ~env & ~atm
    top = r[interior].max() if interior.any() else 0.0
    keep = interior | (env & (r > top))
    top = r[keep].max() if keep.any() else 0.0
    keep |= atm & (r > top)
    idx = np.nonzero(keep)[0]
    idx = idx[np.argsort(r[idx], kind='stable')]
    distinct = np.ones(idx.size, dtype=bool)
    distinct[1:] = np.diff(r[idx]) > 0.0
    return idx[distinct]


def brunt_vaisala(r, log_p, log_rho, gamma1, g) -> np.ndarray:
    """N^2 (s^-2) = g (d ln P / dr / Gamma_1 - d ln rho / dr) on points of increasing r (cm), log10 P and rho."""
    ln10 = np.log(10.0)
    dlnp = np.gradient(log_p * ln10, r)
    dlnrho = np.gradient(log_rho * ln10, r)
    return g * (dlnp / gamma1 - dlnrho)


def period_spacing(model: dict, degree: int = 1) -> float:
    """`model` is one of read_store's (the last one of a run: read_store(run.files['store'])[-1]). The asymptotic
    spacing in period (s) of the gravity modes of `degree` l, DPi_l = 2 pi^2 / sqrt(l (l + 1)) / (integral of N dr /
    r), over the model's radiative interior below the surface convection zone (N^2 > 0 there; the convective shells,
    by the .store's flag, and the envelope's points give nothing), by the trapezoidal rule, and from the center to
    the first shell with N / r constant, its limit there. NaN where no shell counts; a ValueError where N^2 is not
    finite in a shell that should count (YREC writes GAM1 = NaN in some models with its own EOS). N^2 is
    `brunt_vaisala`'s: A thin step in composition (the hydrogen shell's) counts as sharply as the shells resolve it."""
    k = points(model)
    c = {n: v[k] for n, v in model.items()}
    r = 10.0 ** c['RADIUS']
    n2 = brunt_vaisala(r, c['PRESSURE'], c['DENSITY'], c['GAM1'], G * 10.0 ** c['MASS'] / r ** 2)
    conv = c['CONVECTIVE']
    no = np.zeros(r.size, dtype=bool)
    outside = c.get('ENV_PT', no) | c.get('ATM_PT', no)
    inner = np.nonzero(~outside & ~conv)[0]
    surface_zone = np.nonzero(~outside & conv)[0]
    if inner.size and surface_zone.size and surface_zone[-1] > inner[-1]:       # below the surface zone's base
        outside |= np.arange(r.size) > inner[-1]
    lost = np.nonzero(~outside & ~conv & ~np.isfinite(n2))[0]
    if lost.size:
        raise ValueError(f"period_spacing: N^2 is not finite at {lost.size} radiative shells, the first at log r = "
                         f"{c['RADIUS'][lost[0]]:.4f} (GAM1 = {c['GAM1'][lost[0]]})")
    # The gradient's first point is one-sided: The second shell's N / r stands for the center's.
    f = np.where(~outside & ~conv & (n2 > 0.0), np.sqrt(np.maximum(n2, 0.0)) / r, 0.0)
    f[0] = f[1]
    total = float(f[0] * r[0] + np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(r)))
    return 2.0 * np.pi ** 2 / np.sqrt(degree * (degree + 1.0)) / total if total > 0.0 else float('nan')


def write_gyre(model: dict, path, l_sun: float = L_SUN) -> int:
    """`model` (read_store's) written to `path` in GYRE's format (the module's docstring), its luminosities in units
    of `l_sun` (erg/s; the run's CLSUN). Returns the points."""
    k = points(model)
    c = {n: v[k] for n, v in model.items()}
    r = 10.0 ** c['RADIUS']
    mass = 10.0 ** c['MASS']
    lum = c['LUMINOSITY'] * l_sun
    p = 10.0 ** c['PRESSURE']
    t = 10.0 ** c['TEMPERATURE']
    rho = 10.0 ** c['DENSITY']
    g = G * mass / r ** 2       # the .store's GRAV is not computed in the atmosphere (stitch.f's bugs on the map site)
    n2 = brunt_vaisala(r, c['PRESSURE'], c['DENSITY'], c['GAM1'], g)
    eps = c['E_NUC'] + c['E_NEU']
    zero = np.zeros(r.size)
    cols = [r, mass, lum, p, t, rho, c['DEL'], n2, c['GAM1'], c['DELAD'], -c['DLNRHODLNT'], c['OPACITY'], zero, zero,
            eps, zero, zero, c['OMEGA']]
    with open(path, 'w') as fh:
        fh.write(f'{r.size:6d} {mass[-1]:.16E} {r[-1]:.16E} {lum[-1]:.16E} {100:6d}\n')
        for i in range(r.size):
            fh.write(f'{i + 1:6d}' + ''.join(f' {col[i]:.16E}' for col in cols) + '\n')
    return r.size
