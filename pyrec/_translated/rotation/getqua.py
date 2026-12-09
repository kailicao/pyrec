"""Python version of getqua.f (YREC 7be4133 with its pull requests' fixes): the quadrupole moment of a
rotating star (Sweet 1950, as given in Zahn 1992).

Functions
---------
getqua : The routine: getqua_core on the module arrays, compiled with Numba (accel.USE_NUMBA), plain otherwise.
getqua_core : Its loops, every array an argument, so that the same source compiles as `_getqua_nb`;
    it returns the zone of a zero pivot (0 if none), where the Fortran stops, and getqua stops there (_zero_pivot).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.rotation import quadru_mod
from pyrec._translated.rotation import tridi_mod

# SAVE: the work array rho * Omega**2 per shell.
dw2 = np.zeros(dimensions_mod.json + 1)


def getqua(hd: np.ndarray, hg: np.ndarray, hru: np.ndarray, omega: np.ndarray, m: int) -> None:
    """Discretize the second-order equation for the quadrupole term phi
    (centred on the smaller neighbouring interval), with phi -> 0 at the
    centre and phi ~ r**-3 outside the star, and solve the tridiagonal
    system by the Thomas algorithm; phi goes to quadru_mod.quad, g to
    quadru_mod.gg.

    Translates: getqua.f#GETQUA (7be4133 with its pull requests' fixes)

    Arguments: hd (log rho), hg (gravity), hru (radius, unlogged), omega,
    m (number of shells).
    Changed in place: quadru_mod.quad, gg, and the work arrays of
    tridi_mod.

    Returns nothing.

    """

    c = constants_mod
    t = tridi_mod
    jzero = (_getqua_nb if accel.USE_NUMBA else getqua_core)(hd, hg, hru, omega, m, dw2, t.a, t.b, t.c, t.d, t.u,
                                                              t.gama, quadru_mod.quad, quadru_mod.gg, c.cln, c.c4pil,
                                                              c.cgl)
    if jzero:
        _zero_pivot(jzero, m)


def getqua_core(hd: np.ndarray, hg: np.ndarray, hru: np.ndarray, omega: np.ndarray, m: int, dw2: np.ndarray,
                a: np.ndarray, b: np.ndarray, cc: np.ndarray, d: np.ndarray, u: np.ndarray, gama: np.ndarray,
                quad: np.ndarray, gg: np.ndarray, cln: float, c4pil: float, cgl: float) -> int:
    """GETQUA's loops, as getqua, with tridi_mod's system (a, b, cc, d, u, gama), quadru_mod's quad and gg, the
    SAVE'd dw2, and CLN, C4PIL, CGL as arguments.

    Translates: getqua.f#GETQUA (7be4133 with its pull requests' fixes)

    Returns the zone of a zero pivot, where the Fortran stops (label 90), the system then left as far as it got; 0
    if none.

    """

    # rho * Omega**2 per shell, and 4 pi G (Fortran lines 48–51); gfortran
    # -O3 vectorizes the loop: its EXP goes through libmvec (libmvec.py).
    for i in range(1, m + 1):
        if _vector_loop(1, m, i):
            dw2[i] = _vexp(cln * hd[i]) * (omega[i] * omega[i])
        else:
            dw2[i] = math.exp(cln * hd[i]) * (omega[i] * omega[i])
    c4pig = math.exp(cln * (c4pil + cgl))

    # The central row (Fortran lines 52–65).
    # Question (see the page): drho is not divided by r2 - r1, and the
    # right-hand side uses Omega_1**2 drho/dr.
    dr = min(hru[1], hru[2] - hru[1])
    fpl = dr / (hru[2] - hru[1])
    fmi = dr / hru[1]
    fac = 1.0 / (dr * dr)
    dri = 1.0 / dr / hru[1]
    a[1] = 0.0
    drho = (math.exp(cln * hd[2]) - math.exp(cln * hd[1])) / dr
    b[1] = (-fac * (fpl + fmi) + dri * (fmi - fpl) - 6.0 / (hru[1] * hru[1])
              - c4pig * drho / hg[1])
    cc[1] = fpl * (fac + dri)
    d[1] = -c4pig * drho * ((hru[1] * omega[1]) * (hru[1] * omega[1])) / 3.0 / hg[1]

    # The interior rows (Fortran lines 66–90).
    for i in range(2, m):
        drpl = hru[i + 1] - hru[i]
        drmi = hru[i] - hru[i - 1]
        dr = min(drmi, drpl)
        fpl = dr / drpl
        fmi = dr / drmi
        fac = 1.0 / (dr * dr)
        dri = 1.0 / dr / hru[i]
        # The last term at shell i-1, as in DRHOW2 (YREC's fix of getqua.f bug 1: it was taken at shell i).
        # Question (see the page): the sign of the drho term in b.
        drho = 0.5 * (fpl * math.exp(cln * hd[i + 1])
                      + (fmi - fpl) * math.exp(cln * hd[i])
                      - fmi * math.exp(cln * hd[i - 1])) / dr
        a[i] = fmi * (fac - dri)
        b[i] = (-fac * (fpl + fmi) + dri * (fmi - fpl) - 6.0 / (hru[i] * hru[i])
                  - c4pig * drho / hg[i])
        cc[i] = fpl * (fac + dri)
        drhow2 = 0.5 * (fpl * dw2[i + 1] + (fmi - fpl) * dw2[i]
                        - fmi * dw2[i - 1]) / dr
        d[i] = -drhow2 * c4pig * (hru[i] * hru[i]) / 3.0 / hg[i]

    # The surface row: dphi/dr + 3 phi/r = 0 (Fortran lines 91–101).
    dr = hru[m] - hru[m - 1]
    rplu = hru[m] + dr
    fx = ((hru[m] / rplu) * (hru[m] / rplu) * (hru[m] / rplu))
    fac = 1.0 / (dr * dr)
    a[m] = fac
    b[m] = (fx - 2.0) * fac - 1.2e1 / (hru[m] * hru[m])
    cc[m] = 0.0
    d[m] = 0.0

    # The Thomas algorithm (from Numerical Recipes) (Fortran lines 102–114).
    if b[1] == 0.0:
        return 1
    bet = b[1]
    u[1] = d[1] / bet
    for j in range(2, m + 1):
        gama[j] = cc[j - 1] / bet
        bet = b[j] - a[j] * gama[j]
        if bet == 0.0:
            return j
        u[j] = (d[j] - a[j] * u[j - 1]) / bet

    # Back-substitution (Fortran lines 115–118).
    for j in range(m - 1, 0, -1):
        u[j] = u[j] - gama[j + 1] * u[j + 1]

    # The results to QUADRU_MOD (Fortran lines 119–122).
    for i in range(1, m + 1):
        quad[i] = u[i]
        gg[i] = hg[i]
    return 0


def _zero_pivot(j, m):
    """Label 90: report the zero pivot at zone j to the terminal and the
    .short file, and stop (STOP 1, the run-time error code) (Fortran
    lines 126–132)."""

    text = (f" GETQUA: ZERO PIVOT IN THE TRIDIAGONAL SOLVE AT ZONE{j:5d}"
            f" OF{m:5d}\n RUN STOPPED")  # format 900
    print(text)
    iounits_mod.write(iounits_mod.ishort, text)
    raise SystemExit(1)


# The core's libmvec names (the ctypes function, or the scalar one without libmvec), rebound to the kernels' in
# _getqua_nb.
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_getqua_nb = accel.njit_as(getqua_core, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
