"""Python version of ccoeft.f (YREC 7be4133): the implicit tridiagonal
system for one step of composition mixing on the even grid.

Functions
---------
ccoeft : The routine, on tridi_mod's arrays.
ccoeft_core : Its loops, the arrays a, b, c, d as arguments, so that the same source compiles as `_ccoeft_nb` (called
    from mixcom's kernel; Nov 20, 2026).

"""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.rotation import tridi_mod


def ccoeft(cod: np.ndarray, dr: float, dt: float, ecomp: np.ndarray, em: np.ndarray, ntot: int) -> None:
    """Fill the tridiagonal system a, b, c, d of tridi_mod for one fully
    implicit diffusion step of a mass fraction on the even grid in chi,
    with no flux across either end.

    Translates: ccoeft.f#CCOEFT (7be4133)

    Arguments: cod, the diffusion coefficients at the interfaces (cod[i]
    between points i-1 and i); dr, the grid spacing (MIXCOM passes the
    spacing in chi); dt, the time step (s); ecomp, the mass fractions at
    the start of the step; em, the shell masses (g); ntot, the number of
    points. None is set; the results go to tridi_mod.

    """

    ccoeft_core(cod, dr, dt, ecomp, em, ntot, tridi_mod.a, tridi_mod.b, tridi_mod.c, tridi_mod.d)


def ccoeft_core(cod: np.ndarray, dr: float, dt: float, ecomp: np.ndarray, em: np.ndarray, ntot: int, a: np.ndarray,
                b: np.ndarray, c: np.ndarray, d: np.ndarray) -> None:
    """CCOEFT's loops, as ccoeft, with tridi_mod's a, b, c, d as arguments.

    Translates: ccoeft.f#CCOEFT (7be4133)

    """

    # The composition at the start of the step (Fortran lines 58–60).
    for i in range(1, ntot + 1):
        d[i] = ecomp[i]

    # First shell: no flow below it (Fortran lines 64–68).
    fact0 = dt / dr
    fact = fact0 / em[1]
    a[1] = 0.0
    b[1] = 1.0 + fact * cod[2]
    c[1] = -fact * cod[2]

    # The interior shells (Fortran lines 69–74).
    for i in range(2, ntot):
        fact = fact0 / em[i]
        a[i] = -fact * cod[i]
        b[i] = 1.0 + fact * (cod[i] + cod[i + 1])
        c[i] = -fact * cod[i + 1]

    # Last shell: no flow above it (Fortran lines 76–79).
    fact = fact0 / em[ntot]
    a[ntot] = -fact * cod[ntot]
    b[ntot] = 1.0 + fact * cod[ntot]
    c[ntot] = 0.0


_ccoeft_nb = accel.njit(ccoeft_core)
