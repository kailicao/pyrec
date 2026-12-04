"""Python version of mmid.f (YREC 7be4133): the modified midpoint step of
Numerical Recipes, the inner step of BSSTEP.

Functions
---------
mmid : The routine, plain (the derivative routine passed as a function).

The kernels, links of the envelope's chain (bsstep.py): `_mmid_k` (the routine, resumable after a stopped derivative
call) and `_deriv_k` (DERIV: qatm's or qenv's kernel, by a flag).

"""

from collections.abc import Callable

import numpy as np

from pyrec_oop import accel
from pyrec_oop.atmosphere.qatm import _qatm_k as atmosphere_point  # OOP atmosphere: the chain's integrands
from pyrec_oop.atmosphere.qenv import STAGE_DONE
from pyrec_oop.atmosphere.qenv import _qenv_k as envelope_point  # OOP atmosphere

# The Fortran's local arrays, kept by SAVE (Fortran line 19).
ym = np.zeros(4)
yn = np.zeros(4)


def _call_deriv(deriv, x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, locond,
                lsave, rl, teffl, x, z, kount, ksaha):
    # DERIV is QENV, which returns (rl, kenv, ksaha), or QATM, which returns
    # (katm, ksaha); the Fortran passes RL, KOUNT and KSAHA by reference.
    result = deriv(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, locond,
                   lsave, rl, teffl, x, z, kount, ksaha)
    if len(result) == 3:
        rl, kount, ksaha = result
    else:
        kount, ksaha = result
    return rl, kount, ksaha


def mmid(y: np.ndarray, dydx: np.ndarray, nvar: int, xs: float, htot: float, nstep: int, yout: np.ndarray,
         deriv: Callable, b: float, fpl: float, ftl: float, gl: float, latmo: bool, lderiv: bool, locond: bool,
         lsave: bool, rl: float, teffl: float, x: float, z: float, kount: int, ksaha: int) -> tuple[float, int, int]:
    """Advance y from xs to xs + htot in nstep substeps by the modified
    midpoint method; the result goes to yout.

    Translates: mmid.f#MMID (7be4133)

    Arguments: y and dydx at xs (three variables, index 0 unused; nvar of
    them used); the step htot and the number of substeps nstep; yout, set
    in place; deriv, the derivative routine (qenv or qatm); the arguments
    from b to ksaha are only passed on to deriv.

    Returns (rl, kount, ksaha), as deriv leaves them.

    """

    # The substep (Fortran line 28).
    h = htot / float(nstep)

    # First step (Fortran lines 29–34).
    for i in range(1, nvar + 1):                         # loop 10
        ym[i] = y[i]
        yn[i] = y[i] + dydx[i] * h
    x0 = xs + h

    # yout holds the derivatives in between (Fortran lines 35–38).
    rl, kount, ksaha = _call_deriv(deriv, x0, yn, yout, b, fpl, ftl, gl,
                                   latmo, lderiv, locond, lsave, rl, teffl,
                                   x, z, kount, ksaha)
    h2 = 2.0 * h

    # General step (Fortran lines 39–49).
    for n in range(2, nstep + 1):                        # loop 30
        for i in range(1, nvar + 1):
            swap = ym[i] + h2 * yout[i]
            ym[i] = yn[i]
            yn[i] = swap
        x0 = x0 + h
        rl, kount, ksaha = _call_deriv(deriv, x0, yn, yout, b, fpl, ftl, gl,
                                       latmo, lderiv, locond, lsave, rl,
                                       teffl, x, z, kount, ksaha)

    # Last step (Fortran lines 50–54).
    for i in range(1, nvar + 1):                         # loop 40
        yout[i] = 0.5 * (ym[i] + yn[i] + h * yout[i])
    return rl, kount, ksaha


# --- The Numba kernel, a link of the envelope's chain (see qenv.py and bsstep.py) -----------------------------------
#
# The derivative routine is a flag, `which` (0 qatm, 1 qenv: Numba does not pass functions cheaply), and _deriv_k
# calls its kernel. _mmid_k can stop at a derivative call the kernel does not cover (its stage) and be resumed after
# the plain code has done that call: `after` is the number of derivative calls already done (0 to start), and sx
# keeps X0 and, at a stop, the number of the call stopped at.


@accel.njit(_nrt=False)
def _deriv_k(which: int, x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float,
             latmo: bool, lderiv: bool, lsave: bool, teffl: float, x: float, z: float, cf: np.ndarray, ci: np.ndarray,
             ctx: tuple) -> int:
    """DERIV(X0, Y, DYDX, ...): qatm's kernel (which = 0) or qenv's (1); returns its stage (qenv.py)."""
    if which == 0:
        return atmosphere_point(x0, y, dydx, fpl, gl, latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)  # OOP atmosphere
    return envelope_point(x0, y, dydx, b, fpl, ftl, latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)  # OOP atmosphere


@accel.njit(_nrt=False)
def _mmid_k(after: int, y: np.ndarray, dydx: np.ndarray, nvar: int, xs: float, htot: float, nstep: int,
            yout: np.ndarray, ym: np.ndarray, yn: np.ndarray, sx: np.ndarray, which: int, b: float, fpl: float,
            ftl: float, gl: float, latmo: bool, lderiv: bool, lsave: bool, teffl: float, x: float, z: float,
            cf: np.ndarray, ci: np.ndarray, ctx: tuple) -> int:
    """mmid's operations, from derivative call `after` + 1.

    Parameters
    ----------
    after : int
        The derivative calls already done (0 to start; k to resume after the plain code did call k).
    y, dydx : np.ndarray, shape: `(4,)`, dtype: ``float``
        As mmid's (index 0 unused).
    nvar, xs, htot, nstep
        As mmid's.
    yout : np.ndarray, shape: `(4,)`, dtype: ``float``
        Set: the result (in between, the derivatives).
    ym, yn : np.ndarray, shape: `(4,)`, dtype: ``float``
        mmid's SAVE'd work arrays (the module's), kept between a stop and the resumption.
    sx : np.ndarray, shape: `(2,)`, dtype: ``float``
        X0 of the last derivative call, and at a stop the number of the call stopped at.
    which, b ... ctx
        The derivative's flag and arguments (_deriv_k).

    Returns
    -------
    int
        STAGE_DONE, or the stage of the derivative call it stopped at (its X0 in sx[0], its Y in yn, its DYDX to go
        to yout).

    """
    # The substep, and the first step (Fortran lines 28–38).
    h = htot / float(nstep)
    if after == 0:
        for i in range(1, nvar + 1):
            ym[i] = y[i]
            yn[i] = y[i] + dydx[i] * h
        x0 = xs + h
        sx[0] = x0
        stage = _deriv_k(which, x0, yn, yout, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)
        if stage != STAGE_DONE:
            sx[1] = 1
            return stage
        after = 1
    # The general step, from the call after `after` (Fortran lines 39–49).
    x0 = sx[0]
    h2 = 2.0 * h
    for n in range(after + 1, nstep + 1):
        for i in range(1, nvar + 1):
            swap = ym[i] + h2 * yout[i]
            ym[i] = yn[i]
            yn[i] = swap
        x0 = x0 + h
        sx[0] = x0
        stage = _deriv_k(which, x0, yn, yout, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)
        if stage != STAGE_DONE:
            sx[1] = n
            return stage
    # The last step (Fortran lines 50–54).
    for i in range(1, nvar + 1):
        yout[i] = 0.5 * (ym[i] + yn[i] + h * yout[i])
    return STAGE_DONE
