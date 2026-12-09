"""Python version of op952d.f (YREC 7be4133): the OPAL95 opacity from the
table at the surface X and Z.

Functions
---------
op952d_extrap : Log kappa extrapolated in log R beyond the table's edge (Fortran lines 51–65).
op952d : The routine (its Numba kernel when accel.USE_NUMBA).
_op952d_nb : The kernel; getopal95's kernel calls it directly.

Constants
---------
NWK : The rows of the kernel's work array (the two local arrays, each of 5).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.opacity import llot95e_mod
from pyrec._translated.opacity import op95interp_mod

# The Fortran's local arrays (SAVE).
c = np.zeros(5)
qc = np.zeros(5)
NWK = 2                     # the kernel's work array's rows (c, qc)
_wk = np.zeros((NWK, 5))    # the kernel's work array, for this routine's own call


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def op952d_extrap(c: np.ndarray, qc: np.ndarray, lextl: bool, lexth: bool, lexh: np.ndarray, rho_t63l: float,
                  rho_t63ll: float, rlh: np.ndarray) -> None:
    """Outside the table in rho: log kappa at the four T extrapolated with the slope at the edge (Fortran lines
    51–65).

    Parameters
    ----------
    c : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Log kappa at the four T (index 0 unused); changed in place.
    qc : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Dlog kappa/dlog R at the four T.
    lextl, lexth : bool
        op95interp_mod's LEXTL (below the table in R, at every T) and LEXTH (above it at some T).
    lexh : np.ndarray, shape: `(5,)`, dtype: ``bool``
        op95interp_mod's LEXH: above the table at that T (index 0 unused).
    rho_t63l, rho_t63ll : float
        op95interp_mod's log R = log(rho/T6^3) and the table's lowest log R.
    rlh : np.ndarray, shape: `(5,)`, dtype: ``float64``
        op95interp_mod's RLH: the table's highest log R at each T.

    """
    if lextl:
        deltar = rho_t63l - rho_t63ll
        for i in range(1, 5):
            c[i] = c[i] + deltar * qc[i]
    elif lexth:
        for i in range(1, 5):
            if lexh[i]:
                deltar = rho_t63l - rlh[i]
                c[i] = c[i] + deltar * qc[i]


_op952d_extrap_nb = accel.njit(op952d_extrap, _nrt=False)


def op952d(o: float, ol: float, qod: float, qot: float) -> tuple[float, float, float, float]:
    """Get the OPAL95 opacity from the table pre-interpolated to the
    surface composition (MHP 7/98): four-point Lagrange interpolation in
    log R (R = rho/T6**3), with linear extrapolation beyond the table, then
    in log T, with the indices and weights GETOPAL95 left in
    op95interp_mod.

    Translates: op952d.f#OP952D (7be4133)

    Parameters
    ----------
    o, ol, qod, qot : float
        Output only (passed in with any value).

    Returns
    -------
    o, ol, qod, qot : float
        kappa, log10 kappa, dlog kappa/dlog rho, and dlog kappa/dlog T (at
        constant rho).

    """

    im = op95interp_mod
    if accel.USE_NUMBA:
        return _op952d_nb(im.jx, im.jt, im.jd, im.bd, im.bdd, im.bt, im.btt, im.bx, im.lextl, im.lexth, im.lexh,
                          im.rho_t63l, im.rho_t63ll, im.rlh, llot95e_mod.cappae, _wk)
    cappae = llot95e_mod.cappae

    # Log kappa at the desired rho, and its slope in log R, at each of the
    # four nearby values of T (Fortran lines 39–49).
    for i in range(1, 5):
        it = im.jt + i - 1
        id_ = im.jd[i]
        c[i] = (im.bd[i, 1] * cappae[it, id_] + im.bd[i, 2] * cappae[it, id_ + 1]
                + im.bd[i, 3] * cappae[it, id_ + 2]
                + im.bd[i, 4] * cappae[it, id_ + 3])
        qc[i] = (im.bdd[i, 1] * cappae[it, id_]
                 + im.bdd[i, 2] * cappae[it, id_ + 1]
                 + im.bdd[i, 3] * cappae[it, id_ + 2]
                 + im.bdd[i, 4] * cappae[it, id_ + 3])

    # Outside the table in rho: extrapolate with the slope at the edge
    # (Fortran lines 51–65).
    op952d_extrap(c, qc, im.lextl, im.lexth, im.lexh, im.rho_t63l, im.rho_t63ll, im.rlh)

    # Interpolate in T: log kappa, dlog kappa/dlog T and dlog kappa/dlog R
    # (Fortran lines 67–71).
    ol = im.bt[1] * c[1] + im.bt[2] * c[2] + im.bt[3] * c[3] + im.bt[4] * c[4]
    qot = (im.btt[1] * c[1] + im.btt[2] * c[2] + im.btt[3] * c[3]
           + im.btt[4] * c[4])
    qod = (im.bt[1] * qc[1] + im.bt[2] * qc[2] + im.bt[3] * qc[3]
           + im.bt[4] * qc[4])

    # From the derivative at fixed R to the derivative at fixed rho
    # (Fortran lines 73–74).
    qot = qot - 3.0 * qod
    o = 10.0**ol
    return o, ol, qod, qot


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
# The statements above, with op95interp_mod's state and the table passed in (the module's arrays are read only).

@accel.njit(_nrt=False)
def _op952d_nb(jx: np.ndarray, jt: int, jd: np.ndarray, bd: np.ndarray, bdd: np.ndarray, bt: np.ndarray,
            btt: np.ndarray, bx: np.ndarray, lextl: bool, lexth: bool, lexh: np.ndarray, rho_t63l: float,
            rho_t63ll: float, rlh: np.ndarray, cappae: np.ndarray, wk: np.ndarray) -> tuple[float, float, float, float]:
    """op952d's kernel (Fortran lines 39–74): op95interp_mod's stencil and weights (jx ... rlh, as the module
    names them) and llot95e_mod's CAPPAE passed in, read only; returns (o, ol, qod, qot) as op952d. The local arrays
    C, QC are the rows of wk (shape `(NWK, 5)` or more, ``float64``), passed in so that the kernel allocates nothing."""
    c = wk[0]
    qc = wk[1]
    for i in range(1, 5):
        it = jt + i - 1
        id_ = jd[i]
        c[i] = (bd[i, 1] * cappae[it, id_] + bd[i, 2] * cappae[it, id_ + 1]
                + bd[i, 3] * cappae[it, id_ + 2]
                + bd[i, 4] * cappae[it, id_ + 3])
        qc[i] = (bdd[i, 1] * cappae[it, id_]
                 + bdd[i, 2] * cappae[it, id_ + 1]
                 + bdd[i, 3] * cappae[it, id_ + 2]
                 + bdd[i, 4] * cappae[it, id_ + 3])
    _op952d_extrap_nb(c, qc, lextl, lexth, lexh, rho_t63l, rho_t63ll, rlh)
    ol = bt[1] * c[1] + bt[2] * c[2] + bt[3] * c[3] + bt[4] * c[4]
    qot = (btt[1] * c[1] + btt[2] * c[2] + btt[3] * c[3]
           + btt[4] * c[4])
    qod = (bt[1] * qc[1] + bt[2] * qc[2] + bt[3] * qc[3]
           + bt[4] * qc[4])
    qot = qot - 3.0 * qod
    o = 10.0**ol
    return o, ol, qod, qot
