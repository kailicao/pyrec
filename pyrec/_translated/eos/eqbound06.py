"""Python version of eqbound06.f (YREC 7be4133): whether (T, rho) lies in the OPAL 2006 equation-of-state table, and
the blending weight near its edges.

Functions
---------
eqbound06_tsearch : The temperature index k with T6A(k-1) >= T6 > T6A(k), by a linear search (labels 10, 20).
eqbound06_rsearch : The density index l with RHO(l-1) < D <= RHO(l), by a linear search (labels 30, 40).
eqbound06 : Whether (T, rho) is in the table, and the weight fac (the routine; its Numba kernel when
    accel.USE_NUMBA).

The utilities' kernels are `_<name>_nb`; the routine's kernel is `_eqbound06_nb`, which eqstat2's kernel calls
directly.
The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import aeos06_mod
from pyrec._translated.eos import eos06misc_mod

# PARAMETER (mx=5, mv=10, nr=169, nt=197): the table's dimensions.
MX = 5
MV = 10
NR = 169
NT = 197
T6_PER_K = 1.0e-6  # T6 = T * 1e-6 (Fortran line 35).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def eqbound06_tsearch(t6: float, t6a: np.ndarray, k: int) -> int:
    """The temperature index k with T6A(k-1) >= T6 > T6A(k), by a linear search from k (labels 10 and 20, Fortran
    lines 69–77).

    Parameters
    ----------
    t6 : float
        The temperature in 10^6 K, within the table (T6A(NT) < T6 <= T6A(1)).
    t6a : np.ndarray, shape: `(NT + 1,)`, dtype: ``float64``
        aeos06_mod.t6a, decreasing with its index.
    k : int
        The start: ESAC06's last K3.

    Returns
    -------
    int
        k.

    """
    while t6 <= t6a[k]:  # label 10
        k = k + 1
    while t6 > t6a[k - 1]:  # label 20
        k = k - 1
    return k


def eqbound06_rsearch(d: float, rho: np.ndarray, l: int) -> int:  # noqa: E741  (YREC's name)
    """The density index l with RHO(l-1) < D <= RHO(l), by a linear search from l (labels 30 and 40, Fortran lines
    80–88).

    Parameters
    ----------
    d : float
        The density, g/cc, within the table (RHO(1) <= D < RHO(NR)).
    rho : np.ndarray, shape: `(NR + 1,)`, dtype: ``float64``
        aeos06_mod.rho, increasing with its index.
    l : int
        The start: ESAC06's last L2.

    Returns
    -------
    int
        l.

    """
    while d > rho[l]:  # label 30
        l = l + 1  # noqa: E741
    while d <= rho[l - 1]:  # label 40
        l = l - 1  # noqa: E741
    return l


_eqbound06_tsearch_nb = accel.njit(eqbound06_tsearch, _nrt=False)
_eqbound06_rsearch_nb = accel.njit(eqbound06_rsearch, _nrt=False)


def eqbound06(t: float, dl: float, fac: float, ltab: bool, lramp: bool) -> tuple[float, bool, bool]:
    """Test whether (T, log rho) lies inside the OPAL 2006 table, following its irregular edge (nta, nra), and give
    the weight fac = f_rho * f_T for blending OPAL with the Yale/SCV equation of state near the edges.

    Translates: eqbound06.f#EQBOUND06 (7be4133)

    Parameters
    ----------
    t : float
        The temperature, K.
    dl : float
        log10 rho.
    fac, ltab, lramp : float, bool, bool
        Set only (passed in with any value).

    Returns
    -------
    fac, ltab, lramp : float, bool, bool
        The weight (0 out of table), whether the point is in the table, and whether ramping is on (True out of
        table).

    """

    rho = aeos06_mod.rho
    t6a = aeos06_mod.t6a
    nta = eos06misc_mod.nta
    nra = eos06misc_mod.nra
    if accel.USE_NUMBA:
        return _eqbound06_nb(t, dl, float(fac), bool(ltab), bool(lramp), rho, t6a, nta, nra, eos06misc_mod.k3,
                             eos06misc_mod.l2)
    # The units (Fortran lines 35–36).
    t6 = t * T6_PER_K
    d = 10.0**dl

    while True:  # one pass; break goes to the out-of-table exit, label 9999

        # Out of the table's rectangle (Fortran lines 38–46).
        if d < rho[1] or d >= rho[NR]:
            break  # out of table in density
        if t6 > t6a[1] or t6 <= t6a[NT]:
            break  # out of table in temperature

        # Initialize (Fortran lines 48–53).
        drampf = 1.0
        trampf = 1.0
        ltab = True
        lramp = False

        # Ramps at the easy borders, linear in T6 and rho (Fortran lines
        # 55–63).
        # Question (see the page): linear, where the older OPAL tables
        # ramped in log rho.
        if t6 > t6a[2]:
            trampf = (t6 - t6a[1]) / (t6a[2] - t6a[1])
            lramp = True
        if d < rho[2]:
            drampf = (d - rho[1]) / (rho[2] - rho[1])
            lramp = True

        # Find k, l by a linear search from ESAC06's last indices (Fortran lines 65–89).
        # Question (see the page): k3, l2 are left by ESAC06's last call.
        k = eqbound06_tsearch(t6, t6a, eos06misc_mod.k3)
        l = eqbound06_rsearch(d, rho, eos06misc_mod.l2)  # noqa: E741

        # The irregular edge (Fortran lines 91–117).
        if l > nra[k]:
            break  # out of table in density
        if l == nra[k]:
            lramp = True
            drampf = (rho[l] - d) / (rho[l] - rho[l - 1])
        if k > nta[l]:
            break  # out of table in temperature
        if k == nta[l]:
            lramp = True
            trampf = (t6 - t6a[k]) / (t6a[k - 1] - t6a[k])

        # The weight (Fortran lines 119–120).
        fac = drampf * trampf
        return fac, ltab, lramp

    # label 9999: out of table (Fortran lines 122–128).
    ltab = False
    lramp = True
    fac = 0.0
    return fac, ltab, lramp


@accel.njit(_nrt=False)
def _eqbound06_nb(t: float, dl: float, fac: float, ltab: bool, lramp: bool, rho: np.ndarray, t6a: np.ndarray,
                  nta: np.ndarray, nra: np.ndarray, k3: int, l2: int) -> tuple[float, bool, bool]:
    """The Numba kernel of eqbound06: the same operations, with the module variables passed in.

    Parameters
    ----------
    t, dl, fac, ltab, lramp : float or bool
        As for eqbound06.
    rho, t6a : np.ndarray, shapes: `(NR + 1,)`, `(NT + 1,)`, dtype: ``float64``
        aeos06_mod's grids.
    nta, nra : np.ndarray, shapes: `(NR + 1,)`, `(NT + 1,)`, dtype: ``int64``
        eos06misc_mod's edges of the table.
    k3, l2 : int
        ESAC06's last indices (eos06misc_mod's scalars).

    Returns
    -------
    fac, ltab, lramp : float, bool, bool
        As for eqbound06.

    """
    # The units (Fortran lines 35–36).
    t6 = t * T6_PER_K
    d = 10.0**dl
    while True:  # one pass; break goes to label 9999

        # Out of the table's rectangle (Fortran lines 38–46).
        if d < rho[1] or d >= rho[NR]:
            break
        if t6 > t6a[1] or t6 <= t6a[NT]:
            break

        # Initialize (Fortran lines 48–53).
        drampf = 1.0
        trampf = 1.0
        ltab = True
        lramp = False

        # Ramps at the easy borders (Fortran lines 55–63).
        if t6 > t6a[2]:
            trampf = (t6 - t6a[1]) / (t6a[2] - t6a[1])
            lramp = True
        if d < rho[2]:
            drampf = (d - rho[1]) / (rho[2] - rho[1])
            lramp = True

        # Find k, l by a linear search from ESAC06's last indices (Fortran lines 65–89).
        k = _eqbound06_tsearch_nb(t6, t6a, k3)
        l = _eqbound06_rsearch_nb(d, rho, l2)  # noqa: E741

        # The irregular edge (Fortran lines 91–117).
        if l > nra[k]:
            break
        if l == nra[k]:
            lramp = True
            drampf = (rho[l] - d) / (rho[l] - rho[l - 1])
        if k > nta[l]:
            break
        if k == nta[l]:
            lramp = True
            trampf = (t6 - t6a[k]) / (t6a[k - 1] - t6a[k])

        # The weight (Fortran lines 119–120).
        fac = drampf * trampf
        return fac, ltab, lramp

    # label 9999: out of table (Fortran lines 122–128).
    ltab = False
    lramp = True
    fac = 0.0
    return fac, ltab, lramp
