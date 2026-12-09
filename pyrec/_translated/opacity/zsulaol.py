"""Python version of zsulaol.f (YREC 7be4133): splines of the pure-Z LAOL89
opacity table in density.

Functions
---------
zsulaol : The splines, into zslaol_mod (plain Python; called once at setup).

"""

import math

import numpy as np

from pyrec.support import libmvec
from pyrec._translated.opacity import zlaol_mod
from pyrec._translated.opacity import zslaol_mod
from pyrec._translated.utilities.cspline import cspline


# The Fortran's local work arrays (SAVE).
top = np.zeros(105)
tr = np.zeros(105)
tdor = np.zeros(105)
NATURAL = 1.0e30  # The end slope passed to CSPLINE for a natural spline (1.0D30, Fortran line 40).


def zsulaol() -> None:
    """Convert the pure-Z table's temperatures to log10 T in place, and
    for each temperature fit a natural cubic spline of log kappa against
    log rho through the nonzero entries, if there are at least four
    (otherwise numrsz is 0 and gtpurz skips that temperature).

    Translates: zsulaol.f#ZSULAOL (7be4133)

    Notes
    -----
    Reads zlaol_mod (from rdzlaol), sets zslaol_mod (NUMRSZ, ZSLAOLL, ZSRHOL, ZSDORL).

    """

    z = zlaol_mod
    zs = zslaol_mod

    # The temperatures to log10 T, in place (Fortran lines 23–25).
    # gfortran -O3 vectorizes this loop: pairs of values go through libmvec's log10, a last odd one (assumed: the
    # recorded table has 52) through the scalar log10, which can differ in the last bit (utilities/libmvec.py).
    for it in range(1, z.numtz + 1):
        z.zot[it] = (libmvec.log10 if libmvec.vector_loop(1, z.numtz, it, log10=True) else math.log10)(z.zot[it])

    # For each temperature, a spline in density (Fortran lines 26–49).
    for it in range(1, z.numtz + 1):
        # The nonzero entries, in logs (Fortran lines 27–37).
        nums = 0
        for ir in range(1, z.numrhoz + 1):
            zs.zslaoll[ir, it] = 0.0
            zs.zsrhol[ir, it] = 0.0
            zs.zsdorl[ir, it] = 0.0
            if z.zolaol[ir, it] != 0.0:
                nums = nums + 1
                top[nums] = math.log10(z.zolaol[ir, it])
                tr[nums] = math.log10(z.zorho[ir])

        # A natural spline through them, if there are at least four (Fortran lines 38–48).
        if nums >= 4:
            zs.numrsz[it] = nums
            cspline(tr, top, nums, NATURAL, NATURAL, tdor)
            for ir in range(1, nums + 1):
                zs.zslaoll[ir, it] = top[ir]
                zs.zsrhol[ir, it] = tr[ir]
                zs.zsdorl[ir, it] = tdor[ir]
        else:
            zs.numrsz[it] = 0
