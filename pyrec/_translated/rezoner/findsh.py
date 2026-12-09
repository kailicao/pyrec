"""Python version of findsh.f (YREC 7be4133): the edges of the
convective core, the surface convection zone and the hydrogen shell.

Functions
---------
findsh : The edges (plain Python; called once a model).

"""

import numpy as np

from pyrec._translated.io import nmlpar_mod

# DATA: the shell ends where L grows by less than dlmin * L_surf, or X is
# within dxmin of its surface value. (Fixed values, kept in lower case: the shell's branch, which reads them, is
# not taken on the solar run, so its code stays as it was.)
dlmin = 1.0e-5
dxmin = 1.0e-5


def findsh(hcomp: np.ndarray, hl: np.ndarray, lc: np.ndarray, m: int, jcore: int, jenv: int, jxbeg: int, jxend: int,
           jxmid: int, lshell: bool) -> tuple[int, int, int, int, int, bool]:
    """Find the outermost point of the convective core, the innermost
    point of the surface convection zone and, once the central X is at
    most nmlpar_mod.atime[1], the start, middle and end of the hydrogen
    shell.

    Translates: findsh.f#FINDSH (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(NSPEC + 1, JSON + 1)`, dtype: ``float64``
        The abundances (row 1 is X; index 0 unused).
    hl : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The luminosities.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convective flags.
    m : int
        The number of points.
    jcore, jenv, jxbeg, jxend, jxmid : int
        Output only.
    lshell : bool
        Output only.

    Returns
    -------
    jcore, jenv, jxbeg, jxend, jxmid : int
        The convective core's outermost point, the surface convection zone's innermost point, and the hydrogen
        shell's start, middle, and end (1 without a shell).
    lshell : bool
        Whether the hydrogen shell was looked for.

    """

    # Fortran lines 74–78.
    jxbeg = 1
    jxmid = 1
    jxend = 1
    lshell = False

    # The hydrogen shell, if the central X is below the threshold (Fortran
    # lines 79–102).
    if hcomp[1, 1] <= nmlpar_mod.atime[1]:
        lshell = True
        xmid = 0.50 * hcomp[1, m]
        xlend = dlmin * hl[m]
        # Question (see the page): jxmid counts points rather than
        # recording an index.
        i = m  # if no end is found
        for ii in range(1, m + 1):  # label 10
            if hcomp[1, ii] <= nmlpar_mod.atime[1]:
                jxbeg = jxbeg + 1
                jxmid = jxmid + 1
            elif hcomp[1, ii] <= xmid:
                jxmid = jxmid + 1
            elif hl[ii] - hl[ii - 1] < xlend:
                i = ii
                break  # GOTO 20
            elif hcomp[1, m] - hcomp[1, ii] < dxmin:
                i = ii
                break  # GOTO 20
        jxend = i  # label 20

    # The core: the last point of the convective run from the centre
    # (Fortran lines 103–111).
    i = m + 1  # Fortran's index after a loop that runs out
    for ii in range(1, m + 1):  # label 30
        if not lc[ii]:
            i = ii
            break  # GOTO 40
    if i > 1:  # label 40
        jcore = i - 1
    else:
        jcore = 1

    # The envelope: the first point of the convective run from the surface
    # (Fortran lines 112–120).
    i = 0
    for ii in range(m, 0, -1):  # label 50
        if not lc[ii]:
            i = ii
            break  # GOTO 60
    if i < m:  # label 60
        jenv = i + 1
    else:
        jenv = m

    # Fully convective: JCORE is used in the nuclear time step, and
    # putting it at the surface does strange things (Fortran lines
    # 121–124).
    if jenv == 1:
        jcore = 1

    return jcore, jenv, jxbeg, jxend, jxmid, lshell
