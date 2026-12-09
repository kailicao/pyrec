"""Python version of mu.f (YREC 7be4133): the ions' and electrons' mean-molecular-weight terms for the equation of
state.

Functions
---------
mu_ions : The ions' term amu, from the envelope's corrected for the change of X and Z (Fortran lines 33–44).
mu : amu, the electrons' term emu from the gas pressure, and rmu = CGAS (amu + emu) (the routine; its Numba kernel
    when accel.USE_NUMBA).

The utility's kernel is `_mu_ions_nb`; the routine's kernel is `_mu_nb`, which eqstat2's kernel calls directly.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured).

"""

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod

# DATA ATOMWT: 1/A for H, He4 and C12 (excess metals), and 2/4.004, unused in the Fortran too (index 0 unused;
# Fortran line 29).
ATOMWT = (0.0, 0.9921, 0.24975, 0.08322, 0.4995)
SAME_COMP = 1.0e-5  # |dX| + |dZ| below this: the envelope's abundances (Fortran line 35).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def mu_ions(x: float, z: float, xenv: float, zenv: float, amuenv: float) -> float:
    """The ions' term AMU (Fortran lines 33–44): the envelope's, corrected for the change of X and Z.

    Parameters
    ----------
    x, z : float
        The mass fractions of hydrogen and of the metals.
    xenv, zenv, amuenv : float
        comp_mod's envelope composition and its ions' term (module variables, passed in).

    Returns
    -------
    float
        amu.

    """
    dfx1 = x - xenv
    dfx12 = z - zenv
    if abs(dfx1) + abs(dfx12) < SAME_COMP:
        # The envelope's abundances.
        return amuenv
    dfx1 = dfx1 * ATOMWT[1]
    dfx12 = dfx12 * ATOMWT[3]
    dfx4 = (xenv + zenv - x - z) * ATOMWT[2]
    # Question (see the page): excess Z (metals) taken as carbon 12.
    return amuenv + dfx1 + dfx4 + dfx12


_mu_ions_nb = accel.njit(mu_ions, _nrt=False)


def mu(t: float, p: float, d: float, x: float, z: float, rmu: float, amu: float, emu: float,
       beta: float) -> tuple[float, float, float]:
    """The ions' term amu (AMUENV corrected for the change of X and Z, excess metals as carbon), the electrons' term
    emu from the gas pressure beta*p, and rmu = CGAS (amu + emu).

    Translates: mu.f#MU (7be4133)

    Parameters
    ----------
    t, p, d : float
        T (K), P (dyn/cm^2), rho (g/cc).
    x, z : float
        The mass fractions of hydrogen and of the metals.
    rmu, amu, emu : float
        Set only (passed in with any value).
    beta : float
        P_gas/P.

    Returns
    -------
    rmu, amu, emu : float
        CGAS (amu + emu), the ions' term, and the electrons' term.

    """
    cgas = constants_mod.cgas
    if accel.USE_NUMBA:
        return _mu_nb(t, p, d, x, z, beta, cgas, comp_mod.xenv, comp_mod.zenv, comp_mod.amuenv)

    # The ions' term (Fortran lines 33–44).
    amu = mu_ions(x, z, comp_mod.xenv, comp_mod.zenv, comp_mod.amuenv)

    # The electrons' term from the gas pressure (Fortran lines 45–47).
    ee = ((beta * p) / (d * t * cgas * amu)) - 1.0
    emu = ee * amu
    rmu = cgas * (amu + emu)
    return rmu, amu, emu


@accel.njit(_nrt=False)
def _mu_nb(t: float, p: float, d: float, x: float, z: float, beta: float, cgas: float, xenv: float, zenv: float,
           amuenv: float) -> tuple[float, float, float]:
    """The Numba kernel of mu: the same operations, with comp_mod's and constants_mod's variables passed in.

    Parameters
    ----------
    t, p, d, x, z, beta : float
        As for mu.
    cgas : float
        constants_mod.cgas.
    xenv, zenv, amuenv : float
        comp_mod's envelope composition and its ions' term.

    Returns
    -------
    rmu, amu, emu : float
        As for mu.

    """
    # The ions' term (Fortran lines 33–44).
    amu = _mu_ions_nb(x, z, xenv, zenv, amuenv)

    # The electrons' term from the gas pressure (Fortran lines 45–47).
    ee = ((beta * p) / (d * t * cgas * amu)) - 1.0
    emu = ee * amu
    rmu = cgas * (amu + emu)
    return rmu, amu, emu
