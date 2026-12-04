"""Python version of radsub06.f (YREC 7be4133): radiation added to the OPAL 2006 gas equation of state.

Functions
---------
radsub06_prad : The radiation pressure 4/3 (sigma/c) T6^4 in Mb, T6^4 by squaring as gfortran does (line 76).
radsub06 : Rewrite eos06misc_mod.eos with radiation added (the routine; its Numba kernel when accel.USE_NUMBA).

The utility's kernel is `_radsub06_prad_nb`; the routine's kernel is `_radsub06_nb`, which esac06's kernel calls
directly.
The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured Nov 15, 2026).

"""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.eos import eos06misc_mod

# DATA: sigma/c = a/4 in Mb per unit T6^4, and the gas constant in Mb cc per mole and unit T6 (Fortran line 35).
SIGMACC = 1.8914785e-3
APROP = 83.14510


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def radsub06_prad(t6: float) -> float:
    """The radiation pressure in Mb (Fortran lines 56 and 76: RAT = SIGMACC; PR = 4/3 RAT T6**4).

    T6**4 is computed as gfortran computes an integer power, (x*x)*(x*x), not by pow() as Python's ** does (they
    can differ in the last bit).

    Parameters
    ----------
    t6 : float
        The temperature in 10^6 K.

    Returns
    -------
    float
        The radiation pressure, Mb.

    """
    t62 = t6 * t6
    return 4.0 / 3.0 * SIGMACC * (t62 * t62)


_radsub06_prad_nb = accel.njit(radsub06_prad, _nrt=False)


def radsub06(irad: int, t6: float, density: float, moles: float, tmass: float) -> None:
    """Rewrite EOS(IRI(1..7)) in eos06misc_mod with radiation added (when irad != 0).

    Pressure, energy, entropy, dE/drho, c_V, chi_rho, and chi_T are rewritten, and the radiation's differences are
    added to Gamma_1 and Gamma_2/(Gamma_2-1). With irad = 0 only the gas values are rewritten (c_V times Nk/M).

    Translates: radsub06.f#RADSUB06 (7be4133)

    Parameters
    ----------
    irad : int
        1 (any nonzero value) to add radiation; esac06 calls this routine only with irad = 1.
    t6 : float
        The temperature in 10^6 K.
    density : float
        The density, g/cc.
    moles : float
        The particles per nucleus (gmass06's amoles).
    tmass : float
        The mean mass per nucleus (gmass06's value).

    Notes
    -----
    Changes eos06misc_mod.eos in place, at the indices eos06misc_mod.iri(1..9). Returns nothing.

    """
    eos = eos06misc_mod.eos
    iri = eos06misc_mod.iri
    if accel.USE_NUMBA:
        _radsub06_nb(irad, t6, density, moles, tmass, eos, iri)
        return

    # Constants (Fortran lines 56–58).
    molenak = moles * APROP     # Mb-cc/unit T6

    # The equation of state without radiation (Fortran lines 60–72).
    pt = eos[iri[1]]
    et = eos[iri[2]]
    st = eos[iri[3]]
    dedrho = eos[iri[4]]
    chir = eos[iri[6]] * eos[iri[1]] / pt
    chitt = (eos[iri[1]] * eos[iri[7]]) / pt
    cvtt = (eos[iri[5]] * molenak / tmass)
    gam3pt_norad = pt * chitt / (cvtt * density * t6)
    gam1t_norad = chir + chitt * gam3pt_norad
    gam2pt_norad = gam1t_norad / gam3pt_norad

    # With radiation; esac06 calls this routine only with irad = 1 (Fortran lines 74–103).
    if irad != 0:
        pr = radsub06_prad(t6)          # Mb
        er = 3.0 * pr / density         # Mb-cc/gm
        sr = 4.0 / 3.0 * er / t6        # Mb-cc/(gm-unit T6)
        pt = eos[iri[1]] + pr
        et = eos[iri[2]] + er
        st = eos[iri[3]] + sr
        dedrho = eos[iri[4]] - er / density
        chir = eos[iri[6]] * eos[iri[1]] / pt
        chitt = (eos[iri[1]] * eos[iri[7]] + 4.0 * pr) / pt
        cvtt = (eos[iri[5]] * molenak / tmass + 4.0 * er / t6)
        gam3pt = pt * chitt / (cvtt * density * t6)
        gam1t = chir + chitt * gam3pt   # eq 16.16 Landau & Lifshitz
        gam2pt = gam1t / gam3pt
        # Add the differences with and without radiation.
        eos[iri[8]] = eos[iri[8]] + gam1t - gam1t_norad
        eos[iri[9]] = eos[iri[9]] + gam2pt - gam2pt_norad
        # Gamma_3 (IRI(10)) is not corrected: it is never computed.

    # Store (Fortran lines 109–115).
    eos[iri[1]] = pt
    eos[iri[2]] = et
    eos[iri[3]] = st
    eos[iri[4]] = dedrho
    eos[iri[5]] = cvtt
    eos[iri[6]] = chir
    eos[iri[7]] = chitt


@accel.njit(_nrt=False)
def _radsub06_nb(irad: int, t6: float, density: float, moles: float, tmass: float, eos: np.ndarray,
                 iri: np.ndarray) -> None:
    """The Numba kernel of radsub06: the same operations on eos06misc_mod's eos and iri, passed in.

    Parameters
    ----------
    irad, t6, density, moles, tmass : int or float
        As for radsub06.
    eos : np.ndarray, shape: `(11,)`, dtype: ``float64``
        eos06misc_mod.eos, changed in place.
    iri : np.ndarray, shape: `(11,)`, dtype: ``int64``
        eos06misc_mod.iri, the storage index of each quantity.

    """
    # Constants (Fortran lines 56–58).
    molenak = moles * APROP

    # The equation of state without radiation (Fortran lines 60–72).
    pt = eos[iri[1]]
    et = eos[iri[2]]
    st = eos[iri[3]]
    dedrho = eos[iri[4]]
    chir = eos[iri[6]] * eos[iri[1]] / pt
    chitt = (eos[iri[1]] * eos[iri[7]]) / pt
    cvtt = (eos[iri[5]] * molenak / tmass)
    gam3pt_norad = pt * chitt / (cvtt * density * t6)
    gam1t_norad = chir + chitt * gam3pt_norad
    gam2pt_norad = gam1t_norad / gam3pt_norad

    # With radiation (Fortran lines 74–103).
    if irad != 0:
        pr = _radsub06_prad_nb(t6)
        er = 3.0 * pr / density
        sr = 4.0 / 3.0 * er / t6
        pt = eos[iri[1]] + pr
        et = eos[iri[2]] + er
        st = eos[iri[3]] + sr
        dedrho = eos[iri[4]] - er / density
        chir = eos[iri[6]] * eos[iri[1]] / pt
        chitt = (eos[iri[1]] * eos[iri[7]] + 4.0 * pr) / pt
        cvtt = (eos[iri[5]] * molenak / tmass + 4.0 * er / t6)
        gam3pt = pt * chitt / (cvtt * density * t6)
        gam1t = chir + chitt * gam3pt
        gam2pt = gam1t / gam3pt
        eos[iri[8]] = eos[iri[8]] + gam1t - gam1t_norad
        eos[iri[9]] = eos[iri[9]] + gam2pt - gam2pt_norad

    # Store (Fortran lines 109–115).
    eos[iri[1]] = pt
    eos[iri[2]] = et
    eos[iri[3]] = st
    eos[iri[4]] = dedrho
    eos[iri[5]] = cvtt
    eos[iri[6]] = chir
    eos[iri[7]] = chitt
