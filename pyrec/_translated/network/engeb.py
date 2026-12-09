"""Python version of engeb.f (YREC 7be4133 with its pull requests' fixes): nuclear energy generation at
one point, its derivatives, the reaction rates, the solar neutrino fluxes
and the neutrino losses.

Functions
---------
engeb_comp_sums : The composition sums 1/mu_I, 1/mu_e, and the screening sums (loop 10).
engeb_fprf : Salpeter's degeneracy factor F'/F.
engeb_screen : The screening factors of the 13 reactions and their derivatives (loop 30).
engeb_r1 : The S-factor polynomial of reactions 1-7 (loop 40) and of Be7+p.
_screen_weak_or_int : Weak or intermediate screening of Be7+p and He3+p (the plain code's).
engeb : Energy generation at one point (the routine; its Numba kernel when accel.USE_NUMBA).
state_in, state_out : The SAVE'd scalars to and from the kernel's array.
kernel_args : The arrays and module variables the kernel takes, in its order.
EngebData, data_in, _engeb_point : The kernel's arguments as one named tuple, and the translated routine's own
    binding of the chains' `network_point` (pyrec/support/hook.py).

The utilities' kernels are `_<name>_nb`, compiled from the same source; the routine's kernel is `_engeb_nb`, which
coefft's kernel calls directly.

Constants
---------
V1, V2, V3 : The old neutrino-loss fits (pair, photo, plasma).
ANUC, ZNUC, NELEM : The 13 isotopes' bare nuclear masses (amu) and charges.
Q1-Q8, NRXNS : The rate coefficients of reactions 1-7 and Be7+p.
ZPRD, Z53, Z43, Z23, Z86 : The screening's charge products and coefficients.
C21 : (s per 1e9 yr) * (amu in g).
ZNUC158 : ZNUC**1.58 as gfortran computes it in loop 10.
SP_1EM2, SP_1EM30, SP_1EM12, SP_1EM5, SP_0P2 : The comparisons' single-precision constants.

The reaction rates' fit coefficients stay inline, in the Fortran's formulas: named one by one (about 150), they
would hide the mapping to the Fortran's lines rather than show it.

Variables
---------
xfrac, rate, dratro, dratt, utot, dscr, dsct, dg, eg : The SAVE'd arrays (kept below TCUT(1)).
f1-f4, rho, t9, ..., convert : The SAVE'd scalars (SSV_NAMES).

"""

import collections
import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import cross_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.network import fluxes_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.network.neutrino import _neutrino_nb, neutrino

# ---- DATA (all arrays with index 0 unused) ----

# Old neutrino-loss fits (pair, photo, plasma): DATA V1,V2,V3/21 values/.
V1 = np.array([0.0, 6.002e19, 2.084e20, 1.872e21, 9.383e-1, -4.141e-1,
               5.829e-2, 5.5924])
V2 = np.array([0.0, 4.886e10, 7.580e10, 6.023e10, 6.290e-3, 7.483e-3,
               3.061e-4, 1.5654])
V3 = np.array([0.0, 2.320e-7, 8.449e-8, 1.787e-8, 2.581e-2, 1.734e-2,
               6.990e-4, 0.56457])
# Bare nuclear masses (amu) and charges of the 13 isotopes:
# n, p, 2H, 3H, 3He, 4He, 12C, 13C, 14N, 16O, 18O, 20Ne, 24Mg.
ANUC = np.array([0.0, 1.008665, 1.007276, 2.013553, 3.015501, 3.014933,
                 4.001506, 11.996709, 13.000064, 13.999233, 15.990526,
                 17.994772, 19.986954, 23.978458])
ZNUC = np.array([0.0, 0., 1., 1., 1., 2., 2., 6., 6., 7., 8., 8., 10., 12.])
NELEM = 13
# Rate coefficients of reactions 1-7 (eq. 3.14 form); Q1-Q5 element 8 is
# Be7 + p.
Q1 = np.array([0.0, 0.12317, .03392, .0325, .0304, .03035, .0273, .02494,
               .040572])
Q2 = np.array([0.0, 1.08749, -.273, -.2085, .7630, -0.4044, -1.60, -1.224,
               -0.2095])
Q3 = np.array([0.0, .93833, -.0648, -.0474, .1626, -.08598, -.3064, -.2139,
               -0.0595])
Q4 = np.array([0.0, 0., 0., 0., 4.79, 7.456, 0.0, .69703, 0.16762])
Q5 = np.array([0.0, 0., 0., 0., 2.595, 4.032, 0.0, 0.3097, 0.12114])
Q6 = np.array([0.0, -3.3804, -12.2757, -12.826, -13.6899, -13.7173,
               -15.2281, -16.6925])
Q7 = np.array([0.0, 20.8964, 76.6003, 67.8036, 69.130, 70.3809, 69.8517,
               70.8012])
Q8 = np.zeros(8)
NRXNS = 13
# Screening: charge products and the strong/intermediate coefficients.
ZPRD = np.array([0.0, 1., 4., 4., 6., 6., 7., 8., 12., 16., 12., 14., 12.,
                 36.])
Z53 = np.array([0.0, 1.175, 3.73, 3.73, 4.804, 4.804, 5.385, 5.941, 9.014,
                11.24, 9.014, 10.15, 9.104, 23.28])
Z43 = np.array([0.0, 0.52, 1.31, 1.31, 1.488, 1.488, 1.61, 1.721, 2.577,
                3.025, 2.577, 2.81, 2.577, 5.668])
Z23 = np.array([0.0, -0.413, -0.655, -0.655, -0.643, -0.643, -0.659,
                -0.673, -0.889, -0.946, -0.889, -0.92, -0.889, -1.36])
Z86 = np.array([0.0, 1.630, 5.917, 5.917, 8.302, 8.302, 9.520, 10.716,
                16.192, 20.978, 16.192, 18.606, 16.192, 45.6635])
# (s per 1e9 yr) * (amu in g), per the comment.
C21 = 5.240358e-8
# ZNUC(I)**1.58D0 of loop 10 (Fortran line 515 in engeb.f, 328 in rates.f): gfortran -O3 vectorizes the loop and
# unrolls it fully; I = 1 is folded at compile time (ZNUC(1) = 0 and XFRAC(1) = 0, so its term is 0, no pow called),
# and I = 2-13 go through libmvec's pow two at a time, (2, 3) ... (12, 13), with no scalar pow call (as the compiler's
# output shows). ZNUC is constant, so the 13 powers are computed once: 0 for I = 1, libmvec's pow for
# the rest (the same bits as the scalar pow for these values on the machine checked).
ZNUC158 = np.array([0.0, 0.0] + [libmvec.pow(ZNUC[i], 1.58) for i in range(2, NELEM + 1)])
# The single-precision constants of the comparisons (1.E-2, 1.E-30, 1.E-12, 1.E-5, 0.2), as the Fortran has them.
SP_1EM2 = float(np.float32(1.0e-2))
SP_1EM30 = float(np.float32(1.0e-30))
SP_1EM12 = float(np.float32(1.0e-12))
SP_1EM5 = float(np.float32(1.0e-5))
SP_0P2 = float(np.float32(0.2))

# ---- SAVE: locals kept between calls ----
# Below TCUT(1) the routine jumps to label 200, and these keep the previous
# call's values there. Suspected bug (see the page): the stale values.
xfrac = np.zeros(NELEM + 1)
rate = np.zeros(NRXNS + 1)
dratro = np.zeros(NRXNS + 1)
dratt = np.zeros(NRXNS + 1)
utot = np.zeros(NRXNS + 1)
dscr = np.zeros(NRXNS + 1)
dsct = np.zeros(NRXNS + 1)
dg = np.zeros(NRXNS + 1)
eg = np.zeros(51)
f1 = f2 = f3 = f4 = 0.0
rho = t9 = t9m1 = t9m12 = t9m13 = t9m23 = t9p13 = 0.0
tm1 = xxl8 = z58 = z28 = 0.0
be7proton = be7electron = 0.0
convert = 0.0  # set above TCUT(1); read at label 200 on every path


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def engeb_comp_sums(xfrac: np.ndarray) -> tuple[float, float, float, float]:
    """The composition sums of loop 10 (Fortran lines 507–517).

    ZNUC(I)**1.58D0 is the precomputed ZNUC158 (above); ZNUC(I)**2 is the product gfortran computes (line 516).

    Parameters
    ----------
    xfrac : np.ndarray, shape: `(NELEM + 1,)`, dtype: ``float64``
        The mass fractions of the 13 isotopes (index 0 unused).

    Returns
    -------
    amu, emu, xtr, zet : float
        Sum of X/A (1/mu_I), of Z X/A (1/mu_e), of Z^1.58 X/A, and of Z^2 X/A.

    """
    amu = 0.0
    emu = 0.0
    xtr = 0.0
    zet = 0.0
    for i in range(1, NELEM + 1):  # loop 10
        trm = xfrac[i] / ANUC[i]
        amu = amu + trm
        emu = emu + trm * ZNUC[i]
        xtr = xtr + trm * ZNUC158[i]
        zet = zet + trm * (ZNUC[i] * ZNUC[i])
    return amu, emu, xtr, zet


def engeb_fprf(efmkt: float) -> float:
    """Salpeter's degeneracy factor F'/F from E_F/kT, a fit to his figure 1 (Fortran lines 620–630).

    DEGD**2 to DEGD**6 as gfortran's powi expands them (x3 = x2*x, x4 = x2*x2, x5 = x3*x2, x6 = x3*x3); the
    comparison with 1.E-2 is single precision, as in the Fortran.

    Parameters
    ----------
    efmkt : float
        The Fermi energy over kT.

    Returns
    -------
    float
        F'/F: 1 below 0.01, 0 from log10(E_F/kT) = 1.5, the polynomial in between.

    """
    if efmkt <= SP_1EM2:
        return 1.0
    degd = math.log10(efmkt)
    if degd >= 1.5:
        return 0.0
    degd2 = degd * degd
    degd3 = degd2 * degd
    degd4 = degd2 * degd2
    degd5 = degd3 * degd2
    degd6 = degd3 * degd3
    return (0.75793 - 0.54621 * degd - 0.30964 * degd2
            + 0.12535 * degd3 + 0.1203 * degd4
            - 0.012857 * degd5 - 0.014768 * degd6)


def engeb_screen(tm1: float, xxl6: float, xxl8: float, xtr: float, amu: float, zbar: float, z58: float, z28: float,
                 z33: float, weakscreening: float, utot: np.ndarray, dscr: np.ndarray, dsct: np.ndarray) -> None:
    """The screening factor of each reaction and its derivatives: weak, intermediate, or strong (loop 30, Fortran
    lines 668–710).

    Parameters
    ----------
    tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33 : float
        The plasma quantities of Fortran lines 658–666 (TM1 = XXL*ZCURL, ...).
    weakscreening : float
        nmlpar_mod.weakscreening (a namelist setting, passed in).
    utot, dscr, dsct : np.ndarray, shape: `(NRXNS + 1,)`, dtype: ``float64``
        Filled in place, [1..13]: the exponent of the screening factor and its logarithmic derivatives in rho and
        in T.

    """
    for i in range(1, NRXNS + 1):  # loop 30
        uwk = tm1 * ZPRD[i]
        if uwk <= weakscreening:
            utot[i] = uwk
            dscr[i] = 0.5 * uwk
            dsct[i] = -1.5 * uwk
        else:
            uint = 0.38 * xxl8 * xtr * Z86[i] / (amu * z58 * z28)
            if uwk <= 2.0:
                utot[i] = uint
                dscr[i] = 0.43 * uint
                dsct[i] = -1.29 * uint
            else:
                ustr = 0.624 * z33 * xxl6 * (
                    Z53[i] + 0.316 * z33 * Z43[i]
                    + 0.737 * Z23[i] / (zbar * xxl6))
                if ustr < uint or uwk >= 5.0:
                    utot[i] = ustr
                    dscr[i] = (0.208 * z33 * (Z53[i] + 0.316 * z33
                                              * Z43[i]) * xxl6)
                    dsct[i] = -3.0 * dscr[i]
                else:
                    utot[i] = uint
                    dscr[i] = 0.43 * uint
                    dsct[i] = -1.29 * uint


def engeb_r1(i: int, t9m23: float, t9m13: float, t9p13: float, t9p23: float, t9: float, qs0e: np.ndarray,
             qqs0ee: np.ndarray) -> float:
    """The S-factor polynomial of reaction i (Fortran lines 749–750, and QRBE7 at 805–806 for i = 8).

    Parameters
    ----------
    i : int
        The reaction, 1-8.
    t9m23, t9m13, t9p13, t9p23, t9 : float
        Powers of T9.
    qs0e, qqs0ee : np.ndarray, shape: `(9,)` at least, dtype: ``float64``
        cross_mod's S-factor derivative scalings (module variables, passed in).

    Returns
    -------
    float
        R1 = T9^-2/3 + Q1 T9^-1/3 + QS0E (Q2 + Q3 T9^1/3) + QQS0EE (Q4 T9^2/3 + Q5 T9).

    """
    return (t9m23 + Q1[i] * t9m13
            + qs0e[i] * (Q2[i] + Q3[i] * t9p13)
            + qqs0ee[i] * (Q4[i] * t9p23 + Q5[i] * t9))


# inline='always': compiled into the calling kernel (a hot chain's small function).
_engeb_comp_sums_nb = accel.njit(inline='always')(engeb_comp_sums)
_engeb_fprf_nb = accel.njit(inline='always')(engeb_fprf)
_engeb_screen_nb = accel.njit(inline='always')(engeb_screen)
_engeb_r1_nb = accel.njit(inline='always')(engeb_r1)



def _screen_weak_or_int(uwk: float, z86: float, amu: float, xtr: float) -> float:
    """Weak screening, or Graboske et al.'s intermediate form (as used for
    Be7 + p and He3 + p): UWK if at most WEAKSCREENING, else UINT.

    Reads the SAVE'd xxl8, z58, z28 and nmlpar_mod.weakscreening (plain code only; the kernel has these lines
    inline).

    Parameters
    ----------
    uwk : float
        The weak-screening exponent, TM1 times the charge product.
    z86 : float
        The intermediate form's coefficient.
    amu, xtr : float
        The composition sums.

    Returns
    -------
    float
        The screening exponent.

    """
    if uwk <= nmlpar_mod.weakscreening:
        return uwk
    return 0.38 * xxl8 * xtr * z86 / (amu * z58 * z28)


def engeb(epp1: float, epp2: float, epp3: float, ecn: float, e3al: float, pep: float, pet: float, sum1: float,
          dl: float, tl: float, x: float, y: float, xhe3: float, xc12: float, xc13: float, xn14: float, xo16: float,
          xo18: float, xh2: float, iu: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray,
          hr5: np.ndarray, hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr9: np.ndarray, hr10: np.ndarray,
          hr11: np.ndarray, hr12: np.ndarray, hr13: np.ndarray, hf1: np.ndarray, hf2: np.ndarray,
          be7massfraction: float, ealpca: float, enu: float) -> tuple[float, float, float, float, float, float, float,
          float, float, float, float]:
    """Nuclear energy generation at one point: screening, the pp/CNO rates
    with S-factor scaling, the Be7 and N15 branchings, alpha captures,
    deuterium burning, energies net of neutrinos, the derivatives PEP and
    PET, the per-reaction rates HR1-HR13, the solar neutrino fluxes and
    the neutrino losses.

    Translates: engeb.f#ENGEB (7be4133 with its pull requests' fixes)

    Also sets fluxes_mod.flux.

    Parameters
    ----------
    epp1, epp2, epp3, ecn, e3al, pep, pet : float
        Set only (passed in with any value).
    sum1 : float
        The total; kept from the last call below TCUT(1).
    dl, tl : float
        log rho and log T.
    x, y, xhe3, xc12, xc13, xn14, xo16, xo18, xh2 : float
        The mass fractions.
    iu : int
        The point's index.
    hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2 : np.ndarray
        Shape `(JSON + 1,)`, dtype ``float64``: set at index iu, the rates per Gyr per amu and the branchings.
    be7massfraction : float
        Kept unless LSNU and X > 1e-6.
    ealpca, enu : float
        Set only.

    Returns
    -------
    epp1, epp2, epp3, ecn, e3al : float
        The energy of the pp chain's three branches, CNO, and triple alpha (erg/g/s).
    pep, pet : float
        d eps/d ln rho and d eps/d ln T.
    sum1 : float
        The total (erg/g/s).
    be7massfraction : float
        The Be7 mass fraction.
    ealpca : float
        The energy from alpha captures.
    enu : float
        The neutrino losses (negative).

    """

    global f1, f2, f3, f4, rho, t9, t9m1, t9m12, t9m13, t9m23, t9p13
    global tm1, xxl8, z58, z28, be7proton, be7electron, convert
    if accel.USE_NUMBA:
        ssv = state_in()
        r = _engeb_nb(sum1, dl, tl, x, y, xhe3, xc12, xc13, xn14, xo16, xo18, xh2, iu, hr1, hr2, hr3, hr4, hr5, hr6,
                      hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2, be7massfraction, *kernel_args())
        if r[11] == 0:
            state_out(ssv)
            return r[:11]
        # status 1: never (the kernel computes the neutrino losses); the plain code if it were
    c = constants_mod
    nml = nmlpar_mod
    cr = cross_mod

    # Fortran lines 465–466.
    enu = 0.0
    ealpca = 0.0

    # Mass fractions of the 13 isotopes (n, 3H, Ne, Mg taken as zero)
    # (Fortran lines 472–486).
    xfrac[1] = 0.0
    xfrac[2] = x
    xfrac[3] = xh2
    xfrac[4] = 0.0
    xfrac[5] = xhe3
    xfrac[6] = y
    xfrac[7] = xc12
    xfrac[8] = xc13
    xfrac[9] = xn14
    xfrac[10] = xo16
    xfrac[11] = xo18
    xfrac[12] = 0.0
    xfrac[13] = 0.0

    # 1/mu_I, 1/mu_e, the sum for intermediate screening, and zeta
    # (Fortran lines 507–517).
    amu, emu, xtr, zet = engeb_comp_sums(xfrac)

    # Fortran lines 528–533.
    rwe = math.exp(c.cln * dl) * emu
    dd = dl

    # Fortran lines 537–550.
    low_t = tl <= nml.tcut[1]
    if low_t:
        # Below TCUT(1): no burning; jump to label 200.
        # Suspected bug (see the page): SUM1, F1, F3 and the Be7 terms are
        # stale.
        dgdeut = 0.0
        qrtdeut = 0.0
        en = -20.0  # noqa: F841  (unused in the Fortran too)
        pep = 0.0
        pet = 0.0
        for i in range(1, NRXNS + 1):  # loop 20
            eg[i] = 0.0
            rate[i] = 0.0
            dg[i] = 0.0
    else:
        # Fortran lines 555–564.
        rho = math.exp(c.cln * dd)
        t9 = math.exp(c.cln * (tl - 9.0))
        t9p13 = t9**c.cc13
        t9p23 = t9p13 * t9p13
        t9m13 = 1.0 / t9p13
        t9m23 = t9m13 * t9m13
        t9m1 = 1.0 / t9
        t9m2 = t9m1 * t9m1
        t9m12 = 1.0 / math.sqrt(t9)
        t9m32 = t9m1 * t9m12

        # Deuterium burning, as in DEUTRATE (MHP 5/02) (Fortran lines
        # 571–603).
        if xh2 <= 1.0e-11:
            rdeut = 0.0
            qrtdeut = 0.0
        else:
            qdeut = 5.494
            zz = -3.72 * t9m13
            tfacdeut = 1.0 + 0.112 * t9p13 + 3.38 * t9p23 + 2.65 * t9
            # CAVOG/ANUC(3): Avogadro's number over the deuteron's mass in amu.
            rdeut = (rho * 2.240e3 * t9m23 * math.exp(zz) * tfacdeut
                     * c.cavog / ANUC[3])
            tfacdeut2 = 0.112 * t9p13 + 6.76 * t9p23 + 7.95 * t9
            qrtdeut = c.cc13 * ((tfacdeut2 / tfacdeut) - 2.0 - zz)
            # Cap in the surface convection zone by the overturn time.
            if iu >= deuter_mod.jcz and ovrtrn_mod.taucz > 1.0:
                rdeutmax = c.cavog / ANUC[3] / ovrtrn_mod.taucz
                rdeut2 = rdeut * x
                if rdeut2 > rdeutmax:
                    if x > 1.0e-6:
                        rdeut = rdeutmax / x

        # Degeneracy factor f'/f, a fit to Salpeter's figure 1 (Fortran
        # lines 618–630).
        pfmc2 = 1.017677e-4 * rwe**c.cc23
        efmkt = 5.92986 * t9m1 * (math.sqrt(1.0 + pfmc2) - 1.0)
        fprf = engeb_fprf(efmkt)

        # Screening: weak, intermediate or strong, for each reaction
        # (Fortran lines 658–710).
        xxl = 5.9426e-6 * t9m32 * math.sqrt(rho * amu)
        xxl6 = xxl**c.cc23
        xxl8 = xxl**0.86
        zcurl = math.sqrt((zet + fprf * emu) / amu)
        zbar = emu / amu
        z58 = zcurl**0.58
        z28 = zbar**0.28
        z33 = zbar**c.cc13
        tm1 = xxl * zcurl
        engeb_screen(tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, nml.weakscreening, utot, dscr, dsct)

        # pp chain and CNO, reactions 1-7 (none without hydrogen) (Fortran
        # lines 716–767).
        if x == 0.0:
            nz = 1
            f1 = 0.0
            f2 = 0.0
            f3 = 0.0
            f4 = 0.0
        else:
            nz = 8
            for i in range(1, 8):  # loop 40
                r1 = engeb_r1(i, t9m23, t9m13, t9p13, t9p23, t9, cr.qs0e, cr.qqs0ee)
                q8t9 = Q8[i] * t9
                rate[i] = rho * r1 * math.exp(Q6[i] * t9m13 + Q7[i]
                                              + q8t9 * q8t9 + utot[i])
                rate[i] = rate[i] * nml.sstandard[i]
                if rate[i] < SP_1EM30:
                    rate[i] = 0.0
                    dratt[i] = 0.0
                else:
                    dratro[i] = 1.0 + dscr[i]
                    # The bracket's derivative carries the same QS0E, QQS0EE
                    # factors as R1.
                    dratt[i] = (dsct[i] - (Q6[i] * t9m13
                                           + (2.0 * t9m23 + Q1[i] * t9m13
                                              - cr.qs0e[i] * Q3[i] * t9p13
                                              - cr.qqs0ee[i]
                                              * (2.0 * Q4[i] * t9p23
                                                 + 3.0 * Q5[i] * t9)) / r1)
                                / 3.0
                                + 2.0 * (q8t9 * q8t9))

            # Be7: electron capture against proton capture (Fortran lines
            # 795–831).
            be7electron = (1.752e-10 * t9m12
                           * (1.0 + 0.004 * (1000.0 * t9 - 16.0)))
            be7electron = be7electron * emu * nml.sstandard[15]
            temp3 = -10.2625 * t9m13
            be7proton = 3.128813e+5 * x * nml.sstandard[16] * math.exp(temp3)
            qrbe7 = engeb_r1(8, t9m23, t9m13, t9p13, t9p23, t9, cr.qs0e, cr.qqs0ee)
            be7proton = be7proton * qrbe7
            # Screening of Be7 + p (ZPRD = 4).
            utotbe7p = _screen_weak_or_int(tm1 * 4.0, 5.7790, amu, xtr)
            be7proton = be7proton * math.exp(utotbe7p)
            camube7 = rho * 8.584981e+22
            be7proton = camube7 * be7proton
            be7electron = camube7 * be7electron
            f1 = be7electron / (be7electron + be7proton)
            f2 = be7proton / (be7electron + be7proton)

            # N15 + p: (p,alpha) to C12 against (p,gamma) to O16 (Fortran
            # lines 856–869).
            o16gamma = (t9m23 + 0.0273016 * t9m13 + 0.14374
                        + 0.027490 * t9p13 + 6.14685 * t9p23 + 2.98940 * t9)
            o16gamma = o16gamma * 64 * cr.fo16
            c12alpha = (t9m23 + 0.0273016 * t9m13 + 2.01186
                        + 0.384763 * t9p13 + 17.0579 * t9p23 + 8.29580 * t9)
            c12alpha = c12alpha * 67500 * cr.fc12
            f3 = c12alpha / (c12alpha + o16gamma)
            f4 = 1.0 - f3

        # Fortran lines 871–875.
        for i in range(nz, NRXNS + 1):  # label 50, loop 60
            rate[i] = 0.0
            dratro[i] = 0.0
            dratt[i] = 0.0

        # Alpha captures, above TCUT(4) (Fortran line 884).
        # Suspected bug (see the page): the derivatives DRATT(8, 10, 11).
        if tl >= nml.tcut[4]:
            # C13(alpha,n)O16 (Fortran lines 886–906).
            r1 = t9m23 + 0.0129 * t9m13 + 2.04 + 0.184 * t9p13
            tq = t9 / 1.284
            a1 = 6.77e15 * math.exp(-32.329 * t9m13 - tq * tq)
            a2 = 3.82e5 * math.exp(-9.373 * t9m1)
            a3 = 1.41e6 * math.exp(-11.873 * t9m1)
            a4 = 2.00e9 * math.exp(-20.409 * t9m1)
            a5 = 2.92e9 * math.exp(-29.283 * t9m1)
            rate[8] = (1.157126e22 * rho * math.exp(utot[8])
                       * (a1 * r1 + t9m32 * (a2 + a3 + a4 + a5)))
            dratro[8] = 1.0 + dscr[8]
            dr1 = c.cc13 * (-2.0 * t9m23 - 0.0129 * t9m13 + 0.184 * t9p13)
            da1 = a1 * (c.cc13 * 32.329 * t9m13 - 2.0 * (tq * tq))
            # Each bracket's derivative divided by the bracket, not by the rate, with the factors T9M32 (reaction 8)
            # and T9M23 (reaction 10) that the rates' terms carry (YREC's fix of engeb.f bug 3).
            dratt[8] = dsct[8] + (
                dr1 * a1 + r1 * da1 + t9m32 * (
                    a2 * (9.373 * t9m1 - 1.5) + a3 * (11.873 * t9m1 - 1.5)
                    + a4 * (20.409 * t9m1 - 1.5) + a5 * (29.283 * t9m1 - 1.5))
            ) / (a1 * r1 + t9m32 * (a2 + a3 + a4 + a5))

            # C12(alpha,gamma)O16 (Fortran lines 908–925).
            r1 = 1.0 / (1.0 + 0.0489 * t9m23)
            r2 = 1.0 / (1.0 + 0.2654 * t9m23)
            a1 = t9m2 * math.exp(-32.120 * t9m13)
            tq = t9 / 3.496
            a2 = 1.04e8 * (r1 * r1) * math.exp(-(tq * tq))
            a3 = 1.76e8 * (r2 * r2)
            a4 = 1.25e3 * t9m32 * math.exp(-27.499 * t9m1)
            t92 = t9 * t9
            a5 = 1.43e-2 * ((t92 * t9) * t92) * math.exp(-15.541 * t9m1)
            rate[10] = (1.25388e22 * rho * math.exp(utot[10])
                        * (a1 * (a2 + a3) + a4 + a5))
            dratro[10] = 1.0 + dscr[10]
            dratt[10] = dsct[10] + (
                a1 * ((c.cc13 * 32.120 * t9m13 - 2.0) * (a2 + a3)
                      + a2 * (r1 * c.cc13 * 0.1956 * t9m23 - 2.0 * (tq * tq))
                      + a3 * (c.cc13 * 1.0616 * r2 * t9m23))
                + a4 * (27.499 * t9m1 - 1.5) + a5 * (5.0 + 15.541 * t9m1)) / (a1 * (a2 + a3) + a4 + a5)

            # N14(alpha,gamma)F18, F18 -> O18 + e+ + nu (Fortran lines
            # 927–943).
            r1 = (t9m23 + 0.012 * t9m13 + 1.45 + 0.177 * t9p13
                  + 1.97 * t9p23 + 0.406 * t9)
            tq = t9 / 0.881
            a1 = 7.78e9 * math.exp(-36.031 * t9m13 - tq * tq)
            a2 = t9m32 * 2.36e-10 * math.exp(-2.798 * t9m1)
            a3 = t9m32 * 2.03 * math.exp(-5.054 * t9m1)
            a4 = t9m23 * 1.15e4 * math.exp(-12.310 * t9m1)
            rate[11] = (1.07452e22 * rho * math.exp(utot[11])
                        * (a1 * r1 + a2 + a3 + a4))
            dratro[11] = 1.0 + dscr[11]
            dr1 = (c.cc13 * (-2.0 * t9m23 - 0.012 * t9m13 + 0.177 * t9p13
                             + 3.94 * t9p23) + 0.406 * t9)
            da1 = a1 * (c.cc13 * 36.031 * t9m13 - 2.0 * (tq * tq))
            dratt[11] = dsct[11] + (
                dr1 * a1 + r1 * da1 + a2 * (2.798 * t9m1 - 1.5)
                + a3 * (5.054 * t9m1 - 1.5) + a4 * (12.310 * t9m1 - c.cc23)) / (a1 * r1 + a2 + a3 + a4)

            # Triple alpha (Fortran lines 945–948).
            rate[12] = (1.565315e21 * (rho * rho) * t9m1 * t9m2 * 2.79e-8
                        * math.exp(-4.4027 * t9m1 + utot[12]))
            dratro[12] = 2.0 + dscr[12]
            dratt[12] = -3.0 + dsct[12] + 4.4027 * t9m1

        # Label 100: rates times abundances (Fortran lines 954–971).
        eg[1] = rate[1] * x * x
        if xh2 > 1.0e-11:
            egdeut = rdeut * x * xh2
        else:
            egdeut = 0.0
        eg[2] = rate[2] * xhe3 * xhe3
        eg[3] = rate[3] * xhe3 * y
        eg[4] = rate[4] * x * xc12
        eg[5] = rate[5] * x * xc13
        eg[6] = rate[6] * x * xn14
        eg[7] = rate[7] * x * xo16
        eg[8] = rate[8] * y * xc13
        eg[10] = rate[10] * y * xc12
        eg[11] = rate[11] * y * xn14
        eg[12] = rate[12] * ((y * y) * y)

        # Energies, MeV net of neutrinos, converted to erg (Fortran lines
        # 987–1019).
        convert = 1.602177e-6
        dg[1] = eg[1] * 6.664 * convert
        if xh2 > 1.0e-11:
            dgdeut = egdeut * qdeut * convert
        else:
            dgdeut = 0.0
        dg[2] = eg[2] * 12.860 * convert
        dg[3] = eg[3] * (1.586 + f1 * 17.394 + f2 * 11.499) * convert
        dg[4] = eg[4] * 3.457372 * convert
        dg[5] = eg[5] * 7.550628 * convert
        dg[6] = eg[6] * (9.054 + f3 * 4.966 + f4 * 12.128) * convert
        dg[7] = eg[7] * 3.553 * convert
        dg[8] = eg[8] * 2.216 * convert
        dg[10] = eg[10] * 7.162 * convert
        # N14(a,g)F18(e+ nu)O18: Q = 6.071 MeV less <E_nu> = 0.425 MeV.
        dg[11] = eg[11] * 5.646 * convert
        dg[12] = eg[12] * 7.275 * convert

        # Reactions 9 and 13 are zeroed (Fortran lines 1028–1033).
        dratro[9] = 0.0
        dratt[9] = 0.0
        dg[9] = 0.0
        dratro[13] = 0.0
        dratt[13] = 0.0
        dg[13] = 0.0

        # Total, and its absolute derivatives d eps/d ln rho, d eps/d ln T
        # (Fortran lines 1035–1058).
        sum1 = 0.0
        sum2 = 0.0
        sum3 = 0.0
        for i in range(1, NRXNS + 1):  # loop 110
            sum1 = sum1 + dg[i]
            sum2 = sum2 + dg[i] * dratro[i]
            sum3 = sum3 + dg[i] * dratt[i]
        sum1 = sum1 + dgdeut
        sum2 = sum2 + dgdeut
        sum3 = sum3 + dgdeut * qrtdeut

        # Question (see the page): the comment says relative derivatives;
        # the hard-coded thresholds (Fortran lines 1059–1087).
        if sum1 <= SP_1EM12:
            en = -20.0  # noqa: F841  (unused in the Fortran too)
            pep = 0.0
            pet = 0.0
            for i in range(1, NRXNS + 1):  # loop 120
                eg[i] = 0.0
        else:
            pep = sum2
            pet = sum3
        for i in range(1, NRXNS + 1):  # loop 130
            if rate[i] <= SP_1EM5:
                rate[i] = 0.0

    # Label 200: rates per Gyr per amu, for the abundance routines
    # (Fortran lines 1097–1111).
    hr1[iu] = rate[1] * C21
    hr2[iu] = rate[2] * C21
    hr3[iu] = rate[3] * C21
    hr4[iu] = rate[4] * C21
    hr5[iu] = rate[5] * C21
    hr6[iu] = rate[6] * C21
    hr7[iu] = rate[7] * C21
    hr8[iu] = rate[8] * C21
    hr9[iu] = rate[9] * C21
    hr10[iu] = rate[10] * C21
    hr11[iu] = rate[11] * C21
    hr12[iu] = rate[12] * C21
    hr13[iu] = rate[13] * C21
    hf1[iu] = f3
    hf2[iu] = f1

    # Energy by branch: pp I (with deuterium), pp II, pp III; CNO (Fortran
    # lines 1129–1147).
    epp1 = dg[1] + dg[2] + dgdeut
    epp3 = eg[3] * f2 * (1.586 + 11.499) * convert
    epp2 = dg[3] - epp3
    ecn = dg[4] + dg[5] + dg[6] + dg[7]
    e3al = dg[12]
    ealpca = dg[8] + dg[10] + dg[11]

    # Solar neutrino fluxes per gram at 1 AU, in 1e10 cm^-2 s^-1 (Fortran
    # lines 1148–1235).
    flux = fluxes_mod.flux
    if nml.lsnu:
        if x <= 1.0e-6:
            for i in range(1, 11):
                flux[i] = 0.0
        else:
            fourpiau2 = 2.812295e+27
            flux[1] = eg[1] / fourpiau2                      # pp
            flux[2] = (3.4848e-6 * rwe * t9m12 * (1.0 + 20.0 * t9)
                       * eg[1])                               # pep
            flux[2] = flux[2] * nml.sstandard[14] / fourpiau2
            q6hep = -6.1399
            flux[3] = 1.71724e+11 * rho * t9m23 * math.exp(q6hep * t9m13)
            flux[3] = (1.0 + 0.067862 * t9p13) * nml.sstandard[17] * flux[3]
            # Screening of He3 + p (ZPRD = 2), for the hep flux.
            utothe3p = _screen_weak_or_int(tm1 * 2.0, 3.08687, amu, xtr)
            flux[3] = flux[3] * math.exp(utothe3p)
            flux[3] = flux[3] * x * xhe3 / fourpiau2          # hep
            # Kept by main.f's SAVE between the calls that set it.
            be7massfraction = eg[3] / (be7proton + be7electron)
            flux[4] = eg[3] * f1 / fourpiau2                  # Be7
            flux[5] = eg[3] * f2 / fourpiau2                  # B8
            flux[6] = eg[4] / fourpiau2                       # N13
            flux[7] = eg[6] / fourpiau2                       # O15
            flux[8] = eg[7] / fourpiau2                       # F17
            flux[9] = eg[2] / fourpiau2                       # "fictional"
            flux[10] = eg[3] / fourpiau2                      # "fictional"
            for k in range(1, 11):
                flux[k] = 1.0e-10 * flux[k]
                temp = flux[k]
                if temp <= 0.0:
                    flux[k] = 0.0

    # Neutrino losses, above TCUT(5) (Fortran line 1244).
    if tl <= nml.tcut[5]:
        state_in()   # _ssv (State.network_saved) follows the plain code's SAVE'd scalars
        return (epp1, epp2, epp3, ecn, e3al, pep, pet, sum1,
                be7massfraction, ealpca, enu)

    # Fortran lines 1247–1250.
    zc = xc12 + xc13
    zo = xo16 + xo18
    t = 10.0**tl
    d = 10.0**dl

    if nml.lnulos1:
        # Itoh et al. 1996, through NEUTRINO (Grant Newsham 9/06) (Fortran
        # lines 1256–1281).
        snu, dsnudt, dsnudd = neutrino(t, d, x, y, zc, zo, 0.0, 0.0, 0.0)
        enu = -snu
        # The derivatives kept absolute, d ENU/d ln T and d ENU/d ln rho, as PEP and PET are (YREC's fix of engeb.f
        # bug 2: they were divided by ENU and added to absolute ones).
        dsnudt = -dsnudt * t
        dsnudd = -dsnudd * d
        sum1 = sum1 + enu
        pep = pep + dsnudd
        pet = pet + dsnudt  # YREC's fix of engeb.f bug 1: added to PEP, not to PET
    else:
        # The old fits: pair, photo- and plasma neutrinos (Fortran lines
        # 1287–1317).
        el = t9 / 5.9302
        eli = 1.0 / el
        ez = math.exp(c.cc13 * c.cln * (dl - 9.0)) * eli * (0.7937 + 0.2063 * x)
        ez3 = (ez * ez) * ez
        emue = 0.5 * (1.0 + x)
        ex1 = 0.0
        if t9 >= SP_0P2:
            el2 = el * el
            polx10 = 1.0 + el2 * (-13.04 + el2 * (133.5 + el2 * (
                1534.0 + el2 * 918.6)))
            polx11 = V1[1] + ez * (V1[2] + ez * V1[3])
            polx12 = ez3 + eli * (V1[4] + eli * (V1[5] + eli * V1[6]))
            ex1 = (math.exp(-ez * V1[7] - eli - eli - c.cln * dl)
                   * polx10 * polx11 / polx12)
        polx21 = V2[1] + ez * (V2[2] + ez * V2[3])
        polx22 = ez3 + eli * (V2[4] + eli * (V2[5] + eli * V2[6]))
        el2_ = el * el
        ex2 = emue * ((el2_ * el) * el2_) * math.exp(-ez * V2[7]) * polx21 / polx22
        polx31 = V3[1] + ez * (V3[2] + ez * V3[3])
        polx32 = ez3 + eli * (V3[4] + eli * (V3[5] + eli * V3[6]))
        ex3 = (((emue * emue) * emue) * math.exp(-ez * V3[7] + c.cln * (dl + dl))
               * polx31 / polx32)
        enu = -(ex1 + ex2 + ex3)
        sum1 = sum1 + enu

        # Derivatives of the losses (Fortran lines 1318–1340).
        qetnx = 0.0
        qednx = 0.0
        if t9 >= SP_0P2:
            qedn = (ez * (V1[2] + 2.0 * ez * V1[3]) / polx11 - ez * V1[7]
                    - 3.0 * ez3 / polx12)
            qetn = -qedn + eli * (V1[4] + eli * (2.0 * V1[5]
                                                 + 3.0 * eli * V1[6])) / polx12
            qetnx = el2 * (-26.08 + el2 * (534.0 + el2 * (
                9204.0 + el2 * 7348.8))) / polx10
            qetnx = (qetnx + qetn + eli + eli) * ex1
            qednx = (-1.0 + c.cc13 * qedn) * ex1
        qedn = (ez * (V2[2] + 2.0 * ez * V2[3]) / polx21 - ez * V2[7]
                - 3.0 * ez3 / polx22)
        qetn = -qedn + eli * (V2[4] + eli * (2.0 * V2[5]
                                             + 3.0 * eli * V2[6])) / polx22
        qetnx = qetnx + (5.0 + qetn) * ex2
        qednx = qednx + c.cc13 * qedn * ex2
        qedn = (ez * (V3[2] + 2.0 * ez * V3[3]) / polx31 - ez * V3[7]
                - 3.0 * ez3 / polx32)
        qetn = -qedn + eli * (V3[4] + eli * (2.0 * V3[5]
                                             + 3.0 * eli * V3[6])) / polx32
        qetnx = qetnx + qetn * ex3
        qednx = qednx + (2.0 + c.cc13 * qedn) * ex3
        pet = pet - qetnx
        pep = pep - qednx
    state_in()   # _ssv (State.network_saved) follows the plain code's SAVE'd scalars
    return (epp1, epp2, epp3, ecn, e3al, pep, pet, sum1, be7massfraction,
            ealpca, enu)


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
#
# The plain code's operations, compiled, for every path, the neutrino losses above TCUT(5) included (NEUTRINO through
# neutrino._neutrino_nb). The SAVE'd arrays are passed in; the SAVE'd scalars go in one array (ssv, SSV_NAMES), filled
# from the module-level names and written back by the routine (state_in, state_out), or kept by a calling kernel
# (coefft's) between its calls. Callable from other kernels.

SSV_NAMES = ("f1", "f2", "f3", "f4", "rho", "t9", "t9m1", "t9m12", "t9m13", "t9m23", "t9p13", "tm1", "xxl8", "z58",
             "z28", "be7proton", "be7electron", "convert")
_ssv = np.zeros(len(SSV_NAMES))


def state_in() -> np.ndarray:
    """The SAVE'd scalars, in the array the kernel takes (reused at each call)."""
    g = globals()
    for i, k in enumerate(SSV_NAMES):
        _ssv[i] = g[k]
    return _ssv


def state_out(ssv: np.ndarray) -> None:
    """The SAVE'd scalars back from the kernel's array."""
    globals().update(zip(SSV_NAMES, ssv.tolist()))


def kernel_args() -> tuple:
    """The arrays and module variables _engeb_nb takes after be7massfraction."""
    nml = nmlpar_mod
    c = constants_mod
    cr = cross_mod
    return (xfrac, rate, dratro, dratt, utot, dscr, dsct, dg, eg, _ssv, fluxes_mod.flux, nml.tcut,
            nml.weakscreening, nml.sstandard, nml.lsnu, cr.qs0e, cr.qqs0ee, cr.fo16, cr.fc12, deuter_mod.jcz,
            ovrtrn_mod.taucz, c.cln, c.cc13, c.cc23, c.cavog, bool(nml.lnulos1))


# --- The kernel's arguments as one named tuple, for the chains ------------------------------------------------------
#
# coefft's compiled loop calls the energy generation as `network_point(dl, tl, hcomp, iu, hrs, data)` (the composition
# array whole, read at shell iu: any number of species): the translated routine's own binding is _engeb_point below;
# the network family binds its own static method instead (hook.py, the generated chains). `hrs` is the tuple of the
# 15 per-point rate arrays (HR1 - HR13, HF1, HF2), set at index iu; `data` holds what _engeb_nb takes after
# be7massfraction, in its order (kernel_args()): the SAVE'd arrays, the SAVE'd scalars (ssv, which state_out() writes
# back), fluxes_mod.flux, the settings, cross_mod's, deuter_mod.jcz, ovrtrn_mod.taucz, and the constants.

ENGEB_FIELDS = ("xfrac", "rate", "dratro", "dratt", "utot", "dscr", "dsct", "dg", "eg", "ssv", "flux", "tcut",
                "weakscreening", "sstandard", "lsnu", "qs0e", "qqs0ee", "fo16", "fc12", "jcz", "taucz", "cln", "cc13",
                "cc23", "cavog", "lnulos1")
EngebData = collections.namedtuple("EngebData", ENGEB_FIELDS)


def data_in(ssv: np.ndarray | None = None) -> EngebData:
    """_engeb_nb's arguments after be7massfraction as EngebData; the SAVE'd scalars read into `ssv` (shape `(18,)`,
    the caller's; default the module's own array, state_in()), which state_out(data.ssv) writes back."""
    args = list(kernel_args())
    s = state_in()
    if ssv is not None:
        ssv[:] = s
        args[9] = ssv
    return EngebData(*args)


@accel.njit(inline="always", _nrt=False)
def _engeb_point(dl: float, tl: float, hcomp: np.ndarray, iu: int, hrs: tuple, d: EngebData) -> tuple:
    """engeb's kernel on data_in()'s tuple, the mass fractions read from HCOMP(:, IU) (X 1, Y 2, XHE3 4, XC12 5, XC13 6,
    XN14 7, XO16 9, XO18 11, XH2 12; sum1 and be7massfraction passed in as 0, as every caller does): (epp1, epp2,
    epp3, ecn, e3al, pep, pet, sum1, be7massfraction, ealpca, enu, status), as _engeb_nb."""
    return _engeb_nb(0.0, dl, tl, hcomp[1, iu], hcomp[2, iu], hcomp[4, iu], hcomp[5, iu], hcomp[6, iu], hcomp[7, iu],
                     hcomp[9, iu], hcomp[11, iu], hcomp[12, iu], iu, hrs[0], hrs[1], hrs[2], hrs[3],
                     hrs[4], hrs[5], hrs[6], hrs[7], hrs[8], hrs[9], hrs[10], hrs[11], hrs[12], hrs[13], hrs[14], 0.0,
                     d.xfrac, d.rate, d.dratro, d.dratt, d.utot, d.dscr, d.dsct, d.dg, d.eg, d.ssv, d.flux, d.tcut,
                     d.weakscreening, d.sstandard, d.lsnu, d.qs0e, d.qqs0ee, d.fo16, d.fc12, d.jcz, d.taucz, d.cln,
                     d.cc13, d.cc23, d.cavog, d.lnulos1)


@accel.njit(inline="always", _nrt=False)
def _engeb_serves(tl: float, d: EngebData) -> bool:
    """Whether _engeb_point serves a point at log T tl: always, since the kernel computes the neutrino losses above
    TCUT(5)."""
    return True


@accel.njit(_nrt=False)
def _engeb_nb(sum1: float, dl: float, tl: float, x: float, y: float, xhe3: float, xc12: float, xc13: float, xn14: float,
              xo16: float, xo18: float, xh2: float, iu: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray,
              hr4: np.ndarray, hr5: np.ndarray, hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr9: np.ndarray,
              hr10: np.ndarray, hr11: np.ndarray, hr12: np.ndarray, hr13: np.ndarray, hf1: np.ndarray, hf2: np.ndarray,
              be7massfraction: float, xfrac: np.ndarray, rate: np.ndarray, dratro: np.ndarray, dratt: np.ndarray,
              utot: np.ndarray, dscr: np.ndarray, dsct: np.ndarray, dg: np.ndarray, eg: np.ndarray, ssv: np.ndarray,
              flux: np.ndarray, tcut: np.ndarray, weakscreening: float, sstandard: np.ndarray, lsnu: bool,
              qs0e: np.ndarray, qqs0ee: np.ndarray, fo16: float, fc12: float, jcz: int, taucz: float, cln: float,
              cc13: float, cc23: float, cavog: float, lnulos1: bool) -> tuple:
    """engeb's kernel. Returns (epp1, epp2, epp3, ecn, e3al, pep, pet, sum1, be7massfraction, ealpca, enu,
    status): status always 0 (the neutrino losses above TCUT(5) compiled too; nmlpar_mod's LNULOS1
    passed in last).

    The arguments: engeb's (from sum1 to be7massfraction), then kernel_args()'s: the SAVE'd arrays, the SAVE'd
    scalars ssv, fluxes_mod.flux, the namelist settings (tcut, weakscreening, sstandard, lsnu), cross_mod's (qs0e,
    qqs0ee, fo16, fc12), deuter_mod.jcz, ovrtrn_mod.taucz, and constants_mod's cln, cc13, cc23, cavog.

    """
    # The SAVE'd scalars from ssv.
    f1 = ssv[0]
    f2 = ssv[1]
    f3 = ssv[2]
    f4 = ssv[3]
    rho = ssv[4]
    t9 = ssv[5]
    t9m1 = ssv[6]
    t9m12 = ssv[7]
    t9m13 = ssv[8]
    t9m23 = ssv[9]
    t9p13 = ssv[10]
    tm1 = ssv[11]
    xxl8 = ssv[12]
    z58 = ssv[13]
    z28 = ssv[14]
    be7proton = ssv[15]
    be7electron = ssv[16]
    convert = ssv[17]
    # Fortran lines 465–466.
    enu = 0.0
    ealpca = 0.0
    pep = 0.0
    pet = 0.0
    rdeut = 0.0
    qdeut = 0.0
    # Mass fractions of the 13 isotopes (Fortran lines 472–486).
    xfrac[1] = 0.0
    xfrac[2] = x
    xfrac[3] = xh2
    xfrac[4] = 0.0
    xfrac[5] = xhe3
    xfrac[6] = y
    xfrac[7] = xc12
    xfrac[8] = xc13
    xfrac[9] = xn14
    xfrac[10] = xo16
    xfrac[11] = xo18
    xfrac[12] = 0.0
    xfrac[13] = 0.0
    # The composition sums (loop 10, Fortran lines 507–517).
    amu, emu, xtr, zet = _engeb_comp_sums_nb(xfrac)
    # Fortran lines 528–533.
    rwe = math.exp(cln * dl) * emu
    dd = dl
    # Below TCUT(1): no burning; jump to label 200 (Fortran lines 537–550).
    if tl <= tcut[1]:
        dgdeut = 0.0
        qrtdeut = 0.0
        pep = 0.0
        pet = 0.0
        for i in range(1, NRXNS + 1):
            eg[i] = 0.0
            rate[i] = 0.0
            dg[i] = 0.0
    else:
        # Fortran lines 555–564.
        rho = math.exp(cln * dd)
        t9 = math.exp(cln * (tl - 9.0))
        t9p13 = t9**cc13
        t9p23 = t9p13 * t9p13
        t9m13 = 1.0 / t9p13
        t9m23 = t9m13 * t9m13
        t9m1 = 1.0 / t9
        t9m2 = t9m1 * t9m1
        t9m12 = 1.0 / math.sqrt(t9)
        t9m32 = t9m1 * t9m12
        # Deuterium burning, as in DEUTRATE (Fortran lines 571–603).
        if xh2 <= 1.0e-11:
            rdeut = 0.0
            qrtdeut = 0.0
        else:
            qdeut = 5.494
            zz = -3.72 * t9m13
            tfacdeut = 1.0 + 0.112 * t9p13 + 3.38 * t9p23 + 2.65 * t9
            rdeut = (rho * 2.240e3 * t9m23 * math.exp(zz) * tfacdeut
                     * cavog / ANUC[3])
            tfacdeut2 = 0.112 * t9p13 + 6.76 * t9p23 + 7.95 * t9
            qrtdeut = cc13 * ((tfacdeut2 / tfacdeut) - 2.0 - zz)
            if iu >= jcz and taucz > 1.0:
                rdeutmax = cavog / ANUC[3] / taucz
                rdeut2 = rdeut * x
                if rdeut2 > rdeutmax:
                    if x > 1.0e-6:
                        rdeut = rdeutmax / x
        # Degeneracy factor f'/f (Fortran lines 618–630).
        pfmc2 = 1.017677e-4 * rwe**cc23
        efmkt = 5.92986 * t9m1 * (math.sqrt(1.0 + pfmc2) - 1.0)
        fprf = _engeb_fprf_nb(efmkt)
        # The plasma quantities of the screening (Fortran lines 658–666).
        xxl = 5.9426e-6 * t9m32 * math.sqrt(rho * amu)
        xxl6 = xxl**cc23
        xxl8 = xxl**0.86
        zcurl = math.sqrt((zet + fprf * emu) / amu)
        zbar = emu / amu
        z58 = zcurl**0.58
        z28 = zbar**0.28
        z33 = zbar**cc13
        tm1 = xxl * zcurl
        # Screening (loop 30, Fortran lines 668–710).
        _engeb_screen_nb(tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, weakscreening, utot, dscr, dsct)
        # pp chain and CNO, reactions 1-7 (none without hydrogen) (Fortran lines 716–767).
        if x == 0.0:
            nz = 1
            f1 = 0.0
            f2 = 0.0
            f3 = 0.0
            f4 = 0.0
        else:
            nz = 8
            for i in range(1, 8):
                r1 = _engeb_r1_nb(i, t9m23, t9m13, t9p13, t9p23, t9, qs0e, qqs0ee)
                q8t9 = Q8[i] * t9
                rate[i] = rho * r1 * math.exp(Q6[i] * t9m13 + Q7[i]
                                              + q8t9 * q8t9 + utot[i])
                rate[i] = rate[i] * sstandard[i]
                if rate[i] < SP_1EM30:
                    rate[i] = 0.0
                    dratt[i] = 0.0
                else:
                    dratro[i] = 1.0 + dscr[i]
                    dratt[i] = (dsct[i] - (Q6[i] * t9m13
                                           + (2.0 * t9m23 + Q1[i] * t9m13
                                              - qs0e[i] * Q3[i] * t9p13
                                              - qqs0ee[i]
                                              * (2.0 * Q4[i] * t9p23
                                                 + 3.0 * Q5[i] * t9)) / r1)
                                / 3.0
                                + 2.0 * (q8t9 * q8t9))
            # Be7: electron capture against proton capture (Fortran lines 795–831).
            be7electron = (1.752e-10 * t9m12
                           * (1.0 + 0.004 * (1000.0 * t9 - 16.0)))
            be7electron = be7electron * emu * sstandard[15]
            temp3 = -10.2625 * t9m13
            be7proton = 3.128813e+5 * x * sstandard[16] * math.exp(temp3)
            qrbe7 = _engeb_r1_nb(8, t9m23, t9m13, t9p13, t9p23, t9, qs0e, qqs0ee)
            be7proton = be7proton * qrbe7
            # Screening of Be7 + p (ZPRD = 4).
            uwk = tm1 * 4.0
            if uwk <= weakscreening:
                utotbe7p = uwk
            else:
                utotbe7p = 0.38 * xxl8 * xtr * 5.7790 / (amu * z58 * z28)
            be7proton = be7proton * math.exp(utotbe7p)
            camube7 = rho * 8.584981e+22
            be7proton = camube7 * be7proton
            be7electron = camube7 * be7electron
            f1 = be7electron / (be7electron + be7proton)
            f2 = be7proton / (be7electron + be7proton)
            # N15 + p: (p,alpha) to C12 against (p,gamma) to O16 (Fortran lines 856–869).
            o16gamma = (t9m23 + 0.0273016 * t9m13 + 0.14374
                        + 0.027490 * t9p13 + 6.14685 * t9p23 + 2.98940 * t9)
            o16gamma = o16gamma * 64 * fo16
            c12alpha = (t9m23 + 0.0273016 * t9m13 + 2.01186
                        + 0.384763 * t9p13 + 17.0579 * t9p23 + 8.29580 * t9)
            c12alpha = c12alpha * 67500 * fc12
            f3 = c12alpha / (c12alpha + o16gamma)
            f4 = 1.0 - f3
        # Fortran lines 871–875.
        for i in range(nz, NRXNS + 1):
            rate[i] = 0.0
            dratro[i] = 0.0
            dratt[i] = 0.0
        # Alpha captures, above TCUT(4) (Fortran lines 884–948).
        if tl >= tcut[4]:
            # C13(alpha,n)O16 (Fortran lines 886–906).
            r1 = t9m23 + 0.0129 * t9m13 + 2.04 + 0.184 * t9p13
            tq = t9 / 1.284
            a1 = 6.77e15 * math.exp(-32.329 * t9m13 - tq * tq)
            a2 = 3.82e5 * math.exp(-9.373 * t9m1)
            a3 = 1.41e6 * math.exp(-11.873 * t9m1)
            a4 = 2.00e9 * math.exp(-20.409 * t9m1)
            a5 = 2.92e9 * math.exp(-29.283 * t9m1)
            rate[8] = (1.157126e22 * rho * math.exp(utot[8])
                       * (a1 * r1 + t9m32 * (a2 + a3 + a4 + a5)))
            dratro[8] = 1.0 + dscr[8]
            dr1 = cc13 * (-2.0 * t9m23 - 0.0129 * t9m13 + 0.184 * t9p13)
            da1 = a1 * (cc13 * 32.329 * t9m13 - 2.0 * (tq * tq))
            # YREC's fix of engeb.f bug 3, as above.
            dratt[8] = dsct[8] + (
                dr1 * a1 + r1 * da1 + t9m32 * (
                    a2 * (9.373 * t9m1 - 1.5) + a3 * (11.873 * t9m1 - 1.5)
                    + a4 * (20.409 * t9m1 - 1.5) + a5 * (29.283 * t9m1 - 1.5))
            ) / (a1 * r1 + t9m32 * (a2 + a3 + a4 + a5))
            # C12(alpha,gamma)O16 (Fortran lines 908–925).
            r1 = 1.0 / (1.0 + 0.0489 * t9m23)
            r2 = 1.0 / (1.0 + 0.2654 * t9m23)
            a1 = t9m2 * math.exp(-32.120 * t9m13)
            tq = t9 / 3.496
            a2 = 1.04e8 * (r1 * r1) * math.exp(-(tq * tq))
            a3 = 1.76e8 * (r2 * r2)
            a4 = 1.25e3 * t9m32 * math.exp(-27.499 * t9m1)
            t92 = t9 * t9
            a5 = 1.43e-2 * ((t92 * t9) * t92) * math.exp(-15.541 * t9m1)
            rate[10] = (1.25388e22 * rho * math.exp(utot[10])
                        * (a1 * (a2 + a3) + a4 + a5))
            dratro[10] = 1.0 + dscr[10]
            dratt[10] = dsct[10] + (
                a1 * ((cc13 * 32.120 * t9m13 - 2.0) * (a2 + a3)
                      + a2 * (r1 * cc13 * 0.1956 * t9m23 - 2.0 * (tq * tq))
                      + a3 * (cc13 * 1.0616 * r2 * t9m23))
                + a4 * (27.499 * t9m1 - 1.5) + a5 * (5.0 + 15.541 * t9m1)) / (a1 * (a2 + a3) + a4 + a5)
            # N14(alpha,gamma)F18, F18 -> O18 + e+ + nu (Fortran lines 927–943).
            r1 = (t9m23 + 0.012 * t9m13 + 1.45 + 0.177 * t9p13
                  + 1.97 * t9p23 + 0.406 * t9)
            tq = t9 / 0.881
            a1 = 7.78e9 * math.exp(-36.031 * t9m13 - tq * tq)
            a2 = t9m32 * 2.36e-10 * math.exp(-2.798 * t9m1)
            a3 = t9m32 * 2.03 * math.exp(-5.054 * t9m1)
            a4 = t9m23 * 1.15e4 * math.exp(-12.310 * t9m1)
            rate[11] = (1.07452e22 * rho * math.exp(utot[11])
                        * (a1 * r1 + a2 + a3 + a4))
            dratro[11] = 1.0 + dscr[11]
            dr1 = (cc13 * (-2.0 * t9m23 - 0.012 * t9m13 + 0.177 * t9p13
                           + 3.94 * t9p23) + 0.406 * t9)
            da1 = a1 * (cc13 * 36.031 * t9m13 - 2.0 * (tq * tq))
            dratt[11] = dsct[11] + (
                dr1 * a1 + r1 * da1 + a2 * (2.798 * t9m1 - 1.5)
                + a3 * (5.054 * t9m1 - 1.5) + a4 * (12.310 * t9m1 - cc23)) / (a1 * r1 + a2 + a3 + a4)
            # Triple alpha (Fortran lines 945–948).
            rate[12] = (1.565315e21 * (rho * rho) * t9m1 * t9m2 * 2.79e-8
                        * math.exp(-4.4027 * t9m1 + utot[12]))
            dratro[12] = 2.0 + dscr[12]
            dratt[12] = -3.0 + dsct[12] + 4.4027 * t9m1
        # Label 100: rates times abundances (Fortran lines 954–971).
        eg[1] = rate[1] * x * x
        if xh2 > 1.0e-11:
            egdeut = rdeut * x * xh2
        else:
            egdeut = 0.0
        eg[2] = rate[2] * xhe3 * xhe3
        eg[3] = rate[3] * xhe3 * y
        eg[4] = rate[4] * x * xc12
        eg[5] = rate[5] * x * xc13
        eg[6] = rate[6] * x * xn14
        eg[7] = rate[7] * x * xo16
        eg[8] = rate[8] * y * xc13
        eg[10] = rate[10] * y * xc12
        eg[11] = rate[11] * y * xn14
        eg[12] = rate[12] * ((y * y) * y)
        # Energies, MeV net of neutrinos, converted to erg (Fortran lines 987–1019).
        convert = 1.602177e-6
        dg[1] = eg[1] * 6.664 * convert
        if xh2 > 1.0e-11:
            dgdeut = egdeut * qdeut * convert
        else:
            dgdeut = 0.0
        dg[2] = eg[2] * 12.860 * convert
        dg[3] = eg[3] * (1.586 + f1 * 17.394 + f2 * 11.499) * convert
        dg[4] = eg[4] * 3.457372 * convert
        dg[5] = eg[5] * 7.550628 * convert
        dg[6] = eg[6] * (9.054 + f3 * 4.966 + f4 * 12.128) * convert
        dg[7] = eg[7] * 3.553 * convert
        dg[8] = eg[8] * 2.216 * convert
        dg[10] = eg[10] * 7.162 * convert
        dg[11] = eg[11] * 5.646 * convert
        dg[12] = eg[12] * 7.275 * convert
        # Reactions 9 and 13 are zeroed (Fortran lines 1028–1033).
        dratro[9] = 0.0
        dratt[9] = 0.0
        dg[9] = 0.0
        dratro[13] = 0.0
        dratt[13] = 0.0
        dg[13] = 0.0
        # Total, and its absolute derivatives (Fortran lines 1035–1058).
        sum1 = 0.0
        sum2 = 0.0
        sum3 = 0.0
        for i in range(1, NRXNS + 1):
            sum1 = sum1 + dg[i]
            sum2 = sum2 + dg[i] * dratro[i]
            sum3 = sum3 + dg[i] * dratt[i]
        sum1 = sum1 + dgdeut
        sum2 = sum2 + dgdeut
        sum3 = sum3 + dgdeut * qrtdeut
        # The relative derivatives, with the hard-coded thresholds (Fortran lines 1059–1087).
        if sum1 <= SP_1EM12:
            pep = 0.0
            pet = 0.0
            for i in range(1, NRXNS + 1):
                eg[i] = 0.0
        else:
            pep = sum2
            pet = sum3
        for i in range(1, NRXNS + 1):
            if rate[i] <= SP_1EM5:
                rate[i] = 0.0
    # Label 200: rates per Gyr per amu (Fortran lines 1097–1111).
    hr1[iu] = rate[1] * C21
    hr2[iu] = rate[2] * C21
    hr3[iu] = rate[3] * C21
    hr4[iu] = rate[4] * C21
    hr5[iu] = rate[5] * C21
    hr6[iu] = rate[6] * C21
    hr7[iu] = rate[7] * C21
    hr8[iu] = rate[8] * C21
    hr9[iu] = rate[9] * C21
    hr10[iu] = rate[10] * C21
    hr11[iu] = rate[11] * C21
    hr12[iu] = rate[12] * C21
    hr13[iu] = rate[13] * C21
    hf1[iu] = f3
    hf2[iu] = f1
    # Energy by branch (Fortran lines 1129–1147).
    epp1 = dg[1] + dg[2] + dgdeut
    epp3 = eg[3] * f2 * (1.586 + 11.499) * convert
    epp2 = dg[3] - epp3
    ecn = dg[4] + dg[5] + dg[6] + dg[7]
    e3al = dg[12]
    ealpca = dg[8] + dg[10] + dg[11]
    # Solar neutrino fluxes (Fortran lines 1148–1235).
    if lsnu:
        if x <= 1.0e-6:
            for i in range(1, 11):
                flux[i] = 0.0
        else:
            fourpiau2 = 2.812295e+27
            flux[1] = eg[1] / fourpiau2
            flux[2] = (3.4848e-6 * rwe * t9m12 * (1.0 + 20.0 * t9)
                       * eg[1])
            flux[2] = flux[2] * sstandard[14] / fourpiau2
            q6hep = -6.1399
            flux[3] = 1.71724e+11 * rho * t9m23 * math.exp(q6hep * t9m13)
            flux[3] = (1.0 + 0.067862 * t9p13) * sstandard[17] * flux[3]
            uwk = tm1 * 2.0
            if uwk <= weakscreening:
                utothe3p = uwk
            else:
                utothe3p = 0.38 * xxl8 * xtr * 3.08687 / (amu * z58 * z28)
            flux[3] = flux[3] * math.exp(utothe3p)
            flux[3] = flux[3] * x * xhe3 / fourpiau2
            be7massfraction = eg[3] / (be7proton + be7electron)
            flux[4] = eg[3] * f1 / fourpiau2
            flux[5] = eg[3] * f2 / fourpiau2
            flux[6] = eg[4] / fourpiau2
            flux[7] = eg[6] / fourpiau2
            flux[8] = eg[7] / fourpiau2
            flux[9] = eg[2] / fourpiau2
            flux[10] = eg[3] / fourpiau2
            for k in range(1, 11):
                flux[k] = 1.0e-10 * flux[k]
                if flux[k] <= 0.0:
                    flux[k] = 0.0
    # Neutrino losses, above TCUT(5) (Fortran lines 1244–1340), as the plain code.
    if tl > tcut[5]:
        zc = xc12 + xc13
        zo = xo16 + xo18
        t = 10.0**tl
        d = 10.0**dl
        if lnulos1:
            snu, dsnudt, dsnudd = _neutrino_nb(t, d, x, y, zc, zo)
            enu = -snu
            dsnudt = -dsnudt * t  # YREC's fix of engeb.f bug 2, as above
            dsnudd = -dsnudd * d
            sum1 = sum1 + enu
            pep = pep + dsnudd
            pet = pet + dsnudt  # YREC's fix of engeb.f bug 1, as above
        else:
            el = t9 / 5.9302
            eli = 1.0 / el
            ez = math.exp(cc13 * cln * (dl - 9.0)) * eli * (0.7937 + 0.2063 * x)
            ez3 = (ez * ez) * ez
            emue = 0.5 * (1.0 + x)
            ex1 = 0.0
            el2 = 0.0
            polx10 = 0.0
            polx11 = 0.0
            polx12 = 0.0
            if t9 >= SP_0P2:
                el2 = el * el
                polx10 = 1.0 + el2 * (-13.04 + el2 * (133.5 + el2 * (1534.0 + el2 * 918.6)))
                polx11 = V1[1] + ez * (V1[2] + ez * V1[3])
                polx12 = ez3 + eli * (V1[4] + eli * (V1[5] + eli * V1[6]))
                ex1 = math.exp(-ez * V1[7] - eli - eli - cln * dl) * polx10 * polx11 / polx12
            polx21 = V2[1] + ez * (V2[2] + ez * V2[3])
            polx22 = ez3 + eli * (V2[4] + eli * (V2[5] + eli * V2[6]))
            el2_ = el * el
            ex2 = emue * ((el2_ * el) * el2_) * math.exp(-ez * V2[7]) * polx21 / polx22
            polx31 = V3[1] + ez * (V3[2] + ez * V3[3])
            polx32 = ez3 + eli * (V3[4] + eli * (V3[5] + eli * V3[6]))
            ex3 = ((emue * emue) * emue) * math.exp(-ez * V3[7] + cln * (dl + dl)) * polx31 / polx32
            enu = -(ex1 + ex2 + ex3)
            sum1 = sum1 + enu
            qetnx = 0.0
            qednx = 0.0
            if t9 >= SP_0P2:
                qedn = ez * (V1[2] + 2.0 * ez * V1[3]) / polx11 - ez * V1[7] - 3.0 * ez3 / polx12
                qetn = -qedn + eli * (V1[4] + eli * (2.0 * V1[5] + 3.0 * eli * V1[6])) / polx12
                qetnx = el2 * (-26.08 + el2 * (534.0 + el2 * (9204.0 + el2 * 7348.8))) / polx10
                qetnx = (qetnx + qetn + eli + eli) * ex1
                qednx = (-1.0 + cc13 * qedn) * ex1
            qedn = ez * (V2[2] + 2.0 * ez * V2[3]) / polx21 - ez * V2[7] - 3.0 * ez3 / polx22
            qetn = -qedn + eli * (V2[4] + eli * (2.0 * V2[5] + 3.0 * eli * V2[6])) / polx22
            qetnx = qetnx + (5.0 + qetn) * ex2
            qednx = qednx + cc13 * qedn * ex2
            qedn = ez * (V3[2] + 2.0 * ez * V3[3]) / polx31 - ez * V3[7] - 3.0 * ez3 / polx32
            qetn = -qedn + eli * (V3[4] + eli * (2.0 * V3[5] + 3.0 * eli * V3[6])) / polx32
            qetnx = qetnx + qetn * ex3
            qednx = qednx + (2.0 + cc13 * qedn) * ex3
            pet = pet - qetnx
            pep = pep - qednx
    ssv[0] = f1
    ssv[1] = f2
    ssv[2] = f3
    ssv[3] = f4
    ssv[4] = rho
    ssv[5] = t9
    ssv[6] = t9m1
    ssv[7] = t9m12
    ssv[8] = t9m13
    ssv[9] = t9m23
    ssv[10] = t9p13
    ssv[11] = tm1
    ssv[12] = xxl8
    ssv[13] = z58
    ssv[14] = z28
    ssv[15] = be7proton
    ssv[16] = be7electron
    ssv[17] = convert
    return epp1, epp2, epp3, ecn, e3al, pep, pet, sum1, be7massfraction, ealpca, enu, 0
