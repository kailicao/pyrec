"""Python version of rates.f (YREC 7be4133): the nuclear reaction rates at
one shell, for the abundance updates (a stripped-down ENGEB).

Functions
---------
rates_comp_sums : The composition sums 1/mu_I, 1/mu_e, and the screening sums (loop 10).
rates_fprf : Salpeter's degeneracy factor F'/F.
rates_screen : The screening factors of the 13 reactions (loop 30).
rates_r1 : The S-factor polynomial of reactions 1-8 (loop 40, and Be7+p).
rates : The rates at one shell (the routine; its Numba kernel when accel.USE_NUMBA).
state_in, state_out : The SAVE'd scalars F1, F3 to and from the kernel's array.
kernel_args : The module variables the kernel takes, in its order.

The utilities' kernels are `_<name>_nb`, compiled from the same source; the routine's kernel is `_rates_nb`, which
mix.py's burning chain (`_mix_burn_nb`) and xtime.py call directly.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import cross_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod

NELEM = 13
NRXNS = 13

# Thresholds still written as single-precision constants in the Fortran
# (1.E-2, 1.E-30, 1.E-5), kept at their single-precision values.
_SP_1EM2 = float(np.float32(1.0e-2))
_SP_1EM30 = float(np.float32(1.0e-30))
_SP_1EM5 = float(np.float32(1.0e-5))

# DATA (index 0 unused). Isotopes: n, H1, D, H3, He3, He4, C12, C13, N14,
# O16, O18, Ne20, Mg24. ANUC: bare nuclear masses (amu); ZNUC: charges.
ANUC = np.array([0.0, 1.008665, 1.007276, 2.013553, 3.015501, 3.014933,
                 4.001506, 11.996709, 13.000064, 13.999233, 15.990526,
                 17.994772, 19.986954, 23.978458])
ZNUC = np.array([0.0, 0., 1., 1., 1., 2., 2., 6., 6., 7., 8., 8., 10., 12.])
# The coefficients of eq. 3.14 of Neutrino Astrophysics, reactions 1-7 and
# Be7+p (8).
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
Q8 = np.array([0.0, 0., 0., 0., 0.0, 0.0, 0.0, 0.])
# Screening: charge products and the coefficients of Graboske et al. 1973.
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
# (10^9 years / 1 second) * (1 amu / 1 gram).
C21 = 5.240358e-8
# ZNUC(I)**1.58D0 of loop 10 (Fortran line 328; as engeb.py): gfortran -O3 vectorizes the loop and
# unrolls it fully; I = 1 is folded at compile time (ZNUC(1) = 0 and XFRAC(1) = 0, so its term is 0, no pow called),
# and I = 2-13 go through libmvec's pow two at a time, (2, 3) ... (12, 13), with no scalar pow call (as the compiler's
# output shows). ZNUC is constant, so the 13 powers are computed once: 0 for I = 1, libmvec's pow for
# the rest (the same bits as the scalar pow for these values on the machine checked).
ZNUC158 = np.array([0.0, 0.0] + [libmvec.pow(ZNUC[i], 1.58) for i in range(2, NELEM + 1)])

# Locals kept between calls (SAVE): the branching fractions, which reach
# the output unchanged below TCUT(1), a path no caller takes (see the page).
f1 = 0.0
f3 = 0.0
SSV_NAMES = ("f1", "f3")  # The SAVE'd scalars, in the kernel's array.
_ssv = np.zeros(len(SSV_NAMES), dtype=np.float64)  # Reused at each call.
# The kernel's work arrays, rows XFRAC, RATE, UTOT (index 0 unused), allocated once, so that the kernel allocates
# nothing and compiles without reference counting (docs/conventions.md, Numba); the kernel zeroes them at each call, as
# the plain code's np.zeros does.
WK_XFRAC, WK_RATE, WK_UTOT = 0, 1, 2
_wk = np.zeros((3, max(NELEM, NRXNS) + 1), dtype=np.float64)


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def rates_comp_sums(xfrac: np.ndarray) -> tuple:
    """The composition sums of loop 10 (Fortran lines 320–330).

    ZNUC(I)**1.58D0 is the precomputed ZNUC158 (above); ZNUC(I)**2 is the product gfortran computes (line 329).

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


def rates_fprf(efmkt: float) -> float:
    """Salpeter's degeneracy factor F'/F from E_F/kT (Fortran lines 382–392).

    DEGD**2 to DEGD**6 as gfortran multiplies them (x3 = x2*x, x4 = x2*x2, x5 = x3*x2, x6 = x3*x3); the comparison
    with 1.E-2 is single precision, as in the Fortran.

    Parameters
    ----------
    efmkt : float
        The Fermi energy over kT.

    Returns
    -------
    float
        F'/F: 1 below 0.01, 0 from log10(E_F/kT) = 1.5, the polynomial in between.

    """
    if efmkt <= _SP_1EM2:
        return 1.0
    degd = math.log10(efmkt)
    if degd >= 1.5:
        return 0.0
    degd2 = degd * degd
    degd3 = degd2 * degd
    return (0.75793 - 0.54621 * degd - 0.30964 * degd2 + 0.12535 * degd3 + 0.1203 * (degd2 * degd2)
            - 0.012857 * (degd3 * degd2) - 0.014768 * (degd3 * degd3))


def rates_screen(tm1: float, xxl6: float, xxl8: float, xtr: float, amu: float, zbar: float, z58: float, z28: float,
                 z33: float, weakscreening: float, utot: np.ndarray) -> None:
    """The screening factor of each reaction, weak, intermediate, or strong (loop 30, Fortran lines 430–458).

    Parameters
    ----------
    tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33 : float
        The plasma quantities of Fortran lines 420–429 (TM1 = XXL*ZCURL, ...).
    weakscreening : float
        nmlpar_mod.weakscreening (a namelist setting, passed in).
    utot : np.ndarray, shape: `(NRXNS + 1,)`, dtype: ``float64``
        Filled in place: UTOT(1..13), the exponent of the screening factor.

    """
    for i in range(1, NRXNS + 1):
        uwk = tm1 * ZPRD[i]
        if uwk <= weakscreening:
            utot[i] = uwk
        else:
            uint = 0.38 * xxl8 * xtr * Z86[i] / (amu * z58 * z28)
            if uwk <= 2.0:
                utot[i] = uint
            else:
                ustr = 0.624 * z33 * xxl6 * (Z53[i] + 0.316 * z33 * Z43[i] + 0.737 * Z23[i] / (zbar * xxl6))
                if ustr < uint or uwk >= 5.0:
                    utot[i] = ustr
                else:
                    utot[i] = uint


def rates_r1(i: int, t9m23: float, t9m13: float, t9p13: float, t9p23: float, t9: float, qs0e: np.ndarray,
             qqs0ee: np.ndarray) -> float:
    """The S-factor polynomial of reaction i (Fortran lines 490–491, and QRBE7 at 536–537 for i = 8).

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
    return (t9m23 + Q1[i] * t9m13 + qs0e[i] * (Q2[i] + Q3[i] * t9p13)
            + qqs0ee[i] * (Q4[i] * t9p23 + Q5[i] * t9))


# inline='always': compiled into the calling kernel (a hot chain's small function).
_rates_comp_sums_nb = accel.njit(inline='always')(rates_comp_sums)
_rates_fprf_nb = accel.njit(inline='always')(rates_fprf)
_rates_screen_nb = accel.njit(inline='always')(rates_screen)
_rates_r1_nb = accel.njit(inline='always')(rates_r1)


def rates(dl: float, tl: float, x: float, y: float, xhe3: float, xc12: float, xc13: float, xn14: float, xo16: float,
          xo18: float, iu: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray,
          hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr9: np.ndarray, hr10: np.ndarray, hr11: np.ndarray,
          hr12: np.ndarray, hr13: np.ndarray, hf1: np.ndarray, hf2: np.ndarray) -> None:
    """Nuclear reaction rates at shell iu: the 13 rates (pp chain, CNO,
    alpha captures) with weak, intermediate or strong screening, times
    C21, and the branching fractions of N15+p (hf1) and Be7 (hf2).

    Translates: rates.f#RATES (7be4133)

    Arguments: log10 rho (dl), log10 T (tl), the mass fractions x ... xo18,
    the shell index iu. Arrays changed in place: hr1 ... hr13, hf1, hf2
    (element iu). Nothing is returned.

    """

    global f1, f3
    if accel.USE_NUMBA:
        ssv = state_in()
        _rates_nb(dl, tl, x, y, xhe3, xc12, xc13, xn14, xo16, xo18, iu, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9,
                  hr10, hr11, hr12, hr13, hf1, hf2, ssv, *kernel_args())
        state_out(ssv)
        return
    c = constants_mod
    cr = cross_mod
    nml = nmlpar_mod
    xfrac = np.zeros(NELEM + 1)
    rate = np.zeros(NRXNS + 1)
    utot = np.zeros(NRXNS + 1)

    # Mass fractions of the 13 isotopes (Fortran lines 287–299).
    xfrac[1] = 0.0
    xfrac[2] = x
    xfrac[3] = 0.0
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

    # Composition sums: 1/mu_I, 1/mu_e, and the sums for screening (Fortran
    # lines 320–330). ZNUC(I)**1.58D0 is the precomputed ZNUC158 (above);
    # ZNUC(I)**2 is the product gfortran computes (Fortran lines 328–329).
    amu, emu, xtr, zet = rates_comp_sums(xfrac)

    # Fortran lines 339–344.
    rwe = math.exp(c.cln * dl) * emu
    dd = dl

    # Below TCUT(1): no burning (Fortran lines 346–351).
    if tl <= nml.tcut[1]:
        for i in range(1, NRXNS + 1):
            rate[i] = 0.0
        # go to 200; f1, f3 keep the previous call's values.
    else:
        # Fortran lines 356–365.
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

        # Electron degeneracy, for Salpeter's screening (Fortran lines
        # 380–392).
        pfmc2 = 1.017677e-4 * rwe**c.cc23
        efmkt = 5.92986 * t9m1 * (math.sqrt(1.0 + pfmc2) - 1.0)
        fprf = rates_fprf(efmkt)

        # Screening (Fortran lines 420–458).
        xxl = 5.9426e-6 * t9m32 * math.sqrt(rho * amu)
        xxl6 = xxl**c.cc23
        xxl8 = xxl**0.86
        zcurl = math.sqrt((zet + fprf * emu) / amu)
        zbar = emu / amu
        z58 = zcurl**0.58
        z28 = zbar**0.28
        z33 = zbar**c.cc13
        tm1 = xxl * zcurl
        rates_screen(tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, nml.weakscreening, utot)

        # No hydrogen: no pp or CNO rates (Fortran lines 464–470).
        nz = 1
        if x == 0.0:
            f1 = 0.0
            f3 = 0.0
        else:
            nz = 8

            # Reactions 1-7 (Fortran lines 486–495).
            for i in range(1, 8):
                r1 = rates_r1(i, t9m23, t9m13, t9p13, t9p23, t9, cr.qs0e, cr.qqs0ee)
                # EXP: libmvec's vector exp for I = 1-6, the scalar exp for
                # I = 7 (loop 40 vectorized; Fortran line 492).
                vexp = libmvec.exp if libmvec.vector_loop(1, 7, i) else math.exp
                rate[i] = rho * r1 * vexp(Q6[i] * t9m13 + Q7[i]
                                          + (Q8[i] * t9) * (Q8[i] * t9) + utot[i])
                rate[i] = rate[i] * nml.sstandard[i]
                if rate[i] < _SP_1EM30:
                    rate[i] = 0.0

            # Be7: electron and proton capture (Fortran lines 525–561).
            be7electron = (1.752e-10 * t9m12
                           * (1.0 + 0.004 * (1000.0 * t9 - 16.0)))
            be7electron = be7electron * emu * nml.sstandard[15]
            temp3 = -10.2625 * t9m13
            be7proton = 3.128813e+5 * x * nml.sstandard[16] * math.exp(temp3)
            qrbe7 = rates_r1(8, t9m23, t9m13, t9p13, t9p23, t9, cr.qs0e, cr.qqs0ee)
            be7proton = be7proton * qrbe7
            # Question (see the page): Be7+p's own screening constants,
            # with no strong branch.
            zprdbe7p = 4.0
            z86be7p = 5.7790
            uwk = tm1 * zprdbe7p
            if uwk <= nml.weakscreening:
                utotbe7p = uwk
            else:
                uint = 0.38 * xxl8 * xtr * z86be7p / (amu * z58 * z28)
                utotbe7p = uint
            be7proton = be7proton * math.exp(utotbe7p)
            camube7 = rho * 8.584981e+22
            be7proton = camube7 * be7proton
            be7electron = camube7 * be7electron
            f1 = be7electron / (be7electron + be7proton)

            # N15+p: the (p,gamma) and (p,alpha) branches (Fortran lines
            # 586–599).
            o16gamma = (t9m23 + 0.0273016 * t9m13 + 0.14374
                        + 0.027490 * t9p13 + 6.14685 * t9p23 + 2.98940 * t9)
            o16gamma = o16gamma * 64 * cr.fo16
            c12alpha = (t9m23 + 0.0273016 * t9m13 + 2.01186
                        + 0.384763 * t9p13 + 17.0579 * t9p23 + 8.29580 * t9)
            c12alpha = c12alpha * 67500 * cr.fc12
            f3 = c12alpha / (c12alpha + o16gamma)
            f4 = 1.0 - f3  # noqa: F841  (unused in the Fortran too)

        # label 50 (Fortran lines 601–603).
        for i in range(nz, NRXNS + 1):
            rate[i] = 0.0

        # Alpha captures, above TCUT(4) (Fortran line 612).
        if tl >= nml.tcut[4]:
            # C13(alpha,n)O16 (Fortran lines 614–621).
            r1 = t9m23 + 0.0129 * t9m13 + 2.04 + 0.184 * t9p13
            a1 = 6.77e15 * math.exp(-32.329 * t9m13 - (t9 / 1.284) * (t9 / 1.284))
            a2 = 3.82e5 * math.exp(-9.373 * t9m1)
            a3 = 1.41e6 * math.exp(-11.873 * t9m1)
            a4 = 2.00e9 * math.exp(-20.409 * t9m1)
            a5 = 2.92e9 * math.exp(-29.283 * t9m1)
            rate[8] = 1.157126e22 * rho * math.exp(utot[8]) * (
                a1 * r1 + t9m32 * (a2 + a3 + a4 + a5))

            # C12(alpha,gamma)O16 (Fortran lines 623–630).
            r1 = 1.0 / (1.0 + 0.0489 * t9m23)
            r2 = 1.0 / (1.0 + 0.2654 * t9m23)
            a1 = t9m2 * math.exp(-32.120 * t9m13)
            a2 = 1.04e8 * (r1 * r1) * math.exp(-((t9 / 3.496) * (t9 / 3.496)))
            a3 = 1.76e8 * (r2 * r2)
            a4 = 1.25e3 * t9m32 * math.exp(-27.499 * t9m1)
            a5 = 1.43e-2 * (((t9 * t9) * t9) * (t9 * t9)) * math.exp(-15.541 * t9m1)
            rate[10] = 1.25388e22 * rho * math.exp(utot[10]) * (
                a1 * (a2 + a3) + a4 + a5)

            # N14(alpha,gamma)F18, F18 => O18 + e+ + nu (Fortran lines
            # 632–638).
            r1 = (t9m23 + 0.012 * t9m13 + 1.45 + 0.177 * t9p13
                  + 1.97 * t9p23 + 0.406 * t9)
            a1 = 7.78e9 * math.exp(-36.031 * t9m13 - (t9 / 0.881) * (t9 / 0.881))
            a2 = t9m32 * 2.36e-10 * math.exp(-2.798 * t9m1)
            a3 = t9m32 * 2.03 * math.exp(-5.054 * t9m1)
            a4 = t9m23 * 1.15e4 * math.exp(-12.310 * t9m1)
            rate[11] = 1.07452e22 * rho * math.exp(utot[11]) * (
                a1 * r1 + a2 + a3 + a4)

            # Triple alpha (Fortran lines 640–641).
            rate[12] = (1.565315e21 * (rho * rho) * t9m1 * t9m2 * 2.79e-8
                        * math.exp(-4.4027 * t9m1 + utot[12]))

        # label 100 (Fortran lines 642–648).
        rate[9] = 0.0
        rate[13] = 0.0
        # Question (see the page): a second, much higher cut to zero.
        for i in range(1, NRXNS + 1):
            if rate[i] <= _SP_1EM5:
                rate[i] = 0.0

    # label 200: the rates in output units (Fortran lines 658–672).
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


# --- The kernel -----------------------------------------------------------------------------------------------------


def state_in() -> np.ndarray:
    """The SAVE'd scalars F1, F3 in the array the kernel takes.

    Returns
    -------
    np.ndarray, shape: `(2,)`, dtype: ``float64``
        f1, f3 (the module's own array, reused at each call).

    """
    _ssv[0] = f1
    _ssv[1] = f3
    return _ssv


def state_out(ssv: np.ndarray) -> None:
    """The SAVE'd scalars F1, F3 back from the kernel's array.

    Parameters
    ----------
    ssv : np.ndarray, shape: `(2,)`, dtype: ``float64``
        f1, f3, as the kernel left them.

    """
    global f1, f3
    f1 = float(ssv[0])
    f3 = float(ssv[1])


def kernel_args() -> tuple:
    """The module variables `_rates_nb` takes after ssv, in its order (namelist and run-time values as arguments).

    Returns
    -------
    tuple
        cross_mod.qqs0ee, qs0e (arrays), nmlpar_mod.sstandard, tcut (arrays), constants_mod.cc13, cc23, cln,
        cross_mod.fc12, fo16, nmlpar_mod.weakscreening (floats), and the kernel's work array `_wk`.

    """
    c = constants_mod
    return (cross_mod.qqs0ee, cross_mod.qs0e, nmlpar_mod.sstandard, nmlpar_mod.tcut, c.cc13, c.cc23, c.cln,
            cross_mod.fc12, cross_mod.fo16, nmlpar_mod.weakscreening, _wk)


@accel.njit(_nrt=False)
def _rates_nb(dl: float, tl: float, x: float, y: float, xhe3: float, xc12: float, xc13: float, xn14: float,
              xo16: float, xo18: float, iu: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray,
              hr5: np.ndarray, hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr9: np.ndarray, hr10: np.ndarray,
              hr11: np.ndarray, hr12: np.ndarray, hr13: np.ndarray, hf1: np.ndarray, hf2: np.ndarray,
              ssv: np.ndarray, qqs0ee: np.ndarray, qs0e: np.ndarray, sstandard: np.ndarray, tcut: np.ndarray,
              cc13: float, cc23: float, cln: float, fc12: float, fo16: float, weakscreening: float,
              wk: np.ndarray) -> None:
    """rates's kernel: the plain body's operations, compiled (loop 40's EXP through libmvec's exp_nb).

    Parameters
    ----------
    dl, tl, x, y, xhe3, xc12, xc13, xn14, xo16, xo18 : float
        The arguments DL ... XO18 (log10 rho, log10 T, the mass fractions).
    iu : int
        The shell, the element of the output arrays set.
    hr1 ... hr13, hf1, hf2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rates and branching fractions; element iu set in place.
    ssv : np.ndarray, shape: `(2,)`, dtype: ``float64``
        The SAVE'd F1, F3 (state_in), read and set in place.
    qqs0ee, qs0e : np.ndarray, shape: `(9,)`, dtype: ``float64``
        cross_mod's S-factor scalings (index 0 unused).
    sstandard : np.ndarray, dtype: ``float64``
        nmlpar_mod.sstandard, the rate multipliers.
    tcut : np.ndarray, shape: `(6,)`, dtype: ``float64``
        nmlpar_mod.tcut, the temperature cuts.
    cc13, cc23, cln : float
        constants_mod's 1/3, 2/3, ln 10.
    fc12, fo16 : float
        cross_mod's N15+p branch factors.
    weakscreening : float
        nmlpar_mod.weakscreening.
    wk : np.ndarray, shape: `(3, max(NELEM, NRXNS) + 1)`, dtype: ``float64``
        The work array `_wk`: rows XFRAC, RATE, UTOT, zeroed here.

    """
    f1 = ssv[0]
    f3 = ssv[1]
    xfrac = wk[WK_XFRAC]
    rate = wk[WK_RATE]
    utot = wk[WK_UTOT]
    for i in range(wk.shape[1]):  # as np.zeros: the plain code's fresh arrays
        xfrac[i] = 0.0
        rate[i] = 0.0
        utot[i] = 0.0

    # Mass fractions of the 13 isotopes (Fortran lines 287–299).
    xfrac[1] = 0.0
    xfrac[2] = x
    xfrac[3] = 0.0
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

    # Composition sums: 1/mu_I, 1/mu_e, and the sums for screening (Fortran
    # lines 320–330). ZNUC(I)**1.58D0 is the precomputed ZNUC158 (above);
    # ZNUC(I)**2 is the product gfortran computes (Fortran lines 328–329).
    amu, emu, xtr, zet = _rates_comp_sums_nb(xfrac)

    # Fortran lines 339–344.
    rwe = math.exp(cln * dl) * emu
    dd = dl

    # Below TCUT(1): no burning (Fortran lines 346–351).
    if tl <= tcut[1]:
        for i in range(1, NRXNS + 1):
            rate[i] = 0.0
        # go to 200; f1, f3 keep the previous call's values (ssv).
    else:
        # Fortran lines 356–365.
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

        # Electron degeneracy, for Salpeter's screening (Fortran lines
        # 380–392).
        pfmc2 = 1.017677e-4 * rwe**cc23
        efmkt = 5.92986 * t9m1 * (math.sqrt(1.0 + pfmc2) - 1.0)
        fprf = _rates_fprf_nb(efmkt)

        # Screening (Fortran lines 420–458).
        xxl = 5.9426e-6 * t9m32 * math.sqrt(rho * amu)
        xxl6 = xxl**cc23
        xxl8 = xxl**0.86
        zcurl = math.sqrt((zet + fprf * emu) / amu)
        zbar = emu / amu
        z58 = zcurl**0.58
        z28 = zbar**0.28
        z33 = zbar**cc13
        tm1 = xxl * zcurl
        _rates_screen_nb(tm1, xxl6, xxl8, xtr, amu, zbar, z58, z28, z33, weakscreening, utot)

        # No hydrogen: no pp or CNO rates (Fortran lines 464–470).
        nz = 1
        if x == 0.0:
            f1 = 0.0
            f3 = 0.0
        else:
            nz = 8

            # Reactions 1-7 (Fortran lines 486–495).
            for i in range(1, 8):
                r1 = _rates_r1_nb(i, t9m23, t9m13, t9p13, t9p23, t9, qs0e, qqs0ee)
                # EXP: libmvec's vector exp for I = 1-6, the scalar exp for
                # I = 7 (loop 40 vectorized; Fortran line 492).
                arg = Q6[i] * t9m13 + Q7[i] + (Q8[i] * t9) * (Q8[i] * t9) + utot[i]
                if libmvec.vector_loop_nb(1, 7, i):
                    rate[i] = rho * r1 * libmvec.exp_nb(arg)
                else:
                    rate[i] = rho * r1 * math.exp(arg)
                rate[i] = rate[i] * sstandard[i]
                if rate[i] < _SP_1EM30:
                    rate[i] = 0.0

            # Be7: electron and proton capture (Fortran lines 525–561).
            be7electron = (1.752e-10 * t9m12
                           * (1.0 + 0.004 * (1000.0 * t9 - 16.0)))
            be7electron = be7electron * emu * sstandard[15]
            temp3 = -10.2625 * t9m13
            be7proton = 3.128813e+5 * x * sstandard[16] * math.exp(temp3)
            qrbe7 = _rates_r1_nb(8, t9m23, t9m13, t9p13, t9p23, t9, qs0e, qqs0ee)
            be7proton = be7proton * qrbe7
            # Question (see the page): Be7+p's own screening constants,
            # with no strong branch.
            zprdbe7p = 4.0
            z86be7p = 5.7790
            uwk = tm1 * zprdbe7p
            if uwk <= weakscreening:
                utotbe7p = uwk
            else:
                uint = 0.38 * xxl8 * xtr * z86be7p / (amu * z58 * z28)
                utotbe7p = uint
            be7proton = be7proton * math.exp(utotbe7p)
            camube7 = rho * 8.584981e+22
            be7proton = camube7 * be7proton
            be7electron = camube7 * be7electron
            f1 = be7electron / (be7electron + be7proton)

            # N15+p: the (p,gamma) and (p,alpha) branches (Fortran lines
            # 586–599).
            o16gamma = (t9m23 + 0.0273016 * t9m13 + 0.14374
                        + 0.027490 * t9p13 + 6.14685 * t9p23 + 2.98940 * t9)
            o16gamma = o16gamma * 64 * fo16
            c12alpha = (t9m23 + 0.0273016 * t9m13 + 2.01186
                        + 0.384763 * t9p13 + 17.0579 * t9p23 + 8.29580 * t9)
            c12alpha = c12alpha * 67500 * fc12
            f3 = c12alpha / (c12alpha + o16gamma)
            f4 = 1.0 - f3  # noqa: F841  (unused in the Fortran too)

        # label 50 (Fortran lines 601–603).
        for i in range(nz, NRXNS + 1):
            rate[i] = 0.0

        # Alpha captures, above TCUT(4) (Fortran line 612).
        if tl >= tcut[4]:
            # C13(alpha,n)O16 (Fortran lines 614–621).
            r1 = t9m23 + 0.0129 * t9m13 + 2.04 + 0.184 * t9p13
            a1 = 6.77e15 * math.exp(-32.329 * t9m13 - (t9 / 1.284) * (t9 / 1.284))
            a2 = 3.82e5 * math.exp(-9.373 * t9m1)
            a3 = 1.41e6 * math.exp(-11.873 * t9m1)
            a4 = 2.00e9 * math.exp(-20.409 * t9m1)
            a5 = 2.92e9 * math.exp(-29.283 * t9m1)
            rate[8] = 1.157126e22 * rho * math.exp(utot[8]) * (
                a1 * r1 + t9m32 * (a2 + a3 + a4 + a5))

            # C12(alpha,gamma)O16 (Fortran lines 623–630).
            r1 = 1.0 / (1.0 + 0.0489 * t9m23)
            r2 = 1.0 / (1.0 + 0.2654 * t9m23)
            a1 = t9m2 * math.exp(-32.120 * t9m13)
            a2 = 1.04e8 * (r1 * r1) * math.exp(-((t9 / 3.496) * (t9 / 3.496)))
            a3 = 1.76e8 * (r2 * r2)
            a4 = 1.25e3 * t9m32 * math.exp(-27.499 * t9m1)
            a5 = 1.43e-2 * (((t9 * t9) * t9) * (t9 * t9)) * math.exp(-15.541 * t9m1)
            rate[10] = 1.25388e22 * rho * math.exp(utot[10]) * (
                a1 * (a2 + a3) + a4 + a5)

            # N14(alpha,gamma)F18, F18 => O18 + e+ + nu (Fortran lines
            # 632–638).
            r1 = (t9m23 + 0.012 * t9m13 + 1.45 + 0.177 * t9p13
                  + 1.97 * t9p23 + 0.406 * t9)
            a1 = 7.78e9 * math.exp(-36.031 * t9m13 - (t9 / 0.881) * (t9 / 0.881))
            a2 = t9m32 * 2.36e-10 * math.exp(-2.798 * t9m1)
            a3 = t9m32 * 2.03 * math.exp(-5.054 * t9m1)
            a4 = t9m23 * 1.15e4 * math.exp(-12.310 * t9m1)
            rate[11] = 1.07452e22 * rho * math.exp(utot[11]) * (
                a1 * r1 + a2 + a3 + a4)

            # Triple alpha (Fortran lines 640–641).
            rate[12] = (1.565315e21 * (rho * rho) * t9m1 * t9m2 * 2.79e-8
                        * math.exp(-4.4027 * t9m1 + utot[12]))

        # label 100 (Fortran lines 642–648).
        rate[9] = 0.0
        rate[13] = 0.0
        # Question (see the page): a second, much higher cut to zero.
        for i in range(1, NRXNS + 1):
            if rate[i] <= _SP_1EM5:
                rate[i] = 0.0

    # label 200: the rates in output units (Fortran lines 658–672).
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
    ssv[0] = f1
    ssv[1] = f3
