"""Python version of shape.f (YREC 7be4133): the distortion of each shell
of a rotating star (Radau's eta_2 and the characteristic radius r_0)."""

import math
import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec._translated.rotation import errmom_mod
from pyrec._translated.io import nmlpar_mod

# The values the rotation kernels (shape, momi, solid, wczimp, getrot) read from the modules, passed as two arrays
# (a kernel reads a module's value as a constant frozen at compile time): RP the reals, IP the integers and flags.
(RP_CLN, RP_CGL, RP_C4PI3L, RP_CC13, RP_CC23, RP_ACFPFT, RP_WALPCZ, RP_SAGE, RP_TDISK, RP_PDISK, RP_TOLERI, RP_C4PI,
 RP_C4PIL) = range(13)
IP_ITFP1, IP_ITFP2, IP_IMPJMOD, IP_LSOLID, IP_LDISK = range(5)


def rot_params() -> tuple[np.ndarray, np.ndarray]:
    """The arrays RP and IP of the rotation kernels, from the modules as they stand (read at each call)."""
    c = constants_mod
    n = nmlpar_mod
    rp = np.array([c.cln, c.cgl, c.c4pi3l, c.cc13, c.cc23, n.acfpft, n.walpcz, disk_mod.sage, n.tdisk, n.pdisk,
                   errmom_mod.toleri, c.c4pi, c.c4pil], dtype=np.float64)
    ip = np.array([n.itfp1, n.itfp2, n.impjmod, int(bool(n.lsolid)), int(bool(n.ldisk))], dtype=np.int64)
    return rp, ip


def _deta(dr, rho, rhobar, eta, r):
    """One Runge-Kutta increment of Radau's equation over dr, at radius r."""

    return dr * (6.0 - 6.0 * rho * (eta + 1.0) / rhobar
                 - eta * (eta - 1.0)) / r


def shape(hd: np.ndarray, hr: np.ndarray, hs: np.ndarray, jstart: int, jend: int, omega: np.ndarray, eta2: np.ndarray,
          r0: np.ndarray) -> None:
    """For shells jstart..jend: integrate Radau's equation outward for
    eta_2, solve for the characteristic radius r_0 (the shell's radius
    being r_0 (1 - A P_2)) by Newton's method, and iterate the two.

    Translates: shape.f#SHAPE (7be4133)

    Arguments: hd, hr, hs (log rho, log r, log m, cgs); jstart, jend;
    omega (angular velocity per shell); eta2 and r0, changed in place
    (when jstart > 1, eta2[jstart-1] and r0[jstart-1] are read as the
    starting values). None is returned.

    """

    rp, ip = rot_params()
    (_shape_nb if accel.USE_NUMBA else shape_core)(hd, hr, hs, jstart, jend, omega, eta2, r0, rp, ip)


def shape_core(hd: np.ndarray, hr: np.ndarray, hs: np.ndarray, jstart: int, jend: int, omega: np.ndarray,
               eta2: np.ndarray, r0: np.ndarray, rp: np.ndarray, ip: np.ndarray) -> None:
    """SHAPE's loops, as shape, with the module values in RP and IP (rot_params), so that the same source compiles
    as a kernel (`_shape_nb`, also called from SOLID's kernel).

    Translates: shape.f#SHAPE (7be4133)

    """

    cln = rp[RP_CLN]
    c4pi3l = rp[RP_C4PI3L]
    cc13 = rp[RP_CC13]
    acfpft = rp[RP_ACFPFT]
    itfp1 = ip[IP_ITFP1]
    itfp2 = ip[IP_ITFP2]

    # The constants of the r_0 relation (Fortran lines 46–51).
    cg = math.exp(cln * rp[RP_CGL])
    c1 = 0.6
    c2 = 2.0 / 3.5e1
    c3 = 3.0 * c1
    c4 = 4.0 * c2
    jbegin = jstart

    if jstart == 1:
        # The first shell: eta_2 from its leading term near the centre
        # (Fortran lines 52–60).
        # Suspected bug (see the page): the factor 6 should be 6/7.
        rhobar = math.exp(cln * (hs[1] - c4pi3l - 3.0 * hr[1]))
        rphi = math.exp(cln * hr[1])
        rho = math.exp(cln * hd[1])
        eta2[1] = 6.0 * (1.0 - rho / rhobar)

        # Newton's method for r_0 at the first shell (Fortran lines 61–73).
        gm = cg * math.exp(cln * hs[1])
        rphi3 = (rphi * rphi * rphi)
        r03 = rphi3
        fact = 5.0 * cc13 * (omega[1] * omega[1]) / (gm * (2.0 + eta2[1]))
        # Question (see the page): silent non-convergence.
        for j in range(1, itfp2 + 1):
            a = fact * r03
            delr03 = ((rphi3 - r03 * (1.0 + c1 * (a * a) - c2 * (a * a * a)))
                      / (1.0 + c3 * (a * a) - c4 * (a * a * a)))
            r03 = r03 + delr03
            # Suspected bug (see the page): compared with ACFPFT, not its
            # cube root.
            if abs(delr03 / r03) <= acfpft:
                break
        r0[1] = r03 ** cc13  # label 20

        # The values at the previous shell (Fortran lines 74–83).
        if jend == 1:
            return
        rhobp = rhobar
        rphip = rphi
        rhop = rho
        jbegin = 2
    else:
        rhobp = math.exp(cln * (hs[jstart - 1] - c4pi3l
                                  - 3.0 * hr[jstart - 1]))
        rphip = math.exp(cln * hr[jstart - 1])
        rhop = math.exp(cln * hd[jstart - 1])

    for i in range(jbegin, jend + 1):

        # The shell's values (Fortran lines 86–89).
        rhobar = math.exp(cln * (hs[i] - c4pi3l - 3.0 * hr[i]))
        rho = math.exp(cln * hd[i])
        rphi = math.exp(cln * hr[i])
        gm = cg * math.exp(cln * hs[i])

        # Runge-Kutta step in the volume radius (Fortran lines 90–118).
        dr = rphi - rphip
        deta1 = _deta(dr, rhop, rhobp, eta2[i - 1], rphip)
        rhoa = 0.5 * (rho + rhop)
        rhoba = 0.5 * (rhobar + rhobp)
        etaa = eta2[i - 1] + 0.5 * deta1
        rphia = rphip + 0.5 * dr
        deta2 = _deta(dr, rhoa, rhoba, etaa, rphia)
        etaa = eta2[i - 1] + 0.5 * deta2
        deta3 = _deta(dr, rhoa, rhoba, etaa, rphia)
        etaa = eta2[i - 1] + deta3
        deta4 = _deta(dr, rho, rhobar, etaa, rphi)
        eta2[i] = eta2[i - 1] + cc13 * (0.5 * deta1 + deta2 + deta3
                                          + 0.5 * deta4)

        # Iterate between eta_2 and r_0 (Fortran lines 119–163).
        rphi3 = (rphi * rphi * rphi)
        r03 = rphi3
        r0est = rphi
        acc = acfpft ** cc13
        for k in range(1, itfp1 + 1):
            fact = 5.0 * cc13 * (omega[i] * omega[i]) / (gm * (2.0 + eta2[i]))
            for j in range(1, itfp2 + 1):
                a = fact * r03
                delr03 = ((rphi3 - r03 * (1.0 + c1 * (a * a) - c2 * (a * a * a)))
                          / (1.0 + c3 * (a * a) - c4 * (a * a * a)))
                r03 = r03 + delr03
                # Suspected bug (see the page): compared with ACFPFT, not
                # its cube root.
                if abs(delr03 / r03) < acfpft:
                    break
            r0[i] = r03 ** cc13  # label 50
            err = r0[i] - r0est
            # Question (see the page): the two tolerance tests use one ACC.
            if abs(err) / r0[i] <= acc:
                break

            # Runge-Kutta step again, in r_0 (Fortran lines 141–162).
            # Question (see the page): RHOA, RHOBA are the first pass's.
            eta2t = eta2[i]
            dr = r0[i] - r0[i - 1]
            deta1 = _deta(dr, rhop, rhobp, eta2[i - 1], r0[i - 1])
            etaa = eta2[i - 1] + 0.5 * deta1
            r0a = r0[i - 1] + 0.5 * dr
            deta2 = _deta(dr, rhoa, rhoba, etaa, r0a)
            etaa = eta2[i - 1] + 0.5 * deta2
            deta3 = _deta(dr, rhoa, rhoba, etaa, r0a)
            etaa = eta2[i - 1] + deta3
            deta4 = _deta(dr, rho, rhobar, etaa, r0[i])
            eta2[i] = eta2[i - 1] + cc13 * (0.5 * deta1 + deta2 + deta3
                                              + 0.5 * deta4)
            err = eta2t - eta2[i]
            if abs(err) <= acc:
                break
            r0est = r0[i]

        # label 70: the values for the next shell (Fortran lines 163–166).
        rhop = rho
        rhobp = rhobar
        rphip = rphi


_deta_nb = accel.njit(_deta)
_shape_nb = accel.njit_as(shape_core, _deta=_deta_nb)
