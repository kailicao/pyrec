"""Python version of vcirc.f (YREC 7be4133): the velocities of the
rotational mixing processes (meridional circulation, the GSF instability,
secular and dynamical shear) at each interface of a radiative region."""

import math
from collections import namedtuple

import numpy as np

from pyrec_oop import accel
from pyrec_oop.io import constants_mod
from pyrec_oop.rotation import difad2_mod
from pyrec_oop.rotation import difad3_mod
from pyrec_oop.io import dimensions_mod
from pyrec_oop.rotation import egridder_mod
from pyrec_oop.solver import intvar_mod
from pyrec_oop.utilities import libmvec
from pyrec_oop.rotation import mdphy_mod
from pyrec_oop.io import nmlpar_mod
from pyrec_oop.rotation import oldrot2_mod
from pyrec_oop.rotation import quadd_mod
from pyrec_oop.rotation import quadru_mod
from pyrec_oop.rotation import taukh_mod
from pyrec_oop.rotation import temp2_mod
from pyrec_oop.rotation import vfact_mod

JSON = dimensions_mod.json

# Local arrays kept between calls (SAVE): the midpoint values (formerly
# COMMON/INTVR2/), VMU of the previous iteration (formerly COMMON/PREVMU/)
# and VMU2.
viscmi = np.zeros(JSON + 1)
thdifmi = np.zeros(JSON + 1)
amumi = np.zeros(JSON + 1)
wm = np.zeros(JSON + 1)
vmup = np.zeros(JSON + 1)
vmu2 = np.zeros(JSON + 1)

# The speed of light. Suspected bug (see the page): its DATA statement is
# commented out, so the Fortran's CC is undefined; 0.0 stands for it here
# (TKHS is then zero, and the division by it gives an infinity or a NaN, as
# NumPy's values and the kernel do; the suite's five cases with IMU = 3 are
# byte-identical to the Fortran's with it).
CC = 0.0


def _interp4(f: np.ndarray, faci: np.ndarray, i: int, j0: int, vec: bool) -> float:
    """4-point Lagrangian interpolation in the logarithm of f, from shells
    j0..j0+3 with the weights FACI(1..4, I): with libmvec's EXP and LOG
    where vec (the vector lanes of the vectorized loop DO 20), the scalar
    functions otherwise (its odd last iteration, and the two end
    interfaces)."""

    if vec:
        return _vexp(_vlog(f[j0]) * faci[1, i]
                     + _vlog(f[j0 + 1]) * faci[2, i]
                     + _vlog(f[j0 + 2]) * faci[3, i]
                     + _vlog(f[j0 + 3]) * faci[4, i])
    return math.exp(math.log(f[j0]) * faci[1, i]
                    + math.log(f[j0 + 1]) * faci[2, i]
                    + math.log(f[j0 + 2]) * faci[3, i]
                    + math.log(f[j0 + 3]) * faci[4, i])


def vcirc(hr: np.ndarray, hru: np.ndarray, imin: int, imax: int, it: int, lcz: np.ndarray, m: int, omega: np.ndarray,
          ldo: bool, qwlnr: np.ndarray, qwrmax: np.ndarray, hv: np.ndarray, cltot: float, dt: float, hp: np.ndarray,
          faci: np.ndarray) -> bool:
    """Estimate the velocities of meridional circulation, the GSF
    instability and secular and dynamical shear at each radiative
    interface imin..imax (between shells i-1 and i), inhibited by mu
    gradients and scaled by the user's factors; their sum hv sets the
    diffusion coefficient for angular momentum and mixing.

    Translates: vcirc.f#VCIRC (7be4133)

    Arguments: log r hr and r hru, the range imin..imax, the iteration it,
    the convective flags lcz, the number of shells m, omega, ldo (set),
    the shear qwlnr and its dynamical limit qwrmax, hv (filled in place),
    the total luminosity cltot, the time step dt, log P hp, and the
    interpolation weights faci[1..4, i]. The velocities also go to
    temp2_mod, difad2_mod, difad3_mod and quadd_mod.rat.

    Returns ldo: True if any hv is positive.

    """

    # The kernel serves IMU = 3 too (Dec 3, 2026; it had stayed plain for the undefined CC, above).
    if accel.USE_NUMBA:
        ldo, nev = _vcirc_nb(hr, hru, imin, imax, it, lcz, m, omega, qwlnr, qwrmax, hv, cltot, dt, hp, faci,
                             *_groups_nb(), viscmi, thdifmi, amumi, wm, vmup, vmu2, events)
    else:
        ldo, nev = vcirc_core(hr, hru, imin, imax, it, lcz, m, omega, qwlnr, qwrmax, hv, cltot, dt, hp, faci,
                              nmlpar_mod, constants_mod, temp2_mod, difad2_mod, difad3_mod, oldrot2_mod, taukh_mod,
                              vfact_mod, intvar_mod, egridder_mod, quadd_mod, quadru_mod, mdphy_mod, viscmi, thdifmi,
                              amumi, wm, vmup, vmu2, events)
    _print_events(events, nev)
    return ldo


def vcirc_core(hr: np.ndarray, hru: np.ndarray, imin: int, imax: int, it: int, lcz: np.ndarray, m: int,
               omega: np.ndarray, qwlnr: np.ndarray, qwrmax: np.ndarray, hv: np.ndarray, cltot: float, dt: float,
               hp: np.ndarray, faci: np.ndarray, n, c, t2, d2, d3, o2, tk, vf, iv, eg, qd, qu, md, viscmi: np.ndarray,
               thdifmi: np.ndarray, amumi: np.ndarray, wm: np.ndarray, vmup: np.ndarray, vmu2: np.ndarray,
               events: np.ndarray) -> tuple[bool, int]:
    """VCIRC's loops, as vcirc, with the modules it reads and writes as arguments (n: nmlpar_mod, c:
    constants_mod, t2: temp2_mod, d2: difad2_mod, d3: difad3_mod, o2: oldrot2_mod, tk: taukh_mod, vf: vfact_mod,
    iv: intvar_mod, eg: egridder_mod, qd: quadd_mod, qu: quadru_mod, md: mdphy_mod), the modules themselves on the
    plain path, namedtuples of the same values in the kernel (`_vcirc_nb`); and the SAVE'd arrays. The two lines it
    writes (FORMATs 303 and 9911) go into events, in order, which vcirc prints after it (_print_events).

    Translates: vcirc.f#VCIRC (7be4133)

    Returns (ldo, the number of events).

    """

    cln = c.cln
    rat = qd.rat
    quad = qu.quad
    gg = qu.gg
    amum = md.amum
    viscm = md.viscm
    thdifm = md.thdifm
    ves, vgsf, vss, vmu = t2.ves, t2.vgsf, t2.vss, t2.vmu
    rm = iv.rm
    nev = 0

    ldo = False

    # Store the old velocity estimates for later use (Fortran lines 136–149).
    if it > 1:
        for i in range(imin, imax + 1):  # label 5
            vmup[i] = vmu[i]
            t2.vgsf0[i] = vgsf[i]
            t2.ves0[i] = ves[i]
            t2.vss0[i] = vss[i]
        if n.ldifad:
            for i in range(imin, imax + 1):
                d2.vesa0[i] = d2.vesa[i]
                d2.vesd0[i] = d2.vesd[i]

    # Clear the velocities (Fortran lines 150–156).
    for i in range(1, m + 1):  # label 10
        hv[i] = 0.0
        ves[i] = 0.0
        vgsf[i] = 0.0
        vss[i] = 0.0
        vmu[i] = 0.0

    # Viscosity and thermal diffusivity at the interfaces, by 4-point
    # Lagrangian interpolation in their logarithms (Fortran lines 163–191).
    # First interface.
    if imin < 3:
        viscmi[2] = _interp4(viscm, faci, 2, 1, False)
        thdifmi[2] = _interp4(thdifm, faci, 2, 1, False)
        i0 = 3
    else:
        i0 = imin
    # Last interface.
    if imax == m:
        viscmi[m] = _interp4(viscm, faci, m, m - 3, False)
        thdifmi[m] = _interp4(thdifm, faci, m, m - 3, False)
        i1 = m - 1
    else:
        i1 = imax
    # General case.
    for i in range(i0, i1 + 1):  # label 20
        # gfortran -O3 vectorizes DO 20: its EXP and LOG go through libmvec
        # (libmvec.py; Fortran lines 184–191).
        vec = _vector_loop(i0, i1, i)
        viscmi[i] = _interp4(viscm, faci, i, i - 2, vec)
        thdifmi[i] = _interp4(thdifm, faci, i, i - 2, vec)

    # Linear interpolation for omega and mu (Fortran lines 193–196).
    for i in range(2, m + 1):
        amumi[i] = 0.5 * (amum[i] + amum[i - 1])
        wm[i] = 0.5 * (omega[i] + omega[i - 1])

    # Meridional circulation (Fortran lines 202–275).
    if n.ies == 2:
        # Kippenhahn & Moellenhoff (1974), restored (MHP 4/26).
        # Suspected bug (see the page): with LDIFAD, VESA, VESD, VESD2,
        # VESD3, THN and EQQCOD keep the previous call's values.
        for i in range(imin, imax + 1):  # label 30
            if lcz[i] and lcz[i - 1]:
                continue
            dr = hru[i] - hru[i - 1]
            dv = (((omega[i] * hru[i]) * (omega[i] * hru[i]))
                  - ((omega[i - 1] * hru[i - 1]) * (omega[i - 1] * hru[i - 1]))) / dr
            gmid = 0.5 * (gg[i] + gg[i - 1])
            phistd = 2.0 * c.cc23 * (wm[i] * wm[i]) * rm[i] / gmid
            phis2 = c.cc13 * (wm[i] * wm[i]) * ((hru[i] * hru[i]) / gg[i]
                                         - (hru[i - 1] * hru[i - 1]) / gg[i - 1]) / dr
            phi2 = (quad[i - 1] / gg[i - 1] - quad[i] / gg[i]) / dr
            rat[i] = (phis2 + phi2) / phistd
            # Question (see the page): overwritten at once, dropping the
            # quadrupole term.
            rat[i] = phis2 / phistd
            ves[i] = abs(vf.fact1[i] * (vf.fact2[i] * rat[i] * (wm[i] * wm[i])
                                        + tk.fact6[i] * dv))
    else:
        # Zahn (1991), with the quadrupole term of Zahn (1992).
        for i in range(imin, imax + 1):  # label 31
            if lcz[i] and lcz[i - 1]:
                continue
            ves[i] = (wm[i] * wm[i]) * (tk.fes1[i] + (wm[i] * wm[i]) * tk.fes2[i])
            dr = hru[i] - hru[i - 1]
            gmid = 0.5 * (gg[i] + gg[i - 1])
            phistd = 2.0 * c.cc23 * (wm[i] * wm[i]) * rm[i] / gmid
            phis2 = c.cc13 * (wm[i] * wm[i]) * ((hru[i] * hru[i]) / gg[i]
                                         - (hru[i - 1] * hru[i - 1]) / gg[i - 1]) / dr
            phi2 = (quad[i - 1] / gg[i - 1] - quad[i] / gg[i]) / dr
            qw = wm[i] * (omega[i] - omega[i - 1]) / dr
            rat[i] = (phis2 + phi2) / phistd
            if rat[i] < 0.0:
                # FORMAT 303, printed by vcirc (_print_events).
                _event(events, nev, 1.0, i, rat[i], phistd, phis2, phi2, quad[i], quad[i - 1], gg[i], gg[i - 1],
                       hru[i], hru[i - 1])
                nev += 1
            if not n.ldifad:
                ves[i] = abs(rat[i] * ves[i] - tk.fes3[i] * qw)
            else:
                # The d theta/dt term, and the factor 1/5 (MHP 06/02, 05/02).
                o2.thn[i] = o2.festime[i] * (o2.thm[i] * qw - o2.thp[i]) / dt
                d2.vesa[i] = 0.2 * (rat[i] * ves[i] + o2.thn[i])
                q1 = vf.fact7[i] * (wm[i] * wm[i])
                q2 = vf.fact8[i] * qw
                q0 = tk.fes3[i] * (wm[i] * wm[i])
                d2.vesd[i] = 0.2 * (q0 + q1 + q2)
                # Second- and third-order terms.
                d3.vesd2[i] = 0.2 * d3.facd2[i] * wm[i]
                d3.vesd3[i] = 0.2 * d3.facd3[i] * wm[i]
                ves[i] = (rat[i] * ves[i] + o2.thn[i]
                          + (tk.fes3[i] + vf.fact7[i]) * qw
                          + vf.fact8[i] * (((omega[i] - omega[i - 1]) / dr) * ((omega[i] - omega[i - 1]) / dr)))
                eg.eqqcod[i] = eg.qqcod[i] * wm[i]

    # Inhibition by mu gradients (Fortran lines 280–337).
    if n.imu == 3:
        # Kippenhahn & Moellenhoff (1974): fictitious mu currents that oppose
        # the circulation, restored (MHP 4/26).
        for i in range(imin, imax + 1):
            if lcz[i] and lcz[i - 1]:
                continue  # GOTO 32
            # Square root of tKH* (Kippenhahn, IAU 66, p. 23); the factor
            # of g is in FACT4.
            tkhs = math.sqrt(viscmi[i] * CC / thdifmi[i])
            qmu = (amum[i] - amum[i - 1]) / (hru[i] - hru[i - 1])
            vmu[i] = abs(n.fmu * vf.fact1[i] * vf.fact4[i] * amumi[i] * qmu
                         / tkhs)
            vmu2[i] = n.fmu * iv.hgm[i] * abs(qmu) / amumi[i] / (wm[i] * wm[i])
    else:
        # Zahn & Maeder (1998): (del - del_ad) replaced by
        # (del + del_mu - del_ad).
        # Question (see the page): convective interfaces are not skipped.
        # gfortran -O3 vectorizes this loop: its two LOGs go through
        # libmvec (libmvec.py; Fortran line 298).
        for i in range(imin, imax + 1):
            if _vector_loop(imin, imax, i):
                qmu = _vlog(amum[i]) - _vlog(amum[i - 1])
            else:
                qmu = math.log(amum[i]) - math.log(amum[i - 1])
            qp = cln * (hp[i] - hp[i - 1])
            ddel = o2.ddelm[i] + qmu / qp
            ddtest = max(o2.ddelm[i], 1.0e-3)
            ddtest2 = max(ddel, 1.0e-3)
            qqq = ddtest / ddtest2
            ves[i] = ves[i] * qqq
            if n.ldifad:
                d2.vesa[i] = d2.vesa[i] * qqq
                d2.vesd[i] = d2.vesd[i] * qqq
                d3.vesd2[i] = d3.vesd2[i] * qqq
                d3.vesd3[i] = d3.vesd3[i] * qqq
            q1 = vf.fact7[i] * (wm[i] * wm[i]) * qqq
            q0 = tk.fes3[i] * (wm[i] * wm[i]) * qqq
            dr = hru[i] - hru[i - 1]
            v2 = 0.2 * (q0 + q1) * (omega[i] - omega[i - 1]) / dr / wm[i]  # noqa: F841  (unused in the Fortran too)
            # Suspected bug (see the page): FESTIME's factor compounds over
            # SECULR's iterations; FV0 is read nowhere.
            o2.festime[i] = o2.festime[i] * qqq
            d3.fv0[i] = d3.fv0[i] * qqq

    # GSF instability: the Kippenhahn (1980) estimate. IGSF = 0: inhibited
    # by viscosity and mu gradients; 1: not inhibited; 2: by viscosity only
    # (Fortran lines 351–407).
    for i in range(imin, imax + 1):  # label 40
        if lcz[i] and lcz[i - 1]:
            continue
        if n.igsf == 2 or n.igsf == 0:
            qwrmx = 2.0 * math.sqrt(viscmi[i] / thdifmi[i]) * qwrmax[i]
            if abs(qwlnr[i]) < qwrmx:
                vgsf[i] = 0.0
                continue
            fxx = math.sqrt((abs(qwlnr[i]) - qwrmx) / qwrmx)
        else:
            fxx = 1.0
        dr = hru[i] - hru[i - 1]
        if n.igsf == 0:
            qwrmx = 2.0 * math.sqrt(iv.hgm[i] * abs(amum[i] - amum[i - 1])
                                    / dr / amumi[i])
            if abs(qwlnr[i]) < qwrmx:
                vgsf[i] = 0.0
                continue
            # Tests to avoid dividing by zero (MHP 05/02).
            qq = 1.0e-2 * qwlnr[i]
            if abs(qwrmx) < abs(qq):
                fxx2 = 1.0
            elif abs(qwrmx) < 1.0e-20:
                fxx2 = 1.0
            else:
                fxx2 = math.sqrt((abs(qwlnr[i]) - qwrmx) / qwrmx)
            fxx = min(fxx, fxx2)
        rmid = 0.5 * (hru[i] + hru[i - 1])
        dlnwdr = abs(math.log(omega[i]) - math.log(omega[i - 1])) / dr
        # If d ln(j)/dr < 0, use the larger of the two criteria; otherwise
        # only d omega/dz nonzero. The factor 1/r: all the velocities are
        # later multiplied by r.
        if omega[i] * (hru[i] * hru[i]) < omega[i - 1] * (hru[i - 1] * hru[i - 1]):
            dlnjmdr = abs(2.0 / rmid + (math.log(omega[i])
                                        - math.log(omega[i - 1])) / dr)
            fx = max(2.0 * dlnjmdr, 0.25 * dlnwdr)
            vgsf[i] = tk.fgsfk[i] * fx * thdifmi[i] * (wm[i] * wm[i]) / rmid
        else:
            vgsf[i] = 0.25 * tk.fgsfk[i] * thdifmi[i] * dlnwdr * (wm[i] * wm[i]) \
                / rmid
        vgsf[i] = abs(fxx * vgsf[i])

    # Secular and dynamical shear (Endal & Sofia, paper II) (Fortran lines
    # 441–532).
    for i in range(imin, imax + 1):  # label 60
        if abs(qwlnr[i]) > qwrmax[i]:
            # Dynamical shear: a (large) velocity, and the GSF velocity
            # rescaled to the gradient at the limit.
            qwr = abs(qwlnr[i])
            vss[i] = 8.0 / 4.5e1 * thdifmi[i] * ((qwr / qwrmax[i]) * (qwr / qwrmax[i])) / rm[i]
            dr = hru[i] - hru[i - 1]
            rmid = 0.5 * (hru[i] + hru[i - 1])
            if omega[i] < omega[i - 1]:
                wmid = omega[i] + qwrmax[i] * cln * (hr[i] - math.log10(rmid))  # noqa: F841  (unused in the Fortran too)
            else:
                wmid = omega[i] - qwrmax[i] * cln * (hr[i] - math.log10(rmid))  # noqa: F841  (unused in the Fortran too)
            # WMIN: the OMEGA(I-1) at which the centred gradient QWLNR
            # equals QWRMAX, between OMEGA(I) and OMEGA(I-1) (since 7be4133).
            wmin = omega[i] + (omega[i - 1] - omega[i]) * qwrmax[i] / qwr
            # DLNWDR0 > 0: the branch runs only if the two omegas differ.
            dlnwdr0 = abs(math.log(omega[i]) - math.log(omega[i - 1])) / dr
            dlnjmdr0 = abs(2.0 / rmid + (math.log(omega[i])
                                         - math.log(omega[i - 1])) / dr)
            dlnjmdr = abs(2.0 / rmid + (math.log(omega[i])
                                        - math.log(wmin)) / dr)
            dlnwdr = abs(math.log(omega[i]) - math.log(wmin)) / dr
            # The branch from the actual profile (since 7be4133).
            if omega[i] * (hru[i] * hru[i]) < omega[i - 1] * (hru[i - 1] * hru[i - 1]):
                fx = max(2.0 * dlnjmdr, 0.25 * dlnwdr)
                fx2 = max(2.0 * dlnjmdr0, 0.25 * dlnwdr0)
                vgsf[i] = vgsf[i] * fx / fx2
            else:
                vgsf[i] = vgsf[i] * dlnwdr / dlnwdr0
            # To unit 6 at every such interface, at every call (FORMAT 9911, printed by vcirc: _print_events).
            _event(events, nev, 2.0, i, omega[i], omega[i - 1], wmin, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            nev += 1
            continue
        # Secular shear: the maximum gradient it allows, with the square
        # root of the Prandtl number; velocity from Zahn 1991 (MHP 3/92).
        qwrmx = math.sqrt(viscmi[i] / thdifmi[i] * 1.25e-1 * n.rcrit) \
            * qwrmax[i]
        if abs(qwlnr[i]) > qwrmx:
            if abs((amum[i] - amum[i - 1]) / amumi[i]) < 1.0e-10:
                qwrmx2 = 0.0
                qwr = abs(qwlnr[i]) - qwrmx
                vss[i] = 8.0 / 4.5e1 * thdifmi[i] * ((qwr / qwrmax[i]) * (qwr / qwrmax[i])) \
                    / rm[i]
            else:
                # The limit set by the mu gradient; the larger one is used.
                qwrmx2 = 2.0 * math.sqrt(max(1.0e-20, vf.fact5[i] * abs(
                    (amum[i] - amum[i - 1]) / amumi[i])))
                if abs(qwlnr[i]) > qwrmx2:
                    qwrmx = max(qwrmx2, qwrmx)
                    qwr = abs(qwlnr[i]) - qwrmx
                    vss[i] = 8.0 / 4.5e1 * thdifmi[i] \
                        * ((qwr / qwrmax[i]) * (qwr / qwrmax[i])) / rm[i]

    # The user's scale factors (and, with IMU = 3, the mu currents)
    # (Fortran lines 540–599).
    if n.imu == 3:
        if it > 1:
            for i in range(1, m + 1):
                vmu[i] = 0.5 * (vmu[i] + vmup[i])
        for i in range(imin, imax + 1):
            # VMU2 is stale at convective interfaces, where the velocities
            # it divides are zero.
            fm = 1.0 + vmu2[i]
            rmid = 0.5 * (hru[i] + hru[i - 1])
            fcc = math.sqrt(n.fc * n.fesc)
            vest = max(0.0, n.fes * ves[i]
                       - math.sqrt(n.fes * ves[i] * rmid) * fcc * vmu[i])
            if vest <= 0.0:
                ves[i] = abs(n.fes * ves[i] / fm)
            else:
                ves[i] = vest
            fcc = math.sqrt(n.fc * n.fgsfc)
            if vgsf[i] > 0.0:
                vgsft = max(0.0, n.fgsf * vgsf[i]
                            - math.sqrt(n.fgsf * vgsf[i] * rmid) * fcc
                            * vmu[i])
            else:
                vgsft = 0.0
            if vgsft <= 0.0:
                # Suspected bug (see the page): FES, not FGSF.
                vgsf[i] = abs(n.fes * vgsf[i] / fm)
            else:
                vgsf[i] = vgsft
            vss[i] = max(0.0, n.fss * vss[i])
    else:
        for i in range(imin, imax + 1):
            ves[i] = abs(n.fes * ves[i])
            vgsf[i] = n.fgsf * vgsf[i]
            vss[i] = n.fss * vss[i]

    # Repeat for the diffusive and advective parts (MHP 11/94) (Fortran
    # lines 602–607).
    # Question (see the page): VES is made positive, VESA keeps its sign.
    if n.ldifad:
        for i in range(imin, imax + 1):
            d2.vesd[i] = abs(n.fes * d2.vesd[i])
            d2.vesa[i] = n.fes * d2.vesa[i]

    # The GSF and shear velocities, times r, join the diffusive part (MHP
    # 05/02) (Fortran lines 619–647).
    if n.ldifad:
        for i in range(imin, imax + 1):
            d2.vesd[i] = d2.vesd[i] + rm[i] * (abs(vgsf[i]) + abs(vss[i]))
            d3.dss[i] = rm[i] * abs(vss[i])
            d3.dgsf[i] = rm[i] * abs(vgsf[i])

    # Average the previous and new estimates after the first iteration
    # (Fortran lines 649–662).
    if it > 1:
        for i in range(imin, imax + 1):  # label 70
            vgsf[i] = 0.5 * (vgsf[i] + t2.vgsf0[i])
            ves[i] = 0.5 * (ves[i] + t2.ves0[i])
            vss[i] = 0.5 * (vss[i] + t2.vss0[i])
        if n.ldifad:
            for i in range(imin, imax + 1):
                d2.vesa[i] = 0.5 * (d2.vesa[i] + d2.vesa0[i])
                d2.vesd[i] = 0.5 * (d2.vesd[i] + d2.vesd0[i])

    # The total velocity (Fortran lines 663–667).
    for i in range(imin, imax + 1):  # label 80
        hv[i] = vgsf[i] + ves[i] + vss[i]
        if hv[i] < 1.0e-20:
            hv[i] = 0.0
        if hv[i] > 0.0:
            ldo = True

    # No transport in the core (L(r)/L < 0.99), to avoid numerical problems in
    # the H-burning shell (9/93) (Fortran lines 671–687).
    # Question (see the page): the threshold is hard-coded.
    if n.lnoj:
        for i in range(imin, imax + 1):
            dell = iv.alm[i] / cltot
            if dell < 9.9e-1:
                hv[i] = 0.0
                vgsf[i] = 0.0
                ves[i] = 0.0
                vss[i] = 0.0
                d2.vesa[i] = 0.0
                d2.vesd[i] = 0.0
            else:
                break  # GOTO 81

    return ldo, nev

# --- The kernel (Nov 20, 2026) ---------------------------------------------------------------------------------------
# In plain Python, VCIRC took about 6 s of a 150-model cut of a rotating 3 Msun giant (two or three calls a model).
# The kernel reads the modules' values through namedtuples of the fields the core uses (Numba reads a namedtuple's
# fields as it reads a module's attributes), built at each call from the modules, so a module array rebound or a
# namelist value changed between calls is seen; their arrays are the modules' own, written in place.

# The two lines VCIRC writes, as events: [kind, i, up to 10 values]; at most one of each kind per interface.
events = np.zeros((2 * (JSON + 1), 12))


def _event(events: np.ndarray, k: int, kind: float, i: int, v1: float, v2: float, v3: float, v4: float, v5: float,
           v6: float, v7: float, v8: float, v9: float, v10: float) -> None:
    """Store event k: its kind (1: FORMAT 303, 2: FORMAT 9911), the interface i, and the values it prints."""
    events[k, 0] = kind
    events[k, 1] = i
    events[k, 2] = v1
    events[k, 3] = v2
    events[k, 4] = v3
    events[k, 5] = v4
    events[k, 6] = v5
    events[k, 7] = v6
    events[k, 8] = v7
    events[k, 9] = v8
    events[k, 10] = v9
    events[k, 11] = v10


def _print_events(events: np.ndarray, nev: int) -> None:
    """Print the core's events in order, as the Fortran writes them to unit 6."""
    for k in range(nev):
        e = events[k]
        i = int(e[1])
        if e[0] == 1.0:
            print(f"{i:5d} RAT {e[2]:10.3E} POT SPH,CYL,QUA"
                  f"{e[3]:10.3E}{e[4]:10.3E}{e[5]:10.3E}\n"
                  f" QUA,G,R {e[6]:12.3E}{e[7]:12.3E}"
                  f"{e[8]:12.3E}{e[9]:12.3E}{e[10]:12.3E}"
                  f"{e[11]:12.3E}")  # FORMAT 303
        else:
            print(f" DYNAMICAL SHEAR-SHELL{i:5d} WTOP{e[2]:11.3E}"
                  f" WBOT{e[3]:11.3E} LIMIT{e[4]:11.3E}")  # 9911


_N_FIELDS = ('fc', 'fes', 'fesc', 'fgsf', 'fgsfc', 'fmu', 'fss', 'ies', 'igsf', 'imu', 'ldifad', 'lnoj', 'rcrit')
_C_FIELDS = ('cc13', 'cc23', 'cln')
_T2_FIELDS = ('ves', 'ves0', 'vgsf', 'vgsf0', 'vmu', 'vss', 'vss0')
_D2_FIELDS = ('vesa', 'vesa0', 'vesd', 'vesd0')
_D3_FIELDS = ('dgsf', 'dss', 'facd2', 'facd3', 'fv0', 'vesd2', 'vesd3')
_O2_FIELDS = ('ddelm', 'festime', 'thm', 'thn', 'thp')
_TK_FIELDS = ('fact6', 'fes1', 'fes2', 'fes3', 'fgsfk')
_VF_FIELDS = ('fact1', 'fact2', 'fact4', 'fact5', 'fact7', 'fact8')
_IV_FIELDS = ('alm', 'hgm', 'rm')
_EG_FIELDS = ('eqqcod', 'qqcod')
_QD_FIELDS = ('rat',)
_QU_FIELDS = ('gg', 'quad')
_MD_FIELDS = ('amum', 'thdifm', 'viscm')

_N_T = namedtuple('_N_T', _N_FIELDS)
_C_T = namedtuple('_C_T', _C_FIELDS)
_T2_T = namedtuple('_T2_T', _T2_FIELDS)
_D2_T = namedtuple('_D2_T', _D2_FIELDS)
_D3_T = namedtuple('_D3_T', _D3_FIELDS)
_O2_T = namedtuple('_O2_T', _O2_FIELDS)
_TK_T = namedtuple('_TK_T', _TK_FIELDS)
_VF_T = namedtuple('_VF_T', _VF_FIELDS)
_IV_T = namedtuple('_IV_T', _IV_FIELDS)
_EG_T = namedtuple('_EG_T', _EG_FIELDS)
_QD_T = namedtuple('_QD_T', _QD_FIELDS)
_QU_T = namedtuple('_QU_T', _QU_FIELDS)
_MD_T = namedtuple('_MD_T', _MD_FIELDS)


def _groups_nb() -> tuple:
    """The modules' fields the core reads, as namedtuples, in the core's order of arguments (n, c, t2, ..., md)."""
    return (_N_T(*[getattr(nmlpar_mod, f) for f in _N_FIELDS]),
            _C_T(*[getattr(constants_mod, f) for f in _C_FIELDS]),
            _T2_T(*[getattr(temp2_mod, f) for f in _T2_FIELDS]),
            _D2_T(*[getattr(difad2_mod, f) for f in _D2_FIELDS]),
            _D3_T(*[getattr(difad3_mod, f) for f in _D3_FIELDS]),
            _O2_T(*[getattr(oldrot2_mod, f) for f in _O2_FIELDS]),
            _TK_T(*[getattr(taukh_mod, f) for f in _TK_FIELDS]),
            _VF_T(*[getattr(vfact_mod, f) for f in _VF_FIELDS]),
            _IV_T(*[getattr(intvar_mod, f) for f in _IV_FIELDS]),
            _EG_T(*[getattr(egridder_mod, f) for f in _EG_FIELDS]),
            _QD_T(*[getattr(quadd_mod, f) for f in _QD_FIELDS]),
            _QU_T(*[getattr(quadru_mod, f) for f in _QU_FIELDS]),
            _MD_T(*[getattr(mdphy_mod, f) for f in _MD_FIELDS]))


# The core's libmvec names (the ctypes functions, or the scalar ones without libmvec), rebound to the kernels' in
# _vcirc_nb.
_vexp = libmvec.exp
_vlog = libmvec.log
_vector_loop = libmvec.vector_loop
_interp4_nb = accel.njit_as(_interp4, _vexp=libmvec.exp_nb, _vlog=libmvec.log_nb)
_event_nb = accel.njit(_event)
_vcirc_nb = accel.njit_as(vcirc_core, _interp4=_interp4_nb, _event=_event_nb, _vlog=libmvec.log_nb,
                          _vector_loop=libmvec.vector_loop_nb)
