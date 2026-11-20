"""Python version of condopacp.f (YREC 7be4133): the electron thermal
conductivity interpolated in A. Y. Potekhin's table (condall.d).

Functions
---------
condopacp : log10 K and its derivatives at (Z_ion, T, rho), reading the table at the first call (the routine).
condopacp_in_rho : The cubic in log rho at one temperature and charge of the table (Fortran lines 114–148).
cinterp3 : CINTERP3, the cubic (quadratic at the ends) through four points.
hunt : HUNT, Numerical Recipes' bracketing search.
_read_values : A list-directed READ of n numbers.
_condopacp_nb, _condopacp_in_rho_nb, _cinterp3_nb, _hunt_nb : The kernels; getopac's calls _condopacp_nb directly.

"""

import math

import numpy as np

from pyrec import accel
from pyrec import iounits_mod

# The table's dimensions; they must match the file.
MAXT = 19
MAXR = 64
MAXZ = 15
KRUN_READ = 12345  # KRUN's value once the table is read (Fortran lines 72 and 86; read by its callers too).

# Locals kept between calls (SAVE, DATA): the table, read at the first
# call, and the last indices found, HUNT's first guesses at the next call.
at = np.zeros(MAXT + 1)
ar = np.zeros(MAXR + 1)
az = np.zeros(MAXZ + 1)
akap = np.zeros((MAXT + 1, MAXR + 1, MAXZ + 1))
krun = -1
iz = 0
it = 0
ir = 0
_guess = np.zeros(3, dtype=np.int64)   # the kernel's copy of the three, reused at each call


def _read_values(unit: int, n: int) -> list:
    """A list-directed READ of n numbers: records are read until n values
    are found.

    Parameters
    ----------
    unit : int
        The Fortran unit.
    n : int
        The number of values.

    Returns
    -------
    list of float
        The n values.

    """

    vals = []
    while len(vals) < n:
        rec = iounits_mod.read(unit)
        vals.extend(float(v.replace('D', 'E').replace('d', 'e'))
                    for v in rec.replace(',', ' ').split())
    return vals[:n]


def condopacp(zion: float, tlg: float, rlg: float, ck: float, drk: float, dtk: float) -> tuple[float, float, float]:
    """Interpolate log10 of the electron thermal conductivity, and its
    derivatives in log rho and log T, in Potekhin's table: cubic in
    log rho and log T, linear in log Z_ion. Reads the table at the first
    call.

    Translates: condopacp.f#CONDOPACP (7be4133)

    Parameters
    ----------
    zion : float
        The ion charge.
    tlg, rlg : float
        log10 T (K) and log10 rho (g/cm^3).
    ck, drk, dtk : float
        Output only (passed in with any value).

    Returns
    -------
    ck, drk, dtk : float
        log10 K (cgs), d log K / d log rho, and d log K / d log T.

    """

    global krun, iz, it, ir

    # Read the table at the first call; the file is opened by PARMIN (Fortran lines 72–86).
    if krun != KRUN_READ:
        ip = iounits_mod.icondopacp
        iounits_mod.read(ip)  # skip the first line
        for iz in range(1, MAXZ + 1):
            vals = _read_values(ip, 1 + MAXT)
            z = vals[0]
            for it in range(1, MAXT + 1):
                at[it] = vals[it]
            az[iz] = math.log10(z)
            for ir in range(1, MAXR + 1):
                vals = _read_values(ip, 1 + MAXT)
                ar[ir] = vals[0]
                for it in range(1, MAXT + 1):
                    akap[it, ir, iz] = vals[it]
        iounits_mod.close(ip)
        krun = KRUN_READ

        # The middle of the table, HUNT's first guesses: INT(MAXZ/2.)+1, the same as
        # MAXZ/2+1, KC 2025-05-30 (Fortran lines 87–93).
        iz = int(MAXZ / 2.0) + 1
        it = int(MAXT / 2.0) + 1
        ir = int(MAXR / 2.0) + 1

    # The Numba kernel (accel.py), with the table and HUNT's guesses passed in; a stop is left to the plain code.
    if accel.USE_NUMBA:
        guess = _guess
        guess[0] = iz
        guess[1] = it
        guess[2] = ir
        ck, drk, dtk, status = _condopacp_nb(zion, tlg, rlg, at, ar, az, akap, guess)
        if status == 0:
            iz, it, ir = guess.tolist()
            return ck, drk, dtk

    # The charge in its grid (Fortran lines 96–98).
    zlg = math.log10(zion)
    iz = hunt(az, MAXZ, zlg, iz)
    if iz == 0 or iz == MAXZ:
        raise SystemExit('CONINTER: Z out of range')

    # The temperature in its grid (Fortran lines 99–106).
    it = hunt(at, MAXT, tlg, it)
    # Suspected bug (see the page): a point exactly at the last grid value
    # (log T = 9) also stops here.
    if it == 0 or it == MAXT:
        # A debugging leftover: the Z grid is printed before stopping.
        print(*az[1:])
        print(MAXZ, tlg, iz)
        raise SystemExit('CONINTER: T out of range')

    # The density in its grid (Fortran lines 108–109).
    ir = hunt(ar, MAXR, rlg, ir)
    # Suspected bug (see the page): a point exactly at the last grid value
    # (log rho = 9.75) also stops here.
    if ir == 0 or ir == MAXR:
        raise SystemExit('CONINTER: rho out of range')

    # The neighbors used for the cubics (Fortran lines 110–113).
    itm = max(1, it - 1)
    itp = min(MAXT, it + 2)
    irm = max(1, ir - 1)
    irp = min(MAXR, ir + 2)

    # Cubic interpolation in log rho, at the 4 temperatures ITM, IT,
    # IT+1, ITP and the 2 charges IZ, IZ+1 (Fortran lines 114–148).
    cktmz0, drktmz0, dr2ktmz0 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, itm, iz)
    ckt0z0, drkt0z0, dr2kt0z0 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, it, iz)
    ckt1z0, drkt1z0, dr2kt1z0 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, it + 1, iz)
    cktpz0, drktpz0, dr2ktpz0 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, itp, iz)
    cktmz1, drktmz1, dr2ktmz1 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, itm, iz + 1)
    ckt0z1, drkt0z1, dr2kt0z1 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, it, iz + 1)
    ckt1z1, drkt1z1, dr2kt1z1 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, it + 1, iz + 1)
    cktpz1, drktpz1, dr2ktpz1 = condopacp_in_rho(ar, akap, irm, ir, irp, rlg, itp, iz + 1)

    # Linear interpolation in log Z (Fortran lines 149–163).
    xz1 = (zlg - az[iz]) / (az[iz + 1] - az[iz])
    xz0 = 1.0 - xz1
    cktm = xz0 * cktmz0 + xz1 * cktmz1
    drktm = xz0 * drktmz0 + xz1 * drktmz1
    dr2ktm = xz0 * dr2ktmz0 + xz1 * dr2ktmz1  # noqa: F841  (unused in the Fortran too)
    ckt0 = xz0 * ckt0z0 + xz1 * ckt0z1
    drkt0 = xz0 * drkt0z0 + xz1 * drkt0z1
    dr2kt0 = xz0 * dr2kt0z0 + xz1 * dr2kt0z1  # noqa: F841  (unused in the Fortran too)
    ckt1 = xz0 * ckt1z0 + xz1 * ckt1z1
    drkt1 = xz0 * drkt1z0 + xz1 * drkt1z1
    dr2kt1 = xz0 * dr2kt1z0 + xz1 * dr2kt1z1  # noqa: F841  (unused in the Fortran too)
    cktp = xz0 * cktpz0 + xz1 * cktpz1
    drktp = xz0 * drktpz0 + xz1 * drktpz1
    dr2ktp = xz0 * dr2ktpz0 + xz1 * dr2ktpz1  # noqa: F841  (unused in the Fortran too)

    # Cubic interpolation in log T: of log K (giving d log K / d log T),
    # and of d log K / d log rho (Fortran lines 164–170).
    ck, dtk, dt2k, xt = cinterp3(at[itm], at[it], at[it + 1], at[itp], tlg,
                                 it, MAXT, cktm, ckt0, ckt1, cktp,
                                 0.0, 0.0, 0.0, 0.0)
    drk, drtk, drt2k, xt = cinterp3(at[itm], at[it], at[it + 1], at[itp],
                                    tlg, it, MAXT, drktm, drkt0, drkt1,
                                    drktp, 0.0, 0.0, 0.0, 0.0)
    return ck, drk, dtk


def condopacp_in_rho(ar: np.ndarray, akap: np.ndarray, irm: int, ir: int, irp: int, rlg: float, jt: int,
                     jz: int) -> tuple[float, float, float]:
    """The cubic in log rho through the table's points IRM, IR, IR+1, IRP, at temperature JT and charge JZ (one of
    the eight CINTERP3 calls of Fortran lines 114–148).

    Parameters
    ----------
    ar : np.ndarray, shape: `(MAXR + 1,)`, dtype: ``float64``
        The table's log rho grid.
    akap : np.ndarray, shape: `(MAXT + 1, MAXR + 1, MAXZ + 1)`, dtype: ``float64``
        The table's log K.
    irm, ir, irp : int
        The density points (IRM = max(1, IR-1), IRP = min(MAXR, IR+2)).
    rlg : float
        log10 rho (g/cm^3).
    jt, jz : int
        The temperature and charge points.

    Returns
    -------
    vf, df, d2 : float
        log K, its first and second derivatives in log rho.

    """
    vf, df, d2, xr = cinterp3(ar[irm], ar[ir], ar[ir + 1], ar[irp], rlg, ir, MAXR, akap[jt, irm, jz],
                              akap[jt, ir, jz], akap[jt, ir + 1, jz], akap[jt, irp, jz], 0.0, 0.0, 0.0, 0.0)
    return vf, df, d2


def cinterp3(zm: float, z0: float, z1: float, zp: float, z: float, n0: int, mxnv: int, vm: float, v0: float, v1: float,
             vp: float, vf: float, df: float, d2: float, xh: float) -> tuple[float, float, float, float]:
    """Interpolate at z on [z0, z1] from 4 tabulated points: a cubic
    Hermite polynomial with end slopes from the neighboring secants, and
    quadratic on the table's first and last intervals.

    Translates: condopacp.f#CINTERP3 (7be4133)

    Parameters
    ----------
    zm, z0, z1, zp : float
        The four abscissae (z0 and z1 bracket z).
    z : float
        The point of interpolation.
    n0 : int
        The index of z0 in the table.
    mxnv : int
        The table's length.
    vm, v0, v1, vp : float
        The values at the four abscissae.
    vf, df, d2, xh : float
        Output only (passed in with any value).

    Returns
    -------
    vf, df, d2, xh : float
        The value, the first and the second derivative, and the fraction
        of the way from z0 to z1.

    """
    # The interval checked (Fortran line 189).
    if n0 <= 0 or n0 >= mxnv:
        raise SystemExit('CINTERP: N0 out of range')
    if accel.USE_NUMBA:
        return _cinterp3_nb(zm, z0, z1, zp, z, n0, mxnv, vm, v0, v1, vp)

    # The position in the interval (Fortran lines 190–192).
    x = z - z0
    h = z1 - z0  # the basic interval
    xh = x / h

    # The slopes at the two ends, where there is a neighbor (Fortran lines 193–202).
    if n0 > 1:
        hm = z0 - zm  # the left adjoining interval
        v01 = (((v1 - v0) / (h * h) + (v0 - vm) / (hm * hm))
               / (1.0 / h + 1.0 / hm))  # the left derivative
    if n0 < mxnv - 1:
        hp = zp - z1  # the right adjoining interval
        v11 = (((v1 - v0) / (h * h) + (vp - v1) / (hp * hp))
               / (1.0 / h + 1.0 / hp))  # the right derivative

    if n0 > 1 and n0 < mxnv - 1:
        # Cubic interpolation (Fortran lines 203–210).
        c2 = 3.0 * (v1 - v0) - h * (v11 + 2.0 * v01)
        c3 = h * (v01 + v11) - 2.0 * (v1 - v0)
        vf = v0 + v01 * x + c2 * (xh * xh) + c3 * (xh * xh * xh)
        df = v01 + (2.0 * c2 * xh + 3.0 * c3 * (xh * xh)) / h
        d2 = (2.0 * c2 + 6.0 * c3 * xh) / (h * h)
        return vf, df, d2, xh  # GOTO 10

    if n0 == 1:
        # Quadratic interpolation, first interval (Fortran lines 211–215).
        c2 = v0 - v1 + v11 * h
        vf = v1 - v11 * (h - x) + c2 * ((1.0 - xh) * (1.0 - xh))
        df = v11 - 2.0 * c2 * (1.0 - xh) / h
        d2 = 2.0 * c2 / (h * h)
    else:
        # Quadratic interpolation, last interval, N0 = MXNV-1 (Fortran lines 216–221).
        c2 = v1 - v0 - v01 * h
        vf = v0 + v01 * x + c2 * (xh * xh)
        df = v01 + 2.0 * c2 * xh / h
        d2 = 2.0 * c2 / (h * h)
    return vf, df, d2, xh


def hunt(xx: np.ndarray, n: int, x: float, jlo: int) -> int:
    """Numerical Recipes' HUNT: find jlo with x between xx[jlo] and
    xx[jlo+1] in a monotonic table, starting from the guess jlo and
    doubling the step before bisecting.

    Translates: condopacp.f#HUNT (7be4133)

    Parameters
    ----------
    xx : np.ndarray, shape: `(n + 1,)` at least, dtype: ``float64``
        The table xx[1..n], monotonic (index 0 unused).
    n : int
        The table's length.
    x : float
        The value to bracket.
    jlo : int
        The first guess.

    Returns
    -------
    int
        jlo: 0 or n outside the table (n also for x equal to xx[n]).

    """
    if accel.USE_NUMBA:
        return _hunt_nb(xx, n, x, jlo)

    # The table's order (Fortran line 241).
    ascnd = xx[n] > xx[1]  # True if ascending

    if jlo <= 0 or jlo > n:
        # The guess is not useful: go to bisection (Fortran lines 242–246).
        jlo = 0
        jhi = n + 1
    else:
        inc = 1
        if (x >= xx[jlo]) == ascnd:
            # Hunt up, label 1 (Fortran lines 247–256).
            while True:
                jhi = jlo + inc
                if jhi > n:
                    jhi = n + 1  # off the end of the table
                    break
                elif (x >= xx[jhi]) == ascnd:
                    jlo = jhi
                    inc = inc + inc
                    continue
                break
        else:
            # Hunt down, label 2 (Fortran lines 257–267).
            jhi = jlo
            while True:
                jlo = jhi - inc
                if jlo < 1:
                    jlo = 0  # off the end of the table
                    break
                elif (x < xx[jlo]) == ascnd:
                    jhi = jlo
                    inc = inc + inc
                    continue
                break

    # Bisection, label 3 (Fortran lines 268–276).
    while jhi - jlo != 1:
        jm = (jhi + jlo) // 2
        if (x >= xx[jm]) == ascnd:
            jlo = jm
        else:
            jhi = jm
    return jlo


# --- The Numba kernels (accel.py) -----------------------------------------------------------------------------------
#
# The plain code above is the reference; the kernels repeat its statements, in its order, for Numba. condopacp's
# kernel takes the table (at, ar, az, akap: locals the Fortran SAVEs, module-level here) and HUNT's three guesses
# (guess: iz, it, ir, changed in place) as arguments, and returns a status: 0, or 1-3 for the stops (Z, T, rho out of
# range), left to the plain code, which prints and stops as the Fortran does. getopac's kernel calls it directly.

@accel.njit(_nrt=False, inline='always')
def _cinterp3_nb(zm: float, z0: float, z1: float, zp: float, z: float, n0: int, mxnv: int, vm: float, v0: float,
                 v1: float, vp: float) -> tuple[float, float, float, float]:
    """cinterp3 for 1 <= n0 < mxnv (the caller checks): (vf, df, d2, xh) (Fortran lines 190–221)."""
    x = z - z0
    h = z1 - z0
    xh = x / h
    v01 = 0.0
    v11 = 0.0
    if n0 > 1:
        hm = z0 - zm
        v01 = (((v1 - v0) / (h * h) + (v0 - vm) / (hm * hm))
               / (1.0 / h + 1.0 / hm))
    if n0 < mxnv - 1:
        hp = zp - z1
        v11 = (((v1 - v0) / (h * h) + (vp - v1) / (hp * hp))
               / (1.0 / h + 1.0 / hp))
    if n0 > 1 and n0 < mxnv - 1:
        c2 = 3.0 * (v1 - v0) - h * (v11 + 2.0 * v01)
        c3 = h * (v01 + v11) - 2.0 * (v1 - v0)
        vf = v0 + v01 * x + c2 * (xh * xh) + c3 * (xh * xh * xh)
        df = v01 + (2.0 * c2 * xh + 3.0 * c3 * (xh * xh)) / h
        d2 = (2.0 * c2 + 6.0 * c3 * xh) / (h * h)
        return vf, df, d2, xh
    if n0 == 1:
        c2 = v0 - v1 + v11 * h
        vf = v1 - v11 * (h - x) + c2 * ((1.0 - xh) * (1.0 - xh))
        df = v11 - 2.0 * c2 * (1.0 - xh) / h
        d2 = 2.0 * c2 / (h * h)
    else:
        c2 = v1 - v0 - v01 * h
        vf = v0 + v01 * x + c2 * (xh * xh)
        df = v01 + 2.0 * c2 * xh / h
        d2 = 2.0 * c2 / (h * h)
    return vf, df, d2, xh


@accel.njit(_nrt=False, inline='always')
def _hunt_nb(xx: np.ndarray, n: int, x: float, jlo: int) -> int:
    """hunt's kernel: the new jlo (Fortran lines 241–276)."""
    ascnd = xx[n] > xx[1]
    if jlo <= 0 or jlo > n:
        jlo = 0
        jhi = n + 1
    else:
        inc = 1
        if (x >= xx[jlo]) == ascnd:
            while True:
                jhi = jlo + inc
                if jhi > n:
                    jhi = n + 1
                    break
                elif (x >= xx[jhi]) == ascnd:
                    jlo = jhi
                    inc = inc + inc
                    continue
                break
        else:
            jhi = jlo
            while True:
                jlo = jhi - inc
                if jlo < 1:
                    jlo = 0
                    break
                elif (x < xx[jlo]) == ascnd:
                    jhi = jlo
                    inc = inc + inc
                    continue
                break
    while jhi - jlo != 1:
        jm = (jhi + jlo) // 2
        if (x >= xx[jm]) == ascnd:
            jlo = jm
        else:
            jhi = jm
    return jlo


@accel.njit(_nrt=False)
def _condopacp_in_rho_nb(ar: np.ndarray, akap: np.ndarray, irm: int, ir: int, irp: int, rlg: float, jt: int,
                         jz: int) -> tuple[float, float, float]:
    """condopacp_in_rho's kernel (calling cinterp3's): (vf, df, d2)."""
    vf, df, d2, xr = _cinterp3_nb(ar[irm], ar[ir], ar[ir + 1], ar[irp], rlg, ir, MAXR, akap[jt, irm, jz],
                                  akap[jt, ir, jz], akap[jt, ir + 1, jz], akap[jt, irp, jz])
    return vf, df, d2


@accel.njit(_nrt=False)
def _condopacp_nb(zion: float, tlg: float, rlg: float, at: np.ndarray, ar: np.ndarray, az: np.ndarray,
                  akap: np.ndarray, guess: np.ndarray) -> tuple[float, float, float, int]:
    """condopacp after the table is read (Fortran lines 96–170): (ck, drk, dtk, status), status 0 or 1-3 for the
    stops (Z, T, rho out of range); guess (iz, it, ir) changed in place."""
    zlg = math.log10(zion)
    iz = _hunt_nb(az, MAXZ, zlg, guess[0])
    guess[0] = iz
    if iz == 0 or iz == MAXZ:
        return 0.0, 0.0, 0.0, 1
    it = _hunt_nb(at, MAXT, tlg, guess[1])
    guess[1] = it
    if it == 0 or it == MAXT:
        return 0.0, 0.0, 0.0, 2
    ir = _hunt_nb(ar, MAXR, rlg, guess[2])
    guess[2] = ir
    if ir == 0 or ir == MAXR:
        return 0.0, 0.0, 0.0, 3
    itm = max(1, it - 1)
    itp = min(MAXT, it + 2)
    irm = max(1, ir - 1)
    irp = min(MAXR, ir + 2)
    cktmz0, drktmz0, dr2ktmz0 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, itm, iz)
    ckt0z0, drkt0z0, dr2kt0z0 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, it, iz)
    ckt1z0, drkt1z0, dr2kt1z0 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, it + 1, iz)
    cktpz0, drktpz0, dr2ktpz0 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, itp, iz)
    cktmz1, drktmz1, dr2ktmz1 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, itm, iz + 1)
    ckt0z1, drkt0z1, dr2kt0z1 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, it, iz + 1)
    ckt1z1, drkt1z1, dr2kt1z1 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, it + 1, iz + 1)
    cktpz1, drktpz1, dr2ktpz1 = _condopacp_in_rho_nb(ar, akap, irm, ir, irp, rlg, itp, iz + 1)
    xz1 = (zlg - az[iz]) / (az[iz + 1] - az[iz])
    xz0 = 1.0 - xz1
    cktm = xz0 * cktmz0 + xz1 * cktmz1
    drktm = xz0 * drktmz0 + xz1 * drktmz1
    ckt0 = xz0 * ckt0z0 + xz1 * ckt0z1
    drkt0 = xz0 * drkt0z0 + xz1 * drkt0z1
    ckt1 = xz0 * ckt1z0 + xz1 * ckt1z1
    drkt1 = xz0 * drkt1z0 + xz1 * drkt1z1
    cktp = xz0 * cktpz0 + xz1 * cktpz1
    drktp = xz0 * drktpz0 + xz1 * drktpz1
    ck, dtk, dt2k, xt = _cinterp3_nb(at[itm], at[it], at[it + 1], at[itp], tlg, it, MAXT, cktm, ckt0, ckt1, cktp)
    drk, drtk, drt2k, xt = _cinterp3_nb(at[itm], at[it], at[it + 1], at[itp], tlg, it, MAXT, drktm, drkt0, drkt1,
                                        drktp)
    return ck, drk, dtk, 0
