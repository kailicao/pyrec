"""Python version of setups.f (YREC 7be4133): the one-time setup of a run's
constants and tables."""

import math

from pyrec._translated.atmosphere import atmos2_mod
from pyrec._translated.atmosphere import atmos2c_mod
from pyrec._translated.atmosphere import atmos_mod
from pyrec._translated.eos import ccr_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.atmosphere import fac_mod
from pyrec._translated.io import iounits_mod  # ISHORT; Python opens the tables by name
from pyrec._translated.io import nmlpar_mod
from pyrec.support import npyio
from pyrec._translated.eos import scveos_mod
from pyrec._translated.atmosphere.alfilein import alfilein
from pyrec._translated.eos.esac06 import seteos06
from pyrec._translated.atmosphere.hra import hra
from pyrec._translated.opacity.setupopac import setupopac

NT, NG = 57, 11      # the atmosphere grid (KTTAU = 3, 4)
NTC, NGC = 76, 11    # the Kurucz/Castelli grid (KTTAU = 5)
NTS = 63             # temperatures of the SCV tables
TABLE_VERSION = 1    # the binary copies' version (npyio.cached_table): raised when a reader below changes


def _fields(line, widths):
    """Split a fixed-format record into floats (a blank field reads as 0,
    as in Fortran)."""

    out, pos = [], 0
    for w in widths:
        text = line[pos:pos + w].strip()
        out.append(iounits_mod.fortran_real(text))
        pos += w
    return out


def _read_e16(f, n, rows):
    """Read n values in E16.8 fields, as many per record as `rows` says
    (formats 201, 202, 203, 206, 208)."""

    values = []
    for count in rows:
        values += _fields(f.readline(), [16] * count)
    return values[:n]


def setups(falex06: str, fallard: str, fatm: str, ffermi: str, fliv95: str, fpurez: str, fscvh: str, fscvhe: str,
           fscvz: str) -> None:
    """Set the physical constants, then read every table the run needs:
    opacities (through setupopac), the Fermi-Dirac tables, the
    model-atmosphere pressure tables, the OPAL 2006 EOS tables and the SCV
    EOS tables. All results go into modules; nothing is returned.

    Translates: setups.f#SETUPS (7be4133)

    Arguments: the file names of the tables (strings).

    """

    c = constants_mod

    # Setup constants (cgs) (Fortran lines 131–177).
    c.clndp = math.log(10.0)
    c.cln = c.clndp
    c.clni = 1.0 / c.cln
    c.clsunl = math.log10(c.clsun)          # clsun as already set
    c.clnsun = c.cln / c.clsun
    c.cmsun = 1.9891e33
    c.cmsunl = math.log10(c.cmsun)
    c.crsunl = math.log10(c.crsun)          # crsun as already set
    c.cmbol = 4.79
    c.csecyr = 3.1558e7
    c.cc13 = 1.0 / 3.0
    c.cc23 = c.cc13 + c.cc13
    c.cpi = 3.1415926535898
    c.c4pi = 4.0 * c.cpi
    c.c4pil = math.log10(c.c4pi)
    c.c4pi3l = math.log10(c.cc13 * c.c4pi)
    cc = 2.99792458e10                      # speed of light (local)
    c.csig = 5.67051e-5
    c.csigl = math.log10(c.csig)
    c.ca3 = c.csig * 4.0 / (3.0 * cc)       # radiation constant / 3
    c.ca3l = math.log10(c.ca3)
    c.cgas = 8.314510e7
    c.cgl = -7.17571                        # log G, G = 6.67259e-8
    cmelec = 9.1093897e-28
    cboltz = 1.380658e-16
    cplnck = 6.6260755e-27
    c.cmkh = (1.50 * math.log10(2.0 * c.cpi * cmelec)
              + 2.5 * math.log10(cboltz) - 3.0 * math.log10(cplnck))
    c.cdelrl = -c.c4pi3l - c.csigl - math.log10(16.0)
    c.cmixl2 = c.cc13
    c.cmixl3 = 16.0 * math.sqrt(2.0) * c.csig

    # The Debye-Hueckel constant CDH (DBG) (Fortran lines 178–183).
    hmass = 1.0 / 6.0222137e23
    elec = 4.802e-10
    debhu_mod.cdh = (-math.sqrt(c.cpi / (cboltz * hmass * hmass * hmass))
                     * elec * elec * elec / 3.0)

    # Charges of C, N, O, Ne, Na, Mg, Al, Si, P, S, Cl, Ar, Ca, Ti, Cr, Mn,
    # Fe, Ni (Fortran lines 184–202).
    for k, z in enumerate([6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18,
                           20, 22, 24, 25, 26, 28], start=1):
        debhu_mod.dhnue[k] = float(z)

    # Temperature at tau = 2/3 of the HRA (Fortran lines 203–206).
    atmos_mod.hras = hra(c.cc23)

    # Opacity tables (Fortran lines 207–211).
    setupopac(comp_mod.xenv, falex06, fliv95, fpurez)

    # F-tables for the degenerate equation of state (Fortran lines 214–224); on the NPY path, from their binary
    # copy when there is one (npyio; not in the Fortran).
    npyio.cached_table("setups_fermi", TABLE_VERSION, [ffermi],
                       {"dval": (ccr_mod, "dval"), "etat8": (ccr_mod, "etat8"), "dtable": (ccr_mod, "dtable")},
                       lambda: setups_read_fermi(ffermi))

    # The index IDEN of the density bins; the table's density grid must
    # increase (Fortran lines 225–246).
    k1 = 1
    for i in range(1, 42):
        # Question (see the page): "should be INT(DVAL, etc.)" (MHP 10/02).
        if ccr_mod.dval[i + 1] <= ccr_mod.dval[i]:
            iounits_mod.write(iounits_mod.ishort,          # format 1000
                              ' ' + '>' * 39 + '<' * 40
                              + '\n ERROR IN SUBROUTINE SETUPS'
                              + f'\n GLITCH IN FERMI TABLE ELEMENT{i:4d}'
                              + '\n RUN STOPPED')
            raise SystemExit(3)
        k = int((ccr_mod.dval[i + 1] - ccr_mod.dval[i]) * 20.0 + 0.10)
        k2 = k1 + k - 1
        if i == 41:
            k2 = 261
        for j in range(k1, k2 + 1):
            ccr_mod.iden[j] = i
        k1 = k2 + 1

    # Pressure tables for the surface boundary condition (Fortran lines
    # 248–307).
    kttau = nmlpar_mod.kttau
    if kttau == 3 or kttau == 4:
        a = atmos2_mod
        with open(fatm) as f:
            # Format 200 skips 11 columns (1X,10X: the label "LOG ABUND") before
            # its E16.8 field.
            a.atmz = _fields(f.readline()[11:], [16])[0]   # format 200
            f.readline()
            a.atmtl[1:NT + 1] = _read_e16(f, NT, [4] * 14 + [1])  # 201
            f.readline()
            a.atmgl[1:NG + 1] = _read_e16(f, NG, [4, 4, 3])       # 202
            f.readline()
            for j in range(1, NT + 1):
                a.atmpl[j, 1:NG + 1] = _read_e16(f, NG, [4, 4, 3])  # 203
        _set_imin(a.atmpl, NT, NG, fac_mod.imin, fac_mod.iminmax, NG)
        # Allard model atmospheres, below 10,000 K (MHP 6/97).
        if kttau == 4:
            alfilein(fallard)
    elif kttau == 5:
        # Kurucz/Castelli atmospheres (JNT 6/14) (Fortran lines 309–357).
        a = atmos2c_mod
        with open(fatm) as f:
            atmos2_mod.atmz = _fields(f.readline()[11:], [16])[0]  # 200 (1X,10X skipped)
            f.readline()
            a.atmtlc[1:NTC + 1] = _read_e16(f, NTC, [4] * 19)     # 206
            f.readline()
            a.atmglc[1:NGC + 1] = _read_e16(f, NGC, [4, 4, 3])    # 208
            f.readline()
            for j in range(1, NTC + 1):
                a.atmplc[j, 1:NGC + 1] = _read_e16(f, NGC, [4, 4, 3])
        # Suspected bug (see the page): an empty row sets IMIN2 to NG, not
        # NGC.
        _set_imin(a.atmplc, NTC, NGC, fac_mod.imin2, fac_mod.iminmax2, NG)

    # OPAL 2006 EOS table (Fortran lines 360–367).
    if nmlpar_mod.lopale06:
        seteos06()

    # SCV equation-of-state tables (MHP 5/97) (Fortran lines 368–393); on the NPY path, from their binary copy
    # when there is one (npyio; not in the Fortran).
    if nmlpar_mod.lscv:
        s = scveos_mod
        npyio.cached_table("setups_scv", TABLE_VERSION, [fscvh, fscvhe, fscvz],
                           {name: (s, name) for name in ("tlogx", "nptsx", "tablex", "tabley", "tablez")},
                           lambda: setups_read_scv(fscvh, fscvhe, fscvz))


def setups_read_fermi(ffermi: str) -> None:
    """Read the F-tables for the degenerate equation of state into ccr_mod (DVAL, ETAT8, DTABLE) (Fortran lines
    214–224): the text path's parsing, and the NPY path's when the binary copy is missing.

    Parameters
    ----------
    ffermi : str
        The tables' file.

    """
    with open(ffermi) as f:
        for arr in (ccr_mod.dval, ccr_mod.etat8):
            vals = []
            while len(vals) < 43:                 # format 150: 8X,9F8.4
                line = f.readline()
                vals += _fields(line[8:], [8] * min(9, 43 - len(vals)))
            arr[1:44] = vals
        for ncards in range(1, 861):              # format 160: 2I5,5F12.7
            line = f.readline()
            # Question (see the page): I and J come from the record and are
            # used as subscripts at once.
            i, j = int(line[0:5]), int(line[5:10])
            ccr_mod.dtable[1:6, i, j] = _fields(line[10:], [12] * 5)


def setups_read_scv(fscvh: str, fscvhe: str, fscvz: str) -> None:
    """Read the SCV equation-of-state tables of H, He, and Z into scveos_mod (TLOGX, NPTSX, TABLEX, TABLEY,
    TABLEZ) (Fortran lines 368–393): the text path's parsing, and the NPY path's when the binary copy is missing.

    Parameters
    ----------
    fscvh, fscvhe, fscvz : str
        The three tables' files.

    """
    s = scveos_mod
    with open(fscvh) as fh, open(fscvhe) as fhe, open(fscvz) as fz:
        for i in range(1, NTS + 1):
            line = fh.readline()                      # format 1
            s.tlogx[i] = _fields(line, [5])[0]
            s.nptsx[i] = int(line[5:9])
            fhe.readline()                            # dum1, dum2
            fz.readline()                             # dum3, dum4
            widths2 = [6, 13, 13] + [9] * 8           # format 2
            for j in range(1, s.nptsx[i] + 1):
                s.tablex[i, j, 1:12] = _fields(fh.readline(), widths2)
                s.tabley[i, j, 1:12] = _fields(fhe.readline(), widths2)
            # Metal table (Prather EOS, old Yale code), in reverse order.
            for j in range(s.nptsx[i], 0, -1):        # format 3
                s.tablez[i, j, 1:14] = _fields(fz.readline(),
                                               [6] + [9] * 12)


def _set_imin(atmpl, nt, ng, imin, iminmax, ng_empty):
    """G Somers 5/15: for each temperature j, the range of gravities with a
    valid pressure: iminmax[j], the highest, and imin[j], the lowest of the
    contiguous valid run below it (or ng_empty if there is none). Written
    out twice in the Fortran, for each grid (Fortran lines 270–299 and
    327–356)."""

    for j in range(1, nt + 1):
        lcatch = False
        for k in range(ng, 0, -1):
            if atmpl[j, k] <= 0.0:
                if lcatch:
                    imin[j] = k + 1
                    break  # to label 5 (6)
            else:
                if not lcatch:
                    iminmax[j] = k
                lcatch = True
        else:
            imin[j] = 1
        if not lcatch:
            imin[j] = ng_empty
