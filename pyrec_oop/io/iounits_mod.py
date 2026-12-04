"""Python version of iounits_mod.f (YREC 7be4133): the logical unit numbers
of every file, formerly COMMON/IOUNITS/ (and before it /LUOUT/, /LUNUM/
and eight other blocks).

Translates: iounits_mod.f#IOUNITS_MOD (7be4133)

Module-level names, as in the Fortran module, in lower case (all INTEGER*4;
parmin assigns them). Routines that USE IOUNITS_MOD import this module and
write ``iounits_mod.<name>``.

The functions below are not in the Fortran module: they stand in for
Fortran's own I/O statements (OPEN, CLOSE, REWIND, READ, WRITE on a unit),
so that every translated routine does its I/O the same way. Records are
lines of text; FORMATs are applied by the callers.

With recorded output (npyio, PYREC_OUTPUT_IO=npy or PYREC_IO=npy), OPEN,
CLOSE, and REWIND also record an event, and WRITE to a file records the
record instead of writing it (npyio.recorder); a READ of a unit or file
written so far stops the run. While a table is parsed for its binary copy
with the output written as text, a recorder listens without taking the
writes over (npyio.Recorder.tee).

A file opened with STATUS='OLD' (an input: a table, the starting model) is
opened for reading only, so that a run cannot change it; gfortran opens it
for reading and writing, and no routine writes to such a unit (Nov 19,
2026).
The converter (npyio.replay) calls these functions again on the events,
with the opens deferred to a unit's first WRITE or REWIND (lazy_open), so
that the files a run only reads need not exist then.
"""

import builtins
import math
import os
import re
import sys

from pyrec_oop.io import npyio

# The unit numbers (Fortran lines 24–52).
ilast = 0           # last model (11)
idebug = 0          # debugging output (18)
itrack = 0          # track (19)
ishort = 0          # diagnostic output, the .short file (20)
imilne = 0          # Milne invariant variables (21)
imodpt = 0          # shell-by-shell output (22)
istor = 0           # saved models (23)
iowr = 0            # status output, the screen (6; main sets 9 first)
ifirst = 0          # starting model (12)
irun = 0            # PHYSICS namelist (13)
istand = 0          # CONTROL namelist (14)
ifermi = 0          # Fermi-Dirac tables (15)
iopmod = 0          # pulsation output, interior (24)
iopenv = 0          # pulsation output, envelope (25)
iopatm = 0          # pulsation output, atmosphere (26)
isnu = 0            # neutrino fluxes (33)
ialex06 = 0         # Alexander 2006 opacities (90)
iclcd = 0           # acoustic-depth output (91, only with lacout)
# Suspected bug (see the page): ijlast is never assigned.
ijlast = 0          # used by wrtout (ljlast), assigned nowhere
iopurez = 0         # pure-CN opacities (62)
icondopacp = 0      # Potekhin conductive opacities (75); IcondOpacP
iliv95 = 0          # OPAL95 opacities (48)
ioatm = 0           # Kurucz atmospheres (38)
ioatma = 0          # Allard atmospheres (66)
iopale = 0          # OPAL 2006 EOS (49)
iscvh = 0           # SCV EOS, hydrogen (72)
iscvhe = 0          # SCV EOS, helium (73)
iscvz = 0           # SCV EOS, metals (74)
isound = 0          # sound-speed profile (500)


# --- Stand-ins for Fortran I/O (Python only) -------------------------------

_units = {}         # unit number -> open text file
_pending = {}       # unit -> (name, status): opens deferred by lazy_open
_lazy = False       # whether opens are deferred (the converter)
_at_end = set()     # units whose position is the file's end, where a WRITE's truncation changes nothing (Nov 20, 2026)


def lazy_open(flag: bool) -> None:
    """Defer each OPEN to the unit's first WRITE, REWIND, or READ (the
    converter, npyio.replay), or stop deferring (pending opens dropped)."""

    global _lazy
    _lazy = flag
    _pending.clear()


def open(unit, name, status='UNKNOWN', form='FORMATTED', access='SEQUENTIAL'):
    """OPEN(unit, FILE=name, STATUS=status): connect a unit to a file.

    status is Fortran's: 'OLD' (must exist; opened for reading only),
    'NEW' (must not exist), 'REPLACE', 'SCRATCH' or 'UNKNOWN' (kept if it
    exists, positioned at its start). form and access are accepted and
    ignored (formatted, sequential).

    """

    close(unit)
    name = str(name).strip()
    status = status.upper()
    rec = npyio.recorder
    if rec is not None:
        rec.text(npyio.OPEN, unit, f"{name}\0{status}")
    if _lazy:
        _pending[unit] = (name, status)
        return
    _open_now(unit, name, status)


def _open_now(unit, name, status):
    """The OPEN itself: the file connected in the mode its status asks."""

    if status == 'NEW' and _lazy and os.path.exists(name) and os.path.getsize(name) == 0:
        status = 'REPLACE'  # the converter: the recorded run created the file, empty
    if status == 'OLD':
        mode = 'r'  # an input, read only (gfortran: read and write)
    elif status == 'NEW':
        mode = 'x+'
    elif status in ('REPLACE', 'SCRATCH'):
        mode = 'w+'
    else:   # UNKNOWN
        mode = 'r+' if os.path.exists(name) else 'w+'
    _units[unit] = builtins.open(name, mode)
    if mode in ('w+', 'x+'):
        _at_end.add(unit)    # a new or emptied file: at its end
    else:
        _at_end.discard(unit)


def _file(unit):
    """The file of a unit, connecting an unopened unit to fort.<unit> as
    Fortran does."""

    if unit in _pending:
        _open_now(unit, *_pending.pop(unit))
    if unit not in _units:
        open(unit, f'fort.{unit}')
    return _units[unit]


def close(unit):
    """CLOSE(unit)."""

    rec = npyio.recorder
    if rec is not None and unit in _units:
        rec.text(npyio.CLOSE, unit, '')
    _pending.pop(unit, None)
    _at_end.discard(unit)
    f = _units.pop(unit, None)
    if f is not None:
        f.close()


def rewind(unit):
    """REWIND(unit)."""

    rec = npyio.recorder
    if rec is not None:
        rec.text(npyio.REWIND, unit, '')
    if unit in _units:  # a deferred open stays deferred: it will open at the start
        _units[unit].seek(0)
    _at_end.discard(unit)


def read(unit):
    """READ(unit, ...): the next record as a string, without its newline,
    or None at the end of the file (Fortran's END= branch). Unit 5 is
    standard input."""

    rec = npyio.recorder
    if rec is not None and not rec.tee and unit in rec.written:
        raise SystemExit(f"pyrec: PYREC_OUTPUT_IO=npy: unit {unit} reads a file this run has written; "
                         f"use PYREC_OUTPUT_IO=text")
    if unit == 5:
        line = sys.stdin.readline()
    else:
        line = _file(unit).readline()
        _at_end.discard(unit)
    if line == '':
        return None
    return line.rstrip('\n')


# A real as Fortran's input reads it (F, E, D, and G editing, and list-directed and namelist input), blanks removed:
# a signed mantissa with or without a decimal point, then an optional exponent, either a letter (E, D, or Q, either
# case) with an optionally signed integer, or a signed integer alone; the latter is how Fortran writes an exponent of
# three digits in an Ew.d field (0.94922915-297), which a later run reads back.
_REAL = re.compile(r'([+-]?(?:\d+\.?\d*|\.\d+))(?:[EDQ]([+-]?\d+)|([+-]\d+))?$')


def iw(v: int, w: int) -> str:
    """An integer in an Iw format: right-justified to w characters, or w asterisks when it does not fit, as gfortran
    writes it (NMODLS = 1000000 in parmin's I5, the GN93 TAHB cases' format 351; shell numbers above 999 in the I3
    fields of convec's and sconvec's zone-merger messages, the made-up case getopal95-2, Nov 20, 2026)."""

    text = str(int(v))
    return text.rjust(w) if len(text) <= w else '*' * w


def list_real(x: float) -> str:
    """One REAL(8) item of a list-directed WRITE (`write(unit,*) ..., x`) as gfortran writes it: the separating blank,
    then 1PG25.17E3 editing: the value rounded to 17 significant digits, written in F form with 17 - k decimals and
    five trailing blanks when 0.1 <= |x| < 1E17 (k its decimal exponent; zero as 0.0000000000000000), otherwise in
    E form with three exponent digits, right-justified in 25 columns (checked against gfortran 13.2, Nov 20, 2026)."""

    sign = '-' if math.copysign(1.0, x) < 0 else ''
    a = abs(x)
    if not math.isfinite(a):
        return ' ' + (sign + ('Infinity' if a == math.inf else 'NaN')).rjust(25)
    if a == 0.0:
        return ' ' + (sign + '0.0000000000000000').rjust(20) + ' ' * 5
    mant, e = ('%.16e' % a).split('e')
    k = int(e) + 1
    if 0 <= k <= 17:
        f = '%.*f' % (17 - k, a)
        return ' ' + (sign + (f if '.' in f else f + '.')).rjust(20) + ' ' * 5
    return ' ' + (sign + mant + 'E' + ('-' if int(e) < 0 else '+') + '%03d' % abs(int(e))).rjust(25)


def fortran_real(text: str, decimals: int = 0) -> float:
    """One real field or value read as gfortran reads it: blanks are
    ignored (BLANK='NULL', the default) and a blank field reads as 0; the
    exponent's letter may be E, D, or Q, or left out before a signed
    exponent; a mantissa without a decimal point has its last `decimals`
    digits taken as decimals (the d of Fw.d or Ew.d; 0 in list-directed
    and namelist input), with an exponent or without; Inf, Infinity, and
    NaN read as IEEE values. One correctly rounded conversion of the
    whole field, as gfortran's read does (a mantissa scaled by a power of
    ten afterwards can differ in the last bit). A field Fortran cannot
    read (its ERR= branch) raises ValueError."""

    t = text.replace(' ', '').upper()
    if not t:
        return 0.0
    if (decimals == 0 or '.' in t) and '_' not in t:
        try:  # the common forms, faster (a table's first read parses every field); the same value
            return float(t)
        except ValueError:
            pass
    m = _REAL.match(t)
    if m is None:
        if t.lstrip('+-') in ('INF', 'INFINITY', 'NAN'):
            return float(t)
        raise ValueError(f"could not read a Fortran real from {text!r}")
    mant, expo = m.group(1), m.group(2) or m.group(3)
    e = int(expo) if expo else 0
    if '.' not in mant:
        e -= decimals
    return float(f"{mant}E{e}")


def write(unit, text):
    """WRITE(unit, ...): write text as one or more records. Units 6 and '*'
    are the screen. As in a sequential file, what follows the record just
    written is cut off."""

    if unit in (6, '*') and unit not in _units:
        print(text)
        return
    rec = npyio.recorder
    if rec is not None:
        rec.text(npyio.WRITE, unit, text)
        if not rec.tee:
            return
    f = _file(unit)
    f.write(f'{text}\n')
    if unit not in _at_end:  # the truncation, needed only when the position is not the file's end (each one a system
        f.truncate()         # call, slow on a parallel file system; Nov 20, 2026); after it, the position is the end
        _at_end.add(unit)
    f.flush()


def file_name(unit):
    """The name of the file connected to a unit (for the NPY path's table
    copies, which are keyed by the file's content)."""

    if unit in _pending:
        return _pending[unit][0]
    return _units[unit].name
