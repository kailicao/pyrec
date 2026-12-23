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
for reading and writing, and no routine writes to such a unit.
The converter (npyio.replay) calls these functions again on the events,
with the opens deferred to a unit's first WRITE or REWIND (lazy_open), so
that the files a run only reads need not exist then.
"""

import builtins
import io
import math
import os
import re
import sys

import numpy as np

from pyrec.support import npyio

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
_at_end = set()     # units whose position is the file's end, where a WRITE's truncation changes nothing


def lazy_open(flag: bool) -> None:
    """Defer each OPEN to the unit's first WRITE, REWIND, or READ (the
    converter, npyio.replay), or stop deferring (pending opens dropped)."""

    global _lazy
    _lazy = flag
    _pending.clear()


def open(unit, name, status='UNKNOWN', form='FORMATTED', access='SEQUENTIAL', err=False):
    """OPEN(unit, FILE=name, STATUS=status): connect a unit to a file.

    status is Fortran's: 'OLD' (must exist; opened for reading only),
    'NEW' (must not exist), 'REPLACE', 'SCRATCH' or 'UNKNOWN' (kept if it
    exists, positioned at its start). form and access are accepted and
    ignored (formatted, sequential). err: the OPEN has an ERR= branch, so a
    file that cannot be opened raises OSError for the caller to take that
    branch; without it, the run stops as gfortran's runtime stops it.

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
    if status == 'OLD' and npyio.mode == 'npy' and not os.path.exists(name) \
            and npyio.manifest_entry(name, npyio.tables_dir()) is not None:
        _pending[unit] = (name, status)    # a table a set's copy replaces (npyio.cached_table): opened if read
        return
    _open_now(unit, name, status, err)


def _open_now(unit, name, status, err=False):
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
    if mode == 'r+' and not os.access(name, os.W_OK):
        mode = 'r'  # as gfortran: a file it may not write is connected for reading
    try:
        _units[unit] = builtins.open(name, mode)
    except (FileNotFoundError, FileExistsError, IsADirectoryError, PermissionError) as e:
        if err:
            raise                # the OPEN's ERR= branch, taken by the caller
        # Not in the Fortran: gfortran's run-time error, which ends the run with exit status 2 (its message on
        # stderr, without the line of the OPEN, which the Python does not know).
        sys.stdout.flush()
        print(f"At an OPEN (unit = {unit})\nFortran runtime error: Cannot open file '{name}': {e.strerror}\n"
              "pyrec: the namelists' {YREC_INPUT}/... and {YREC_START}/... take the environment's YREC_INPUT and "
              "YREC_START; a path without them is read from the current folder", file=sys.stderr)
        raise SystemExit(2) from None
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
    fields of convec's and sconvec's zone-merger messages, the made-up case getopal95-2)."""

    text = str(int(v))
    return text.rjust(w) if len(text) <= w else '*' * w


def fw(v: float, w: int, d: int) -> str:
    """A real in an Fw.d format: right-justified to w characters, or w asterisks when it does not fit, as gfortran
    writes it (RSCLM = -10 in parmin's F9.6, format 452, the example m10000gs98z040000_prems). A NaN or an infinity
    is not handled here."""

    text = f"{v:.{d}f}"
    return text.rjust(w) if len(text) <= w else '*' * w


def list_real(x: float) -> str:
    """One REAL(8) item of a list-directed WRITE (`write(unit,*) ..., x`) as gfortran writes it: the separating blank,
    then 1PG25.17E3 editing: the value rounded to 17 significant digits, written in F form with 17 - k decimals and
    five trailing blanks when 0.1 <= |x| < 1E17 (k its decimal exponent; zero as 0.0000000000000000), otherwise in
    E form with three exponent digits, right-justified in 25 columns (checked against gfortran 13.2)."""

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


def list_items(*items) -> str:
    """The record of a list-directed WRITE (`write(unit,*) items`) as gfortran writes it: a blank, then text as it is,
    a float as `list_real` writes it, and an integer right-justified in 11 columns after its separating blank; a text
    after a number is separated by a blank, a text after a text is not."""

    out = '' if items and not isinstance(items[0], str) else ' '
    number = False
    for item in items:
        if isinstance(item, str):
            out += (' ' if number else '') + item
            number = False
        else:
            out += list_real(float(item)) if isinstance(item, (float, np.floating)) else ' ' + str(int(item)).rjust(11)
            number = True
    return out


def not_finite(v: float, w: int) -> str:
    """A NaN or an infinity in an Fw.d or Ew.d field, as gfortran writes it: NaN, and Infinity where the field holds
    it, else Inf; w asterisks where that does not fit either."""

    sign = '-' if v < 0 else ''
    text = 'NaN' if v != v else sign + ('Infinity' if len(sign) + 8 <= w else 'Inf')
    return text.rjust(w) if len(text) <= w else '*' * w


# A NaN or an infinity as Python's formats write it (nan, NAN, inf, INF), with the blanks before it.
_NOT_FINITE = re.compile(r'(?: +|(?<![\w./-]))-?(?:nan|inf|NAN|INF)(?![\w./-])')


def _named(text: str) -> str:
    """A record with its NaNs and infinities as gfortran names them (`not_finite`). The field's width is taken as the
    blanks before the value and the value: right for a NaN always, and for an infinity unless blanks of the format's own
    come before a field narrower than 8, which then holds Infinity where gfortran writes Inf."""

    return _NOT_FINITE.sub(lambda m: not_finite(float(m[0]), len(m[0])), text)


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

    if 'nan' in text or 'NAN' in text or 'inf' in text or 'INF' in text:
        text = _named(text)
    if unit in (6, '*') and unit not in _units:
        print(text)
        return
    rec = npyio.recorder
    if rec is not None:
        rec.text(npyio.WRITE, unit, text)
        if not rec.tee:
            return
    f = _file(unit)
    try:
        f.write(f'{text}\n')
    except io.UnsupportedOperation:          # connected for reading (_open_now): gfortran's run-time error, status 2
        if os.access(f.name, os.W_OK):       # an input (STATUS OLD), which pyrec opens for reading alone
            raise
        sys.stdout.flush()
        print(f"Fortran runtime error: Cannot write to file opened for READ (unit = {unit}, file = '{f.name}')",
              file=sys.stderr)
        raise SystemExit(2) from None
    if unit not in _at_end:  # the truncation, needed only when the position is not the file's end (each one a system
        f.truncate()         # call, slow on a parallel file system); after it, the position is the end
        _at_end.add(unit)
    f.flush()


def file_name(unit):
    """The name of the file connected to a unit (for the NPY path's table
    copies, which are keyed by the file's content)."""

    if unit in _pending:
        return _pending[unit][0]
    return _units[unit].name
