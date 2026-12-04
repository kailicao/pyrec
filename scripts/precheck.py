"""Static pre-check of a YREC Fortran file and its pyrec translation, before the file's first test replay.

It lists, for each Fortran file, the constructs where a translation has differed from gfortran's results in the last
bit, or in its logic, in the groups tested so far (tests/results.md, Nov 14–15, 2026: groups 1–3 and eqstat2's
chain), with the Fortran line and, where the translation's block comments ("Fortran lines 210–212") locate it, the
pyrec line:

  power      Fortran X**n with an integer exponent (gfortran multiplies: x**3 = (x*x)*x; a variable n calls
             libgcc's __powidf2), or X**2.0D0 (compiled as x*x); in the pyrec module, ** with an integer literal
             exponent (Python's ** calls the C library's pow, which can differ in the last bit).
  libmvec    loops (and basic blocks) gfortran -O3 vectorizes that hold EXP, LOG, LOG10, a real **, or another
             function glibc's libmvec provides: each call of a _ZGV symbol in the object, by its source line (from
             -g), the loop it is in, and whether pyrec uses pyrec_oop/utilities/libmvec.py there.
  logic      .EQV. or .NEQV. in a statement with .OR. or .AND. (Fortran gives .EQV. and .NEQV. the lowest
             precedence).
  single     a real literal without a D exponent (single precision) whose value is not exact in single
             precision, and whether pyrec writes it as float(np.float32(...)).
  saved      a routine's locals that keep a value between calls (SAVE, DATA, or an initializer) and are read
             before they are set, or set after a DATA: the routine needs a replay of a sequence of calls.
  read       READ statements: list-directed reads, FORMATs with X or T edit descriptors, and real fields
             (pyrec must convert each field in one correctly rounded step, as gfortran does).
  doindex    a DO index read after its loop (Fortran leaves last + 1 on normal completion, Python's for loop
             leaves last), or a module variable used as a DO index.
  numpy      in the pyrec module: NumPy reductions and transcendental ufuncs (np.sum, np.dot, np.exp, ...), whose
             order of operations or implementation may differ from the Fortran's loop.
  globals    in the pyrec module: Numba kernels that read run-time module-level names (module variables, SAVE'd
             locals, constants rebound at run time), which Numba freezes when it compiles (Nov 15, 2026; see the
             section "Kernels that read run-time globals" below). --globals runs this check alone, over pyrec.

--report (text) and --json FILE (machine use: the test and kernel-interface generators read it) give, instead of the
findings, a static report of each file and each routine in it, derived from the source and followed through the call
graph (callees on the solar path, from build/solar/path.csv, a working file of the runs, not part of the repository;
every callee for a routine off it): the module variables read and written (by the routine, and through its callees),
with types and shapes; the state kept between calls (SAVE'd or DATA'd locals that may be read before they are set,
by a flow analysis of IF blocks, DO loops, and GO TOs, which is conservative: "in_text_order" marks those the text
alone shows; and the callees' state); the I/O (units read and written, OPENs, namelists, CHARACTER variables, STOP);
whether Numba can compile it, and the kernels pyrec already has for it and its callees; and a kernel's interface
(the module arrays and scalars it needs, and what the plain wrapper writes back). Arguments a routine reads and
writes are found to a fixed point over the call graph (an argument is read when the callee may read it before
setting it). The schema (version "precheck-report/1"):

  {"schema": "precheck-report/1", "fortran_src": "yrec/src",
   "files": {"<stem>": {
     "fortran": "yrec/src/<stem>.f", "pyrec": "pyrec/pyrec_oop/<folder>/<stem>.py" | null,
     "group": "<queue group>" | null,
     "module_variables": {"<MODULE>.<NAME>": VAR, ...},            (a module file only)
     "routines": {"<NAME>": {
       "kind": "SUBROUTINE" | "FUNCTION" | "PROGRAM", "line": int, "calls_in_run": int | null (off the path),
       "args": [{"name", "type", "array": bool, "read": bool, "written": bool, "procedure": bool}, ...],
       "modules": {"read": {"<MODULE>.<NAME>": VAR}, "written": {...}},        (by the routine itself)
       "modules_via_callees": {"read": {...}, "written": {...}},              (VAR with "via": the callee)
       "state": {"carried": [{"name", "read_at": line, "data": bool, "array": bool, "in_text_order": bool,
                              "partial": bool (an array found only because one element's assignment does not
                              set the whole array; not counted for sequence_replay)}],
                 "saved_not_carried": [names], "via_callees": [{"routine", "name", "read_at", "partial"}],
                 "sequence_replay": bool, "partial_only": bool (only partial arrays carried)},
       "io": {"reads": [{"line", "unit", "kind": "formatted" | "list" | "namelist" | "unformatted" | "internal"}],
              "writes": [...], "opens": [{"line", "unit", "file"}], "other": [{"line", "verb", "unit"}],
              "namelists": {"<GROUP>": [names]}, "character_vars": [names], "stops": [lines],
              "via_callees": [routines], "reads_input": bool, "reads_input_via_callees": [routines],
              "writes_text": bool, "writes_text_via_callees": [routines], "stops_via_callees": [routines],
              "sandbox": bool},
       "numba": {"compilable": "yes" | "with_status" (WRITE or STOP: a status for the plain code) | "no",
                 "reasons": [str], "kernels": ["_<name>_nb" | "_<name>_k"], "callees_not_compilable": [routines]},
       "callees": [{"name", "file", "on_path": bool, "kernels": ["<file>.py:<kernel>"], "numba", "known": bool}],
       "followed": [the callees followed, transitively],
       "kernel_interface": {"arguments": [dummy names], "module_arrays_in": ["<MODULE>.<NAME>"],
                            "module_scalars_in": [...], "constants": [PARAMETERs read],
                            "write_back_scalars": [...], "in_place_arrays": [...],
                            "state_locals": [carried names], "state_via_callees": ["<ROUTINE>.<NAME>"],
                            "pyrec_globals": [the SAVE'd locals pyrec's function declares global],
                            "state_write_back": [state_locals and pyrec_globals: what the wrapper passes
                                                 to the kernel and writes back]}}}}}}
  VAR = {"module", "type": "REAL*8" | "INTEGER*4" | "LOGICAL*4" | ..., "dims": "<as declared>" | "",
         "shape": [extents] | [] (a scalar) | null (not evaluated), "parameter": bool}
  Names are the Fortran's, upper case; pyrec's are the same in lower case.

--fix rewrites a pyrec module mechanically (a unified diff on stdout; in place only with --write; --diff-out FILE
saves the diff), where the block comment of the pyrec line cites Fortran lines that hold the same construct:
integer powers (** n with |n| < 32) as gcc's multiplication chain (its powi table: x**2 = x*x, x**3 = (x*x)*x,
x**4 = (x*x)*(x*x), x**5 = x**3*x**2, x**6 = x**3*x**3, ...; 1.0/chain for n < 0; checked bit for bit against
gfortran -O3 for n = 2 to 31 and -1 to -14), single-precision literals as float(np.float32(...)), and the loops gfortran
vectorizes with libmvec calls as (libmvec.f if libmvec.vector_loop(first, last, i) else math.f)(...). A site
whose rewrite is ambiguous (no block cites the Fortran line, the Fortran's call count differs from pyrec's, a
loop that is not range(first, last + 1), a base with a call, ...) is left and listed on stderr; so is a line the
rewrite makes longer than 120 characters (to reflow by hand).

A report, not a gate: the exit status is 0. The objects are compiled into a work folder (never into yrec/src),
one file at a time, with the Makefile's release flags (-O3, -ffixed-line-length-132, -cpp) and -g, which
leaves gcc's code unchanged (checked on rates.f: the same instructions) and gives each call its source line.

Usage (from pyrec/):
    python scripts/precheck.py starin gettau               # Fortran file stems
    python scripts/precheck.py --group 4 --group 5 --md    # the files of queue groups 4 and 5, as Markdown
    python scripts/precheck.py --no-compile engeb          # without the libmvec check
    python scripts/precheck.py --report coefft             # the static report
    python scripts/precheck.py --group 4 --json ../build/solar/precheck-g4.json   # the report as JSON
    python scripts/precheck.py --fix --group 4             # the mechanical rewrites, as a diff (--write: in place)
    python scripts/precheck.py --globals                   # kernels reading run-time globals, all of pyrec
"""

import argparse
import ast
import csv
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from module_paths import ModuleDir

ROOT = Path(__file__).resolve().parents[2]  # the project folder: yrec/, pyrec/, build/
SRC = ROOT / "yrec" / "src"
PYREC = ModuleDir(ROOT / "pyrec")  # the modules of YREC's files, in pyrec_oop's folders (module_paths.py)
QUEUE = ROOT / "build" / "solar" / "queue.csv"  # the groups: a working file of the runs, not in the repository
FFLAGS = ["-ffixed-line-length-132", "-cpp", "-DGIT_HASH='precheck'", "-O3"]  # the Makefile's, less -Wall

SCHEMA_VERSION = "precheck-report/1"
KINDS = ["power", "libmvec", "logic", "single", "saved", "read", "doindex", "numpy", "globals"]

# The functions glibc's libmvec provides (2.35 and later), by the Fortran names of the intrinsics.
VECTOR_FUNCS = {
    "EXP": "exp", "DEXP": "exp", "LOG": "log", "DLOG": "log", "ALOG": "log", "LOG10": "log10",
    "DLOG10": "log10", "ALOG10": "log10", "SIN": "sin", "DSIN": "sin", "COS": "cos", "DCOS": "cos",
    "TAN": "tan", "DTAN": "tan", "ATAN": "atan", "DATAN": "atan", "ATAN2": "atan2", "DATAN2": "atan2",
    "ASIN": "asin", "DASIN": "asin", "ACOS": "acos", "DACOS": "acos", "SINH": "sinh", "DSINH": "sinh",
    "COSH": "cosh", "DCOSH": "cosh", "TANH": "tanh", "DTANH": "tanh",
}

# gcc's powi_table (tree-ssa-math-opts.cc): x**n = x**(n - t[n]) * x**t[n], for a constant n.
POWI_TABLE = [0, 1, 1, 2, 2, 3, 3, 4, 4, 6, 5, 6, 6, 10, 7, 9, 8, 16, 9, 16, 10, 12, 11, 13, 12, 17, 13, 18,
              14, 24, 15, 26]

DECL_RE = re.compile(r"^(REAL\s*\*\s*\d+|REAL\s*\(\s*\d+\s*\)|REAL|DOUBLE\s*PRECISION|INTEGER(?:\s*\*\s*\d+)?|"
                     r"LOGICAL(?:\s*\*\s*\d+)?|CHARACTER(?:\s*\*\s*(?:\d+|\(\s*[*\w]+\s*\)))?|COMPLEX(?:\s*\*\s*\d+)?)"
                     r"(?=[\s,:(]|$)(.*)$")
UNIT_RE = re.compile(r"^(?:(?:RECURSIVE|PURE|ELEMENTAL)\s+)?(?:(?:REAL\s*\*\s*\d+|DOUBLE\s*PRECISION|"
                     r"INTEGER(?:\s*\*\s*\d+)?|LOGICAL(?:\s*\*\s*\d+)?|REAL)\s+)?"
                     r"(SUBROUTINE|FUNCTION|PROGRAM|MODULE|BLOCK\s*DATA)\s+(\w+)\s*(?:\((.*)\))?")
END_RE = re.compile(r"^END(?:\s*(?:SUBROUTINE|FUNCTION|PROGRAM|MODULE|BLOCK\s*DATA)\b.*)?$")
NONEXEC_RE = re.compile(r"^(IMPLICIT|USE|DIMENSION|PARAMETER|DATA|SAVE|COMMON|EXTERNAL|INTRINSIC|EQUIVALENCE|"
                        r"FORMAT|INCLUDE|NAMELIST|CONTAINS)\b")
DOTOP_RE = re.compile(r"\.(EQ|NE|LT|LE|GT|GE|AND|OR|NOT|EQV|NEQV|TRUE|FALSE)\.")
REAL_LIT_RE = re.compile(r"(?<![\w])((?:\d+\.\d*|\.\d+)(?:[ED][+-]?\d+)?|\d+[ED][+-]?\d+)(_\w+)?(?![\w])")
DO_RE = re.compile(r"^DO\s*(\d+)?\s*,?\s*(\w+)\s*=")


# ---------------------------------------------------------------------------------------------------------------
# Reading the Fortran


@dataclass
class Stmt:
    line: int  # the first physical line
    label: str
    raw: str  # the statement's text, continuations joined
    code: str  # upper case, string contents masked, inline comments removed
    starts: list  # (offset in code, physical line) of each joined line


@dataclass
class Unit:
    kind: str
    name: str
    args: list
    stmts: list = field(default_factory=list)
    types: dict = field(default_factory=dict)  # local declarations: name -> type
    arrays: set = field(default_factory=set)
    params: set = field(default_factory=set)
    uses: list = field(default_factory=list)
    save_all: bool = False
    save_names: set = field(default_factory=set)
    data_names: dict = field(default_factory=dict)  # name -> line of its DATA
    init_names: set = field(default_factory=set)  # initialized in the declaration


def _mask(text: str) -> str:
    """Upper case, string contents replaced by '_', a '!' comment removed."""
    out, quote = [], None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
                out.append(ch)
            else:
                out.append("_")
        elif ch in "'\"":
            quote = ch
            out.append(ch)
        elif ch == "!":
            break
        else:
            out.append(ch.upper())
    return "".join(out).rstrip()


def read_fortran(path: Path) -> list:
    """The statements of a fixed-form file, continuation lines joined."""
    stmts = []
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
        line = line.expandtabs(6)[:132]
        if not line.strip() or line[0] in "Cc*!#" or line.lstrip().startswith("!"):
            continue
        if len(line) > 5 and line[5] not in " 0" and not line[:5].strip() and stmts:
            s = stmts[-1]
            s.starts.append((len(s.code), n))
            s.raw += line[6:]
            s.code += _mask(line[6:])
            continue
        stmts.append(Stmt(n, line[:5].strip(), line[6:], "", [(0, n)]))
        stmts[-1].code = _mask(line[6:])
    for s in stmts:
        s.code = s.code.strip()
    return stmts


def line_at(s: Stmt, pos: int) -> int:
    """The physical line of offset pos in a statement's code."""
    n = s.line
    for off, ln in s.starts:
        if off <= pos:
            n = ln
    return n


def split_top(text: str) -> list:
    """Split at the commas outside parentheses."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def match_paren(text: str, i: int) -> int:
    """The index of the parenthesis closing the one at i (len(text) if unclosed)."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return len(text)


def _declare(unit: Unit, typ: str, rest: str) -> None:
    rest = rest.split("::", 1)[1] if "::" in rest else rest
    for item in split_top(rest):
        m = re.match(r"(\w+)\s*(\(.*?\))?\s*(\*\s*\d+)?\s*(=.*)?$", item)
        if not m:
            continue
        name = m.group(1)
        if typ:
            unit.types[name] = typ
        if m.group(2):
            unit.arrays.add(name)
        if m.group(4):
            unit.init_names.add(name)


def parse_units(stmts: list) -> list:
    """Split statements into program units and read their declarations."""
    units, stack = [], []
    for s in stmts:
        m = UNIT_RE.match(s.code)
        if m and not s.code.startswith("MODULE PROCEDURE"):
            args = [a.strip() for a in (m.group(3) or "").split(",") if a.strip() and a.strip() != "*"]
            u = Unit(m.group(1).replace(" ", ""), m.group(2), args)
            u.stmts.append(s)
            units.append(u)
            stack.append(u)
            continue
        if not stack:
            if END_RE.match(s.code):
                continue
            u = Unit("PROGRAM", "MAIN", [])  # a main program without a PROGRAM statement (main.f)
            units.append(u)
            stack.append(u)
        u = stack[-1]
        u.stmts.append(s)
        if END_RE.match(s.code):
            stack.pop()
            continue
        c = s.code
        d = DECL_RE.match(c)
        if d and not re.match(r"^(REAL|INTEGER|LOGICAL|DOUBLE|CHARACTER|COMPLEX)\w*\s*FUNCTION\b", c):
            typ = d.group(1).replace(" ", "")
            typ = "INTEGER" if typ.startswith("INTEGER") else "LOGICAL" if typ.startswith("LOGICAL") else \
                "CHARACTER" if typ.startswith("CHARACTER") else "REAL"
            attrs = d.group(2).split("::")[0] if "::" in d.group(2) else ""
            if "PARAMETER" in attrs:
                for item in split_top(d.group(2).split("::", 1)[1]):
                    u.params.add(item.split("=")[0].strip())
                    u.types[item.split("=")[0].strip()] = typ
                continue
            if "SAVE" in attrs:
                for item in split_top(d.group(2).split("::", 1)[1]):
                    u.save_names.add(re.match(r"\w+", item).group(0))
            _declare(u, typ, d.group(2))
        elif c.startswith("DIMENSION"):
            _declare(u, "", c[len("DIMENSION"):])
        elif c.startswith("PARAMETER"):
            for item in split_top(c[c.find("(") + 1:c.rfind(")")]):
                u.params.add(item.split("=")[0].strip())
        elif c.startswith("USE"):
            u.uses.append(re.match(r"USE\s*(\w+)", c).group(1))
        elif re.match(r"^SAVE\b", c):
            names = c[4:].strip().lstrip(":").strip()
            if not names:
                u.save_all = True
            for item in split_top(names):
                u.save_names.add(item.strip("/ "))
        elif re.match(r"^DATA\b", c):
            for grp in re.findall(r"([^/]+)/[^/]*/", c[4:]):
                for item in split_top(grp.strip().lstrip(",")):
                    name = re.match(r"\(?\s*(\w+)", item)
                    if name:
                        u.data_names.setdefault(name.group(1), s.line)
    return units


def module_types(src: Path) -> dict:
    """The declared types of every module's variables: module -> {name: type}."""
    out = {}
    for path in sorted(src.glob("*_mod.f")):
        for u in parse_units(read_fortran(path)):
            if u.kind == "MODULE":
                out[u.name] = dict(u.types)
    return out


def executable(u: Unit) -> list:
    """The unit's executable statements (its first and END statements and declarations left out)."""
    out = []
    for s in u.stmts[1:]:
        c = s.code
        assign = re.match(r"^\w+\s*(\([^=]*\))?\s*=(?!=)", c)  # SAVE = A(IA) is an assignment
        if END_RE.match(c) or (NONEXEC_RE.match(c) and not assign):
            continue
        if DECL_RE.match(c) and not re.match(r"^(REAL|INTEGER|LOGICAL|DOUBLE|CHARACTER|COMPLEX)\w*\s*FUNCTION", c):
            continue
        out.append(s)
    return out


def type_of(name: str, u: Unit, mods: dict) -> str:
    if name in u.types:
        return u.types[name]
    for m in u.uses:
        if name in mods.get(m, {}):
            return mods[m][name]
    return ""


# ---------------------------------------------------------------------------------------------------------------
# Reading the Python


@dataclass
class PyMod:
    path: Path
    lines: list
    tokens: list
    blocks: list  # (python line, [(first, last) Fortran lines]) from the block comments


def read_pyrec(path: Path):
    if not path.exists():
        return None
    text = path.read_text()
    lines = text.splitlines()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        tokens = []
    blocks = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("#") and "Fortran line" in lines[i]:
            start = i
            comment = lines[i]
            while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("#") and ")" not in comment.split(
                    "Fortran line", 1)[1]:
                i += 1
                comment += " " + lines[i].lstrip("# ")
            cited = comment.split("Fortran line", 1)[1]
            cited = re.split(r"[);]|\blabel\b", cited)[0]
            ranges = []
            for a, b in re.findall(r"(\d+)\s*(?:[–-]\s*(\d+))?", cited):
                ranges.append((int(a), int(b or a)))
            if ranges:
                blocks.append((start + 1, ranges))
        i += 1
    return PyMod(path, lines, tokens, blocks)


def py_block(py: PyMod, fline: int):
    """The pyrec lines [first, last) of the block whose comment cites Fortran line fline (the narrowest)."""
    best = None
    for k, (pl, ranges) in enumerate(py.blocks):
        for a, b in ranges:
            if a <= fline <= b and (best is None or b - a < best[0]):
                end = py.blocks[k + 1][0] if k + 1 < len(py.blocks) else len(py.lines) + 1
                best = (b - a, pl, end)
    return (best[1], best[2]) if best else None


def py_locate(py, fline: int, keys=()) -> str:
    """'pyrec line N' for Fortran line fline: the first line of its block holding one of keys, else the block."""
    if py is None:
        return "no pyrec module"
    blk = py_block(py, fline)
    if not blk:
        return "not located"
    for n in range(blk[0], blk[1]):
        text = py.lines[n - 1].split("#")[0].lower()
        if any(re.search(k, text) for k in keys):
            return f"py {n}"
    return f"py block {blk[0]}"


# ---------------------------------------------------------------------------------------------------------------
# The checks


@dataclass
class Finding:
    kind: str
    fline: object  # int, or "-" for a finding of the pyrec module alone
    where: str  # the pyrec line, or a note
    text: str


def powi(n: int) -> str:
    """gcc's multiplication chain for x**n, written out (x2 = x*x, x3 = x2*x, ...)."""
    steps = {}

    def build(k):
        if k == 1 or k in steps:
            return
        t = POWI_TABLE[k] if k < len(POWI_TABLE) else k // 2
        build(k - t)
        build(t)
        steps[k] = f"x{k} = {'x' if k - t == 1 else f'x{k - t}'}*{'x' if t == 1 else f'x{t}'}"

    build(abs(n))
    chain = ", ".join(steps[k] for k in sorted(steps))
    return chain + (f"; x**{n} = 1/x{-n}" if n < 0 else "")


def _operand_left(code: str, i: int) -> str:
    j = i - 1
    while j >= 0 and code[j] == " ":
        j -= 1
    end = j + 1
    if j >= 0 and code[j] == ")":
        depth = 0
        while j >= 0:
            depth += code[j] == ")"
            depth -= code[j] == "("
            if depth == 0:
                break
            j -= 1
        j -= 1
    while j >= 0 and (code[j].isalnum() or code[j] in "_.%"):
        j -= 1
    return code[j + 1:end].strip()


def _operand_right(code: str, i: int) -> str:
    j = i + 2
    while j < len(code) and code[j] == " ":
        j += 1
    m = re.match(r"[+-]?\s*(\((?:[^()]|\([^()]*\))*\)|(?:\d+\.?\d*|\.\d+)(?:[ED][+-]?\d+)?(?:_\w+)?|"
                 r"\w+(?:\s*\((?:[^()]|\([^()]*\))*\))?)", code[j:])
    return m.group(0).replace(" ", "") if m else ""


def _literal(text: str):
    """The value of a numeric literal, else None."""
    t = re.sub(r"_\w+$", "", text).replace("D", "E")
    try:
        return float(t) if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)(E[+-]?\d+)?", t) else None
    except ValueError:
        return None


def check_powers(u: Unit, mods: dict, py) -> list:
    out = []
    for s in executable(u):
        for m in re.finditer(r"\*\*", s.code):
            base, expo = _operand_left(s.code, m.start()), _operand_right(s.code, m.start())
            e = expo
            while e.startswith("(") and e.endswith(")") and match_paren(e, 0) == len(e) - 1:
                e = e[1:-1]
            bname = re.match(r"\w+", base)
            if _literal(base) is not None or (bname and type_of(bname.group(0), u, mods) == "INTEGER"):
                continue  # an integer power of an integer, or a constant folded by the compiler
            key = [re.escape(bname.group(0).lower()) if bname else r"\*\*"]
            ln = line_at(s, m.start())
            if re.fullmatch(r"[+-]?\d+", e):
                n = int(e)
                if n in (0, 1):
                    continue
                note = f"{base}**{e}: gfortran multiplies ({powi(n)})"
            elif _literal(e) is not None:
                v = _literal(e)
                if v == 2.0:
                    note = f"{base}**{e}: a real 2.0 exponent, compiled as x*x"
                elif v == -1.0:
                    note = f"{base}**{e}: a real -1.0 exponent, compiled as 1/x"
                else:
                    continue
            else:
                names = re.findall(r"[A-Z_]\w*", e)
                if not names or "." in re.sub(r"[A-Z_]\w*", "", e):
                    continue
                if all(type_of(nm, u, mods) == "INTEGER" for nm in names if not re.match(r"[A-Z]+\(", nm)):
                    note = f"{base}**{e}: an integer exponent at run time, gfortran calls __powidf2 " \
                           "(binary powering: y = x if n odd; x = x*x, y = y*x for each further bit)"
                else:
                    continue
            out.append(Finding("power", ln, py_locate(py, ln, key), note))
    return out


def check_py_powers(py, int_expos: set) -> list:
    """** in the pyrec module with an integer (or 2.0) literal exponent, or an exponent named like the Fortran's
    integer exponents."""
    out = []
    if py is None:
        return out
    toks = [t for t in py.tokens if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT,
                                                    tokenize.INDENT, tokenize.DEDENT)]
    for k, t in enumerate(toks):
        if t.type != tokenize.OP or t.string != "**" or k + 1 >= len(toks):
            continue
        prev = toks[k - 1]
        if prev.type == tokenize.NUMBER and re.fullmatch(r"\d+", prev.string):
            continue  # an integer base
        j = k + 1
        while j < len(toks) and toks[j].string in "(-+":
            j += 1
        if j >= len(toks):
            continue
        x = toks[j]
        if x.type == tokenize.NUMBER and (re.fullmatch(r"\d+", x.string) or x.string in ("2.0", "2.")):
            if x.string in ("0", "1"):
                continue
            note = f"** {x.string}: Python calls pow; write the product gfortran computes"
        elif x.type == tokenize.NAME and x.string in int_expos:
            note = f"** {x.string}: the Fortran's exponent is an integer (gfortran: __powidf2); Python calls pow"
        else:
            continue
        out.append(Finding("power", "-", f"py {t.start[0]}", note + f": {py.lines[t.start[0] - 1].strip()[:70]}"))
    return out


def compile_vec(path: Path, work: Path) -> tuple:
    """Compile the file as the Makefile does, plus -g (which leaves gcc's code unchanged) for the line of each call,
    with gfortran's vectorization report; return (report lines, {source line: {called symbol: count}}), or
    (None, message)."""
    mods = work / "mods"
    obj = work / "obj"
    obj.mkdir(parents=True, exist_ok=True)
    build_mods(mods)
    info, o = obj / f"{path.stem}.vec", obj / f"{path.stem}.o"
    cmd = ["gfortran", *FFLAGS, "-g", f"-J{mods}", f"-fopt-info-vec-optimized={info}", "-c", str(path), "-o", str(o)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=obj)
    if r.returncode != 0:
        return None, "compile failed: " + (r.stderr.strip().splitlines() or [""])[-1][:100]
    report = info.read_text().splitlines() if info.exists() else []
    dump = subprocess.run(["objdump", "-dlr", str(o)], capture_output=True, text=True).stdout
    calls, line = {}, 0
    for rec in dump.splitlines():
        m = re.match(rf"^/.*/{re.escape(path.name)}:(\d+)", rec)
        if m:
            line = int(m.group(1))
            continue
        m = re.search(r"R_X86_64_PLT32\s+([\w.]+)", rec)
        if m and (m.group(1).startswith("_ZGV") or m.group(1) in set(VECTOR_FUNCS.values()) | {"pow"}):
            calls.setdefault(line, {}).setdefault(m.group(1), 0)
            calls[line][m.group(1)] += 1
    return report, calls


def build_mods(mods: Path) -> None:
    """The .mod files of every module of yrec/src, in the work folder (once; rebuilt when a source is newer)."""
    mods.mkdir(parents=True, exist_ok=True)
    sources = sorted(SRC.glob("*_mod.f"))
    stamp = mods / ".built"
    if stamp.exists() and all(p.stat().st_mtime <= stamp.stat().st_mtime for p in sources):
        return
    todo = sorted(sources, key=lambda p: p.name != "dimensions_mod.f")
    while todo:
        left = []
        for p in todo:
            r = subprocess.run(["gfortran", *FFLAGS, f"-J{mods}", "-fsyntax-only", str(p)],
                               capture_output=True, text=True, cwd=mods)
            if r.returncode != 0:
                left.append(p)
        if len(left) == len(todo):
            print(f"precheck: could not build the modules {[p.name for p in left]}", file=sys.stderr)
            break
        todo = left
    stamp.touch()


def loops_of(u: Unit) -> list:
    """(index, DO statement, end statement, statements inside) for each DO loop of a unit."""
    stmts = executable(u)
    loops, stack = [], []
    for k, s in enumerate(stmts):
        if s.label:
            while stack and stack[-1][1] == s.label:
                start, _, var = stack.pop()
                loops.append((var, stmts[start], s, stmts[start:k + 1]))
        m = DO_RE.match(s.code) if not s.code.startswith("DOUBLE") else None
        if m:
            stack.append((k, m.group(1) or "", m.group(2)))
        elif re.match(r"^DO(\s+WHILE|\s*$)", s.code):
            stack.append((k, "", ""))
        elif re.match(r"^END\s*DO\b", s.code) and stack and not stack[-1][1]:
            start, _, var = stack.pop()
            loops.append((var, stmts[start], s, stmts[start:k + 1]))
    return loops


def check_libmvec(units: list, path: Path, work: Path, py) -> list:
    report, calls = compile_vec(path, work)
    if report is None:
        return [Finding("libmvec", "-", "", calls)]
    uses = py is not None and any(t.type == tokenize.NAME and t.string == "libmvec" for t in py.tokens)
    loops = [lp for u in units for lp in loops_of(u)]
    vec_lines = {int(m.group(1)) for m in (re.match(r".*?:(\d+):\d+: optimized: loop", r) for r in report) if m}
    out = []
    for ln in sorted(calls):
        vector = {k: n for k, n in calls[ln].items() if k.startswith("_ZGV")}
        if not vector:
            continue
        scalar = {k: n for k, n in calls[ln].items() if not k.startswith("_ZGV")}
        cand = [lp for lp in loops if lp[1].line <= ln <= lp[2].line and lp[1].line in vec_lines]
        span = f"loop {cand[-1][1].line}–{cand[-1][2].line}" if cand else "a block"
        note = f"{span} vectorized: " + ", ".join(f"{k} x{n}" for k, n in vector.items()) + \
            (" (scalar " + ", ".join(f"{k} x{n}" for k, n in scalar.items()) + " on the same line)" if scalar else "")
        out.append(Finding("libmvec", ln, py_locate(py, ln, [r"libmvec"]) +
                           ("" if uses else ", module has no libmvec"), note))
    return out


def check_logic(u: Unit, py) -> list:
    out = []
    for s in executable(u):
        if re.search(r"\.N?EQV\.", s.code) and re.search(r"\.(OR|AND)\.", s.code):
            out.append(Finding("logic", s.line, py_locate(py, s.line, [r"!=|==|\^"]),
                               ".EQV./.NEQV. with .OR./.AND. (lowest precedence): " + s.code[:90]))
    return out


def _single_exact(v: float) -> bool:
    return struct.unpack("f", struct.pack("f", v))[0] == v


def check_single(u: Unit, py) -> list:
    out = []
    for s in u.stmts[1:]:
        if s.code.startswith(("FORMAT", "IMPLICIT")) or END_RE.match(s.code):
            continue
        code = DOTOP_RE.sub(lambda m: " " * len(m.group(0)), s.code)
        for m in REAL_LIT_RE.finditer(code):
            lit, kind = m.group(1), m.group(2)
            if "D" in lit or kind:
                continue
            v = float(lit.replace("D", "E"))
            if _single_exact(v):
                continue
            ln = line_at(s, m.start())
            ctx = "DATA" if s.code.startswith("DATA") else "comparison" if re.search(
                r"\.(LT|LE|GT|GE|EQ|NE)\.|[<>]=?|==|/=", s.code) else "arithmetic"
            f32 = struct.unpack("f", struct.pack("f", v))[0]
            where = py_single(py, ln, v, f32)
            out.append(Finding("single", ln, where, f"{lit} in {ctx} is single precision ({f32!r})"))
    return out


def py_single(py, fline: int, v: float, f32: float) -> str:
    """Whether the pyrec block writes the literal as float32 (ok) or as a double (to fix)."""
    if py is None:
        return "no pyrec module"
    blk = py_block(py, fline) or (0, 0)
    for t in py.tokens:
        if t.type != tokenize.NUMBER or not blk[0] <= t.start[0] < blk[1]:
            continue
        try:
            x = float(t.string)
        except ValueError:
            continue
        if x in (v, f32):
            ok = "float32" in py.lines[t.start[0] - 1] or x == f32 != v
            return f"py {t.start[0]}" + (" (float32: ok)" if ok else " (a double: to fix)")
    for t in py.tokens:  # a module-level constant: float(np.float32(...))
        if t.type == tokenize.NUMBER and "float32" in py.lines[t.start[0] - 1]:
            try:
                if float(t.string) == v:
                    return f"py {t.start[0]} (a float32 constant: ok if used here)"
            except ValueError:
                pass
    return f"py block {blk[0]} (literal not found)" if blk[0] else "not located"


def _first_use(name: str, stmts: list):
    """'read', 'write', or None for the first statement in stmts that names `name`."""
    pat = re.compile(rf"(?<![\w%]){name}(?!\w)")
    for s in stmts:
        c = s.code
        if not pat.search(c):
            continue
        body = c
        m = re.match(r"^IF\s*\(", c)
        if m:
            close = match_paren(c, m.end() - 1)
            if pat.search(c[:close + 1]):
                return "read", s
            body = c[close + 1:].strip()
        if re.match(rf"^DO\s*\d*\s*,?\s*{name}\s*=", body):
            rest = body.split("=", 1)[1]
            return ("read", s) if pat.search(rest) else ("write", s)
        a = re.match(rf"^{name}\s*(\((?:[^()]|\([^()]*\))*\))?\s*=(?!=)(.*)$", body)
        if a:
            if pat.search(a.group(2)) or (a.group(1) and pat.search(a.group(1))):
                return "read", s
            return "write", s
        if re.match(r"^READ\b", body) or re.search(rf",\s*{name}\s*=(?!=)", body):
            return "write", s  # read into, or an implied-DO index
        if re.match(r"^CALL\b", body):
            return "write", s  # taken as set by the call (an argument it only reads is missed)
        return "read", s
    return None, None


def check_saved(u: Unit, py) -> list:
    if u.kind not in ("SUBROUTINE", "FUNCTION"):
        return []
    locals_ = (set(u.types) | u.arrays) - set(u.args) - u.params - {u.name}
    saved = (locals_ if u.save_all else (u.save_names & locals_)) | (set(u.data_names) & locals_) | \
        (u.init_names & locals_)
    if not saved:
        return []
    stmts = executable(u)
    code = "\n".join(x.code for x in stmts)
    saved = {n for n in saved if n in u.arrays or not re.search(rf"(?<![\w%]){n}\s*\(", code)}  # not functions
    carried = []
    for name in sorted(saved):
        how, s = _first_use(name, stmts)
        assigned = any(re.match(rf"^(IF\s*\(.*\)\s*)?{name}\s*(\(.*?\))?\s*=(?!=)", x.code) for x in stmts)
        if how == "read" and not (name in u.data_names and not assigned):
            carried.append(f"{name} (read at {s.line}{', DATA' if name in u.data_names else ''})")
        elif name in u.data_names and assigned:
            carried.append(f"{name} (DATA at {u.data_names[name]}, set later)")
    if not carried:
        return []
    how = "SAVE" if u.save_all else "SAVE list" if u.save_names else "DATA"
    where = "no pyrec module" if py is None else "module-level in pyrec: " + (", ".join(
        n.split()[0].lower() for n in carried if re.search(rf"^{n.split()[0].lower()}\s*[:=]",
                                                            "\n".join(py.lines), re.M)) or "none found")
    return [Finding("saved", u.stmts[0].line, where,
                    f"{u.name} ({how}): {len(carried)} kept between calls: {'; '.join(carried[:6])}"
                    f"{'; ...' if len(carried) > 6 else ''}; replay a sequence of calls")]


def check_reads(u: Unit, py) -> list:
    out = []
    formats = {s.label: s for s in u.stmts if s.label and s.code.startswith("FORMAT")}
    for s in executable(u):
        body = s.code
        m = re.match(r"^IF\s*\(", body)
        if m:
            body = body[match_paren(body, m.end() - 1) + 1:].strip()
        if not re.match(r"^READ\s*[(*\d']", body):
            continue
        if body.startswith("READ("):
            close = match_paren(body, 4)
            ctl = split_top(body[5:close])
            items = body[close + 1:].strip()
        else:
            ctl = ["*", body[4:].split(",")[0].strip()]
            items = ",".join(body[4:].split(",")[1:])
        fmt = next((c.split("=", 1)[1].strip() for c in ctl if c.startswith("FMT")), None)
        if fmt is None:
            fmt = ctl[1] if len(ctl) > 1 and "=" not in ctl[1] else ""
        if any(c.startswith("NML") for c in ctl):
            note = "namelist read"
        elif fmt == "*":
            if not items:
                continue
            note = f"list-directed read of {items[:50]}"
        else:
            lit = re.search(r"'(\([^']*\))'", s.raw) if fmt.startswith("'") else None
            text = formats[fmt].raw if fmt in formats else lit.group(1) if lit else ""
            spec = text[text.find("("):] if text else fmt
            spec_u = re.sub(r"'[^']*'|\"[^\"]*\"", "", spec.upper())
            skips = sorted(set(re.findall(r"\d*X|T[LR]?\d+", spec_u)))
            reals = sorted(set(re.findall(r"\d*[FEDG]\d+\.\d+(?:E\d+)?", spec_u)))
            if not skips and not reals:
                continue
            note = f"formatted read (FORMAT {fmt}: {re.sub(chr(32) + '+', ' ', spec.strip())[:70]})"
            if skips:
                note += f"; skips {', '.join(skips)}"
            if reals:
                note += f"; real fields {', '.join(reals)}: one correctly rounded conversion each"
        out.append(Finding("read", s.line, py_locate(py, s.line, [r"read\(|_fields|float\("]), note))
    return out


def check_doindex(u: Unit, mods: dict, py) -> list:
    out = []
    stmts = executable(u)
    for var, do, end, _ in loops_of(u):
        if not var:
            continue
        if var not in u.types and type_of(var, u, mods):
            out.append(Finding("doindex", do.line, py_locate(py, do.line, [rf"\b{var.lower()}\b"]),
                               f"DO {var}: a module variable as DO index (keeps last + 1 after the loop)"))
            continue
        k = stmts.index(end)
        how, s = _first_use(var, stmts[k + 1:])
        if how == "read":
            blk = py_block(py, do.line) if py else None
            hint = ""
            if blk:
                body = "\n".join(py.lines[blk[0] - 1:blk[1] - 1])
                hint = "; pyrec loops on it: check" if re.search(rf"\bfor {var.lower()} in\b", body) else \
                    "; pyrec loops on another name: likely handled"
            out.append(Finding("doindex", s.line, py_locate(py, s.line, [rf"\b{var.lower()}\b"]) + hint,
                               f"{var} read after the DO loop {do.line}–{end.line} "
                               "(last + 1 on completion, its value at an exit otherwise)"))
    return out


NUMPY_RE = re.compile(r"\bnp\.(sum|dot|exp|log|log10|power|cumsum|prod|mean|einsum|matmul|linalg\.\w+|"
                      r"polyval|interp)\b|\.sum\(\)|\.dot\(")


def check_numpy(py) -> list:
    out = []
    if py is None:
        return out
    for n, line in enumerate(py.lines, start=1):
        code = line.split("#")[0]
        m = NUMPY_RE.search(code)
        if m:
            out.append(Finding("numpy", "-", f"py {n}", f"{m.group(0)}: the Fortran's loop order and libm? "
                                                         f"{code.strip()[:70]}"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Kernels that read run-time globals (Nov 15, 2026, step 7 of the plan to the milestone)
#
# Numba reads a module-level name as a constant frozen when a kernel is compiled (and the disk cache keeps that
# value), so run-time settings must reach kernels as arguments; only fixed UPPERCASE constants may be module-level
# (the project's rule, Nov 15, 2026). The check reads each pyrec module's syntax tree (nothing is imported or
# compiled): a kernel is a function decorated with an njit (accel.njit, numba.njit) or passed to one at module level
# (`_x_nb = accel.njit(x)`); every name it reads that is not its own (an argument, a local, a nested function's) is
# looked up among the module's top-level bindings, and every attribute it reads of a pyrec module among that
# module's. Allowed: functions, classes, modules, other kernels, builtins, names imported from outside pyrec, and
# constants (a name whose first letter, after leading underscores, is upper case) that nothing rebinds at run time.
# Flagged: a lower-case module variable (pyrec's translation of a Fortran module variable or SAVE'd local), an
# upper-case name some code rebinds (`accel.USE_NUMBA = ...` in a test, or `global NAME` in a function), and a
# kernel defined inside a function (its free names may be the enclosing function's locals, frozen per compile).

KERNEL_DECOR_RE = re.compile(r"(^|\.)njit\b")
# Names bound once at import to a function, which the check cannot see through their binding (libmvec's `exp_nb` and
# the others: `exp_nb, ... = _EXT` or `= math.exp, ...` in an if/else, by whether Numba and libmvec are present).
IMPORT_FUNCTIONS = {("libmvec", n) for n in ("exp_nb", "log_nb", "log10_nb", "pow_nb")}
_BINDINGS = {}


def _is_njit_call(node) -> bool:
    """Whether node is a call of njit (accel.njit(f), numba.njit(f), numba.njit(cache=True)(f))."""
    while isinstance(node, ast.Call):
        if KERNEL_DECOR_RE.search(ast.unparse(node.func)):
            return True
        node = node.func
    return False


def _top_level(body: list):
    """The statements at a module's top level, looking into if/try/with blocks (not into defs or classes)."""
    for st in body:
        yield st
        if isinstance(st, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            for part in ("body", "orelse", "finalbody"):
                yield from _top_level(getattr(st, part, []))
            for h in getattr(st, "handlers", []):
                yield from _top_level(h.body)


def _pyrec_module(name: str) -> bool:
    return (PYREC / f"{name}.py").exists()


def module_bindings(stem: str) -> dict:
    """{name: (kind, detail)} of pyrec module stem's top-level names. kind: 'function', 'class', 'kernel' (a value
    made by njit), 'module' (detail: the pyrec stem, or None outside pyrec), 'external' (imported from outside
    pyrec), 'from' (detail: (pyrec stem, name), resolved by resolve()), 'value' (detail: the line), or 'alias'
    (detail: the expression assigned, a name or an attribute)."""
    if stem in _BINDINGS:
        return _BINDINGS[stem]
    out = {}
    _BINDINGS[stem] = out
    path = PYREC / f"{stem}.py"
    if not path.exists():
        return out
    tree = ast.parse(path.read_text())

    def bind(name, kind, detail=None):
        old = out.get(name)
        if old is None or kind == "value":       # a name bound to a value anywhere counts as a value
            out[name] = (kind, detail)

    for st in _top_level(tree.body):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dec = any(KERNEL_DECOR_RE.search(ast.unparse(d)) for d in st.decorator_list)
            bind(st.name, "kernel" if dec else "function")
        elif isinstance(st, ast.ClassDef):
            bind(st.name, "class")
        elif isinstance(st, ast.Import):
            for al in st.names:
                top = PYREC.old_module(al.name).split(".")  # the names before the move into pyrec_oop's folders
                pyrec = top[0] == "pyrec" and len(top) > 1 and _pyrec_module(top[1])
                bind(al.asname or top[0], "module", top[1] if pyrec and al.asname else None)
        elif isinstance(st, ast.ImportFrom):
            for al in st.names:
                nm = al.asname or al.name
                module = PYREC.old_from(st.module or "", al.name)  # the names before the move
                if module == "pyrec" and _pyrec_module(al.name):
                    bind(nm, "module", al.name)
                elif module.startswith("pyrec.") and _pyrec_module(module.split(".")[1]):
                    bind(nm, "from", (module.split(".")[1], al.name))
                else:
                    bind(nm, "external")
        elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            value = st.value
            for tg in targets:
                names = [e for e in ast.walk(tg) if isinstance(e, ast.Name)]
                for e in names:
                    if value is not None and _is_njit_call(value):
                        bind(e.id, "kernel")
                    elif isinstance(st, ast.Assign) and len(names) == 1 and \
                            isinstance(value, (ast.Name, ast.Attribute)):
                        bind(e.id, "alias", ast.unparse(value))
                    else:
                        bind(e.id, "value", st.lineno)
    return out


def resolve(stem: str, name: str, seen=None) -> tuple:
    """(kind, detail) of name in pyrec module stem, following imports from pyrec modules and aliases; ('builtin',
    None) for a builtin, ('unknown', None) where it cannot be found."""
    import builtins
    seen = seen or set()
    if (stem, name) in seen:
        return ("unknown", None)
    seen.add((stem, name))
    b = module_bindings(stem).get(name)
    if b is None:
        return ("builtin", None) if hasattr(builtins, name) else ("unknown", None)
    kind, detail = b
    if kind == "from":
        return resolve(detail[0], detail[1], seen)
    if kind == "alias":
        parts = detail.split(".")
        head = resolve(stem, parts[0], seen)
        if len(parts) == 1:
            return head
        if head[0] == "module" and head[1]:
            return resolve(head[1], parts[1], seen)
        return ("external", None) if head[0] in ("module", "external") else ("value", None)
    return b


def runtime_rebinds() -> set:
    """{(pyrec stem or '?', NAME)}: upper-case names some code rebinds at run time, by an attribute assignment
    (`accel.USE_NUMBA = False`, in pyrec, its tests, or its scripts) or by `global NAME` in a function."""
    out = set()
    for path in list(PYREC.glob("*.py")) + list((PYREC.parent / "tests").glob("*.py")) + \
            list((PYREC.parent / "scripts").glob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        alias = {}
        for st in ast.walk(tree):
            if isinstance(st, ast.ImportFrom):
                for al in st.names:
                    if PYREC.old_from(st.module or "", al.name) == "pyrec":
                        alias[al.asname or al.name] = al.name
            elif isinstance(st, ast.Import):
                for al in st.names:
                    if PYREC.old_module(al.name).startswith("pyrec.") and al.asname:
                        alias[al.asname] = al.name.split(".")[-1]
        for st in ast.walk(tree):
            if isinstance(st, ast.Attribute) and isinstance(st.ctx, ast.Store) and isinstance(st.value, ast.Name):
                if st.attr.lstrip("_")[:1].isupper():
                    out.add((alias.get(st.value.id, "?"), st.attr))
            elif isinstance(st, ast.Global) and path in PYREC.glob("*.py"):
                for nm in st.names:
                    out.add((path.stem, nm))
    return out


def _own_names(fn) -> set:
    """The names a function (and the functions, lambdas, and comprehensions inside it) binds: its own."""
    own = set()
    for n in ast.walk(fn):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = n.args
            for x in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + \
                    ([a.kwarg] if a.kwarg else []):
                own.add(x.arg)
            if not isinstance(n, ast.Lambda) and n is not fn:
                own.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            own.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            own.add(n.name)
    return own


def kernels_of(stem: str, tree) -> list:
    """[(function node, nested)] of the kernels in a module: decorated with njit, or passed to an njit call at the
    top level; nested is True for a kernel defined inside a function."""
    top = {st.name: st for st in _top_level(tree.body) if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out, seen = [], set()
    for st in _top_level(tree.body):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                any(KERNEL_DECOR_RE.search(ast.unparse(d)) for d in st.decorator_list):
            out.append((st, False)); seen.add(st.name)
        elif isinstance(st, (ast.Assign, ast.AnnAssign)) and st.value is not None and _is_njit_call(st.value):
            node = st.value
            while isinstance(node, ast.Call):
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id in top and arg.id not in seen:
                        out.append((top[arg.id], False)); seen.add(arg.id)
                node = node.func
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                        any(KERNEL_DECOR_RE.search(ast.unparse(d)) for d in n.decorator_list) and n.name not in seen:
                    out.append((n, True)); seen.add(n.name)
    return out


def check_globals(stem: str, rebinds: set = None) -> list:
    """Findings 'globals' for pyrec module stem: each kernel's reads of run-time module-level names (above)."""
    path = PYREC / f"{stem}.py"
    if not path.exists():
        return []
    tree = ast.parse(path.read_text())
    rebinds = runtime_rebinds() if rebinds is None else rebinds
    out = []
    ok_kinds = ("function", "class", "kernel", "module", "external", "builtin")

    def constant(name):
        return name.lstrip("_")[:1].isupper()

    for fn, nested in kernels_of(stem, tree):
        if nested:
            out.append(Finding("globals", "-", f"py {fn.lineno}", f"{fn.name}: a kernel defined inside a function "
                               "(its free names may be the enclosing function's locals, frozen when it compiles)"))
        own = _own_names(fn)
        flagged = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and isinstance(n.ctx, ast.Load) and \
                    n.value.id not in own:
                base = resolve(stem, n.value.id)
                if base[0] != "module" or not base[1]:
                    continue
                mod, attr = base[1], n.attr
                kind, detail = resolve(mod, attr)
                key = f"{mod}.{attr}"
                if key in flagged:
                    continue
                if kind in ok_kinds and kind != "builtin" or (mod, attr) in IMPORT_FUNCTIONS:
                    continue
                if kind == "unknown":
                    msg = f"reads {key}, not found in {mod}.py"
                elif not constant(attr):
                    msg = f"reads {key}, a module variable ({mod}.py line {detail}): pass it as an argument"
                elif (mod, attr) in rebinds or ("?", attr) in rebinds:
                    msg = f"reads {key}, a constant some code rebinds at run time: pass it as an argument"
                else:
                    continue
                flagged.add(key)
                out.append(Finding("globals", "-", f"py {n.lineno}", f"{fn.name}: {msg}"))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in own:
                if n.id in flagged:
                    continue
                kind, detail = resolve(stem, n.id)
                b = module_bindings(stem).get(n.id, ("", None))
                if kind in ok_kinds or (stem, n.id) in IMPORT_FUNCTIONS or \
                        (b[0] == "from" and tuple(b[1]) in IMPORT_FUNCTIONS):
                    continue
                origin = f"{b[1][0]}.py" if b[0] == "from" else f"line {detail}" if detail else "?"
                if kind == "unknown":
                    msg = f"reads {n.id}, not found (a star import, or a name bound elsewhere)"
                elif not constant(n.id):
                    msg = f"reads {n.id}, a module-level variable ({origin}): pass it as an argument"
                elif (stem, n.id) in rebinds or ("?", n.id) in rebinds or \
                        (b[0] == "from" and (b[1][0], b[1][1]) in rebinds):
                    msg = f"reads {n.id}, a constant some code rebinds at run time: pass it as an argument"
                else:
                    continue
                flagged.add(n.id)
                out.append(Finding("globals", "-", f"py {n.lineno}", f"{fn.name}: {msg}"))
    return sorted(out, key=lambda f: int(f.where.split()[1]))


def run_globals(stems: list) -> None:
    """--globals: the check over the given pyrec modules (all of YREC's files' modules when none are given)."""
    stems = stems or sorted(p.stem for p in PYREC.glob("*.py") if p.stem != "__init__")
    rebinds = runtime_rebinds()
    nk = nf = 0
    for stem in stems:
        path = PYREC / f"{stem}.py"
        if not path.exists():
            continue
        nk += len(kernels_of(stem, ast.parse(path.read_text())))
        found = check_globals(stem, rebinds)
        nf += len(found)
        if found:
            print(f"== {stem}.py ({len(found)})")
            for f in found:
                print(f"  {f.where:8s} {f.text}")
    print(f"\n{len(stems)} modules, {nk} kernels; {nf} reads of run-time globals flagged")


# ---------------------------------------------------------------------------------------------------------------
# The static report (--report, --json): module state, saved state, I/O, Numba, and kernel interfaces, through the
# call graph


PATH_CSV = ROOT / "build" / "solar" / "path.csv"  # gcov of the solar run: a working file, not in the repository
MOD_DECL_RE = re.compile(r"^(REAL\s*\*\s*\d+|REAL|DOUBLE\s*PRECISION|INTEGER(?:\s*\*\s*\d+)?|LOGICAL(?:\s*\*\s*\d+)?|"
                         r"CHARACTER(?:\s*\*\s*(?:\d+|\(\s*[*\w]+\s*\)))?)\s*((?:,\s*\w+(?:\([^)]*\))?\s*)*)::(.*)$")
NAME_PAREN_RE = re.compile(r"(?<![\w])([A-Z_][A-Z0-9_]*)\s*(\()?")
IO_RE = re.compile(r"^(READ|WRITE|PRINT|OPEN|CLOSE|INQUIRE|REWIND|BACKSPACE|ENDFILE|FLUSH)\b\s*(.*)$")
INTRINSIC_SUBS = {"DATE_AND_TIME", "SYSTEM_CLOCK", "CPU_TIME", "GETARG", "GET_COMMAND_ARGUMENT", "EXIT", "FLUSH",
                  "RANDOM_NUMBER", "RANDOM_SEED", "GETENV", "GET_ENVIRONMENT_VARIABLE", "SYSTEM"}
IO_WRITES_SPEC = {"IOSTAT", "EXIST", "OPENED", "NUMBER", "NAMED", "NAME", "SIZE", "NEXTREC", "IOMSG", "RECL",
                  "FORM", "ACCESS", "SEQUENTIAL", "DIRECT", "FORMATTED", "UNFORMATTED", "POSITION", "ACTION",
                  "READ", "WRITE", "READWRITE", "BLANK", "DELIM", "PAD"}


@dataclass
class ModVar:
    name: str
    module: str
    type: str  # REAL*8, INTEGER*4, LOGICAL*4, CHARACTER*n
    dims: str  # the declared bounds, as written ("" for a scalar)
    shape: list  # the extents, evaluated from the PARAMETERs ([] for a scalar; None where not evaluated)
    parameter: bool
    private: bool

    def as_json(self) -> dict:
        return {"module": self.module, "type": self.type, "dims": self.dims, "shape": self.shape,
                "parameter": self.parameter}


def _norm_type(t: str) -> str:
    t = re.sub(r"\s+", "", t)
    if t in ("REAL", "DOUBLEPRECISION"):
        return "REAL*8" if t.startswith("D") else "REAL*4"
    return {"INTEGER": "INTEGER*4", "LOGICAL": "LOGICAL*4"}.get(t, t)


def _eval_int(expr: str, params: dict):
    """An integer constant expression, with the PARAMETERs known; None where it cannot be evaluated."""
    e = re.sub(r"[A-Z_]\w*", lambda m: str(params.get(m.group(0), "?")), expr.replace(" ", ""))
    if "?" in e or not re.fullmatch(r"[\d+\-*/()]+", e):
        return None
    try:
        return int(eval(e.replace("/", "//"), {"__builtins__": {}}))  # digits and + - * / ( ) only
    except (SyntaxError, ZeroDivisionError, ValueError):
        return None


def _shape(dims: str, params: dict):
    if not dims:
        return []
    out = []
    for d in split_top(dims):
        lo, hi = (d.split(":", 1) if ":" in d else ("1", d))
        a, b = _eval_int(lo, params), _eval_int(hi, params)
        if a is None or b is None:
            return None
        out.append(b - a + 1)
    return out


class Index:
    """Every program unit of yrec/src: the modules' variables (with types and shapes), the routines by name, the
    arguments each routine reads and writes (to a fixed point over the call graph), and the solar path."""

    def __init__(self, src: Path):
        self.files = {}  # stem -> [Unit]
        self.routines = {}  # NAME -> (stem, Unit)
        self.mods = {}  # MODULE -> {NAME: ModVar}
        self.mod_uses = {}  # MODULE -> [MODULE]
        params = {}
        for path in sorted(src.glob("*.f")):
            units = parse_units(read_fortran(path))
            self.files[path.stem] = units
            for u in units:
                if u.kind == "MODULE":
                    self._read_module(u, params)
                else:
                    self.routines.setdefault(u.name, (path.stem, u))
        self.functions = {n for n, (_, u) in self.routines.items() if u.kind == "FUNCTION"}
        self._exports = {}
        self.path = self._read_path()
        self.intents = {n: (set(), set()) for n in self.routines}  # positions read, positions written
        self.effects = {}
        for _ in range(20):
            changed = False
            for n, (_, u) in self.routines.items():
                eff = unit_effects(u, self)
                self.effects[n] = eff
                first = flow_state(u, eff, set(u.args), elements_set=True)  # read before it is set: an input
                pos_r = {k for k, a in enumerate(u.args) if a in first}
                pos_w = {k for k, a in enumerate(u.args) if a in eff.writes_any}
                if (pos_r, pos_w) != self.intents[n]:
                    self.intents[n] = (pos_r, pos_w)
                    changed = True
            if not changed:
                break

    def _read_module(self, u: Unit, params: dict) -> None:
        vs = self.mods.setdefault(u.name, {})
        self.mod_uses[u.name] = list(u.uses)
        local = dict(params)
        for s in u.stmts[1:]:
            m = MOD_DECL_RE.match(s.code)
            if not m:
                d = DECL_RE.match(s.code)
                if d and not s.code.startswith("DATA"):
                    m2 = re.match(r"^(.*?)(\s+[A-Z_].*)$", s.code)
                    typ, attrs, rest = (m2.group(1), "", m2.group(2)) if m2 else (d.group(1), "", d.group(2))
                else:
                    continue
            else:
                typ, attrs, rest = m.group(1), m.group(2), m.group(3)
            typ = _norm_type(typ)
            for item in split_top(rest):
                im = re.match(r"(\w+)\s*(?:\((.*)\))?\s*(?:=\s*(.*))?$", item)
                if not im:
                    continue
                name, dims, value = im.group(1), im.group(2) or "", im.group(3)
                if "PARAMETER" in attrs and value is not None:
                    v = _eval_int(value, local)
                    if v is not None:
                        local[name] = v
                        if "PRIVATE" not in attrs:
                            params[name] = v
                vs[name] = ModVar(name, u.name, typ, dims, _shape(dims, local), "PARAMETER" in attrs,
                                  "PRIVATE" in attrs)

    def exports(self, module: str) -> dict:
        """The names a USE of `module` brings in: its public variables and those of the modules it USEs."""
        if module not in self._exports:
            self._exports[module] = {}
            out = {}
            for m in self.mod_uses.get(module, []):
                out.update(self.exports(m))
            out.update({n: v for n, v in self.mods.get(module, {}).items() if not v.private})
            self._exports[module] = out
        return self._exports[module]

    def visible(self, u: Unit) -> dict:
        out = {}
        for m in u.uses:
            out.update(self.exports(m))
        return out

    def _read_path(self) -> dict:
        """(file stem, ROUTINE) -> calls in the solar run, from build/solar/path.csv (a working file of the runs)."""
        out = {}
        if PATH_CSV.exists():
            with open(PATH_CSV, newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("calls"):
                        name = row["routine"].split()[0].upper()
                        out[(Path(row["file"]).stem, name)] = int(row["calls"])
        return out

    def on_path(self, stem: str, u: Unit):
        if u.kind == "PROGRAM":
            return self.path.get((stem, "MAIN"))
        return self.path.get((stem, u.name))


@dataclass
class Effects:
    reads_any: set = field(default_factory=set)
    writes_any: set = field(default_factory=set)
    calls: list = field(default_factory=list)  # (NAME, line, [actual args])
    io: list = field(default_factory=list)  # (verb, line, unit text, details)
    stops: list = field(default_factory=list)
    per_stmt: list = field(default_factory=list)  # (Stmt, reads, writes, cond, jumps, ends_flow, elements set)


def _strip_literals(text: str) -> str:
    text = re.sub(r"'[^']*'|\"[^\"]*\"", " ", text)
    text = DOTOP_RE.sub(" ", text)
    return REAL_LIT_RE.sub(" ", text)


def _names(text: str) -> list:
    return re.findall(r"(?<![\w])[A-Z_][A-Z0-9_]*", _strip_literals(text))


class _Ctx:
    def __init__(self, u: Unit, index: Index):
        self.u, self.index = u, index
        self.vars = set(u.types) | u.arrays | set(u.args) | set(index.visible(u))
        self.externals = {n for s in u.stmts for n in (split_top(s.code[8:]) if s.code.startswith("EXTERNAL")
                                                         else [])}
        self.namelists = {}
        for s in u.stmts:
            if s.code.startswith("NAMELIST"):
                for grp, members in re.findall(r"/\s*(\w+)\s*/([^/]*)", s.code):
                    self.namelists.setdefault(grp, []).extend(split_top(members))

    def is_call(self, name: str) -> bool:
        if name in self.u.arrays or self.u.types.get(name) == "CHARACTER":
            return False
        return name in self.externals or name in self.index.functions and name not in self.u.args


def _expr(text: str, ctx: _Ctx, reads: set, writes: set, calls: list, line: int) -> None:
    """The variables an expression reads, and the function calls in it (with what they write)."""
    t = _strip_literals(text)
    pos = 0
    while True:
        m = NAME_PAREN_RE.search(t, pos)
        if not m:
            return
        name = m.group(1)
        if m.group(2) and ctx.is_call(name) and name != ctx.u.name:
            close = match_paren(t, m.end() - 1)
            _actuals(name, split_top(t[m.end():close]), ctx, reads, writes, calls, line)
            pos = close + 1
            continue
        if name in ctx.vars:
            reads.add(name)
        pos = m.end(1)


def _actuals(callee: str, args: list, ctx: _Ctx, reads: set, writes: set, calls: list, line: int) -> None:
    calls.append((callee, line, args))
    intents = ctx.index.intents.get(callee)
    for k, a in enumerate(args):
        if a.startswith("*"):
            continue
        m = re.fullmatch(r"([A-Z_]\w*)\s*(\((.*)\))?", a.strip())
        if m and m.group(1) in ctx.vars:
            name = m.group(1)
            if m.group(3):
                _expr(m.group(3), ctx, reads, writes, calls, line)
            if intents is None or k in intents[0]:
                reads.add(name)
            if intents is None or k in intents[1]:
                writes.add(name)
        elif m and not m.group(2) and (m.group(1) in ctx.externals or m.group(1) in ctx.index.routines):
            calls.append((m.group(1), line, ["(passed as an argument)"]))
        else:
            _expr(a, ctx, reads, writes, calls, line)


def _io_items(items: str, ctx: _Ctx, reads: set, writes: set, calls: list, line: int, into: bool) -> None:
    for item in split_top(items):
        m = re.fullmatch(r"\((.*),\s*([A-Z_]\w*)\s*=(.*)\)", item.strip())
        if m:  # an implied DO: its index is set by the loop, not read
            inner = set()
            _expr(m.group(3), ctx, reads, writes, calls, line)
            _io_items(m.group(1), ctx, inner, writes, calls, line, into)
            reads |= inner - {m.group(2)}
            if m.group(2) in ctx.vars:
                writes.add(m.group(2))
            continue
        v = re.fullmatch(r"([A-Z_]\w*)\s*(\((.*)\))?", item.strip())
        if into and v and v.group(1) in ctx.vars:
            writes.add(v.group(1))
            if v.group(3):
                _expr(v.group(3), ctx, reads, writes, calls, line)
        else:
            _expr(item, ctx, reads, writes, calls, line)


def stmt_effects(s: Stmt, code: str, ctx: _Ctx, eff: Effects, reads: set, writes: set) -> tuple:
    """Fill reads and writes for one statement (or the action of a logical IF); return (jump labels, whether the
    flow ends here, whether the writes are conditional)."""
    calls = eff.calls
    ln = s.line
    m = re.match(r"^(ELSE\s*)?IF\s*\(", code)
    if m:
        close = match_paren(code, m.end() - 1)
        _expr(code[m.end():close], ctx, reads, writes, calls, ln)
        rest = code[close + 1:].strip()
        if rest == "THEN" or not rest:
            return [], False, False
        if code[m.end():close].strip() == ".FALSE.":
            return [], False, False  # IF (.FALSE.) action: never run
        labels = re.fullmatch(r"(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+))?", rest)
        if labels:  # an arithmetic IF
            return [x for x in labels.groups() if x], True, False
        sub_reads, sub_writes = set(), set()
        jumps, ends, _ = stmt_effects(s, rest, ctx, eff, sub_reads, sub_writes)
        reads |= sub_reads
        writes |= {("?", w) for w in sub_writes}  # conditional
        return jumps, False, True
    if re.match(r"^(ELSE|END\s*IF|CONTINUE|END\s*DO|EXIT|CYCLE|END\b)", code):
        return [], False, False
    m = re.match(r"^GO\s*TO\s*(\d+)$", code)
    if m:
        return [m.group(1)], True, False
    m = re.match(r"^GO\s*TO\s*\(([\d\s,]+)\)\s*,?(.*)$", code)
    if m:
        _expr(m.group(2), ctx, reads, writes, calls, ln)
        return [x.strip() for x in m.group(1).split(",")], False, False
    if re.match(r"^RETURN\b", code):
        return [], True, False
    if re.match(r"^(STOP|ERROR\s*STOP)\b", code) or re.match(r"^CALL\s+EXIT\b", code):
        eff.stops.append(ln)
        return [], True, False
    m = re.match(r"^DO\s+WHILE\s*\((.*)\)$", code)
    if m:
        _expr(m.group(1), ctx, reads, writes, calls, ln)
        return [], False, False
    m = re.match(r"^DO\s*(\d+)?\s*,?\s*(\w+)\s*=(.*)$", code)
    if m and not code.startswith("DOUBLE"):
        _expr(m.group(3), ctx, reads, writes, calls, ln)
        writes.add(m.group(2))
        return [], False, False
    m = re.match(r"^CALL\s+(\w+)\s*(\((.*)\))?\s*$", code)
    if m:
        args = split_top(m.group(3) or "")
        _actuals(m.group(1), args, ctx, reads, writes, calls, ln)
        labels = [a[1:] for a in args if a.startswith("*")]
        return labels, False, False
    m = IO_RE.match(code)
    if m:
        return _io_effects(m.group(1), m.group(2), s, ctx, eff, reads, writes)
    m = re.match(r"^([A-Z_]\w*)\s*(\((?:[^()]|\([^()]*\))*\))?\s*(\(\s*[^()]*:[^()]*\))?\s*=(?!=)(.*)$", code)
    if m:
        _expr(m.group(4), ctx, reads, writes, calls, ln)
        for g in (m.group(2), m.group(3)):
            if g:
                _expr(g[1:-1], ctx, reads, writes, calls, ln)
        if m.group(2) and m.group(1) in ctx.u.arrays:
            # One element (or section) set: the array is written, but not set as a whole, so the flow analysis does
            # not count it as set (engeb's DRATRO(9) = 0.0 before the loop that reads DRATRO(1..13)).
            writes.add(("()", m.group(1)))
        else:
            writes.add(m.group(1))
        return [], False, False
    _expr(code, ctx, reads, writes, calls, ln)
    return [], False, False


def _io_effects(verb: str, rest: str, s: Stmt, ctx: _Ctx, eff: Effects, reads: set, writes: set) -> tuple:
    calls, ln = eff.calls, s.line
    jumps = []
    if verb == "PRINT" or (verb in ("READ", "WRITE") and not rest.startswith("(")):
        parts = split_top(rest)
        unit, ctl, items = "*", [parts[0]] if parts else [], ",".join(parts[1:])
        detail = "list" if parts and parts[0] == "*" else "formatted"
    elif rest.startswith("("):
        close = match_paren(rest, 0)
        ctl = split_top(rest[1:close])
        items = rest[close + 1:].strip()
        unit = next((c.split("=", 1)[1] for c in ctl if c.startswith("UNIT=")), ctl[0] if ctl and "=" not in ctl[0]
                    else "")
        fmt = next((c.split("=", 1)[1] for c in ctl if c.startswith("FMT=")),
                   ctl[1] if len(ctl) > 1 and "=" not in ctl[1] else None)
        detail = "namelist" if any(c.startswith("NML=") for c in ctl) else \
            "list" if fmt == "*" else "unformatted" if fmt is None else "formatted"
    else:
        ctl, items, unit, detail = [], "", rest, ""
    unit = unit.strip()
    internal = bool(re.fullmatch(r"[A-Z_]\w*(\(.*\))?", unit)) and ctx.u.types.get(
        re.match(r"\w+", unit).group(0)) == "CHARACTER"
    for c in ctl:
        if "=" in c:
            key, val = c.split("=", 1)
            key = key.strip()
            if key in ("ERR", "END", "EOR"):
                jumps.append(val.strip())
            elif key == "NML":
                if verb == "READ":
                    writes.update(ctx.namelists.get(val.strip(), []))
                else:
                    reads.update(ctx.namelists.get(val.strip(), []))
            elif key in IO_WRITES_SPEC and verb == "INQUIRE" or key in ("IOSTAT", "IOMSG"):
                v = re.match(r"\w+", val.strip())
                if v and v.group(0) in ctx.vars:
                    writes.add(v.group(0))
            elif key != "FMT":
                _expr(val, ctx, reads, writes, calls, ln)
        elif c != "*" and not re.fullmatch(r"\d+", c):
            _expr(c, ctx, reads, writes, calls, ln)
    if verb == "READ":
        _io_items(items, ctx, reads, writes, calls, ln, into=True)
    elif internal and verb == "WRITE":
        writes.add(re.match(r"\w+", unit).group(0))
        _io_items(items, ctx, reads, writes, calls, ln, into=False)
    else:
        _io_items(items, ctx, reads, writes, calls, ln, into=False)
    file_ = next((c.split("=", 1)[1].strip() for c in ctl if c.startswith("FILE=")), "")
    eff.io.append((verb, ln, unit, "internal" if internal else detail, file_))
    return jumps, False, False


def unit_effects(u: Unit, index: Index) -> Effects:
    ctx = _Ctx(u, index)
    eff = Effects()
    for s in executable(u):
        reads, writes = set(), set()
        jumps, ends, _ = stmt_effects(s, s.code, ctx, eff, reads, writes)
        plain = {w for w in writes if isinstance(w, str)}
        # ("?", name): set only in a logical IF's action; ("()", name): an array element set; both written, not set
        cond = {w[1] if isinstance(w[1], str) else w[1][1] for w in writes if isinstance(w, tuple)}
        elems = {w[1] for w in writes if isinstance(w, tuple) and w[0] == "()"}
        eff.reads_any |= reads
        eff.writes_any |= plain | cond
        eff.per_stmt.append((s, reads, plain, cond, jumps, ends, elems))
    return eff


def flow_state(u: Unit, eff: Effects, candidates: set, elements_set: bool = False) -> dict:
    """For each candidate local, the first line where it may be read before it is set on some path from the
    routine's entry: structured IF blocks (a value set in every branch of an IF with an ELSE counts as set), DO
    loops (whose bodies may not run), forward GO TOs (and ERR=, END=, alternate returns), RETURN and STOP. A value
    set only in a logical IF's action, or by a call that may not set it, does not count. Code reached only by a
    backward jump is not examined. An array is set by an assignment to the whole array (or a READ, or a call), not
    by an assignment to one element, unless elements_set (the first version's rule, kept to mark the arrays found
    only by this one as "partial"). Returns {name: line}."""
    first = {}
    definite = set()  # the names set on every path to here; None where falling through cannot reach
    stack = []  # [kind, definite before, branch results (IF) or terminal label (DO), has ELSE]
    pending = {}  # label -> [definite at each forward jump to it]

    def meet(a, b):
        return b if a is None else a if b is None else a & b

    def copy(a):
        return None if a is None else set(a)

    def check(reads, known):
        if known is None:
            return
        for n in reads & candidates:
            if n not in known and n not in first:
                first[n] = s.line

    for s, reads, writes, cond, jumps, ends, elems in eff.per_stmt:
        code = s.code
        if elements_set:
            writes = writes | elems
        if s.label and s.label in pending:
            for snap in pending.pop(s.label):
                definite = meet(definite, snap)
        bif = re.match(r"^IF\s*\(", code)
        if re.match(r"^ELSE(\s*IF\s*\(|\s*$)", code) and stack and stack[-1][0] == "if":
            check(reads, stack[-1][1])
            stack[-1][2].append(definite)
            definite = copy(stack[-1][1])
            if not re.match(r"^ELSE\s*IF", code):
                stack[-1][3] = True
            continue
        if re.match(r"^END\s*IF\b", code) and stack and stack[-1][0] == "if":
            _, before, branches, has_else = stack.pop()
            out = None
            for b in branches + [definite] + ([] if has_else else [before]):
                out = meet(out, b)
            definite = out
            continue
        check(reads, definite)
        if bif and code[match_paren(code, bif.end() - 1) + 1:].strip() == "THEN":
            stack.append(["if", copy(definite), [], False])
            continue
        do = DO_RE.match(code) if not code.startswith("DOUBLE") else None
        if do or re.match(r"^DO(\s+WHILE|\s*$)", code):
            definite = None if definite is None else definite | writes  # the index
            stack.append(["do", copy(definite), do.group(1) if do and do.group(1) else "", False])
            continue
        ended_do = False
        if re.match(r"^END\s*DO\b", code) and stack and stack[-1][0] == "do":
            definite = meet(stack.pop()[1], definite)
            ended_do = True
        elif definite is not None:
            definite = definite | writes
        while s.label and stack and stack[-1][0] == "do" and stack[-1][2] == s.label:
            definite = meet(stack.pop()[1], definite)
            ended_do = True
        for lab in jumps:
            if definite is not None:
                pending.setdefault(lab, []).append(set(definite))
        if ends and not ended_do:
            definite = None
    return first


def saved_locals(u: Unit, index: Index) -> set:
    locals_ = (set(u.types) | u.arrays) - set(u.args) - u.params - {u.name} - set(index.visible(u))
    locals_ = {n for n in locals_ if n not in index.routines or n in u.arrays}
    if u.save_all:
        return locals_
    return (u.save_names | set(u.data_names) | u.init_names) & locals_


@dataclass
class RoutineInfo:
    stem: str
    unit: Unit
    js: dict


def _kernels() -> dict:
    """NAME -> [(pyrec file, kernel name)] for the kernels in pyrec (_<name>_nb, _<name>_k)."""
    out = {}
    for p in sorted(PYREC.glob("*.py")):
        for m in re.finditer(r"^def (_(\w+?)_(nb|k))\(", p.read_text(), re.M):
            out.setdefault(m.group(2).upper(), []).append((p.name, m.group(1)))
    return out


def pyrec_globals(stem: str, name: str) -> list:
    """The names pyrec's function for routine `name` (in pyrec_oop/<folder>/<stem>.py) declares global, upper case: the
    SAVE'd locals the translation keeps at module level, which a kernel behind the function takes and writes back
    whether or not the Fortran reads them before setting them (engeb's F4 and T9M1)."""
    path = PYREC / f"{stem}.py"
    if not path.exists():
        return []
    out, inside = set(), False
    for line in path.read_text().splitlines():
        if re.match(rf"def {name.lower()}\(", line):
            inside = True
            continue
        if inside and re.match(r"(def |class |@|[A-Za-z_])", line):
            break
        m = re.match(r"\s+global\s+(.*)$", line) if inside else None
        if m:
            out |= {x.strip().upper() for x in m.group(1).split("#")[0].split(",") if x.strip()}
    return sorted(out)


class Reporter:
    """The per-routine report, built once for every routine of yrec/src, so that a routine's callees are at hand."""

    def __init__(self):
        self.index = Index(SRC)
        self.kernels = _kernels()
        self._own = {}
        self._full = {}

    def own(self, name: str) -> dict:
        if name in self._own:
            return self._own[name]
        stem, u = self.index.routines[name]
        eff = self.index.effects[name]
        vis = self.index.visible(u)
        ctx = _Ctx(u, self.index)
        saved = saved_locals(u, self.index) if u.kind in ("SUBROUTINE", "FUNCTION") else set()
        first = flow_state(u, eff, saved)
        first_whole = flow_state(u, eff, saved, elements_set=True)
        assigned = eff.writes_any
        carried = sorted(n for n in saved if n in first and n in assigned)
        partial = {n for n in carried if n not in first_whole}
        stmts = executable(u)
        textual = {n for n in carried if _first_use(n, stmts)[0] == "read" or n in u.data_names}
        kept = sorted(n for n in saved if n in assigned and n not in first)
        chars = sorted(n for n, t in u.types.items() if t == "CHARACTER")
        io = {"reads": [], "writes": [], "opens": [], "other": []}
        for verb, ln, unit, detail, file_ in eff.io:
            rec = {"line": ln, "unit": unit, "kind": detail}
            if verb == "READ":
                io["reads"].append(rec)
            elif verb in ("WRITE", "PRINT"):
                io["writes"].append(rec)
            elif verb == "OPEN":
                io["opens"].append({"line": ln, "unit": unit, "file": file_})
            else:
                io["other"].append({"line": ln, "verb": verb, "unit": unit})
        calls = {}
        for callee, ln, args in eff.calls:
            calls.setdefault(callee, ln)
        info = {
            "name": name, "file": stem, "kind": u.kind, "line": u.stmts[0].line,
            "calls_in_run": self.index.on_path(stem, u),
            "args": [{"name": a, "type": u.types.get(a, ""), "array": a in u.arrays,
                      "read": a in eff.reads_any, "written": a in assigned,
                      "procedure": a in ctx.externals} for a in u.args],
            "mod_read": sorted(n for n in eff.reads_any if n in vis),
            "mod_written": sorted(n for n in assigned if n in vis),
            "carried": [{"name": n, "read_at": first[n], "data": n in u.data_names or n in u.init_names,
                         "array": n in u.arrays, "in_text_order": n in textual, "partial": n in partial}
                        for n in carried],
            "kept": kept,
            "io": io, "namelists": ctx.namelists, "character_vars": chars, "stops": eff.stops,
            "callees": calls, "externals": sorted(ctx.externals),
        }
        self._own[name] = info
        return info

    def full(self, name: str) -> dict:
        """The routine's own report, and what its callees on the solar path (all callees, for a routine off it)
        add, followed through their callees."""
        if name in self._full:
            return self._full[name]
        own = self.own(name)
        stem, u = self.index.routines[name]
        here_on_path = self.index.on_path(stem, u) is not None
        seen, order, todo = {name}, [], list(own["callees"])
        via_read, via_written, via_state, via_io = {}, {}, [], []
        while todo:
            c = todo.pop(0)
            if c in seen or c not in self.index.routines:
                continue
            seen.add(c)
            cstem, cu = self.index.routines[c]
            if here_on_path and self.index.on_path(cstem, cu) is None:
                continue
            order.append(c)
            co = self.own(c)
            for n in co["mod_read"]:
                via_read.setdefault(n, c)
            for n in co["mod_written"]:
                via_written.setdefault(n, c)
            via_state += [{"routine": c, "name": x["name"], "read_at": x["read_at"], "partial": x["partial"]}
                          for x in co["carried"]]
            if co["io"]["reads"] or co["io"]["writes"] or co["io"]["opens"] or co["io"]["other"] or co["stops"]:
                via_io.append(c)
            todo += list(co["callees"])
        self._full[name] = {"followed": order, "via_read": via_read, "via_written": via_written,
                            "via_state": via_state, "via_io": via_io}
        return self._full[name]

    def numba(self, name: str) -> dict:
        own = self.own(name)
        hard, soft = [], []
        if own["character_vars"]:
            hard.append("CHARACTER variables: " + ", ".join(own["character_vars"][:6]))
        if own["namelists"]:
            hard.append("NAMELIST " + ", ".join(own["namelists"]))
        if own["io"]["reads"] or own["io"]["opens"] or own["io"]["other"]:
            ls = [r["line"] for r in own["io"]["reads"] + own["io"]["opens"] + own["io"]["other"]]
            hard.append(f"file I/O (lines {_lines(ls)})")
        procs = [a["name"] for a in own["args"] if a["procedure"]]
        if procs:
            hard.append("procedure arguments (EXTERNAL " + ", ".join(procs) + ")")
        if own["io"]["writes"]:
            soft.append(f"WRITE/PRINT (lines {_lines([w['line'] for w in own['io']['writes']])})")
        if own["stops"]:
            soft.append(f"STOP (lines {_lines(own['stops'])})")
        verdict = "no" if hard else "with_status" if soft else "yes"
        return {"compilable": verdict, "reasons": hard + soft}

    def report(self, name: str) -> dict:
        own, full = self.own(name), self.full(name)
        stem, u = self.index.routines[name]
        vis = self.index.visible(u)
        vis_all = {}
        for c in [name] + full["followed"]:
            vis_all.update(self.index.visible(self.index.routines[c][1]))

        def mv(names, src=None):
            out = {}
            for n in sorted(names):
                v = vis.get(n) or vis_all.get(n)
                if v is None:
                    continue
                d = v.as_json()
                if src is not None:
                    d["via"] = src[n]
                out[f"{v.module}.{n}"] = d
            return out

        mod_read, mod_written = mv(own["mod_read"]), mv(own["mod_written"])
        via_read = mv(set(full["via_read"]) - set(own["mod_read"]), full["via_read"])
        via_written = mv(set(full["via_written"]) - set(own["mod_written"]), full["via_written"])
        all_read = {**mod_read, **via_read}
        all_written = {**mod_written, **via_written}
        numba = self.numba(name)
        numba["kernels"] = [k for _, k in self.kernels.get(name, [])]
        callees = []
        for c in own["callees"]:
            known = c in self.index.routines
            cstem, cu = self.index.routines[c] if known else ("", None)
            callees.append({
                "name": c, "file": cstem or None,
                "on_path": bool(known and self.index.on_path(cstem, cu) is not None),
                "kernels": [f"{f}:{k}" for f, k in self.kernels.get(c, [])],
                "numba": self.numba(c)["compilable"] if known else "unknown",
                "known": known or c in INTRINSIC_SUBS})
        blocking = [c for c in full["followed"] if self.numba(c)["compilable"] == "no"]
        numba["callees_not_compilable"] = blocking
        io_own = own["io"]
        via_input = [c for c in full["via_io"] if _reads_input(self.own(c))]
        via_text = [c for c in full["via_io"] if _writes_text(self.own(c))]
        state_own = own["carried"]
        js = {
            "kind": u.kind, "line": own["line"], "calls_in_run": own["calls_in_run"],
            "args": own["args"],
            "modules": {"read": mod_read, "written": mod_written},
            "modules_via_callees": {"read": via_read, "written": via_written},
            "state": {"carried": state_own, "saved_not_carried": own["kept"],
                      "via_callees": full["via_state"],
                      "sequence_replay": any(not x["partial"] for x in state_own + full["via_state"]),
                      "partial_only": bool(state_own or full["via_state"])
                      and all(x["partial"] for x in state_own + full["via_state"])},
            "io": {**io_own, "namelists": own["namelists"], "character_vars": own["character_vars"],
                   "stops": own["stops"], "via_callees": full["via_io"],
                   "reads_input": _reads_input(own), "reads_input_via_callees": via_input,
                   "writes_text": _writes_text(own), "writes_text_via_callees": via_text,
                   "stops_via_callees": [c for c in full["via_io"] if self.own(c)["stops"]],
                   "sandbox": bool(_reads_input(own) or _writes_text(own) or via_input or via_text)},
            "numba": numba,
            "callees": callees,
            "followed": full["followed"],
            "kernel_interface": {
                "arguments": [a["name"] for a in own["args"]],
                "module_arrays_in": sorted(k for k, v in all_read.items() if v["shape"] != [] and not v["parameter"]),
                "module_scalars_in": sorted(k for k, v in all_read.items() if v["shape"] == [] and not v["parameter"]),
                "constants": sorted(k for k, v in all_read.items() if v["parameter"]),
                "write_back_scalars": sorted(k for k, v in all_written.items() if v["shape"] == []),
                "in_place_arrays": sorted(k for k, v in all_written.items() if v["shape"] != []),
                "state_locals": [x["name"] for x in state_own],
                "state_via_callees": [f"{x['routine']}.{x['name']}" for x in full["via_state"]],
                "pyrec_globals": (pg := [n for n in pyrec_globals(stem, name)
                                         if n in {x["name"] for x in state_own} | set(own["kept"])]),
                "state_write_back": sorted({x["name"] for x in state_own} | set(pg)),
            },
        }
        return js


def _reads_input(own: dict) -> bool:
    """READ from a unit (not an internal file), OPEN, or a namelist read."""
    io = own["io"]
    return bool(io["opens"] or [r for r in io["reads"] if r["kind"] != "internal"])


def _writes_text(own: dict) -> bool:
    return bool([w for w in own["io"]["writes"] if w["kind"] != "internal"])


def _lines(ls: list) -> str:
    ls = sorted(set(ls))
    return ", ".join(map(str, ls[:8])) + (", ..." if len(ls) > 8 else "")


def file_report(rep: Reporter, stem: str, group: str = "") -> dict:
    path = SRC / f"{stem}.f"
    if not path.exists():
        return {"fortran": None, "error": f"no file {stem}.f in yrec/src"}
    py = PYREC / f"{stem}.py"
    rel = f"pyrec/{PYREC.path(stem).relative_to(PYREC.parent)}"
    out = {"fortran": f"yrec/src/{stem}.f", "pyrec": rel if py.exists() else None,
           "group": group or None, "routines": {}}
    for u in rep.index.files.get(stem, []):
        if u.kind == "MODULE":
            out.setdefault("module_variables", {}).update(
                {f"{u.name}.{n}": v.as_json() for n, v in rep.index.mods.get(u.name, {}).items()})
            continue
        if rep.index.routines.get(u.name, ("",))[0] != stem:
            continue
        out["routines"][u.name] = rep.report(u.name)
    return out


def print_file_report(stem: str, fr: dict) -> None:
    print(f"== {stem}.f" + (f" (group {fr['group']})" if fr.get("group") else "") +
          (f"; pyrec {fr['pyrec']}" if fr.get("pyrec") else "; no pyrec module"))
    if fr.get("error"):
        print("  " + fr["error"])
        return
    if "module_variables" in fr:
        print(f"  module data: {len(fr['module_variables'])} variables")
    for name, r in fr["routines"].items():
        calls = r["calls_in_run"]
        print(f"  {r['kind']} {name} (line {r['line']}; " + ("off the solar path" if calls is None
                                                              else f"{calls} calls in the run") + ")")
        ki = r["kernel_interface"]

        def short(d):
            return ", ".join(sorted(d)) or "-"
        print(f"    module read:            {short(r['modules']['read'])}")
        print(f"    module written:         {short(r['modules']['written'])}")
        vr = r["modules_via_callees"]["read"]
        vw = r["modules_via_callees"]["written"]
        print(f"    via callees, read:      {short(vr)}")
        print(f"    via callees, written:   {short(vw)}")
        st = r["state"]
        sure = [x for x in st["carried"] if x["in_text_order"]]
        maybe = [x for x in st["carried"] if not x["in_text_order"]]
        print("    state carried:          " + (", ".join(f"{x['name']} (read at {x['read_at']}"
                                                         f"{', DATA' if x['data'] else ''})" for x in sure) or "-"))
        if maybe:
            print("      on some paths:        " + ", ".join(f"{x['name']} ({x['read_at']}"
                                                         f"{', partial' if x['partial'] else ''})" for x in maybe))
        if st["saved_not_carried"]:
            nk = st["saved_not_carried"]
            print(f"    saved, set before read: {', '.join(nk) if len(nk) <= 10 else f'{len(nk)} locals'}")
        if st["via_callees"]:
            print("    state via callees:      " + ", ".join(f"{x['routine']}.{x['name']}"
                                                              for x in st["via_callees"]))
        print(f"    sequence replay:        {'yes' if st['sequence_replay'] else 'no'}")
        io = r["io"]
        parts = []
        for key in ("reads", "writes"):
            if io[key]:
                units = sorted({f"{x['unit']}" + (f" ({x['kind']})" if x["kind"] else "") for x in io[key]})
                parts.append(f"{key} {', '.join(units)}")
        if io["opens"]:
            parts.append("opens " + ", ".join(f"{x['unit']}" + (f" FILE={x['file']}" if x["file"] else "")
                                              for x in io["opens"]))
        if io["other"]:
            parts.append(", ".join(sorted({x["verb"] for x in io["other"]})))
        if io["namelists"]:
            parts.append("namelists " + ", ".join(io["namelists"]))
        if io["character_vars"]:
            parts.append("CHARACTER " + ", ".join(io["character_vars"][:6]))
        if io["stops"]:
            parts.append(f"STOP at {_lines(io['stops'])}")
        print(f"    I/O:                    {'; '.join(parts) or '-'}")
        if io["reads_input_via_callees"]:
            print(f"    input via callees:      {', '.join(io['reads_input_via_callees'])}")
        if io["writes_text_via_callees"]:
            print(f"    text via callees:       {', '.join(io['writes_text_via_callees'])}")
        if io["stops_via_callees"]:
            print(f"    STOP via callees:       {', '.join(io['stops_via_callees'])}")
        print(f"    sandbox:                {'yes' if io['sandbox'] else 'no'}"
              + (" (reads input)" if io["reads_input"] or io["reads_input_via_callees"] else "")
              + (" (writes text)" if io["writes_text"] or io["writes_text_via_callees"] else ""))
        nb = r["numba"]
        print(f"    Numba:                  {nb['compilable']}" + (f" ({'; '.join(nb['reasons'])})"
                                                                    if nb["reasons"] else "")
              + (f"; kernels {', '.join(nb['kernels'])}" if nb["kernels"] else "")
              + (f"; callees not compilable: {', '.join(nb['callees_not_compilable'])}"
                 if nb["callees_not_compilable"] else ""))
        if r["callees"]:
            print("    callees:                " + ", ".join(
                c["name"] + ("" if c["on_path"] else " (off path)" if c["file"] else " (not in yrec/src)")
                + (f" [{', '.join(k.split(':')[1] for k in c['kernels'])}]" if c["kernels"] else "")
                for c in r["callees"]))
        print(f"    kernel: arrays in       {', '.join(ki['module_arrays_in']) or '-'}")
        print(f"            scalars in      {', '.join(ki['module_scalars_in']) or '-'}")
        print(f"            write back      {', '.join(ki['write_back_scalars']) or '-'}")
        print(f"            arrays changed  {', '.join(ki['in_place_arrays']) or '-'}")
        if ki["state_locals"] or ki["state_via_callees"]:
            print(f"            state           {', '.join(ki['state_locals'] + ki['state_via_callees'])}")


# ---------------------------------------------------------------------------------------------------------------
# The mechanical rewrite (--fix): integer powers, single-precision literals, libmvec loops


@dataclass
class Edit:
    start: int  # offsets in the module's text
    end: int
    new: str
    kind: str  # power, single, libmvec
    line: int  # the pyrec line
    note: str


@dataclass
class Left:
    kind: str
    line: object  # the pyrec line, or "-"
    fline: object  # the Fortran line, or "-"
    why: str


PURE_CALLS = {"math", "abs", "min", "max", "float"}
VEC_NAMES = {"exp": {"EXP", "DEXP"}, "log": {"LOG", "DLOG", "ALOG"}, "log10": {"LOG10", "DLOG10", "ALOG10"}}


def _sig_tokens(text: str) -> list:
    """The tokens that matter for expressions (no comments, newlines inside brackets, or indentation)."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return []
    return [t for t in toks if t.type not in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
                                              tokenize.ENCODING)]


def _offsets(text: str) -> list:
    starts, pos = [0], 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def _primary_left(toks: list, k: int) -> int:
    """The index of the first token of the primary that ends at toks[k] (a name, attribute, subscript, call, or
    parenthesized expression); -1 if there is none."""
    j = k
    while j >= 0:
        t = toks[j]
        if t.type == tokenize.OP and t.string in ")]":
            depth = 0
            while j >= 0:
                depth += toks[j].string in ")]"
                depth -= toks[j].string in "(["
                if depth == 0:
                    break
                j -= 1
            if j > 0 and (toks[j - 1].type == tokenize.NAME and not keyword_like(toks[j - 1].string)
                          or toks[j - 1].string in ")]"):
                j -= 1
                continue
            return j
        if t.type in (tokenize.NAME, tokenize.NUMBER):
            if j > 1 and toks[j - 1].string == "." and toks[j - 2].type in (tokenize.NAME,) or \
                    j > 1 and toks[j - 1].string == "." and toks[j - 2].string in ")]":
                j -= 2
                continue
            return j
        return -1
    return -1


def keyword_like(s: str) -> bool:
    return s in {"and", "or", "not", "in", "is", "if", "else", "return", "lambda", "for", "while", "yield", "assert",
                 "del", "elif"}


def _primary_right(toks: list, k: int) -> int:
    """The index of the last token of the primary (with a leading sign) that starts at toks[k]; -1 if none."""
    j = k
    if toks[j].string in "+-":
        j += 1
    if j >= len(toks):
        return -1
    t = toks[j]
    if t.type == tokenize.OP and t.string in "([":
        depth = 0
        while j < len(toks):
            depth += toks[j].string in "(["
            depth -= toks[j].string in ")]"
            if depth == 0:
                break
            j += 1
    elif t.type not in (tokenize.NAME, tokenize.NUMBER):
        return -1
    while j + 2 < len(toks) and toks[j + 1].string == "." and toks[j + 2].type == tokenize.NAME or \
            j + 1 < len(toks) and toks[j + 1].string in "([":
        if toks[j + 1].string == ".":
            j += 2
            continue
        depth = 0
        j += 1
        while j < len(toks):
            depth += toks[j].string in "(["
            depth -= toks[j].string in ")]"
            if depth == 0:
                break
            j += 1
    return j


def _abs(starts: list, tok, end=False) -> int:
    r, c = tok.end if end else tok.start
    return starts[r - 1] + c


def power_chain(base: str, n: int) -> str:
    """gcc's multiplication chain for base**n (powi_table: x**k = x**(k - t[k]) * x**t[k]), written out, with
    1.0 / chain for a negative n."""
    def build(k):
        if k == 1:
            return base
        t = POWI_TABLE[k]
        hi, lo = max(k - t, t), min(k - t, t)  # the larger power first (README: (x*x)*x); the product commutes
        a, b = build(hi), build(lo)
        return f"{a if hi == 1 else f'({a})'} * {b if lo == 1 else f'({b})'}"
    chain = build(abs(n))
    return chain if n > 0 else f"1.0 / ({chain})"


def _fortran_lines(stmts: list, ranges: list) -> list:
    """The statements whose first line falls in any of the (first, last) ranges."""
    return [s for s in stmts if any(a <= s.line <= b or any(a <= ln <= b for _, ln in s.starts) for a, b in ranges)]


def _block_of_line(py: PyMod, pline: int):
    """The (first line, ranges) of the block whose comment precedes pline (the last such comment), and the next
    block's line."""
    best = None
    for k, (pl, ranges) in enumerate(py.blocks):
        if pl <= pline:
            nxt = py.blocks[k + 1][0] if k + 1 < len(py.blocks) else len(py.lines) + 1
            if pline < nxt:
                best = (pl, ranges)
    return best


def _fortran_int_powers(stmts: list) -> dict:
    """{n: count} of the integer powers (and **2.0D0 as 2) in Fortran statements, skipping integer and constant
    bases."""
    out = {}
    for s in stmts:
        for m in re.finditer(r"\*\*", s.code):
            base, expo = _operand_left(s.code, m.start()), _operand_right(s.code, m.start())
            e = expo
            while e.startswith("(") and e.endswith(")") and match_paren(e, 0) == len(e) - 1:
                e = e[1:-1]
            if _literal(base) is not None:
                continue
            if re.fullmatch(r"[+-]?\d+", e.replace(" ", "")):
                n = int(e.replace(" ", ""))
            elif _literal(e) in (2.0,):
                n = 2
            else:
                continue
            out[n] = out.get(n, 0) + 1
    return out


def fix_powers(py: PyMod, text: str, stmts: list) -> tuple:
    """The integer powers of a pyrec module to rewrite as gcc's chains, where the Fortran lines its block cites
    hold the same integer power."""
    edits, left = [], []
    toks = _sig_tokens(text)
    starts = _offsets(text)
    for k, t in enumerate(toks):
        if t.type != tokenize.OP or t.string != "**" or k == 0 or k + 1 >= len(toks):
            continue
        # the exponent: an integer literal, -n, or (n) / (-n)
        j, sign, paren = k + 1, 1, False
        if toks[j].string == "(":
            paren, j = True, j + 1
        if toks[j].string in "+-":
            sign, j = (-1 if toks[j].string == "-" else 1), j + 1
        if j >= len(toks) or toks[j].type != tokenize.NUMBER or not re.fullmatch(r"\d+", toks[j].string):
            continue
        n = sign * int(toks[j].string)
        last = j + 1 if paren else j
        if paren and (last >= len(toks) or toks[last].string != ")"):
            continue
        if n in (0, 1) or abs(n) >= len(POWI_TABLE):
            if abs(n) >= len(POWI_TABLE):
                left.append(Left("power", t.start[0], "-", f"** {n}: beyond the checked chains (|n| < 32)"))
            continue
        if last + 1 < len(toks) and toks[last + 1].string == "**":
            left.append(Left("power", t.start[0], "-", "a chain of ** (right-associative): by hand"))
            continue
        b0 = _primary_left(toks, k - 1)
        if b0 < 0:
            continue
        if toks[b0].type == tokenize.NUMBER and b0 == k - 1:
            continue  # a constant base
        base_toks = toks[b0:k]
        if any(x.string == "**" for x in base_toks):
            continue  # an inner power: rewritten first, this one on the next pass
        calls = [base_toks[i - 1].string for i in range(1, len(base_toks)) if base_toks[i].string == "("
                 and base_toks[i - 1].type == tokenize.NAME]
        roots = {base_toks[i - 2].string for i in range(2, len(base_toks)) if base_toks[i - 1].string == "."
                 and base_toks[i].string in calls}
        bad = [c for c in calls if c not in PURE_CALLS and not roots & {"math"}]
        pline = t.start[0]
        if bad:
            left.append(Left("power", pline, "-", f"base calls {', '.join(bad)}: evaluated twice; by hand"))
            continue
        blk = _block_of_line(py, pline)
        if blk is None:
            left.append(Left("power", pline, "-", f"** {n}: no block comment cites the Fortran lines"))
            continue
        fst = _fortran_lines(stmts, blk[1])
        fp = _fortran_int_powers(fst)
        if n not in fp:
            cited = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in blk[1])
            left.append(Left("power", pline, cited, f"** {n}: the Fortran lines cited ({cited}) hold no integer "
                                                    f"power {n}"))
            continue
        a0 = _abs(starts, toks[b0])
        a1 = _abs(starts, toks[last], end=True)
        base = text[a0:_abs(starts, toks[k - 1], end=True)]
        if "\n" in base:
            left.append(Left("power", pline, "-", "the base spans lines: by hand"))
            continue
        new = power_chain(base, n)
        prev = toks[b0 - 1] if b0 > 0 else None
        unary = prev is not None and prev.string in "+-~" and (b0 < 2 or toks[b0 - 2].type == tokenize.OP and
                                                              toks[b0 - 2].string not in ")]" or
                                                              keyword_like(toks[b0 - 2].string))
        nxt = toks[last + 1] if last + 1 < len(toks) else None
        if (prev is not None and prev.string in ("*", "/", "//", "%", "@", "**")) or unary or n < 0 or \
                (nxt is not None and nxt.string in ("[", "(", ".")):
            new = f"({new})"
        edits.append(Edit(a0, a1, new, "power", pline, f"{text[a0:a1]} -> {new}"))
    return edits, left


def fix_single(py: PyMod, text: str, units: list) -> tuple:
    """Single-precision literals of the Fortran (not exact in single precision) written as doubles in the pyrec
    block that cites their line."""
    edits, left = [], []
    toks = _sig_tokens(text)
    starts = _offsets(text)
    seen = set()
    for u in units:
        for f in check_single(u, py):
            v = float(re.search(r"^([\d.]+(?:[ED][+-]?\d+)?)", f.text).group(1).replace("D", "E"))
            blk = py_block(py, f.fline)
            if not blk:
                if "float32" not in f.where:
                    left.append(Left("single", "-", f.fline, f"{f.text.split(' in ')[0]}: no block cites the line"))
                continue
            fst = _fortran_lines(u.stmts, [(f.fline, f.fline)])
            dlits = [m.group(1) for s in fst for m in REAL_LIT_RE.finditer(DOTOP_RE.sub(" ", s.code))
                     if ("D" in m.group(1) or m.group(2)) and float(m.group(1).replace("D", "E")) == v]
            if dlits:
                left.append(Left("single", "-", f.fline, f"{v!r} occurs in single and double precision on the "
                                                         "line: by hand"))
                continue
            hits = []
            for k, t in enumerate(toks):
                if t.type != tokenize.NUMBER or not blk[0] <= t.start[0] < blk[1]:
                    continue
                try:
                    x = float(t.string)
                except ValueError:
                    continue
                if x != v:
                    continue
                if k >= 2 and toks[k - 1].string == "(" and toks[k - 2].string == "float32":
                    continue  # already float(np.float32(...))
                hits.append(t)
            for t in hits:
                key = (t.start, t.string)
                if key in seen:
                    continue
                seen.add(key)
                a0, a1 = _abs(starts, t), _abs(starts, t, end=True)
                edits.append(Edit(a0, a1, f"float(np.float32({t.string}))", "single", t.start[0],
                                  f"{t.string} (Fortran line {f.fline}, single precision)"))
            if not hits and "float32" not in f.where:
                left.append(Left("single", f"block {blk[0]}", f.fline, f"{v!r}: not found in the block"))
    return edits, left


def _loop_header(py: PyMod, pline: int):
    """The `for` line enclosing pline (the nearest one above with less indentation)."""
    ind = len(py.lines[pline - 1]) - len(py.lines[pline - 1].lstrip())
    for n in range(pline - 1, 0, -1):
        line = py.lines[n - 1]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        i = len(line) - len(line.lstrip())
        if i < ind:
            if line.lstrip().startswith("for "):
                return n
            ind = i
    return None


def _loop_body(py: PyMod, header: int) -> tuple:
    ind = len(py.lines[header - 1]) - len(py.lines[header - 1].lstrip())
    end = header
    for n in range(header + 1, len(py.lines) + 1):
        line = py.lines[n - 1]
        if line.strip() and not line.lstrip().startswith("#") and len(line) - len(line.lstrip()) <= ind:
            break
        end = n
    return header + 1, end


def fix_libmvec(py: PyMod, text: str, units: list, path: Path, work: Path) -> tuple:
    edits, left = [], []
    report, calls = compile_vec(path, work)
    if report is None:
        return [], [Left("libmvec", "-", "-", calls)]
    toks = _sig_tokens(text)
    starts = _offsets(text)
    loops = [lp for u in units for lp in loops_of(u)]
    done = set()
    for ln in sorted(calls):
        vector = {k: c for k, c in calls[ln].items() if k.startswith("_ZGV")}
        if not vector:
            continue
        funcs = {re.sub(r"^_ZGV\w+?_", "", k) for k in vector}
        if funcs - {"exp", "log", "log10", "pow"}:
            left.append(Left("libmvec", "-", ln, f"{', '.join(sorted(funcs))}: not in pyrec_oop/utilities/libmvec.py"))
            continue
        cand = [lp for lp in loops if lp[1].line <= ln <= lp[2].line]
        if not cand:
            left.append(Left("libmvec", "-", ln, "vector calls outside a DO loop: by hand"))
            continue
        var, do, end, body = cand[-1]
        if (do.line, tuple(sorted(funcs))) in done:
            continue
        done.add((do.line, tuple(sorted(funcs))))
        blk = py_block(py, ln)
        dblk = py_block(py, do.line)
        elsewhere = [n for n, x in enumerate(py.lines, 1) if re.search(
            r"libmvec\.(" + "|".join(sorted(funcs)) + r")\b", x.split("#")[0])]
        hint = f" (libmvec.{'/'.join(sorted(funcs))} used at py {_lines(elsewhere)}: likely handled there)" \
            if elsewhere else ""
        if not blk and not dblk:
            left.append(Left("libmvec", "-", ln, f"loop {do.line}–{end.line}: no block cites its lines{hint}"))
            continue
        # the pyrec loop: among the for loops of the blocks citing the DO line and the call's line, the
        # innermost whose body calls the function (math.<f>, a real ** for pow), or one already through libmvec
        fpat = re.compile(r"\bmath\.(" + "|".join(sorted(funcs)) + r")\(" + (r"|\*\*" if "pow" in funcs else ""))
        heads = sorted({n for b in (blk, dblk) if b for n in range(b[0], b[1])
                        if re.match(r"\s*for\s", py.lines[n - 1])})
        handled, cands = False, []
        for n in heads:
            b0, b1 = _loop_body(py, n)
            body_text = "\n".join(x.split("#")[0] for x in py.lines[b0 - 1:b1])
            if "libmvec" in body_text or re.search(r"\b_v\w+\(|_vector", body_text):
                handled = True
            elif fpat.search(body_text):
                cands.append(n)
        if handled:
            continue  # already through libmvec (or a helper of the module's own)
        if not cands:
            left.append(Left("libmvec", f"block {(blk or dblk)[0]}", ln,
                             f"loop {do.line}–{end.line} ({', '.join(sorted(funcs))}): no pyrec loop calling it in "
                             f"the blocks citing the lines{hint}: by hand"))
            continue
        ind = {n: len(py.lines[n - 1]) - len(py.lines[n - 1].lstrip()) for n in cands}
        deepest = [n for n in cands if ind[n] == max(ind.values())]
        if len(deepest) != 1:
            left.append(Left("libmvec", deepest[0], ln, f"loop {do.line}–{end.line}: {len(deepest)} pyrec loops "
                                                        "could be it: by hand"))
            continue
        header = deepest[0]
        h = py.lines[header - 1]
        m = re.match(r"\s*for\s+(\w+)\s+in\s+range\((.*)\)\s*:", h.split("#")[0])
        if not m or len(split_top(m.group(2))) != 2:
            left.append(Left("libmvec", header, ln, f"loop {do.line}–{end.line}: the for loop is not "
                                                    "range(first, last + 1): by hand"))
            continue
        pvar = m.group(1)
        first, stop = split_top(m.group(2))
        last = re.sub(r"\s*\+\s*1$", "", stop) if re.search(r"\+\s*1$", stop) else \
            str(int(stop) - 1) if re.fullmatch(r"\d+", stop) else f"{stop} - 1"
        b0, b1 = _loop_body(py, header)
        fcode = " ".join(s.code for s in body)
        fcount = {f: (len(re.findall(r"(?<![\w])(" + "|".join(VEC_NAMES[f]) + r")\s*\(", fcode)) if f != "pow"
                      else sum(1 for mm in re.finditer(r"\*\*", fcode)
                               if _literal(_operand_right(fcode, mm.start()).strip("()")) is None
                               or _literal(_operand_right(fcode, mm.start()).strip("()")) % 1))
                  for f in funcs}
        flines = {s.line for s in body}
        scalar_only = [x for x in flines if x not in calls or not any(k.startswith("_ZGV") for k in calls[x])]
        new_edits, bad = [], ""
        for f in sorted(funcs):
            sel = "libmvec.vector_loop(" + f"{first}, {last}, {pvar})"
            if f == "pow":
                sites = [k for k, t in enumerate(toks) if t.string == "**" and b0 <= t.start[0] <= b1]
                mp = [k for k, t in enumerate(toks) if t.string == "pow" and k > 1 and toks[k - 1].string == "."
                      and toks[k - 2].string == "math" and b0 <= t.start[0] <= b1]
                real_sites = []
                for k in sites:
                    e1 = _primary_right(toks, k + 1)
                    expo = "".join(x.string for x in toks[k + 1:e1 + 1]) if e1 > 0 else ""
                    if re.fullmatch(r"\(?[+-]?\d+\)?", expo):
                        continue
                    real_sites.append((k, e1))
                if len(real_sites) + len(mp) != fcount[f]:
                    bad = f"pow: {fcount[f]} real ** in the Fortran loop, {len(real_sites) + len(mp)} in pyrec's"
                    break
                for k, e1 in real_sites:
                    b = _primary_left(toks, k - 1)
                    a0, a1 = _abs(starts, toks[b]), _abs(starts, toks[e1], end=True)
                    x = text[a0:_abs(starts, toks[k - 1], end=True)]
                    y = text[_abs(starts, toks[k + 1]):a1]
                    new_edits.append(Edit(a0, a1, f"(libmvec.pow if {sel} else math.pow)({x}, {y})", "libmvec",
                                          toks[k].start[0], f"loop {do.line}–{end.line}: {text[a0:a1]}"))
                for k in mp:
                    a0, a1 = _abs(starts, toks[k - 2]), _abs(starts, toks[k], end=True)
                    new_edits.append(Edit(a0, a1, f"(libmvec.pow if {sel} else math.pow)", "libmvec",
                                          toks[k].start[0], f"loop {do.line}–{end.line}: math.pow"))
                continue
            sites = [k for k, t in enumerate(toks) if t.string == f and k > 1 and toks[k - 1].string == "."
                     and toks[k - 2].string == "math" and b0 <= t.start[0] <= b1 and k + 1 < len(toks)
                     and toks[k + 1].string == "("]
            if len(sites) != fcount[f]:
                bad = f"{f}: {fcount[f]} in the Fortran loop, {len(sites)} math.{f} in pyrec's"
                break
            for k in sites:
                a0, a1 = _abs(starts, toks[k - 2]), _abs(starts, toks[k], end=True)
                new_edits.append(Edit(a0, a1, f"(libmvec.{f} if {sel} else math.{f})", "libmvec", toks[k].start[0],
                                      f"loop {do.line}–{end.line}: math.{f}"))
        if not bad and scalar_only and any(re.search(r"(?<![\w])(" + "|".join(
                VEC_NAMES.get(f, {"**"})) + r")", s.code) for s in body if s.line in scalar_only for f in funcs):
            bad = "calls of the same function on lines with no vector call"
        if bad:
            left.append(Left("libmvec", header, ln, f"loop {do.line}–{end.line}: {bad}: by hand"))
            continue
        edits += new_edits
    return edits, left


def _ensure_import(text: str, line: str, after_prefix: str) -> str:
    """Add an import line (sorted among the lines starting with after_prefix, else after the last import)."""
    lines = text.splitlines(keepends=True)
    if any(x.rstrip("\n") == line for x in lines):
        return text
    idx = [i for i, x in enumerate(lines) if x.startswith(after_prefix)]
    if idx:
        pos = next((i for i in idx if x_key(lines[i]) > x_key(line)), idx[-1] + 1)
    else:
        imports = [i for i, x in enumerate(lines) if re.match(r"(import|from)\s", x)]
        pos = imports[-1] + 1 if imports else 0
    lines.insert(pos, line + "\n")
    return "".join(lines)


def x_key(s: str) -> str:
    return s.strip().lower()


def apply_edits(text: str, edits: list) -> tuple:
    """Apply non-overlapping edits (the later of two overlapping ones is skipped); returns (text, applied)."""
    edits = sorted(edits, key=lambda e: (e.start, -e.end))
    kept, last = [], -1
    for e in edits:
        if e.start < last:
            continue
        kept.append(e)
        last = e.end
    for e in reversed(kept):
        text = text[:e.start] + e.new + text[e.end:]
    return text, kept


def fix_file(stem: str, work: Path, compile_: bool = True) -> tuple:
    """(new text or None, [Edit], [Left]) for one pyrec module."""
    path = SRC / f"{stem}.f"
    ppath = PYREC / f"{stem}.py"
    if not path.exists() or not ppath.exists():
        return None, [], [Left("-", "-", "-", "no Fortran file or no pyrec module")]
    units = parse_units(read_fortran(path))
    stmts = [s for u in units for s in u.stmts]
    text = ppath.read_text()
    all_edits, all_left = [], []
    for _ in range(6):  # powers of powers: the inner one first
        edits, left = fix_powers(_pymod_from(ppath, text), text, stmts)
        if not edits:
            all_left += left
            break
        text, kept = apply_edits(text, edits)
        all_edits += kept
    py = _pymod_from(ppath, text)
    edits, left = fix_single(py, text, units)
    text, kept = apply_edits(text, edits)
    all_edits += kept
    all_left += left
    if compile_:
        py = _pymod_from(ppath, text)
        edits, left = fix_libmvec(py, text, units, path, work)
        text, kept = apply_edits(text, edits)
        all_edits += kept
        all_left += left
    if any(e.kind == "libmvec" for e in all_edits):
        text = _ensure_import(text, "from pyrec_oop.utilities import libmvec", "from pyrec_oop.")
    if any(e.kind == "single" for e in all_edits):
        text = _ensure_import(text, "import numpy as np", "import ")
    if any(e.kind in ("power", "libmvec") for e in all_edits) and not re.search(r"^import math$", text, re.M) \
            and "math." in text:
        text = _ensure_import(text, "import math", "import ")
    return (text if all_edits else None), all_edits, all_left


def _pymod_from(path: Path, text: str) -> PyMod:
    """read_pyrec for a text not (yet) on disk."""
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("#") and "Fortran line" in lines[i]:
            start = i
            comment = lines[i]
            while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("#") and ")" not in comment.split(
                    "Fortran line", 1)[1]:
                i += 1
                comment += " " + lines[i].lstrip("# ")
            cited = comment.split("Fortran line", 1)[1]
            cited = re.split(r"[);]|\blabel\b", cited)[0]
            ranges = [(int(a), int(b or a)) for a, b in re.findall(r"(\d+)\s*(?:[–-]\s*(\d+))?", cited)]
            if ranges:
                blocks.append((start + 1, ranges))
        i += 1
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        tokens = []
    return PyMod(path, lines, tokens, blocks)


def run_fix(stems: list, a) -> None:
    import difflib
    work = Path(a.work)
    out = []
    n_files = n_sites = 0
    lefts = []
    counts = {}
    for stem in dict.fromkeys(stems):
        new, edits, left = fix_file(stem, work, not a.no_compile)
        lefts += [(stem, x) for x in left]
        if new is None:
            continue
        n_files += 1
        n_sites += len(edits)
        for e in edits:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        old = (PYREC / f"{stem}.py").read_text()
        try:
            compile(new, f"{stem}.py", "exec")
        except SyntaxError as err:
            lefts.append((stem, Left("-", "-", "-", f"the rewrite does not parse ({err}); not written")))
            continue
        width = 120  # pyproject.toml's line-length
        for n, line in enumerate(new.splitlines(), 1):
            if len(line) > width and line not in old:
                lefts.append((stem, Left("reflow", n, "-", f"line over {width} characters after the rewrite: "
                                                            "reflow by hand (ruff E501)")))
        out += difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                    f"a/pyrec/{stem}.py", f"b/pyrec/{stem}.py")
        if a.write:
            (PYREC / f"{stem}.py").write_text(new)
    diff = "".join(out)
    if a.diff_out:
        Path(a.diff_out).write_text(diff)
    print(diff, end="")
    summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"
    print(f"\n# {len(dict.fromkeys(stems))} files; rewritten {'(written)' if a.write else '(diff only)'}: "
          f"{n_files} files, {n_sites} sites ({summary}); left by hand: {len(lefts)}", file=sys.stderr)
    for stem, x in lefts:
        print(f"#   left: {stem}.py {x.kind} py {x.line} F {x.fline}: {x.why}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------------
# Driver


def precheck(stem: str, work: Path, mods: dict, compile_: bool) -> list:
    path = SRC / f"{stem}.f"
    if not path.exists():
        return [Finding("-", "-", "", f"no file {path.name} in yrec/src")]
    units = parse_units(read_fortran(path))
    py = read_pyrec(PYREC / f"{stem}.py")
    found = []
    for u in units:
        found += check_powers(u, mods, py) + check_logic(u, py) + check_single(u, py) + check_saved(u, py) + \
            check_reads(u, py) + check_doindex(u, mods, py)
    int_expos = {f.text.split("**")[1].split(":")[0].strip("()").lower() for f in found
                 if f.kind == "power" and "__powidf2" in f.text}
    found += check_py_powers(py, {e for e in int_expos if re.fullmatch(r"\w+", e)}) + check_numpy(py)
    found += check_globals(stem)
    if compile_:
        found += check_libmvec(units, path, work, py)
    if py is None:
        found.append(Finding("-", "-", "", f"no pyrec module {stem}.py"))
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(found, key=lambda f: (order.get(f.kind, 99), f.fline if isinstance(f.fline, int) else 0))


def queue_groups() -> dict:
    out = {}
    with open(QUEUE, newline="") as fh:
        for row in csv.DictReader(fh):
            out[Path(row["file"]).stem] = row["group"]
    return out


def run_report(stems: list, a) -> None:
    rep = Reporter()
    groups = queue_groups()
    files = {}
    for stem in dict.fromkeys(stems):
        files[stem] = file_report(rep, stem, groups.get(stem, ""))
        if a.report:
            print_file_report(stem, files[stem])
    if a.json:
        doc = {"schema": SCHEMA_VERSION, "fortran_src": "yrec/src", "files": files}
        text = json.dumps(doc, indent=1, sort_keys=False)
        if a.json == "-":
            print(text)
        else:
            Path(a.json).write_text(text + "\n")


def queue_stems(groups: list) -> list:
    stems = []
    with open(QUEUE, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["group"].split("-")[0] in {str(g) for g in groups}:
                stems.append(Path(row["file"]).stem)
    return stems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*", help="Fortran file stems (yrec/src/<stem>.f)")
    ap.add_argument("--group", type=int, action="append", default=[],
                    help="the files of a queue group (build/solar/queue.csv, a working file of the runs)")
    ap.add_argument("--md", action="store_true", help="a Markdown table")
    ap.add_argument("--no-compile", action="store_true", help="skip the libmvec check (no gfortran)")
    ap.add_argument("--all", action="store_true", help="also files with no findings")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "pyrec-precheck"),
                    help="the folder for objects and .mod files (default: $TMPDIR/pyrec-precheck)")
    ap.add_argument("--report", action="store_true", help="the static report of each file (module state, saved "
                    "state, I/O, Numba, kernel interface) instead of the findings")
    ap.add_argument("--json", metavar="FILE", help="the report as JSON (the schema in this docstring); '-' for stdout")
    ap.add_argument("--fix", action="store_true", help="the mechanical rewrite of each pyrec module, as a diff")
    ap.add_argument("--write", action="store_true", help="with --fix: write the rewrites in place")
    ap.add_argument("--diff-out", metavar="FILE", help="with --fix: also save the diff to FILE")
    ap.add_argument("--globals", action="store_true", help="only the check of kernels reading run-time globals, "
                    "over the given pyrec modules (all of YREC's files' modules when none are given)")
    a = ap.parse_args()
    stems = a.stems + queue_stems(a.group)
    if a.globals:
        run_globals(stems)
        sys.exit(0)
    if a.report or a.json:
        run_report(stems, a)
        sys.exit(0)
    if a.fix:
        run_fix(stems, a)
        sys.exit(0)
    mods = module_types(SRC)
    work = Path(a.work)
    counts = {}
    if a.md:
        print("| File | Kind | Fortran | pyrec | Finding |\n| --- | --- | --- | --- | --- |")
    for stem in dict.fromkeys(stems):
        found = precheck(stem, work, mods, not a.no_compile)
        for f in found:
            counts[f.kind] = counts.get(f.kind, 0) + 1
        if not found and not a.all:
            continue
        if a.md:
            for f in found:
                text = f.text.replace("|", "\\|")
                print(f"| {stem}.f | {f.kind} | {f.fline} | {f.where} | {text} |")
            if not found:
                print(f"| {stem}.f | none | | | |")
        else:
            print(f"== {stem}.f ({len(found)})")
            for f in found:
                print(f"  {f.kind:8s} F {str(f.fline):>5s}  {f.where:28s} {f.text}")
    total = ", ".join(f"{k} {counts[k]}" for k in KINDS + ["-"] if k in counts)
    print(f"\n{len(dict.fromkeys(stems))} files; findings: {total or 'none'}")
    sys.exit(0)


if __name__ == "__main__":
    main()
