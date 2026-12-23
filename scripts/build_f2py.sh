#!/bin/bash
# build_f2py.sh FILE [OBJDIR]: one of YREC's source files, isolated as a Python extension with f2py, for testing its
# Python translation on the same arrays (pyrec/tests/results.md, Nov 14, 2026).
#
#   FILE    a source file of YREC's src/ (esac06.f, or esac06), a routine file or a module file (*_mod.f)
#   OBJDIR  the objects to link against (default: BUILD/f2py/obj, built here from the clone if missing, -O3 -fPIC,
#           as libyrec.a without main.o); record_calls.py passes an instrumented build's folder instead
#
# The extension, <stem>_f2py, goes to BUILD/f2py/<stem>/ (BUILD is the project folder's build/, or $BUILD). It exposes
#   - every routine of FILE, with every scalar argument intent(in,out) (returned, in argument order, after a
#     FUNCTION's value) and every array argument intent(inout) (changed in place: pass Fortran-ordered arrays of the
#     right dtype, or f2py refuses them);
#   - a routine with alternate returns (CALL X(..., *99)) through a shim <name>_alt, which returns alt (0: normal
#     return, k: the k-th alternate return taken), as pyrec's alt1 does;
#   - the variables of every module FILE uses (and of FILE itself, for a module file), read and set as
#     <ext>.<module>.<name> (arrays are writable views, Fortran-ordered, 0-based in Python where pyrec's are 1-based).
# What f2py cannot reach: SAVE'd locals (98 of the 100 routine files on the solar path have a blanket SAVE) and DATA
# initializers of locals; they are state only the Fortran sees, so a test calls the routines in the recorded order.
# The routine's own object and all it calls come from OBJDIR/libyrec.a, linked statically: each extension has its own
# copy of every module's state, not shared with another extension.
# The clone is ../../yrec beside this repository (the project folder's layout), or $YREC if set; it is only read.
# Every extension also holds four helpers for tests of routines that use units: f2py_open(unit, name) opens a unit
# to a file (STATUS='REPLACE'), f2py_open_old(unit, name) opens one to an existing file for reading (a unit the run
# opened for the routine to read: IFIRST, IcondOpacP; Nov 15, 2026), f2py_close(unit) closes it, and
# f2py_flush(unit) flushes it (6, the screen, before standard output is read back), so that what the routine wrote
# can be read.
#
# A routine with an EXTERNAL argument (bsstep's and mmid's DERIV, the derivative routine) needs its callback's
# signature, which f2py cannot infer where the routine only passes the argument on. F2PY_CALLBACKS="ARG=ROUTINE,..."
# gives it: the callback ARG takes the signature of ROUTINE, a routine passed for it in the run (deriv=qenv), in a
# python module <stem>__user__routines; the extension's routine then takes a Python function for ARG (another
# extension's routine of that signature will do). Without it, the signatures (orig.pyf, sig.pyf) are still written,
# for record_calls.py's wrappers, and the script stops with exit status 3 and a message naming the arguments.
#
# A local variable named END (meval.f's) is renamed in f2py's parse copies only (see below).
#
# build_f2py.sh --decls PYF prints, as JSON, the declarations of every routine's arguments (and a FUNCTION's result)
# in an f2py signature file as plain Fortran ({routine: {name: decl}}); record_calls.py writes its wrappers from it,
# so that the shims here and its wrappers share one implementation of two of f2py's quirks:
#   - f2py writes an array's declaration as "real*8 dimension(7)", which gfortran rejects without a comma before
#     "dimension"; the plain declaration has it, and drops f2py's attributes (intent, depend, check, optional, ...);
#   - a shim's line can run past column 72, where f2py's compiler reads fixed form: FFLAGS gets
#     -ffixed-line-length-none (below), for the extension's own compilation (shim.f).
set -e
read -r -d '' DECLS_PY <<'PYEOF' || true
import json, re
def plain(decl):
    """An f2py declaration (the part before '::') as plain Fortran: type and dimension only."""
    parts = [p.strip() for p in re.split(r",(?![^()]*\))", decl)]
    keep = [p for p in parts if not re.match(r"(intent|optional|depend|check|private|required|hide|note)\b", p)]
    return re.sub(r"^([\w*()]+(?: precision)?)\s+dimension", r"\1, dimension", ", ".join(keep)).strip()
def decls(path):
    """{routine: {argument or result: plain declaration}} of every routine in an f2py signature file."""
    out, cur = {}, None
    for line in open(path):
        s = line.strip()
        m = re.match(r"(?:[\w*()]+\s+)?(subroutine|function) (\w+)", s)
        if m and not s.startswith("end"): cur = m.group(2); out[cur] = {}; continue
        if s.startswith("end ") or s.startswith("module ") or s.startswith("python module"): cur = None; continue
        if cur is None or "::" not in s: continue
        d, name = s.split("::", 1)
        out[cur][name.strip().split("=")[0].strip()] = plain(d)
    return out
PYEOF
if [ "$1" = "--decls" ]; then python3 -c "$DECLS_PY"$'\n'"import sys; print(json.dumps(decls(sys.argv[1])))" "$2"; exit; fi
export FFLAGS="${FFLAGS:+$FFLAGS }-ffixed-line-length-none"
F=${1%.f}; F=$(basename "$F")
Y=${YREC:-$(cd "$(dirname "$0")/../../yrec" && pwd)}
B=${BUILD:-$(cd "$(dirname "$0")/../.." && pwd)/build}
O=${2:-$B/f2py/obj}
[ -f "$Y/src/$F.f" ] || { echo "no $Y/src/$F.f" >&2; exit 9; }
if [ ! -f "$O/libyrec.a" ]; then
  # The objects are built in a fresh folder from real copies of the sources (cp -L: a source given as a link, as in
  # record_calls.py's parse trees, is copied as its content), then moved into OBJDIR, whose links (left by an older
  # build) are removed first and whose files are replaced, never written in place: no copy can write through a link
  # into the clone (Nov 20, 2026: a copy onto such links had added USE lines to four of the clone's files).
  [ -L "$O" ] && { echo "build_f2py.sh: $O is a link; refused (the objects' folder must be a real folder)" >&2; exit 9; }
  RY=$(realpath "$Y"); RO=$(realpath -m "$O")
  case "$RO/" in "$RY"/*) echo "build_f2py.sh: $O lies inside the clone $Y; refused" >&2; exit 9 ;; esac
  mkdir -p "$(dirname "$O")"
  T=$(mktemp -d "$(dirname "$O")/obj-build.XXXXXX")
  cp -rL "$Y/src/." "$T/"
  # The version line's commit as record_calls.py builds the recorded runs (REPO_HASH=7be4133, the commit pyrec
  # translates, pyrec's GIT_HASH), not the clone's HEAD, so that the two agree wherever the clone stands.
  (cd "$T" && make -j4 REPO_HASH=7be4133 GNU_REL_FFLAGS="-O3 -fPIC" > make.log 2>&1 \
     && ar rcs libyrec.a $(ls *.o | grep -v '^main\.o$')) || { echo "build_f2py.sh: make failed ($T/make.log)" >&2; exit 1; }
  mkdir -p "$O"
  find "$O" -type l -delete
  cp -r --remove-destination "$T/." "$O/"
  rm -rf "$T"
fi
W=$B/f2py/$F
mkdir -p "$W" && cd "$W"

# Copies for f2py's parser only (gfortran compiles the clone's files into OBJDIR): a first line "-*- fix -*-" makes
# f2py read them as Fortran 90 in fixed form (without it, a .f file is read as strict Fortran 77 and a MODULE is
# dropped, and lines are cut at column 72). Then the signatures, the shims for alternate returns, and the intents.
python3 - "$Y/src" "$F" "$DECLS_PY" <<'EOF'
import re, subprocess, sys
src, stem, lib = sys.argv[1:]
exec(lib)
def text(f): return open(f"{src}/{f}.f", errors="replace").read()
def uses(f): return {m.lower() for m in re.findall(r"^ {6}\s*USE\s+(\w+)", text(f), re.M | re.I)}
mods = set(uses(stem))
for m in list(mods): mods |= uses(m)
files = [stem] + sorted(mods - {stem})
# A local variable named END, assigned (meval.f's END=NUME), reads to f2py's parser as the end of the routine, which
# closes the signature's python module early ("All blocks must be python module blocks but got 'module'"): in these
# copies only, it is renamed (a local is not in the signature; the compiled code is the clone's).
def parse_copy(t): return re.sub(r"^([ 0-9]{5} [ \t]*)END([ \t]*=(?!=))", r"\1END_F2PY\2", t, flags=re.M | re.I)
import os
def write_new(path, content):                     # never through a link (a link is replaced by a file)
    if os.path.islink(path): os.unlink(path)
    open(path, "w").write(content)
for f in files: write_new(f"{f}.f", "!    -*- fix -*-\n" + parse_copy(text(f)))
subprocess.run(["f2py", "-m", "orig", "-h", "orig.pyf", f"{stem}.f", "--overwrite-signature"], check=True,
               capture_output=True)
pyf = open("orig.pyf").read()
# Routines with alternate returns: f2py names the '*' arguments e__e, e__er, ...
shims, skip, plain_decls = [], [], decls("orig.pyf")
for kind, name, args, body in re.findall(
        r"^\s*(subroutine|function) (\w+)\((.*?)\).*?\n(.*?)^\s*end \1 \2", pyf, re.M | re.S):
    a = [x.strip() for x in args.split(",")]
    alts = [x for x in a if re.fullmatch(r"e__e\w*", x)]
    if not alts: continue
    skip.append(name)
    named = [x for x in a if x not in alts]
    decl = [f"{plain_decls[name][x]} :: {x}" for x in named]
    usel = [l.strip() for l in body.split("\n") if re.match(r"\s*use ", l)]
    labels = ", ".join(f"*{90 + k}" for k in range(1, len(alts) + 1))
    s = [f"      SUBROUTINE {name.upper()}_ALT({', '.join(named + ['ALT'])})"] + [f"      {u}" for u in usel]
    s += ["      IMPLICIT NONE"] + [f"      {d}" for d in decl]
    s += ["      INTEGER*4 ALT", "!f2py intent(out) alt", "      ALT = 0",
          f"      CALL {name.upper()}({', '.join(named + [labels])})", "      RETURN"]
    s += [f"   {90 + k} ALT = {k}\n      RETURN" for k in range(1, len(alts) + 1)] + ["      END"]
    shims.append("\n".join(s))
# Opening and closing a unit from Python, for tests of routines that write (see the header).
shims.append("""      SUBROUTINE F2PY_OPEN(U, NAME)
      INTEGER*4 U
      CHARACTER*(*) NAME
      OPEN(UNIT=U, FILE=NAME, STATUS='REPLACE', FORM='FORMATTED')
      RETURN
      END

      SUBROUTINE F2PY_OPEN_OLD(U, NAME)
      INTEGER*4 U
      CHARACTER*(*) NAME
      OPEN(UNIT=U, FILE=NAME, STATUS='OLD', FORM='FORMATTED', ACTION='READ')
      RETURN
      END

      SUBROUTINE F2PY_CLOSE(U)
      INTEGER*4 U
      CLOSE(U)
      RETURN
      END

      SUBROUTINE F2PY_FLUSH(U)
      INTEGER*4 U
      FLUSH(U)
      RETURN
      END""")
open("shim.f", "w").write("!    -*- fix -*-\n" + "\n\n".join(shims) + "\n")
open("skip.txt", "w").write(" ".join(skip))
open("files.txt", "w").write(" ".join(f"{f}.f" for f in files) + " shim.f")
EOF

SKIP=$(cat skip.txt); FILES=$(cat files.txt)
f2py -m "${F}_f2py" -h sig.pyf $FILES --overwrite-signature ${SKIP:+skip: $SKIP :} > sig.log 2>&1
# Intents: scalar arguments in and out, arrays inout (f2py's default, intent(in), drops what a routine sets).
python3 - "$F" <<'EOF'
import re, sys
s = open("sig.pyf").read()
# A module array sized by another module's PARAMETER (acdpth_mod's DIMENSION(JSON), JSON in dimensions_mod) is
# left as dimension(json) in f2py's C code, which does not compile: integer PARAMETERs are put in by value.
par = dict(re.findall(r"^\s*integer\S*, parameter[^:]*::\s*(\w+)\s*=\s*(\d+)\s*$", s, re.M))
if par:
    pat = re.compile(r"\b(" + "|".join(map(re.escape, par)) + r")\b")
    s = re.sub(r"dimension\(([^)]*)\)", lambda m: "dimension(" + pat.sub(lambda k: par[k.group(1)], m.group(1)) + ")", s)
s = s.split("\n"); out, args = [], None
for l in s:
    m = re.match(r"\s*(?:\w[\w*]*\s+)?(subroutine|function) (\w+)\((.*?)\)", l)
    if m: args = {a.strip() for a in m.group(3).split(",")} - {"alt"}
    if m and m.group(2).endswith("_bn"):
        # f2py renames a routine whose name it reserves (shape.f's SHAPE to shape_bn) and would call the Fortran
        # symbol shape_bn_, which does not exist: fortranname keeps the Python name and calls SHAPE (Nov 20, 2026).
        out.append(l); out.append(" " * (len(l) - len(l.lstrip()) + 4) + "fortranname " + m.group(2)[:-3]); continue
    elif re.match(r"\s*end (subroutine|function)", l): args = None
    elif args is not None and "::" in l and "intent(" not in l:
        n = l.split("::")[1].strip().split("=")[0].strip()
        if n in args:
            l = l.replace("::", (", intent(inout) ::" if "dimension(" in l else ", intent(in,out) ::"), 1)
    out.append(l)
open("sig.pyf", "w").write("\n".join(out))
EOF
# EXTERNAL arguments: the callbacks' signatures from F2PY_CALLBACKS (see the header), or exit 3.
python3 - "$F" "$Y/src" "${F2PY_CALLBACKS:-}" <<'EOF'
import glob, os, re, subprocess, sys
stem, src, spec = sys.argv[1:]
s = open("sig.pyf").read()
ext = {}                                         # routine: its EXTERNAL dummy arguments
for name, args, body in re.findall(r"^\s*(?:[\w*()]+\s+)?(?:subroutine|function) (\w+)\((.*?)\)[^\n]*\n(.*?)"
                                   r"^\s*end (?:subroutine|function) \1", s, re.M | re.S):
    a = {x.strip() for x in args.split(",")}
    for e in re.findall(r"^\s*external (\w+)\s*$", body, re.M):
        if e in a: ext.setdefault(name, []).append(e)
# f2py infers a callback's signature itself where the routine calls it (mmid's CALL DERIV): those are left as they are.
um = re.search(rf"^python module {stem}__user__routines.*?^end python module {stem}__user__routines\n", s, re.M | re.S)
inferred = set(re.findall(r"^\s*subroutine (\w+)\(", um.group(0), re.M)) if um else set()
ext = {k: [e for e in v if e not in inferred] for k, v in ext.items()}
ext = {k: v for k, v in ext.items() if v}
if not ext: sys.exit(0)
cb = dict(x.strip().lower().split("=") for x in spec.split(",") if x.strip())
need = sorted({e for es in ext.values() for e in es})
missing = [e for e in need if e not in cb]
if missing:
    print(f"build_f2py.sh: {stem}: the EXTERNAL argument(s) {', '.join(missing)} need a callback signature, which "
          f"f2py cannot infer; give one as F2PY_CALLBACKS='{missing[0]}=ROUTINE' (a routine passed for it in the run). "
          "Signatures written (orig.pyf, sig.pyf), no extension built.", file=sys.stderr)
    sys.exit(3)
os.makedirs("callbacks", exist_ok=True)
blocks = []
for e in need:
    model = cb[e]
    pat = re.compile(rf"^\s+(?:[\w*]+\s+)*(?:subroutine|function)\s+{model}\b", re.I | re.M)
    f = next(g for g in sorted(glob.glob(f"{src}/*.f")) if pat.search(open(g, errors="replace").read()))
    text = open(f, errors="replace").read()
    mods = {m.lower() for m in re.findall(r"^ {6}\s*USE\s+(\w+)", text, re.M | re.I)}
    files = []
    for g in [os.path.basename(f)[:-2]] + sorted(mods):
        if os.path.islink(f"callbacks/{g}.f"): os.unlink(f"callbacks/{g}.f")     # never through a link
        open(f"callbacks/{g}.f", "w").write("!    -*- fix -*-\n" + open(f"{src}/{g}.f", errors="replace").read())
        files.append(f"{g}.f")
    subprocess.run(["f2py", "-m", "cb", "-h", "cb.pyf", *files, "--overwrite-signature"], check=True,
                   capture_output=True, cwd="callbacks")
    c = open("callbacks/cb.pyf").read()
    par = dict(re.findall(r"^\s*integer\S*, parameter[^:]*::\s*(\w+)\s*=\s*(\d+)\s*$", c, re.M))
    m = re.search(rf"^\s*subroutine {model}\((.*?)\)[^\n]*\n(.*?)^\s*end subroutine {model}", c, re.M | re.S)
    if not m: sys.exit(f"build_f2py.sh: {stem}: no subroutine {model} for the callback {e}")
    lines = [f"            subroutine {e}({m.group(1)})"]
    for l in m.group(2).split("\n"):
        if "::" not in l: continue
        d, n = l.split("::", 1)
        d = re.sub(r"dimension\(([^)]*)\)", lambda k: "dimension(" + re.sub(
            r"\b(\w+)\b", lambda q: par.get(q.group(1), q.group(1)), k.group(1)) + ")", d.strip())
        d = d if "intent(" in d else d + (", intent(inout)" if "dimension(" in d else ", intent(in,out)")
        lines.append(f"                {d} :: {n.strip()}")
    lines.append(f"            end subroutine {e}")
    blocks.append("\n".join(lines))
user = (f"python module {stem}__user__routines\n    interface\n" + "\n".join(blocks)
        + f"\n    end interface\nend python module {stem}__user__routines\n")
if um:                                           # f2py's own module for the inferred ones: the others join it
    s = s.replace(um.group(0), um.group(0).replace("    end interface", "\n".join(blocks) + "\n    end interface", 1))
    user = ""
out, ls = [], s.split("\n")
for j, l in enumerate(ls):
    out.append(l)
    m = re.match(r"\s*(?:[\w*()]+\s+)?(?:subroutine|function) (\w+)\(", l)
    if m and m.group(1) in ext and not (j + 1 < len(ls) and f"use {stem}__user__routines" in ls[j + 1]):
        out.append(f"            use {stem}__user__routines")
s = "\n".join(out)
i = s.index("python module ")
open("sig.pyf", "w").write(s[:i] + user + "\n" + s[i:])
EOF
f2py -c sig.pyf shim.f -I"$O" -L"$O" -lyrec -lgfortran > build.log 2>&1 \
  || { tail -30 build.log >&2; exit 1; }
ls "$W"/${F}_f2py*.so
