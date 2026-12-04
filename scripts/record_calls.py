"""Record what YREC's routines take and give at chosen models of a run, and test Python translations on the same arrays.

A prototype (Nov 14, 2026; pyrec/tests/results.md). Three steps, each a subcommand:

  build    An instrumented copy of YREC's src/ in BUILD/record/src (the clone is only read). Each target routine X is
           renamed X_ORIG in its file, and a generated wrapper X (rec_wrappers.f) dumps, when the call is chosen, its
           arguments and every variable of the modules X uses, calls X_ORIG, and dumps them again (with a FUNCTION's
           value and the alternate return taken). A target module file is dumped whole at the start of each chosen
           model. main.f sets the model number (record_mod.f, generated) at the top of its model loop. Built with
           the release flags (-O3), so that the run is the reference run.
  run      Runs the sample case with it (pyrec-map's bugcheck_run.sh), the dumps going to BUILD/record/dumps/*.bin,
           then converts each to .npz: in__<name> and out__<name> (an output equal to its input is not repeated),
           and meta (model, call, routine).
  compare  For each dump, calls the routine (1) through its f2py extension (scripts/build_f2py.sh), to check that
           the dump holds everything the routine reads, and (2) through pyrec, with the module variables set from
           the dump; prints the largest differences from the recorded outputs.

Choosing calls: --models (model numbers as YREC prints them; 0 is the setup before the model loop) and --ncalls (the
first n calls of each target in each of these models). A target given as X:PARENT is recorded only inside the
recorded calls of PARENT (all its calls there, up to --nwindow), so that routines with SAVE'd state (quadeos06's
cache, filled when ic = 0) are replayed in order from a known start. What a dump cannot hold: SAVE'd locals and
DATA-initialized locals of the routine (f2py cannot reach them either), and arrays of assumed size (dimension(*)),
which are skipped with a warning.

  python scripts/record_calls.py build esac06 quadeos06:esac06 eos06misc_mod --models 30,150,285 --ncalls 1
  python scripts/record_calls.py run
  python scripts/record_calls.py compare

--set NAME (before the subcommand) keeps a second recording beside the first, in BUILD/record/NAME/.

Added Nov 19, 2026: the environment variable PYREC_CASE names another case than the ZAMS sample case (its namelists'
path in the clone, without .nml1/.nml2), for the recording and for the replays' sandbox. The solar model's calls of
coefft with the pulsation output (tests/test_structure.py, set solar-coefft), from build/test-cwd-solar-coefft/:
  export PYREC_CASE=testsuite/Test_solarGS98_base
  L='~xz,t6list,esk,esk2,epl,captalex06,cappa2,cappa,tablex,tabley,tablez,tablenv'
  python ../../pyrec/scripts/record_calls.py --set solar-coefft build "coefft+*@2$L" --models 23,30,100,300,700,1200
  python ../../pyrec/scripts/record_calls.py --set solar-coefft run

Added Nov 15, 2026 (tests/results.md, the step test): `build --main-state` also dumps main.f's locals and every
variable of the modules main.f and its callees USE, before and after the model loop's pass at each of --models
(main_m<model>_0000001.npz), for pyrec's main.step() (tests/test_step.py):
  python scripts/record_calls.py --set step7 build ctol_mod --main-state --models 30,150,285
  python scripts/record_calls.py --set step7 run --no-compress

Added Nov 15, 2026 (tests/results.md, the cleanups, the harness, and the test tiers): `run --no-compress` (the .npz
files uncompressed: faster to write and read for large recordings, more disk); `build --callbacks ARG=ROUTINE` (a
routine with an EXTERNAL argument, bsstep's deriv: without it the routine is recorded and its f2py extension
skipped, with a note; with it the extension takes a Python function for the argument, of ROUTINE's signature); in
replay(), the f2py routine's optional arguments by keyword (an adjustable array's size), the units YREC reads left
out of those opened for writing and opened to their files for reading (input_units, input_files), `callbacks=` and
`returns=`; and replay_sequence(), InitialState, and compare_sequences() for routines whose SAVE'd state carries
over between calls.

A target is NAME[:PARENT][+MODULE...][@NCALLS[,STRIDE]][~VAR,...] (Nov 14, 2026, for the EOS block):
  NAME        a routine (its file is found in src/: seteos06 is in esac06.f) or a module file (*_mod)
  +MODULE     a module NAME does not USE, dumped with each call as if it did (the state of NAME's callees: the EOS
              tables for oeqos06); its f2py extension is built to expose it too
  +*          every module USEd by NAME's callees, directly or not, and not by NAME (pyrec-map's callgraph.json):
              without it, a callee's module variables keep the f2py extension's and pyrec's defaults in a replay
              (wrtlst's callee putmodel2 reads constants_mod's clsun, set by parmin)
  @N,S        this target's own --ncalls, and a stride: every S-th call in the model is chosen, up to N of them, so
              that the calls recorded spread over the whole model (for a child target, N is its window)
  ~VAR,...    large variables (the EOS tables, workspaces) dumped only in the first recorded call of each model (of
              each parent call, for a child target); the tests take them from that call, or from a module snapshot
For the EOS block (tests/test_eos06.py):
  python scripts/record_calls.py build seteos06 aeos06_mod eeeos06_mod eos06misc_mod \
      'esac06@200,97~xz,t6list,esk,esk2,epl' ... --models 0,23,30,60,100,150,200,240,270,289
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYREC = os.path.dirname(HERE)
PROJ = os.path.dirname(PYREC)
YREC = os.environ.get("YREC", os.path.join(PROJ, "yrec"))
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
REC = os.path.join(BUILD, "record")
CASE = os.environ.get("PYREC_CASE", "sample_cases/lowerMS/SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS")
# The case run and replayed: its namelists' path in the YREC clone without .nml1/.nml2 (PYREC_CASE for another case,
# testsuite/Test_solarGS98_base for the solar model's recordings).
CODES = {"real*8": "r8", "double precision": "r8", "real": "r4", "real*4": "r4", "integer": "i4",
         "integer*4": "i4", "integer*8": "i8", "logical": "l4", "logical*4": "l4"}
DTYPES = {"r8": "<f8", "r4": "<f4", "i4": "<i4", "i8": "<i8", "l4": "<i4"}
NW = 64     # the width of a name in a dump ("module.variable"); dumps written before Nov 14, 2026 used
            # 32, which cut nmlbypass_mod.tol_czbase_fine_width; they start with 'meta', the wider ones with 'metw'.


# --- Signatures (from build_f2py.sh's files) ----------------------------------------------------------------------

F2PY_NAME = {}       # {routine: the extension's name for it}: f2py renames a routine whose name it reserves (shape
                     # to shape_bn; Nov 20, 2026), so the wrappers use the Fortran's name and a replay the extension's


def parse_pyf(path):
    """Routines {name: (kind, [arg], {arg: decl}, [use])} and modules {name: [(var, decl)]} of an f2py signature (an
    EXTERNAL argument's decl is "external")."""
    routines, modules, cur, kind = {}, {}, None, None
    for line in open(path):
        s = line.strip()
        m = re.match(r"(?:[\w*]+\s+)?(subroutine|function) (\w+)(?:\((.*?)\))?", s)
        if m and not s.startswith("end"):
            kind, cur = m.group(1), m.group(2)
            if cur.endswith("_bn") and not cur.startswith("f2py_"):    # f2py's rename of a name it reserves
                F2PY_NAME[cur[:-3]] = cur; cur = cur[:-3]
            routines[cur] = (kind, [a.strip() for a in (m.group(3) or "").split(",") if a.strip()], {}, [])
            continue
        m = re.match(r"module (\w+)", s)
        if m and not s.startswith("end"):
            kind, cur = "module", m.group(1); modules[cur] = []; continue
        if s.startswith("end "): cur = None; continue
        if cur is None: continue
        if s.startswith("use ") and kind != "module":
            if not s.split()[1].endswith("__user__routines"): routines[cur][3].append(s.split()[1])
            continue
        if s.startswith("external ") and kind != "module":     # an EXTERNAL argument (bsstep's deriv)
            routines[cur][2][s.split()[1]] = "external"; continue
        if "::" not in s: continue
        decl, name = s.split("::", 1)
        name = name.strip().split("=")[0].strip()
        if kind == "module":
            if "parameter" not in decl: modules[cur].append((name, decl))
        else:
            routines[cur][2][name] = decl
    return routines, modules


_PLAIN = {}


def plain_decls(pyf):
    """{routine: {argument or result: plain Fortran declaration}} of a signature file, from build_f2py.sh --decls
    (the one implementation of the comma f2py leaves out before "dimension")."""
    if pyf not in _PLAIN:
        r = subprocess.run(["bash", os.path.join(HERE, "build_f2py.sh"), "--decls", pyf], check=True,
                           capture_output=True, text=True)
        _PLAIN[pyf] = json.loads(r.stdout)
    return _PLAIN[pyf]


def code_dims(decl):
    t = re.match(r"\s*(character\S*|double precision|[a-z]+(?:\*\d+)?)", decl.lower()).group(1)
    dim = re.search(r"dimension\((.*)\)", decl)
    return ("ch" if t.startswith("character") else CODES.get(t)), (dim.group(1) if dim else None)


# --- Fortran generation ------------------------------------------------------------------------------------------

def fline(s):
    """Fixed-form lines of at most 132 columns, continued with '&' in column 6."""
    out = []
    while len(s) > 130:
        k = s.rfind(",", 0, 128) + 1
        out.append(s[:k]); s = "     &" + s[k:]
    return "\n".join(out + [s])


def put(var, decl, unit="RECU"):
    code, dim = code_dims(decl)
    if code is None: return [f"C (record: {var} of type {decl} skipped)"]
    if dim is not None and "*" in dim:
        print(f"warning: {var} has assumed size, not recorded", file=sys.stderr)
        return [f"C (record: {var}, assumed size, skipped)"]
    tag = f"'{var.lower()[:NW]:<{NW}s}', '{code}'"
    if code == "ch" and dim is None:
        head = f"      WRITE({unit}) {tag}, 1_4, INT(LEN({var}),4)"
    elif code == "ch":                                   # an array of strings: its length, then its shape
        head = f"      WRITE({unit}) {tag}, INT(1+SIZE(SHAPE({var})),4), INT(LEN({var}),4), INT(SHAPE({var}),4)"
    elif dim is None:
        head = f"      WRITE({unit}) {tag}, 0_4"
    else:
        head = f"      WRITE({unit}) {tag}, INT(SIZE(SHAPE({var})),4), INT(SHAPE({var}),4)"
    return [fline(head), f"      WRITE({unit}) {var}"]


def record_mod(targets, models, nwindow):
    n = len(targets)
    ncalls = ", ".join(str(t["ncalls"] if not t["parent"] else min(t["ncalls"], nwindow)) for t in targets)
    stride = ", ".join(str(t["stride"]) for t in targets)
    par = [[x["name"] for x in targets].index(t["parent"]) + 1 if t["parent"] else 0 for t in targets]
    names = ", ".join(f"'{t['name'][:16]:<16s}'" for t in targets)
    return f"""!    record_mod.f: generated by pyrec's scripts/record_calls.py; which calls are dumped.
      MODULE RECORD_MOD
      IMPLICIT NONE
      SAVE
      INTEGER*4 :: REC_MODEL = 0
      INTEGER*4, PARAMETER :: REC_N = {n}, REC_NM = {len(models)}
      INTEGER*4 :: REC_MODELS(REC_NM) = (/{", ".join(map(str, models))}/)
      INTEGER*4 :: REC_PARENT(REC_N) = (/{", ".join(map(str, par))}/)
      CHARACTER*16 :: REC_NAME(REC_N) = (/{names}/)
      INTEGER*4 :: REC_NCALLS(REC_N) = (/{ncalls}/)
      INTEGER*4 :: REC_STRIDE(REC_N) = (/{stride}/)
      INTEGER*4 :: REC_COUNT(REC_N) = 0, REC_LAST(REC_N) = -1, REC_SEQ(REC_N) = 0
      INTEGER*4 :: REC_NREC(REC_N) = 0
      LOGICAL :: REC_ACTIVE(REC_N) = .FALSE., REC_FULL(REC_N) = .FALSE.
      CONTAINS
      INTEGER*4 FUNCTION REC_BEGIN(ID)
C A unit open on a new dump file if this call of routine ID is to be recorded, else 0.
      INTEGER*4 ID, P, U
      CHARACTER*512 DIR, FN
      LOGICAL CHOSEN
      REC_BEGIN = 0
      P = REC_PARENT(ID)
      IF (P .GT. 0) THEN
         IF (.NOT. REC_ACTIVE(P)) RETURN
         IF (REC_COUNT(ID) .EQ. 0) REC_NREC(ID) = 0
      ELSE
         IF (.NOT. ANY(REC_MODELS .EQ. REC_MODEL)) RETURN
         IF (REC_LAST(ID) .NE. REC_MODEL) THEN
            REC_LAST(ID) = REC_MODEL
            REC_COUNT(ID) = 0
            REC_NREC(ID) = 0
         ENDIF
      ENDIF
      CHOSEN = MOD(REC_COUNT(ID), REC_STRIDE(ID)) .EQ. 0 .AND.
     &         REC_COUNT(ID) / REC_STRIDE(ID) .LT. REC_NCALLS(ID)
      REC_COUNT(ID) = REC_COUNT(ID) + 1
      IF (.NOT. CHOSEN) RETURN
      REC_FULL(ID) = REC_NREC(ID) .EQ. 0
      REC_NREC(ID) = REC_NREC(ID) + 1
      REC_SEQ(ID) = REC_SEQ(ID) + 1
      CALL GET_ENVIRONMENT_VARIABLE('REC_DIR', DIR)
      WRITE(FN, '(A, "/", A, "_m", I5.5, "_", I7.7, ".bin")') TRIM(DIR), TRIM(REC_NAME(ID)), REC_MODEL, REC_SEQ(ID)
      OPEN(NEWUNIT=U, FILE=FN, ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE')
      WRITE(U) 'metw', REC_MODEL, REC_SEQ(ID)
      WRITE(U) 'in  '
      REC_ACTIVE(ID) = .TRUE.
      DO P = 1, REC_N
         IF (REC_PARENT(P) .EQ. ID) REC_COUNT(P) = 0
      ENDDO
      REC_BEGIN = U
      RETURN
      END FUNCTION REC_BEGIN
      SUBROUTINE REC_END(ID, U)
      INTEGER*4 ID, U
      CLOSE(U)
      REC_ACTIVE(ID) = .FALSE.
      RETURN
      END SUBROUTINE REC_END
      END MODULE RECORD_MOD
"""


def wrapper(t, rid, routines, modules, plain):
    """The Fortran wrapper that takes the name of routine t and records around t_ORIG (plain: the routine's
    declarations as plain Fortran, plain_decls)."""
    name = t["name"]
    kind, args, decls, uses = routines[name]
    uses = list(uses)
    alts = [a for a in args if re.fullmatch(r"e__e\w*", a)]
    named = [a for a in args if a not in alts]
    star = ["*"] * len(alts)
    big = name.upper()
    head = (f"      {'SUBROUTINE' if kind == 'subroutine' else plain[name] + ' FUNCTION'} {big}("
            + ", ".join(named + star) + ")")
    s = [fline(head), "      USE RECORD_MOD"] + [f"      USE {u.upper()}" for u in uses]
    # Extra modules (+MOD): every variable renamed (RX_k), so that none clashes with an argument.
    rx = {}
    for m in t["extra"]:
        if m in uses: continue
        ren = []
        for v, d in modules.get(m, []):
            vv = "INDEX" if v == "index_bn" else v
            rx[(m, v)] = f"RX_{len(rx) + 1}"; ren.append(f"{rx[(m, v)]} => {vv.upper()}")
        s.append(fline(f"      USE {m.upper()}, ONLY: " + ", ".join(ren)))
    s.append("      IMPLICIT NONE")
    for a in named:
        ext_arg = decls.get(a) == "external"
        s.append(f"      EXTERNAL {a.upper()}" if ext_arg else fline("      " + plain[a] + " :: " + a))
    if kind == "function": s.append(f"      {plain[name]} {big}_ORIG")
    s += ["      INTEGER*4 RECU, RECALT", f"      RECU = REC_BEGIN({rid})"]
    seen = set(a.lower() for a in named) | {name.lower()}
    mvars = []
    for u in uses + [m for m in t["extra"] if m not in uses]:
        for v, d in modules.get(u, []):
            if v.lower() in seen and (u, v) not in rx:
                print(f"warning: {u}.{v} shadows an argument or another module's name, not recorded", file=sys.stderr)
                continue
            if (u, v) not in rx: seen.add(v.lower())
            mvars.append((u, v, d))
    dump, lean = [], []
    for a in named:
        if decls.get(a) != "external": dump += put(a, decls[a])       # a routine passed in: not recorded
    for u, v, d in mvars:
        vv = "INDEX" if v == "index_bn" else v
        local = rx.get((u, v), vv)
        lines = [x.replace(f"'{local.lower()[:NW]:<{NW}s}'", f"'{(u + '.' + vv).lower()[:NW]:<{NW}s}'")
                 for x in put(local, d)]
        (lean if vv.lower() in t["lean"] else dump).extend(lines)
    if lean: dump += [f"      IF (REC_FULL({rid})) THEN"] + lean + ["      ENDIF"]
    s += ["      IF (RECU .NE. 0) THEN"] + dump + ["      ENDIF", "      RECALT = 0"]
    labels = ", ".join(f"*{900 + k}" for k in range(1, len(alts) + 1))
    call = ", ".join(named + ([labels] if alts else []))
    if kind == "function":
        s.append(fline(f"      {big} = {big}_ORIG({call})"))
    else:
        s.append(fline(f"      CALL {big}_ORIG({call})"))
    s.append("      GOTO 999")
    for k in range(1, len(alts) + 1): s += [f"  {900 + k} RECALT = {k}", "      GOTO 999"]
    s += ["  999 CONTINUE", "      IF (RECU .NE. 0) THEN", "      WRITE(RECU) 'out '",
          fline(f"      WRITE(RECU) '{'alt':<{NW}s}', 'i4', 0_4"), "      WRITE(RECU) RECALT"]
    if kind == "function":
        s += [fline(f"      WRITE(RECU) '{'result':<{NW}s}', '{code_dims(decls[name])[0]}', 0_4"),
              f"      WRITE(RECU) {big}"]
    s += dump + [f"      CALL REC_END({rid}, RECU)", "      ENDIF"]
    for k in range(1, len(alts) + 1): s.append(f"      IF (RECALT .EQ. {k}) RETURN {k}")
    s += ["      RETURN", "      END", ""]
    if big == "SHAPE":
        s = no_shape(s)
    return "\n".join(s)


def no_shape(lines):
    """A wrapper's lines without the intrinsic SHAPE, which the wrapper of a routine named SHAPE (shape.f) cannot call
    (gfortran: "Unexpected use of subroutine name 'shape'"): SIZE(SHAPE(x)) as RANK(x), SHAPE(x) as the extents
    UBOUND(x)-LBOUND(x)+1 (the same values for the explicit-shape arrays recorded; Nov 20, 2026)."""
    joined = []
    for line in "\n".join(lines).split("\n"):
        if line.startswith("     &") and joined: joined[-1] += line[6:]
        else: joined.append(line)
    out = []
    for line in joined:
        line = re.sub(r"SIZE\(SHAPE\((\w+)\)\)", r"RANK(\1)", line)
        line = re.sub(r"(?<![\w])SHAPE\((\w+)\)", r"(UBOUND(\1)-LBOUND(\1)+1)", line)
        out.append(fline(line))
    return out


def snapshot(mod, modules, rid):
    """A routine that dumps a whole module (a target module file), called at the top of each model."""
    s = [f"      SUBROUTINE REC_SNAP_{mod.upper()}", "      USE RECORD_MOD", f"      USE {mod.upper()}",
         "      IMPLICIT NONE", "      INTEGER*4 RECU", f"      RECU = REC_BEGIN({rid})",
         "      IF (RECU .EQ. 0) RETURN"]
    for v, d in modules[mod]:
        vv = "INDEX" if v == "index_bn" else v
        s += [x.replace(f"'{vv.lower()[:NW]:<{NW}s}'", f"'{(mod + '.' + vv).lower()[:NW]:<{NW}s}'") for x in put(vv, d)]
    s += ["      WRITE(RECU) 'out '", f"      CALL REC_END({rid}, RECU)", "      RETURN", "      END", ""]
    return "\n".join(s)


# --- main()'s state (Nov 15, 2026, step 7: pyrec's main.State and step(), tests/test_step.py) -----------------------
#
# build --main-state dumps, at each of --models, main.f's locals and every variable of the modules main.f and its
# callees USE, at the top of the model loop's pass that computes the model (as printed) and again at its end (label
# 100): one file per model, main_m<model>_0000001.npz, with in__<local>, in__<module>.<var> (before the step) and
# out__... where the step changed it. Only the instrumented copy of main.f (BUILD/record/[SET/]src) is changed.

def main_locals(lines):
    """[(name, decl)] of main.f's local variables, from its declarations (type statements and DIMENSION), decl as
    put() takes it ("real*8, dimension(json)")."""
    stmts, started = [], False
    for line in lines:
        if not line.strip() or line[:1] in "cC*!": continue
        if started and len(line) > 5 and line[5] not in " 0":
            stmts[-1] += line[6:].split("!")[0]; continue
        body = line[6:].split("!")[0].strip()
        if re.match(r"(REAL|INTEGER|LOGICAL|CHARACTER|DIMENSION|DATA|SAVE|USE|IMPLICIT|PROGRAM)\b", body, re.I):
            stmts.append(body); started = True
        elif started:
            break                                         # the first executable statement
    types, dims, order = {}, {}, []
    for s in stmts:
        m = re.match(r"(REAL\*8|INTEGER\*4|INTEGER|LOGICAL\*4|LOGICAL|CHARACTER\*\d+|DIMENSION)\s+(.*)", s, re.I)
        if not m: continue
        kind, rest = m.group(1).lower(), m.group(2)
        depth, item, items = 0, "", []
        for ch in rest:
            depth += ch == "("; depth -= ch == ")"
            if ch == "," and depth == 0: items.append(item); item = ""
            else: item += ch
        items.append(item)
        for it in items:
            it = it.replace(" ", "")
            mm = re.match(r"(\w+)(?:\((.*)\))?$", it)
            if not mm: continue
            name = mm.group(1).lower()
            if name not in order: order.append(name)
            if mm.group(2): dims[name] = mm.group(2).lower()
            if kind != "dimension": types[name] = {"integer": "integer*4", "logical": "logical*4"}.get(kind, kind)
    return [(n, types[n] + (f", dimension({dims[n]})" if n in dims else "")) for n in order if n in types]


def main_modules():
    """(main.f's own USEd modules, the modules its callees USE, directly or not, and main.f does not), from pyrec-map's
    callgraph.json (callee_modules() for main.f's program unit)."""
    g = json.load(open(os.path.join(PROJ, "yrec-map", "callgraph.json")))
    units = {u: v for f, us in g.items() for u, v in us.items() if u != "(file level)"}
    top = g["main.f"]["(file level)"]
    own = sorted({m.lower() for m in top["uses"]})
    seen, todo, mods = set(), [], set()
    for c in top["calls"]:
        c = c[1].upper() if isinstance(c, list) else str(c).upper()
        if c not in seen: seen.add(c); todo.append(c)
    while todo:
        v = units.get(todo.pop(), {"calls": [], "passes": [], "uses": []})
        mods |= {m.lower() for m in v["uses"]}
        for c in v["calls"] + [[None, x] if isinstance(x, str) else x for x in v.get("passes", [])]:
            c = c[1].upper() if isinstance(c, list) else str(c).upper()
            if c not in seen: seen.add(c); todo.append(c)
    return own, sorted(mods - set(own))


def main_state_hook(m):
    """main.f's lines (already given USE RECORD_MOD and REC_MODEL = MODEL + 1) with the dumps of its state (above)."""
    locs = main_locals(m)
    own, other = main_modules()
    for mod in own + other:
        if not os.path.isfile(os.path.join(BUILD, "f2py", mod, "sig.pyf")): build_ext(mod, [])
    mvars = {mod: parse_pyf(os.path.join(BUILD, "f2py", mod, "sig.pyf"))[1].get(mod, []) for mod in own + other}
    uses, dump, k = [], [], 0
    for n, d in locs:
        dump += put(n.upper(), d, unit="REC_UM")
    for mod in own + other:
        ren = []
        for v, d in mvars[mod]:
            vv = "INDEX" if v == "index_bn" else v
            if mod in own: local = vv.upper()
            else: k += 1; local = f"RXM_{k}"; ren.append(f"{local} => {vv.upper()}")
            dump += [x.replace(f"'{local.lower()[:NW]:<{NW}s}'", f"'{(mod + '.' + vv).lower()[:NW]:<{NW}s}'")
                     for x in put(local, d, unit="REC_UM")]
        for j in range(0, len(ren), 20):
            uses.append(fline(f"      USE {mod.upper()}, ONLY: " + ", ".join(ren[j:j + 20])))
    i = next(k for k, l in enumerate(m) if re.match(r"^\s+IMPLICIT\s+NONE", l, re.I))
    m[i:i + 1] = uses + [m[i], "      INTEGER*4 REC_UM", "      CHARACTER*512 REC_DIRM, REC_FNM"]
    i = next(k for k, l in enumerate(m) if re.match(r"^\s+REC_MODEL = MODEL \+ 1", l))
    while re.match(r"^\s+CALL REC_SNAP_", m[i + 1]): i += 1
    m[i + 1:i + 1] = [
        "C RECORD: main's state at the top of the pass, at the chosen models (record_calls.py --main-state)",
        "      REC_UM = 0", "      IF (ANY(REC_MODELS .EQ. REC_MODEL)) THEN",
        "      CALL GET_ENVIRONMENT_VARIABLE('REC_DIR', REC_DIRM)",
        fline("      WRITE(REC_FNM, '(A, \"/main_m\", I5.5, \"_0000001.bin\")') TRIM(REC_DIRM), REC_MODEL"),
        fline("      OPEN(NEWUNIT=REC_UM, FILE=REC_FNM, ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE')"),
        "      WRITE(REC_UM) 'metw', REC_MODEL, 1_4", "      WRITE(REC_UM) 'in  '"] + dump + ["      ENDIF"]
    i = next(k for k, l in enumerate(m) if re.match(r"^  100\s+CONTINUE", l))
    m[i:i] = ["C RECORD: main's state at the end of the pass (record_calls.py --main-state)",
              "      IF (REC_UM .NE. 0) THEN", "      WRITE(REC_UM) 'out '"] + dump + \
        ["      CLOSE(REC_UM)", "      REC_UM = 0", "      ENDIF"]
    print(f"main state: {len(locs)} locals, {sum(len(v) for v in mvars.values())} variables of "
          f"{len(own) + len(other)} modules")
    return m


def rename(text, name, kind):
    """Rename routine `name` to name_ORIG in its file (for a FUNCTION, also its result variable, within its unit)."""
    lines = text.split("\n")
    pat = re.compile(rf"^(\s+(?:[\w*]+\s+)*(?:subroutine|function)\s+){name}\b", re.I)
    i = next(k for k, l in enumerate(lines) if pat.match(l) and l[:1] not in "cC*!")
    lines[i] = pat.sub(rf"\g<1>{name.upper()}_ORIG", lines[i])
    # Its closing END SUBROUTINE <name> (or END FUNCTION <name>), where it names the routine (liburn.f's
    # SAFEDIVEXP; group 4's finding: tests/results.md, Nov 15, 2026).
    end = re.compile(rf"^(\s+end\s*(?:subroutine|function)\s+){name}\b", re.I)
    k = next((k for k in range(i + 1, len(lines)) if lines[k][:1] not in "cC*!"
              and (end.match(lines[k]) or re.match(r"^\s+end\s*(?:subroutine|function)?\s*$", lines[k], re.I))), None)
    if k is not None and end.match(lines[k]): lines[k] = end.sub(rf"\g<1>{name.upper()}_ORIG", lines[k])
    if kind == "function":
        j = i + 1
        while not re.match(r"^\s+end\s*(function.*)?$", lines[j], re.I): j += 1
        for k in range(i + 1, j):
            if lines[k][:1] not in "cC*!":
                lines[k] = re.sub(rf"\b{name}\b", f"{name.upper()}_ORIG", lines[k], flags=re.I)
    return "\n".join(lines)


def parse_spec(spec):
    """A target {name, parent, extra, ncalls, stride, lean} from NAME[:PARENT][+MOD...][@N[,S]][~VAR,...]."""
    spec, _, lean = spec.partition("~")
    spec, _, count = spec.partition("@")
    head, *extra = spec.split("+")
    name, _, parent = head.partition(":")
    n, _, stride = count.partition(",")
    return {"name": name, "parent": parent or None, "extra": extra, "ncalls": int(n) if n else None,
            "stride": int(stride) if stride else 1, "lean": [v.lower() for v in lean.split(",") if v]}


def callee_modules(name):
    """The modules USEd by the routines `name` calls, directly or not, and not by `name` itself, from pyrec-map's
    callgraph.json (YREC at the commit the site maps): the state a routine's callees read and write (target +*)."""
    g = json.load(open(os.path.join(PROJ, "yrec-map", "callgraph.json")))
    units = {u: (f, v) for f, us in g.items() for u, v in us.items() if u != "(file level)"}
    own = {m.lower() for m in units[name.upper()][1]["uses"]}
    seen, todo, mods = {name.upper()}, [name.upper()], set()
    while todo:
        u = todo.pop()
        v = units.get(u, (None, {"calls": [], "passes": [], "uses": []}))[1]
        if u != name.upper(): mods |= {m.lower() for m in v["uses"]}
        for c in v["calls"] + [[None, x] if isinstance(x, str) else x for x in v.get("passes", [])]:
            c = c[1].upper() if isinstance(c, list) else str(c).upper()
            if c not in seen: seen.add(c); todo.append(c)
    return sorted(mods - own)


def parse_models(spec):
    """Model numbers from "30,150,285" or ranges "22-289/20" (every 20th model from 22 to 289), mixed: for the main
    loop's routines, called once per model, recorded at several models."""
    out = []
    for item in spec.split(","):
        m = re.fullmatch(r"(\d+)-(\d+)(?:/(\d+))?", item.strip())
        out += list(range(int(m.group(1)), int(m.group(2)) + 1, int(m.group(3) or 1))) if m else [int(item)]
    return sorted(set(out))


def file_of(name):
    """The stem of the source file that defines routine (or module file) `name`."""
    if os.path.isfile(os.path.join(YREC, "src", name + ".f")): return name
    pat = re.compile(rf"^\s+(?:[\w*]+\s+)*(?:subroutine|function)\s+{name}\b", re.I | re.M)
    for f in sorted(glob.glob(os.path.join(YREC, "src", "*.f"))):
        if pat.search(open(f, errors="replace").read()): return os.path.basename(f)[:-2]
    sys.exit(f"no source file defines {name}")


def build_ext(stem, extra, callbacks=""):
    """The f2py extension of file `stem` (build_f2py.sh), exposing also the modules in `extra`: f2py reads, from a
    tree of links to the clone's src/ (BUILD/f2py/parse/<stem>/src), a copy of the file with a USE line for each
    (the objects linked are still the clone's, so the extension's code is unchanged). `callbacks` ("deriv=qenv") gives
    the signatures of EXTERNAL arguments (build_f2py.sh's F2PY_CALLBACKS). Returns False where no extension was built
    because a routine has an EXTERNAL argument without one (build_f2py.sh's exit 3: its message is printed, and the
    signatures the recording needs are written all the same); True otherwise."""
    w = os.path.join(BUILD, "f2py", stem)
    have = open(os.path.join(w, "files.txt")).read() if os.path.isfile(os.path.join(w, "files.txt")) else None
    if have is not None and all(f"{m}.f" in have.split() for m in extra):
        return bool(glob.glob(os.path.join(w, f"{stem}_f2py*.so")))
    env = dict(os.environ, F2PY_CALLBACKS=callbacks)
    if extra:
        tree = os.path.join(BUILD, "f2py", "parse", stem, "src")
        if os.path.isdir(tree): shutil.rmtree(tree)
        os.makedirs(tree)
        for f in glob.glob(os.path.join(YREC, "src", "*.f")):
            if os.path.basename(f) != stem + ".f": os.symlink(f, os.path.join(tree, os.path.basename(f)))
        lines = open(os.path.join(YREC, "src", stem + ".f"), errors="replace").read().split("\n")
        # After the first USE line, or after the routine's first line where the file has none (group 1's finding 3).
        i = next((k for k, l in enumerate(lines) if re.match(r"^ {6}\s*USE\s+\w+", l, re.I)), None)
        if i is None:
            i = next(k for k, l in enumerate(lines)
                     if re.match(r"^\s+(?:[\w*]+\s+)*(?:subroutine|function)\s+\w+", l, re.I) and l[:1] not in "cC*!")
            while i + 1 < len(lines) and re.match(r"^ {5}\S", lines[i + 1]): i += 1     # its continuation lines
        lines[i + 1:i + 1] = [f"      USE {m.upper()}" for m in extra]
        open(os.path.join(tree, stem + ".f"), "w").write("\n".join(lines))
        env["YREC"] = os.path.dirname(tree)
    env["BUILD"] = BUILD
    r = subprocess.run(["bash", os.path.join(HERE, "build_f2py.sh"), stem, os.path.join(BUILD, "f2py", "obj")],
                       env=env)
    if r.returncode == 3:
        print(f"note: {stem}: no f2py extension (an EXTERNAL argument; build --callbacks ARG=ROUTINE gives its "
              "signature); recorded all the same, and compare skips it", file=sys.stderr)
        return False
    if r.returncode: sys.exit(f"build_f2py.sh {stem} failed (exit {r.returncode})")
    return True


def cmd_build(a):
    targets = [parse_spec(spec) for spec in a.targets]
    for t in targets:
        t["file"] = file_of(t["name"])
        if "*" in t["extra"]:                            # +*: every module of the routine's callees
            t["extra"] = sorted((set(t["extra"]) - {"*"}) | set(callee_modules(t["name"])))
        t["ncalls"] = t["ncalls"] or (a.nwindow if t["parent"] else a.ncalls)
    for t in targets:
        extra = sorted({m for u in targets if u["file"] == t["file"] for m in u["extra"]})
        build_ext(t["file"], extra, a.callbacks)
        for m in t["extra"]:
            if not os.path.isfile(os.path.join(BUILD, "f2py", m, "sig.pyf")): build_ext(m, [])
    src = os.path.join(REC, "src")
    if os.path.isdir(src): shutil.rmtree(src)
    shutil.copytree(os.path.join(YREC, "src"), src)
    models = parse_models(a.models)
    open(os.path.join(src, "record_mod.f"), "w").write(
        "\n".join(fline(l) for l in record_mod(targets, models, a.nwindow).split("\n")))
    wrappers, snaps = ["!    rec_wrappers.f: generated by pyrec's scripts/record_calls.py."], []
    for rid, t in enumerate(targets, 1):
        w = os.path.join(BUILD, "f2py", t["file"])
        _, modules = parse_pyf(os.path.join(w, "sig.pyf"))
        for m in t["extra"]:
            modules.update(parse_pyf(os.path.join(BUILD, "f2py", m, "sig.pyf"))[1])
        if t["name"].endswith("_mod"):
            wrappers.append(snapshot(t["name"], modules, rid)); snaps.append(t["name"]); continue
        routines, _ = parse_pyf(os.path.join(w, "orig.pyf"))
        f = os.path.join(src, t["file"] + ".f")
        text = rename(open(f).read(), t["name"], routines[t["name"]][0])
        open(f, "w").write(text)
        plain = plain_decls(os.path.join(w, "orig.pyf"))[F2PY_NAME.get(t["name"], t["name"])]
        wrappers.append(wrapper(t, rid, routines, modules, plain))
    open(os.path.join(src, "rec_wrappers.f"), "w").write("\n".join(wrappers))
    # main.f: the model number at the top of the model loop, and the module snapshots.
    m = open(os.path.join(src, "main.f")).read().split("\n")
    i = next(k for k, l in enumerate(m) if re.match(r"^\s+USE\s", l, re.I))
    m.insert(i, "      USE RECORD_MOD")
    i = next(k for k, l in enumerate(m) if re.match(r"^\s+DO 100 MODELN\s*=", l, re.I))
    m[i + 1:i + 1] = ["C RECORD: the model computed in this pass (as printed), and the module snapshots",
                      "      REC_MODEL = MODEL + 1"] + [f"      CALL REC_SNAP_{s.upper()}" for s in snaps]
    if getattr(a, "main_state", False): m = main_state_hook(m)          # step 7: main's state (above)
    open(os.path.join(src, "main.f"), "w").write("\n".join(m))
    json.dump({"targets": targets, "models": models}, open(os.path.join(REC, "targets.json"), "w"), indent=1)
    r = subprocess.run(["make", "-j4", "REPO_HASH=7be4133"], cwd=src, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(1)
    print("built", os.path.join(src, "yrec"))


# --- Dumps --------------------------------------------------------------------------------------------------------

def read_bin(path):
    b = open(path, "rb").read(); p = 0
    assert b[:4] in (b"meta", b"metw"); model, seq = np.frombuffer(b, "<i4", 2, 4); p = 12
    nw = NW if b[:4] == b"metw" else 32
    out = {"meta": np.array([model, seq])}; section = None
    while p < len(b):
        if b[p:p + 4] in (b"in  ", b"out "): section = b[p:p + 4].decode().strip(); p += 4; continue
        name = b[p:p + nw].decode().strip(); code = b[p + nw:p + nw + 2].decode(); p += nw + 2
        rank = int(np.frombuffer(b, "<i4", 1, p)[0]); p += 4
        shape = tuple(int(x) for x in np.frombuffer(b, "<i4", rank, p)); p += 4 * rank
        if code == "ch":                                  # a string, or an array of strings (length, shape)
            n, dims = shape[0], shape[1:]; k = int(np.prod(dims)) if dims else 1
            raw = b[p:p + n * k].decode(errors="replace"); p += n * k
            val = np.array([raw[i * n:(i + 1) * n] for i in range(k)])
            val = val.reshape(dims, order="F") if dims else val[0]
        else:
            dt = np.dtype(DTYPES[code]); n = int(np.prod(shape)) if rank else 1
            val = np.frombuffer(b, dt, n, p).copy(); p += n * dt.itemsize
            val = val.reshape(shape, order="F") if rank else val[0]
            if code == "l4": val = val != 0
        key = f"{section}__{name}"
        if section == "out" and f"in__{name}" in out and np.array_equal(out[f"in__{name}"], val):
            continue                                      # unchanged: the input stands for it
        out[key] = val
    return out


def cmd_run(a):
    yexe = os.path.join(REC, "src", "yrec")
    run, dumps = os.path.join(REC, "run"), os.path.join(REC, "dumps")
    for d in (run, dumps):
        if os.path.isdir(d): shutil.rmtree(d)
    os.makedirs(os.path.join(run, "samplecases")); os.makedirs(dumps)
    case = os.path.join(YREC, CASE)
    env = dict(os.environ, REC_DIR=dumps)
    script = os.path.join(PROJ, "scripts", "bugcheck_run.sh")
    subprocess.run(["bash", script, yexe, case + ".nml1", case + ".nml2", run], check=True, env=env)
    print(open(os.path.join(run, "status.txt")).read().strip())
    n, save = 0, (np.savez if a.no_compress else np.savez_compressed)
    for f in sorted(glob.glob(os.path.join(dumps, "*.bin"))):
        save(f[:-4] + ".npz", **read_bin(f)); os.remove(f); n += 1
    print(n, "dumps in", dumps, "(uncompressed)" if a.no_compress else "")


# --- Comparisons --------------------------------------------------------------------------------------------------

def pad(x):
    """A Fortran array as pyrec holds it: one more element at the front of each dimension."""
    x = np.asarray(x)
    if x.ndim == 0: return x.item()
    y = np.zeros(tuple(n + 1 for n in x.shape), dtype=x.dtype)
    y[tuple(slice(1, None) for _ in x.shape)] = x
    return y


def unpad(y):
    if np.ndim(y) == 0: return y
    return np.asarray(y)[tuple(slice(1, None) for _ in np.shape(y))]


def diff(a, b):
    """Largest absolute and relative difference (0 for equal integers or flags; inf if shapes differ, or if a NaN
    stands in one where the other has none: NaNs agree only at the same places)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return float("inf"), float("inf")
    if a.dtype.kind in "biU" and b.dtype.kind in "biU": return float(np.any(a != b)), float(np.any(a != b))
    a, b = a.astype(float), b.astype(float)
    na, nb = np.isnan(a), np.isnan(b)
    if np.any(na != nb): return float("inf"), float("inf")
    ok = ~na
    if not np.any(ok): return 0.0, 0.0
    a, b = a[ok], b[ok]
    same = a == b                                     # equal values, infinities included, differ by 0
    with np.errstate(invalid="ignore"):
        d = np.where(same, 0.0, np.abs(a - b))
        r = np.where(same, 0.0, d / np.maximum(np.abs(b), 1e-300))
    return float(np.max(d)), float(np.nanmax(np.where(np.isnan(r), np.inf, r)))


def worst(dump, got):
    """{output name: (abs, rel)} for every recorded output, from `got` {name: value}."""
    res = {}
    for k in dump:
        if not k.startswith("out__"): continue
        n = k[5:]
        if n in got: res[n] = diff(got[n], dump[k])
    return res


def set_f2py(ext, dump):
    for k in dump:
        if not k.startswith("in__") or "." not in k: continue
        mod, var = k[4:].split(".")
        m = getattr(ext, mod)
        if np.ndim(dump[k]): getattr(m, var)[...] = dump[k]
        else: setattr(m, var, dump[k])


def get_f2py(ext, dump):
    got = {}
    for k in dump:
        if "." not in k or not k.startswith(("in__", "out__")): continue
        n = k.split("__", 1)[1]; mod, var = n.split(".")
        got[n] = np.array(getattr(getattr(ext, mod), var))
    return got


def set_pyrec(dump):
    import importlib
    for k in dump:
        if not k.startswith("in__") or "." not in k: continue
        mod, var = k[4:].split(".")
        m = importlib.import_module(f"pyrec.{mod}")
        setattr(m, var, pad(dump[k]))


def get_pyrec(dump):
    import importlib
    got = {}
    for k in dump:
        if "." not in k or not k.startswith(("in__", "out__")): continue
        n = k.split("__", 1)[1]; mod, var = n.split(".")
        got[n] = unpad(getattr(importlib.import_module(f"pyrec.{mod}"), var))
    return got


def args_of(dump, routines, name):
    kind, args, _, _ = routines[name]
    return [a for a in args if not re.fullmatch(r"e__e\w*", a)], kind


# --- Replays: a sandbox for files, units, and the screen (Nov 14, 2026) -----------------------------------------
#
# A routine that reads or writes files is replayed in a sandbox: a fresh folder per side (BUILD/record/[SET/]replay/
# f2py or pyrc, names of equal length), made the working directory, with yrec8.nml1/yrec8.nml2 linked to the case's
# namelists (parmin's defaults when no command-line arguments are given, as in f2py's extension and in a test), and
# YREC_INPUT (the clone's input/), YREC_START (a tree of links to its startmodels/), and YREC_OUTPUT (the folder) set
# as pyrec-map's bugcheck_run.sh sets them. Each unit the routine may write to (every nonzero unit of iounits_mod in
# the dump, and the integer arguments named in `units`) is opened to unit<N>.txt there, the screen (unit 6, Python's
# stdout) is captured, and after the call every unit is closed and every file of the folder read back: the texts of
# the two sides are compared line by line, the folder's path replaced by {RUN} (as is the recorded run's in the
# recorded strings, which hold file names).

def _str(v):
    """A recorded or returned string (str, bytes, or a 0-d array of them) as Python's str, trailing blanks cut."""
    v = v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v
    if isinstance(v, bytes): v = v.decode(errors="replace")
    return str(v).rstrip(" \x00")


def norm(v, paths=()):
    """A value made comparable: strings (and arrays of strings) cut of trailing blanks, with each of `paths` (the
    sandbox, the recorded run) replaced by {RUN}; other values unchanged."""
    def one(s):
        s = _str(s)
        for p in paths:
            if p: s = s.replace(p, "{RUN}")
        return s
    if isinstance(v, (str, bytes)) or (isinstance(v, np.ndarray) and v.dtype.kind in "SU"):
        if np.ndim(v) == 0: return np.array(one(v))
        return np.vectorize(one, otypes=[object])(v).astype(str)
    return v


def recorded_run():
    """The folder of the recorded run (its path stands in the recorded file names)."""
    return os.path.join(REC, "run")


def _start_tree():
    """A tree of links to the clone's startmodels/, made once per recording (BUILD/record/[SET/]replay/start); a
    start model the case writes (an F...= "{YREC_START}/..." other than FFIRST) is a real copy, as in bugcheck_run.sh,
    so that no replay writes into the clone."""
    d = os.path.join(REC, "replay", "start")
    if os.path.isdir(d): return d
    src = os.path.join(YREC, "startmodels")
    for root, _, files in os.walk(src):
        out = os.path.join(d, os.path.relpath(root, src)); os.makedirs(out, exist_ok=True)
        for f in files: os.symlink(os.path.join(root, f), os.path.join(out, f))
    case = os.path.join(YREC, CASE)
    for nml in (case + ".nml1", case + ".nml2"):
        for m in re.finditer(r'^\s*(F\w*)\s*=\s*"\{YREC_START\}/([^"]*)"', open(nml).read(), re.M):
            if m.group(1).upper() == "FFIRST": continue
            f = os.path.join(d, m.group(2))
            if os.path.islink(f): shutil.copyfile(os.readlink(f), f + ".tmp"); os.replace(f + ".tmp", f)
            os.makedirs(os.path.dirname(f), exist_ok=True)
    return d


class Sandbox:
    """The working folder, environment, units, and screen of one side's replay of one call (see above).
    with Sandbox("f2py", units, ext=ext) as sb: ... ; then sb.texts is {file: text} (and "stdout")."""

    def __init__(self, side, units, ext=None):
        reads = self._read_units(ext)          # never opened for writing, whoever builds the sandbox
        self.side, self.ext, self.texts = side, ext, {}
        self.units = sorted({u for u in units if u not in (0, 5, 6) and u not in reads})
        self.dir = os.path.join(REC, "replay", side)
        self.inputs = {}             # {unit: file} opened for reading before the call (replay() sets it: input_files)

    def __enter__(self):
        import io
        if os.path.isdir(self.dir): shutil.rmtree(self.dir)
        os.makedirs(os.path.join(self.dir, "samplecases"))
        case = os.path.join(YREC, CASE)
        for k in ("nml1", "nml2"): os.symlink(f"{case}.{k}", os.path.join(self.dir, f"yrec8.{k}"))
        self.env = {k: os.environ.get(k) for k in ("YREC_INPUT", "YREC_START", "YREC_OUTPUT")}
        os.environ.update(YREC_INPUT=os.path.join(YREC, "input"), YREC_START=_start_tree(), YREC_OUTPUT=self.dir)
        self.cwd, self.argv = os.getcwd(), sys.argv
        os.chdir(self.dir); sys.argv = ["pyrec"]                 # parmin: no command-line arguments
        for u in self.units: self._open(u, os.path.join(self.dir, f"unit{u}.txt"))
        for u, path in self.inputs.items(): self._open_old(u, path)
        sys.stdout.flush()
        self.saved_fd = os.dup(1)
        self.screen = open(os.path.join(self.dir, "stdout.fd"), "w")
        os.dup2(self.screen.fileno(), 1)                          # the Fortran's screen
        self.pyout, self.saved_py = io.StringIO(), sys.stdout      # Python's (print, iounits_mod.write(6))
        sys.stdout = self.pyout
        return self

    def _open(self, u, path):
        if self.ext is not None: self.ext.f2py_open(u, path)
        else:
            from pyrec import iounits_mod
            iounits_mod.open(u, path, status="REPLACE")

    @staticmethod
    def _read_units(ext):
        """The unit numbers of input_units() as the side's iounits_mod holds them now (set from the dump)."""
        if ext is not None: mod = getattr(ext, "iounits_mod", None)
        else:
            from pyrec import iounits_mod as mod
        if mod is None: return set()
        return {int(getattr(mod, n, 0) or 0) for n in input_units()} - {0}

    def _open_old(self, u, path):
        """A unit the run opened for the routine to read, opened to its file for reading (as parmin opens IFIRST and
        IcondOpacP); an extension built before Nov 15, 2026 has no f2py_open_old, and the unit then stays closed (as
        before: rebuild it with build_f2py.sh)."""
        if self.ext is not None:
            if hasattr(self.ext, "f2py_open_old"): self.ext.f2py_open_old(u, path)
            elif not getattr(Sandbox, "_warned", False):
                Sandbox._warned = True
                print("note: an f2py extension without f2py_open_old (built before Nov 15, 2026): its input units "
                      "stay closed", file=sys.stderr)
        else:
            from pyrec import iounits_mod
            import builtins
            iounits_mod.close(u)
            iounits_mod._units[u] = builtins.open(path)          # read only: the clone's files are never written

    def __exit__(self, *exc):
        sys.stdout = self.saved_py
        if self.ext is not None:
            self.ext.f2py_flush(6)
            opened = set(self.units) | set(self.inputs)
            try: opened |= {int(v) for v in vars_of(self.ext, "iounits_mod").values()}
            except AttributeError: pass
            for u in sorted(opened - {0, 5, 6}): self.ext.f2py_close(u)
        else:
            from pyrec import iounits_mod
            for u in list(iounits_mod._units): iounits_mod.close(u)
        os.dup2(self.saved_fd, 1); os.close(self.saved_fd); self.screen.close()
        os.chdir(self.cwd); sys.argv = self.argv
        for k, v in self.env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        for root, _, files in os.walk(self.dir):
            for f in files:
                p = os.path.join(root, f); rel = os.path.relpath(p, self.dir)
                if rel.startswith("yrec8.") or os.path.islink(p): continue
                self.texts[rel] = open(p, errors="replace").read().replace(self.dir, "{RUN}")
        self.texts["stdout"] = self.texts.pop("stdout.fd", "") + self.pyout.getvalue().replace(self.dir, "{RUN}")
        return False


def vars_of(ext, mod):
    """{name: value} of an f2py extension's module (scalars as Python values)."""
    m = getattr(ext, mod)
    return {k: getattr(m, k) for k in dir(m) if not k.startswith("_") and not callable(getattr(m, k))}


_INPUT_UNITS = None


def input_units():
    """{iounits_mod variable: (its file's namelist variable, the file that opens it), or (None, None)}: the units YREC
    reads, from the clone's source (Nov 15, 2026; g2.md's finding 3): opened with STATUS='OLD' (parmin's IFIRST and
    IcondOpacP) or read, and never written. The sandbox leaves them out of the units it opens for writing, and opens
    each to its file for reading where the case's namelist names one and another file than the replayed routine's
    opens it (input_files): a routine that opens its own table (rdzlaol) finds the unit closed, as in the run."""
    global _INPUT_UNITS
    if _INPUT_UNITS is not None: return _INPUT_UNITS
    src = os.path.join(YREC, "src")
    text = open(os.path.join(src, "iounits_mod.f")).read()
    names = {v.lower() for v in re.findall(r"^\s+INTEGER\*4\s*::\s*(\w+)", text, re.M | re.I)}
    old, read, written = {}, set(), set()
    for f in glob.glob(os.path.join(src, "*.f")):
        lines = []
        for line in open(f, errors="replace"):
            if line[:1] in "cC*!" or not line.strip(): continue
            line = line.rstrip("\n").split("!")[0]
            if len(line) > 5 and line[5] not in " 0" and lines: lines[-1] += line[6:]       # a continuation line
            else: lines.append(line)
        stem = os.path.basename(f)[:-2]
        for line in lines:
            body = line[6:].lower()
            for kw, out in (("read", read), ("write", written)):
                for u in re.findall(rf"\b{kw}\s*\(\s*(?:unit\s*=\s*)?(\w+)", body):
                    if u in names: out.add(u)
            m = re.search(r"\bopen\s*\((.*)\)", body)
            if m:
                spec = m.group(1)
                u = re.search(r"unit\s*=\s*(\w+)", spec) or re.match(r"\s*(\w+)\s*(?:,|$)", spec)
                fv = re.search(r"file\s*=\s*(\w+)", spec)
                if u and u.group(1) in names and re.search(r"status\s*=\s*'old'", spec):
                    old[u.group(1)] = (fv.group(1) if fv else None, stem)
    _INPUT_UNITS = {u: old.get(u, (None, None)) for u in (set(old) | read) - written}
    return _INPUT_UNITS


def input_files(d, stem=None):
    """For a dump of a routine of file `stem`: (the unit numbers of input_units() that the dump's iounits_mod sets,
    {unit: file} for those whose file the case's namelists name and another file than `stem` opens, with {YREC_INPUT}
    and {YREC_START} as the sandbox sets them)."""
    case = os.path.join(YREC, CASE)
    nml = {}
    for k in ("nml1", "nml2"):
        for m in re.finditer(r'^\s*(\w+)\s*=\s*"([^"]*)"', open(f"{case}.{k}").read(), re.M):
            nml[m.group(1).lower()] = m.group(2)
    units, files = set(), {}
    for name, (fv, opener) in input_units().items():
        u = int(d.get(f"in__iounits_mod.{name}", 0))
        if u in (0, 5, 6): continue
        units.add(u)
        if fv and fv in nml and opener != stem:
            path = nml[fv].replace("{YREC_INPUT}", os.path.join(YREC, "input"))
            if "{YREC_START}" in path: path = path.replace("{YREC_START}", _start_tree())
            if os.path.isfile(path): files[u] = path
    return units, files


def _f2py_call(fn, names, values):
    """Call an f2py routine: its required arguments by position, the optional ones by keyword (an adjustable array's
    size, DIMENSION X(N), which f2py makes an optional last argument: cspline's N, ratext's NV; g1.md's finding 1),
    from the signature on the first line of its docstring; positionally where that cannot be read."""
    m = re.search(r"\w+\(([^)]*)\)\s*$", (fn.__doc__ or "").split("\n")[0])
    if not m: return fn(*values)
    sig = [x.strip() for x in m.group(1).replace("[", ",[").split(",") if x.strip()]
    req = [x for x in sig if not x.startswith("[")]
    opt = {x.strip("[]") for x in sig if x.startswith("[")}
    val = dict(zip(names, values))
    if not set(req) <= set(val): return fn(*values)
    return fn(*[val[x] for x in req], **{x: val[x] for x in opt if x in val})


def text_diff(a, b):
    """(number of lines that differ, the first pair) between two texts; (0, '') when they are equal."""
    la, lb = a.split("\n"), b.split("\n")
    n = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
    if not n: return 0, ""
    k = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
    return n, f"line {k + 1}: {la[k] if k < len(la) else '(none)'!r} vs {lb[k] if k < len(lb) else '(none)'!r}"


def map_returns(r, args, vals, d):
    """pyrec's returned scalars matched to the scalar arguments they set (README, Conventions: set scalars are
    returned, as a tuple in argument order): all scalar arguments if the counts agree, else those the recording shows
    changed; None if neither count agrees (the caller reports it)."""
    scalars = [x for i, x in enumerate(args) if not np.ndim(vals[i])]
    if len(r) == len(scalars): return dict(zip(scalars, r))
    changed = [x for x in scalars if f"out__{x}" in d]
    if len(r) == len(changed): return dict(zip(changed, r))
    return None


def replay(side, stem, name, d, units=(), ext=None, routines=None, io=True, callbacks=None, returns=None):
    """One recorded call, replayed through the Fortran (side 'f2py', ext its extension) or pyrec (side 'pyrc'), with
    module variables set from the dump. Returns (got, texts): got {output: value} as worst() takes it (module
    variables, arguments, 'result', 'alt'), texts {file: text} from the sandbox ({} with io=False). `units` names
    integer arguments that are unit numbers (wrtlst's iwrite). For tests of single files (see the module's notes).

    callbacks {argument: function} gives the EXTERNAL arguments (bsstep's deriv), which a dump does not hold: for
    'f2py' a function f2py can call (another extension's routine of the callback's signature), for 'pyrc' pyrec's.
    returns names pyrec's returned values in order ('result' for a FUNCTION's value, else the scalar arguments it
    sets), where map_returns cannot match them (g1.md's finding 2). The f2py routine's optional arguments are passed
    by keyword (_f2py_call). The units YREC reads (input_units) are not opened for writing; those whose file the
    namelists name are opened to it for reading."""
    import importlib
    routines = routines or parse_pyf(os.path.join(BUILD, "f2py", stem, "orig.pyf"))[0]
    args, kind = args_of(d, routines, name)
    alt = any(re.fullmatch(r"e__e\w*", x) for x in routines[name][1])
    callbacks = callbacks or {}
    external = [x for x in args if routines[name][2].get(x) == "external"]
    if set(external) - set(callbacks):
        raise ValueError(f"{name}: the EXTERNAL argument(s) {sorted(set(external) - set(callbacks))} need callbacks=")
    args = [x for x in args if x not in external]          # the dump's arguments; the callbacks go in by name below
    vals = [d[f"in__{x}"] for x in args]
    inputs, infiles = input_files(d, stem)
    unitset = [int(d[f"in__{x}"]) for x in units]
    unitset += [u for u in (int(v) for k, v in d.items() if k.startswith("in__iounits_mod.")) if u not in inputs]
    allargs = [x for x in routines[name][1] if not re.fullmatch(r"e__e\w*", x)]

    def with_callbacks(values):
        """The argument names and values in the routine's order, the callbacks in their places."""
        v = dict(zip(args, values)); v.update(callbacks)
        return allargs, [v[x] for x in allargs]
    paths = (os.path.join(REC, "replay", side), recorded_run())
    got = {}
    if side == "f2py":
        set_f2py(ext, d)
        fargs = [np.asfortranarray(v.astype(np.int32) if v.dtype == bool else v.copy()) if np.ndim(v)   # LOGICAL*4
                 else (_str(v) if v.dtype.kind in "SU" else v.item()) for v in vals]
        sb = Sandbox(side, unitset if io else [], ext=ext) if io else None
        if sb: sb.inputs.update(infiles); sb.__enter__()
        fun = getattr(ext, f"{name}_alt" if alt else F2PY_NAME.get(name, name))
        try: r = _f2py_call(fun, *with_callbacks(fargs))
        finally:
            if sb: sb.__exit__(None, None, None)
        r = r if isinstance(r, tuple) else (r,)
        got = get_f2py(ext, d)
        if kind == "function": got["result"] = r[0]; r = r[1:]
        if alt: got["alt"] = r[-1]; r = r[:-1]
        sc = iter(r)                                    # f2py returns the scalar arguments only, in order
        got.update({x: (fargs[i] if np.ndim(fargs[i]) else next(sc)) for i, x in enumerate(args)})
    else:
        set_pyrec(d)
        pyfun = getattr(importlib.import_module(f"pyrec.{stem}"), name)
        pargs = [pad(v.copy()) if np.ndim(v) else (_str(v) if v.dtype.kind in "SU" else v.item()) for v in vals]
        sb = Sandbox(side, unitset) if io else None
        if sb: sb.inputs.update(infiles); sb.__enter__()
        try: r = pyfun(*with_callbacks(pargs)[1])
        finally:
            if sb: sb.__exit__(None, None, None)
        r = () if r is None else (r if isinstance(r, tuple) else (r,))
        got = get_pyrec(d)
        if kind == "function": got["result"] = r[0]; r = r[1:]
        if alt: got["alt"] = int(bool(r[-1])); r = r[:-1]
        if returns is not None:
            if kind == "function": r = (got.pop("result"),) + tuple(r)
            if len(r) != len(returns): got["(returns)"] = f"{len(r)} values returned, {len(returns)} expected"
            got.update(dict(zip(returns, r)))
        else:
            m = map_returns(r, args, vals, d)
            if m is None: got["(returns)"] = f"{len(r)} values, cannot be matched to the scalar arguments"
            else: got.update(m)
        for i, x in enumerate(args):
            if np.ndim(vals[i]): got[x] = unpad(pargs[i])
    got = {k: (v if isinstance(v, str) and k.startswith("(") else norm(v, paths)) for k, v in got.items()}
    return got, (sb.texts if sb else {})


# --- Sequences: routines with SAVE'd state (Nov 15, 2026; g2.md's finding 4) -------------------------------------
#
# A routine whose SAVE'd locals carry over between calls (eqsaha's starting guess, envint's last step, ratext's
# tableau) cannot be replayed call by call: a dump does not hold that state, nor can f2py reach it. Each side instead
# replays the recorded calls as one sequence, in the recorded order, from its own initial state (the Fortran's DATA
# values, pyrec's values at import), and pyrec is compared with the f2py side call by call (compare_sequences); where
# the hidden state does not matter, both also agree with the recording. tests/test_envelope.py (reset_state, replay)
# and tests/test_eos06.py (a fresh process per sequence) are the patterns this generalizes.

class InitialState:
    """pyrec's SAVE'd state a dump cannot hold: the module-level numbers and arrays of the pyrec files named (their
    SAVE'd locals), as they are when this is made, which should be at import, before any call. restore() puts them
    back (arrays in place, since kernels and other modules hold references to them), before each sequence."""

    def __init__(self, files):
        import importlib
        self.mods = [importlib.import_module(f"pyrec.{m}") for m in files]
        self.values = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(m).items()
                        if not k.startswith("__") and isinstance(v, (int, float, bool, np.ndarray))}
                       for m in self.mods]

    def restore(self):
        for m, init in zip(self.mods, self.values):
            for k, v in init.items():
                if isinstance(v, np.ndarray): getattr(m, k)[...] = v
                else: setattr(m, k, v)


def _changed(got, d):
    """What a call changed: its arguments, a FUNCTION's value, the alternate return, problems, and the module
    variables the recording shows changed (not every module table, which would hold a copy per call)."""
    return {k: v for k, v in got.items() if "." not in k or f"out__{k}" in d}


def _sequence(side, stem, name, files, ext, kw, prepare, call, keep):
    out = []
    for f in files:
        with np.load(f) as z: d = dict(z)
        if prepare: d = prepare(d)
        try:
            got, texts = call(side, d) if call else replay(side, stem, name, d, ext=ext, **kw)
            out.append((keep(got, d) if keep else got, texts))
        except (Exception, SystemExit) as e:                # a failure is a finding: the sequence goes on
            out.append(({"(raised)": repr(e)[:200]}, {}))
    return out


def replay_sequence(side, stem, name, files, initial=None, fresh=True, prepare=None, call=None, keep=_changed, **kw):
    """The recorded calls in `files` (dump paths, in the recorded order) replayed as one sequence on one side, from
    that side's initial state: a list of replay()'s (got, texts), one per call ({'(raised)': text} where a call
    raised). kw goes to replay() (units, io, callbacks, returns, routines).

    'f2py': with fresh (the default), in a forked process that imports the extension itself, so that its SAVE'd
    locals start from their DATA values (which needs this process not to have imported the extension: else the
    child inherits its state, and a note says so); fresh=False runs in this process, from the extension's state.
    'pyrc': after initial.restore() (an InitialState made at import), in this process.
    prepare(d) returns the dump to use (a test's filling of the tables dumped only in a model's first call: ~VAR);
    call(side, d) replaces replay() where a test calls a routine its own way. keep(got, d) chooses what is kept of
    each call: by default what it changed (_changed), since every module variable of every call would cost a copy
    of the large tables per call (60 calls of qenv: 3 GB); None keeps everything.

    The f2py extension's SAVE'd state cannot be reset within a process (group 3 replayed each Fortran sequence once
    per process and cached the results): here each fresh sequence runs in its own forked child, so a test may replay
    any number of f2py sequences, each from the DATA values, as long as the test process itself never imports that
    extension (use replay_sequence for every f2py call of it, or fresh=False knowingly)."""
    import importlib
    import pickle
    if side == "pyrc":
        if initial is not None: initial.restore()
        return _sequence(side, stem, name, files, None, kw, prepare, call, keep)
    w = os.path.join(BUILD, "f2py", stem)
    if not fresh or call is not None:
        sys.path.insert(0, w); ext = importlib.import_module(f"{stem}_f2py"); sys.path.pop(0)
        return _sequence(side, stem, name, files, ext, kw, prepare, call, keep)
    if f"{stem}_f2py" in sys.modules:
        print(f"note: {stem}_f2py is already imported: the sequence starts from its current state", file=sys.stderr)
    os.makedirs(os.path.join(REC, "replay"), exist_ok=True)
    tmp = os.path.join(REC, "replay", f"sequence-{os.getpid()}.pkl")
    sys.stdout.flush(); sys.stderr.flush()
    pid = os.fork()
    if pid == 0:                                            # the child: import, replay, write the results, leave
        code = 0
        try:
            sys.path.insert(0, w); ext = importlib.import_module(f"{stem}_f2py")
            res = _sequence(side, stem, name, files, ext, kw, prepare, None, keep)
            with open(tmp, "wb") as fh: pickle.dump(res, fh)
        except BaseException as e:                          # noqa: BLE001  (reported by the parent)
            with open(tmp, "wb") as fh: pickle.dump(repr(e), fh)
            code = 1
        finally:
            os._exit(code)
    os.waitpid(pid, 0)
    with open(tmp, "rb") as fh: res = pickle.load(fh)
    os.remove(tmp)
    if isinstance(res, str): raise RuntimeError(f"replay_sequence({stem}.{name}, f2py): {res}")
    return res


def compare_sequences(a, b):
    """Two sides' sequences (replay_sequence), call by call: ({output: worst (abs, rel) of b against a, over the
    outputs both give}, [problems: calls that raised, texts that differ, as text])."""
    worst, problems = {}, []
    if len(a) != len(b): problems.append(f"{len(a)} calls against {len(b)}")
    for i, ((ga, ta), (gb, tb)) in enumerate(zip(a, b)):
        for g in (ga, gb):
            problems += [f"call {i + 1}: {k} {v}" for k, v in g.items() if k.startswith("(")]
        for k in set(ga) & set(gb):
            if k.startswith("("): continue
            x, y = gb[k], ga[k]
            if isinstance(x, str) or np.asarray(x).dtype.kind in "SUO" or np.asarray(y).dtype.kind in "SUO":
                v = (0, 0.0) if np.array_equal(np.asarray(x).astype(str), np.asarray(y).astype(str)) \
                    else (float("inf"), "strings differ")
            else:
                x, y = np.asarray(x), np.asarray(y)
                if x.dtype == bool or y.dtype == bool: x, y = x.astype(int), y.astype(int)
                v = diff(x, y)
            worst[k] = max(worst.get(k, (0, 0.0)), v, key=_key)
        for k in set(ta) | set(tb):
            n, first = text_diff(ta.get(k, "(no file)"), tb.get(k, "(no file)"))
            if n: problems.append(f"call {i + 1}: text {k}: {n} lines differ; {first}")
    return worst, problems


def worst_norm(d, got):
    """worst(), the recorded strings normalized as replay() normalizes the replayed ones."""
    dn = {k: norm(v, (recorded_run(),)) for k, v in d.items()}
    res = worst(dn, {k: v for k, v in got.items() if not k.startswith("(")})
    for k, v in got.items():
        if k.startswith("("): res[k] = (v, "")
    return res


def cmd_compare(a):
    import importlib
    sys.path.insert(0, PYREC)
    cfg = json.load(open(os.path.join(REC, "targets.json")))
    report = []
    only = set(a.only.split(",")) if a.only else None
    units = dict(u.split("=") for u in a.units.split(";")) if a.units else {}
    for t in cfg["targets"]:
        name = t["name"]; stem = t.get("file", name); w = os.path.join(BUILD, "f2py", stem)
        if only and name not in only: continue
        if t.get("parent"):
            report.append((name, "skipped: a child target is replayed by its own test, in order", {}, {})); continue
        if not glob.glob(os.path.join(w, f"{stem}_f2py*.so")):
            report.append((name, "skipped: no f2py extension (an EXTERNAL argument: build --callbacks)", {}, {}))
            continue
        sys.path.insert(0, w); ext = importlib.import_module(f"{stem}_f2py"); sys.path.pop(0)
        files = sorted(glob.glob(os.path.join(REC, "dumps", f"{name}_m[0-9]*.npz")))
        if a.max: files = files[:a.max]
        if not files: report.append((name, "no dumps", {}, {})); continue
        if name.endswith("_mod"):
            # A module file: its DATA initializers in the f2py module and in pyrec, against the first snapshot.
            d = dict(np.load(files[0]))
            pm = importlib.import_module(f"pyrec.{name}")
            fx = {n.split(".")[1]: np.array(getattr(getattr(ext, name), n.split(".")[1]))
                  for n in (k[4:] for k in d if k.startswith("in__") and "." in k)}
            init = set(re.findall(r"::\s*(\w+)\s*=", open(os.path.join(w, "sig.pyf")).read()))
            init = {"index" if v == "index_bn" else v for v in init} & set(fx)
            fd = {v: diff(fx[v], d[f"in__{name}.{v}"]) for v in init}
            pd = {v: diff(unpad(getattr(pm, v)), d[f"in__{name}.{v}"]) for v in init}
            report.append((f"{name} (DATA, {len(files)} snapshots, vars {len(fx)})", "init", fd, pd))
            continue
        routines, _ = parse_pyf(os.path.join(w, "orig.pyf"))
        if "external" in routines[name][2].values():
            report.append((name, "skipped: an EXTERNAL argument, replayed by its own test (replay's callbacks=)",
                           {}, {}))
            continue
        fworst, pworst, tworst = {}, {}, {}
        for f in files:
            d = dict(np.load(f))
            fgot, ftext = replay("f2py", stem, name, d, units.get(name, "").split(",") if units.get(name) else (),
                                 ext=ext, routines=routines, io=not a.no_io)
            for k, v in worst_norm(d, fgot).items(): fworst[k] = max(fworst.get(k, (0, 0)), v, key=_key)
            try:
                pgot, ptext = replay("pyrc", stem, name, d, units.get(name, "").split(",") if units.get(name) else (),
                                     routines=routines, io=not a.no_io)
            except Exception as e:                      # a translation's failure is a finding, not a stop
                pworst["(raised)"] = (repr(e)[:200], ""); continue
            for k, v in worst_norm(d, pgot).items(): pworst[k] = max(pworst.get(k, (0, 0)), v, key=_key)
            # (3) the texts written (files, units, the screen), pyrec's against the Fortran's.
            for k in set(ftext) | set(ptext):
                v = text_diff(ftext.get(k, "(no file)"), ptext.get(k, "(no file)"))
                if v[0] and (k not in tworst or tworst[k][0] == 0): tworst[k] = v
                else: tworst.setdefault(k, v)
        report.append((f"{name} ({len(files)} calls)", "call", fworst, pworst, tworst))
    for label, kind, fw, pw, *tw in report:
        print(f"== {label}" + ("" if kind in ("call", "init") else f": {kind}"))
        sides = (("f2py", fw), ("pyrec", pw)) + ((("text", tw[0]),) if tw else ())
        for side, res in sides:
            bad = {k: v for k, v in res.items() if v[0] != 0}
            m = max((v[1] for v in res.values() if isinstance(v[1], float)), default=0.0)
            what = "files and screen" if side == "text" else "outputs"
            print(f"   {side}: {len(res)} {what} compared, {len(bad)} differ" + ("" if side == "text" else
                  f"; max rel diff {m:.3g}"))
            for k, v in sorted(bad.items(), key=lambda kv: -kv[1][1] if isinstance(kv[1][1], float) else 0)[:8]:
                print(f"      {k}: lines {v[0]}, {v[1]}" if side == "text" else f"      {k}: abs {v[0]}, rel {v[1]}")


def _key(v):
    """Order of findings: numbers by size, a raised error or a text above any number."""
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])



def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build"); b.add_argument("targets", nargs="+")
    b.add_argument("--models", default="30,150,285"); b.add_argument("--ncalls", type=int, default=1)
    b.add_argument("--nwindow", type=int, default=1000)
    b.add_argument("--callbacks", default="", help="EXTERNAL arguments' signatures, as ARG=ROUTINE,... (deriv=qenv)")
    b.add_argument("--main-state", action="store_true", help="also dump main.f's locals and every module of main.f "
                   "and its callees before and after the model loop's pass at each of --models (main_m*.npz)")
    r = s.add_parser("run")
    r.add_argument("--no-compress", action="store_true",
                   help="write the .npz files uncompressed (faster for large recordings, about 3-5 times the disk)")
    c = s.add_parser("compare")
    c.add_argument("--only", default="", help="targets to compare, by name (comma-separated)")
    c.add_argument("--max", type=int, default=0, help="at most this many dumps of each target")
    c.add_argument("--units", default="", help="unit-number arguments, as NAME=ARG,ARG;NAME2=ARG (wrtlst=iwrite)")
    c.add_argument("--no-io", action="store_true", help="no sandbox: files, units, and the screen not compared")
    p.add_argument("--set", default="", help="a second recording, in BUILD/record/SET/ (src, run, dumps, targets)")
    a = p.parse_args()
    global REC
    if a.set: REC = os.path.join(BUILD, "record", a.set)
    {"build": cmd_build, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
