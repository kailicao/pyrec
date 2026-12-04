"""Generate a Numba kernel's interface stub for a pyrec routine, from precheck.py's static report.

For a routine (or the hot, compilable routines of a queue group), from its report's kernel_interface (schema
"precheck-report/1") and pyrec's plain function, this writes the three pieces of the pattern of tpgrad.py, engeb.py,
and coefft.py (pyrec's README, Conventions: Numba; pyrec_oop/accel.py):

  - The plain wrapper's head, to put at the top of the plain function: under `if accel.USE_NUMBA:` it gathers the
    module state (the module arrays, changed in place; the module scalars and PARAMETERs, by value; the SAVE'd arrays
    pyrec keeps at module level; the SAVE'd scalars in one array, `ssv`, filled by state_in() and written back by
    state_out(), as engeb's SSV_NAMES), calls the kernel, and on status 0 writes back the module scalars the routine
    sets and returns what the plain function returns; on any other status the plain code runs from the start, with
    nothing changed (the kernel decides its status before it changes anything, as engeb's does above TCUT(5)).
  - state_in() and state_out() for the SAVE'd scalars, where there are any.
  - The kernel, `_<name>_nb`, under @accel.njit: arguments the routine's scalar arguments it reads, its array
    arguments, then the state and module variables in the wrapper's order; its body the plain function's
    operations, copied (module references `alias.name` made plain names, `global` lines dropped, the SAVE'd scalars
    taken from and put back into `ssv`, each `return` given the module scalars to write back and status 0). Where
    the plain body has what Numba cannot compile (print, I/O, strings, raise, calls of plain functions), the line
    is marked `# TODO(numba)`, and the status convention is left to fill: return status 1 before anything is
    changed for the paths sent back to the plain code (precheck's numba.reasons give their lines).

It is a stub to be finished and checked (bit for bit against the plain path, PYREC_PLAIN=1), not a kernel.

  python scripts/gen_kernel.py rates                         # the stub on stdout
  python scripts/gen_kernel.py --group 4 --out-dir ../build/solar/gen/kernels   # the group's hot routines
  python scripts/gen_kernel.py --validate                    # against _tpgrad_nb, _engeb_nb, and _coefft_nb

Choosing a group's routines: Numba can compile them (precheck: yes or with_status), they have no kernel yet, and they
are hot: the queue's `hot` column (at least 0.5% of the Fortran run's time), or --min-calls calls in the run (default
10,000; the Fortran's profile understates what a call costs in plain Python, about 100 times the Fortran's).
"""

import argparse
import ast
import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import precheck  # noqa: E402

PYREC = precheck.PYREC
NUMBA_OK = {"math", "np", "numpy", "libmvec", "abs", "min", "max", "float", "int", "range", "len", "bool", "round"}


# --- The report and pyrec's source ---------------------------------------------------------------------------------

class Ctx:
    def __init__(self):
        self.rep = precheck.Reporter()

    def report(self, name: str) -> tuple:
        name = name.upper()
        if name not in self.rep.index.routines:
            sys.exit(f"no routine {name} in yrec/src")
        stem, u = self.rep.index.routines[name]
        return stem, u, self.rep.report(name)


class PySource:
    """pyrec's module for a file: its imports' aliases of modules, its module-level names, and a function's source."""

    def __init__(self, stem: str):
        self.path = PYREC / f"{stem}.py"
        self.text = self.path.read_text() if self.path.exists() else ""
        self.lines = self.text.splitlines()
        self.tree = ast.parse(self.text) if self.text else ast.Module(body=[], type_ignores=[])
        self.mods = {}  # alias -> pyrec module name (constants_mod, engeb, ...)
        self.toplevel = set()
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom):
                for al in node.names:
                    if PYREC.old_from(node.module or "", al.name) == "pyrec":  # a module of YREC's files
                        self.mods[al.asname or al.name] = al.name
            elif isinstance(node, ast.Assign):
                for tg in node.targets:
                    if isinstance(tg, ast.Name):
                        self.toplevel.add(tg.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                self.toplevel.add(node.target.id)

    def func(self, name: str):
        return next((n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == name.lower()), None)

    def alias_of(self, module: str) -> str:
        """The name a pyrec module (lower case) goes by in this file, or the module's own name (import needed)."""
        for al, m in self.mods.items():
            if m == module:
                return al
        return module


def _rel(stem: str) -> Path:
    """The module of YREC's file `stem`, from the repository: pyrec_oop/<folder>/<stem>.py."""
    return PYREC.path(stem).relative_to(PYREC.parent)


def _import_line(stem: str) -> str:
    """The import of the module of YREC's file `stem`, from its folder of pyrec_oop."""
    folder, _, name = PYREC.modules[stem].rpartition(".")
    return f"from {folder} import {name}"


def may_pass_through(rep, name: str, cands: list) -> set:
    """The arguments among cands that may reach a RETURN (or the routine's end) without being set: precheck's flow
    analysis run with a read of every candidate placed before each RETURN and at the end."""
    if not cands:
        return set()
    u = rep.index.routines[name][1]
    eff = rep.index.effects[name]
    reads = set(cands)
    per = []
    for e in eff.per_stmt:
        s = e[0]
        if re.match(r"^RETURN\b", s.code) or re.search(r"\)\s*RETURN$", s.code):
            per.append((replace(s, code="CONTINUE"), reads, set(), set(), [], False, set()))
            per.append((replace(s, label=""), *e[1:]))
        else:
            per.append(e)
    if per:
        last = per[-1][0]
        per.append((replace(last, label="", code="CONTINUE", line=last.line + 1), reads, set(), set(), [], False,
                    set()))
    fake = precheck.Effects()
    fake.per_stmt = per
    return set(precheck.flow_state(u, fake, reads))


def fortran_dims(u, name: str) -> str:
    """An array's declared bounds in the routine (as written, e.g. "JSON" or "13"), or "?"."""
    for s in u.stmts:
        m = re.search(rf"(?<![\w%])({name})\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", s.code)
        if m and re.match(r"^(REAL|DOUBLE|INTEGER|LOGICAL|CHARACTER|DIMENSION|COMPLEX)", s.code):
            return m.group(2).replace(" ", "")
    return "?"


def fortran_arrays(u) -> set:
    return set(u.arrays)


# --- The interface --------------------------------------------------------------------------------------------------

class Interface:
    """The kernel's arguments and the wrapper's gathering and write-back, from the report and pyrec's source."""

    def __init__(self, ctx: Ctx, name: str):
        self.stem, self.u, self.r = ctx.report(name)
        self.name = name.upper()
        self.py = PySource(self.stem)
        ki = self.r["kernel_interface"]
        fn = self.py.func(self.name)
        self.fn = fn
        fargs = self.r["args"]
        pyargs = [a.arg for a in fn.args.args] if fn else []
        # pyrec's parameter of each Fortran argument (by position where the counts agree: tpgrad's DEL is dele)
        if len(pyargs) == len(fargs):
            self.pyname = {a["name"]: p for a, p in zip(fargs, pyargs)}
        else:
            self.pyname = {a["name"]: a["name"].lower() for a in fargs}
        # the scalar arguments the kernel takes: those read before they are set, and the outputs that may reach a
        # return unset, whose value the routine passes through (tpgrad's QACT, engeb's BE7MASSFRACTION)
        outs = [a["name"] for a in fargs if not a["array"] and a["written"] and not a["read"] and not a["procedure"]]
        self.through = may_pass_through(ctx.rep, self.name, outs)
        self.scalars_in = [self.pyname[a["name"]] for a in fargs if not a["array"] and not a["procedure"]
                           and (a["read"] or a["name"] in self.through)]
        self.arrays = [self.pyname[a["name"]] for a in fargs if a["array"]]
        self.procedures = [a["name"] for a in fargs if a["procedure"]]
        # state: what pyrec keeps at module level is passed; the rest pyrec keeps local (listed)
        arrays = fortran_arrays(self.u)
        wb = ki.get("state_write_back", ki["state_locals"])
        self.state_arrays = [n.lower() for n in wb if n in arrays and n.lower() in self.py.toplevel]
        self.ssv = [n.lower() for n in wb if n not in arrays and n.lower() in self.py.toplevel]
        self.state_local = [n.lower() for n in wb if n.lower() not in self.py.toplevel]
        self.mod_arrays = sorted(set(ki["module_arrays_in"]) | set(ki["in_place_arrays"]))
        self.mod_scalars = list(ki["module_scalars_in"])
        self.constants = list(ki["constants"])
        self.write_back = list(ki["write_back_scalars"])
        self.via = set(self.r["modules_via_callees"]["read"]) | set(self.r["modules_via_callees"]["written"])
        # the plain function's returned names (as gen_tests.py reads them)
        self.returns = self._returns()

    def _returns(self):
        if self.fn is None:
            return None
        for node in ast.walk(self.fn):
            if isinstance(node, ast.Return) and node.value is not None:
                v = node.value
                elts = v.elts if isinstance(v, ast.Tuple) else [v]
                if all(isinstance(e, ast.Name) for e in elts):
                    return [e.id for e in elts]
        return [] if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(self.fn)) else None

    FTYPE = {"REAL": "float", "DOUBLE": "float", "INTEGER": "int", "LOGICAL": "bool", "CHARACTER": "str"}
    DTYPE = {"float": "float64", "int": "int64", "bool": "bool"}

    def _ptype(self, ftype: str) -> str:
        return next((v for k, v in self.FTYPE.items() if ftype.upper().startswith(k)), "float")

    def param_hints(self) -> dict:
        """{parameter: (type hint, docstring type line and description)} of the kernel's parameters."""
        out = {}
        args = {self.pyname[a["name"]]: a for a in self.r["args"]}
        mods = {**self.r["modules"]["read"], **self.r["modules"]["written"],
                **self.r["modules_via_callees"]["read"], **self.r["modules_via_callees"]["written"]}
        for x in self.kernel_params():
            if x in args:
                a = args[x]
                t = self._ptype(a["type"])
                if a["array"]:
                    dims = fortran_dims(self.u, a["name"])
                    out[x] = ("np.ndarray", f"np.ndarray, shape: `({dims} + 1 for index 0)`, dtype: ``{self.DTYPE[t]}``"
                              f"\n        The argument {a['name']}, changed in place where the routine sets it.")
                else:
                    out[x] = (t, f"{t}\n        The argument {a['name']}.")
            elif x == "ssv":
                out[x] = ("np.ndarray", "np.ndarray, shape: `(len(SSV_NAMES),)`, dtype: ``float64``\n"
                          "        The SAVE'd scalars (state_in()), changed in place.")
            elif x in self.state_arrays:
                t = self._ptype(self.u.types.get(x.upper(), "REAL"))
                out[x] = ("np.ndarray", f"np.ndarray, shape: `({fortran_dims(self.u, x.upper())} + 1 for index 0)`, "
                          f"dtype: ``{self.DTYPE[t]}``\n        The SAVE'd array {x.upper()}, pyrec's module-level "
                          "array, changed in place.")
            else:
                q = next((k for k in mods if k.split(".")[1].lower() == x), None)
                v = mods.get(q, {"type": "REAL*8", "shape": []})
                t = self._ptype(v["type"])
                if v.get("shape"):
                    shape = ", ".join(str(n + 1) for n in v["shape"])
                    out[x] = ("np.ndarray", f"np.ndarray, shape: `({shape},)` (index 0 unused), dtype: "
                              f"``{self.DTYPE[t]}``\n        {q}" + (", changed in place." if q in self.mod_arrays
                                                                    and q in self.r["kernel_interface"]
                                                                    ["in_place_arrays"] else "."))
                elif v.get("shape") is None:
                    dims = v.get("dims", "").split(")")[0] or "?"
                    out[x] = ("np.ndarray", f"np.ndarray, shape: `({dims} + 1 for index 0)`, dtype: "
                              f"``{self.DTYPE[t]}``\n        {q}.")
                else:
                    out[x] = (t, f"{t}\n        {q}" + (" (a PARAMETER)." if v.get("parameter") else "."))
        return out

    def ret_type(self, x: str) -> str:
        a = next((a for a in self.r["args"] if self.pyname[a["name"]] == x), None)
        if a is not None:
            return self._ptype(a["type"])
        q = next((q for q in self.write_back if q.split(".")[1].lower() == x), None)
        mods = {**self.r["modules"]["written"], **self.r["modules_via_callees"]["written"]}
        return self._ptype(mods[q]["type"]) if q in mods else "float"

    def ref(self, qual: str) -> str:
        """`alias.name` in the wrapper for MODULE.NAME."""
        mod, n = qual.lower().split(".")
        return f"{self.py.alias_of(mod)}.{n}"

    @staticmethod
    def local(qual: str) -> str:
        return qual.split(".")[1].lower()

    def kernel_params(self) -> list:
        out = list(self.scalars_in) + list(self.arrays) + list(self.state_arrays)
        if self.ssv:
            out.append("ssv")
        out += [self.local(q) for q in self.mod_arrays + self.mod_scalars + self.constants]
        seen, uniq = set(), []
        for p in out:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq

    def call_args(self) -> list:
        out = list(self.scalars_in) + list(self.arrays) + list(self.state_arrays)
        if self.ssv:
            out.append("ssv")
        out += [self.ref(q) for q in self.mod_arrays + self.mod_scalars + self.constants]
        seen, uniq = set(), []
        for p in out:
            k = p.split(".")[-1]
            if k not in seen:
                seen.add(k)
                uniq.append(p)
        return uniq


# --- The stub -------------------------------------------------------------------------------------------------------

def _wrap_call(head: str, args: list, indent: str, width: int = 116) -> str:
    out, line = [], indent + head + "("
    cont = " " * len(line)
    for i, a in enumerate(args):
        piece = a + (", " if i < len(args) - 1 else ")")
        if len(line) + len(piece.rstrip()) > width:
            out.append(line.rstrip())
            line = cont
        line += piece
    if not args:
        line += ")"
    return "\n".join(out + [line])


def _mod_ref_re(py: PySource, fn) -> tuple:
    """The aliases of modules inside the function (module imports, and `c = constants_mod` assignments)."""
    aliases = set(py.mods)
    local_alias = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in py.mods:
            for tg in node.targets:
                if isinstance(tg, ast.Name):
                    local_alias[tg.id] = node.value.id
    return aliases | set(local_alias), local_alias


def _todo_lines(fn, py: PySource, kernels: dict) -> dict:
    """{line number: reason} where the plain body has what Numba cannot compile."""
    out = {}
    assigned = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    calls_ok = NUMBA_OK | set(py.mods) | assigned  # a local alias (rates' vexp = libmvec.exp or math.exp) is no call
    for node in ast.walk(fn):
        why = None
        if isinstance(node, ast.Raise):
            why = "raise (a stop: return a status for the plain code)"
        elif isinstance(node, ast.JoinedStr):
            why = "a formatted string (a message: return a status)"
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id == "print":
                    why = "print (a message: return a status)"
                elif f.id in ("open", "str", "repr", "format"):
                    why = f"{f.id}() (I/O or strings: return a status)"
                elif f.id not in calls_ok and not f.id.startswith("_"):
                    k = kernels.get(f.id.upper())
                    why = (f"calls {f.id}: call its kernel {k} instead (its own interface)" if k
                           else f"calls the plain function {f.id} (no kernel: a status, or a kernel first)")
            elif isinstance(f, ast.Attribute) and f.attr == "vector_loop":
                why = ("libmvec's choice of function: Numba cannot choose between two functions; write `if <the loop's "
                       "vector_loop condition, inlined>: v = libmvec.<f>(...) else: v = math.<f>(...)` (libmvec's "
                       "ctypes functions compile)")
            elif isinstance(f, ast.Attribute) and f.attr in ("write", "read", "format", "join", "readline", "exit"):
                why = f".{f.attr}() (I/O or strings: return a status)"
        if why and hasattr(node, "lineno"):
            out.setdefault(node.lineno, why)
    return out


def stub(ctx: Ctx, name: str) -> str:
    it = Interface(ctx, name)
    r, nm, fn = it.r, it.name.lower(), it.fn
    kernels = {k: v[0][1] for k, v in ctx.rep.kernels.items()}
    head = [
        f"# Kernel stub for {it.name} ({it.stem}.f; {_rel(it.stem)}), generated by scripts/gen_kernel.py from",
        "# precheck.py's report. A stub to finish and check bit for bit against the plain path (PYREC_PLAIN=1): paste",
        "# the wrapper's head at the top of the plain function, the rest after it; the names resolve in that module.",
        "# ruff: noqa: F821",
        "#",
        f"# Numba: {r['numba']['compilable']}" + (f" ({'; '.join(r['numba']['reasons'])})" if r["numba"]["reasons"]
                                                 else "") + f"; calls in the run: {r['calls_in_run']}.",
    ]
    if it.procedures:
        head.append(f"# EXTERNAL arguments ({', '.join(it.procedures)}): a kernel needs the procedure fixed.")
    cal = [f"{c['name']} ({c['numba']}{', kernel ' + ', '.join(c['kernels']) if c['kernels'] else ''})"
           for c in r["callees"] if c["on_path"]]
    if cal:
        head.append("# Callees on the solar path: " + ", ".join(cal) + ".")
    if it.via:
        head.append("# Module variables through callees (in the lists below): " + ", ".join(sorted(it.via)[:12])
                    + (" ..." if len(it.via) > 12 else ""))
    if it.state_local:
        head.append("# Fortran state pyrec keeps local (not passed; check that pyrec need not keep it): "
                    + ", ".join(it.state_local))
    if r["state"]["via_callees"]:
        head.append("# Callees' state (their kernels' own state arguments): "
                    + ", ".join(sorted({x["routine"] for x in r["state"]["via_callees"]})))
    need = [] if "accel" in it.py.mods else ["from pyrec_oop import accel"]
    if it.ssv and "np" not in it.py.text:
        need.append("import numpy as np")
    need += sorted({_import_line(q.split('.')[0].lower()) for q in it.mod_arrays + it.mod_scalars
                    + it.constants + it.write_back if q.split(".")[0].lower() not in it.py.mods.values()})
    if need:
        head.append(f"# Imports the module needs for the stub: {'; '.join(need)}.")
    head.append("")
    head = [y for x in head for y in (_comment(x[2:], "") if len(x) > 116 else [x])]
    if fn is None:
        return "\n".join(head + [f"# TODO: {_rel(it.stem)} has no function {nm}: nothing generated.", ""])

    rets = it.returns
    wb_local = [it.local(q) for q in it.write_back]
    # The wrapper's head.
    w = ["# --- The wrapper's head (at the top of the plain function, after its docstring) ---", ""]
    w += it.py.lines[fn.lineno - 1:fn.body[0].lineno - 1]  # pyrec's signature, with its type hints
    w.append('    """(the plain function\'s docstring, unchanged)"""')
    for i in range(0, len(it.ssv), 12):
        w.append(f"    global {', '.join(it.ssv[i:i + 12])}")
    guard = []
    if r["numba"]["compilable"] == "with_status":
        guard.append(f"{'; '.join(r['numba']['reasons'])}: the kernel returns status 1 there")
    w.append("    if accel.USE_NUMBA:  # TODO: and the case the kernel covers (tpgrad: nml.spotf == 0.0)")
    if it.ssv:
        w.append("        ssv = state_in()")
    nret = len(rets or [])
    only_status = not nret and not it.write_back  # the kernel returns its status alone, an integer
    w.append(_wrap_call(f"{'status' if only_status else 'r'} = _{nm}_nb", it.call_args(), "        "))
    w.append(f"        if {'status' if only_status else 'r[-1]'} == 0:")
    if it.ssv:
        w.append("            state_out(ssv)")
    for k, q in enumerate(it.write_back):
        w.append(f"            {it.ref(q)} = r[{nret + k}]")
    if rets:
        w.append(f"            return {'r[0]' if nret == 1 else f'r[:{nret}]'}")
    else:
        w.append("            return")
    w += _comment(f"status 1: {guard[0] if guard else 'a path the kernel leaves to the plain code'}; nothing was "
                  "changed, and the plain code runs", "        ")
    w.append("    ...  # the plain body, unchanged")
    w.append("")

    # state_in / state_out
    s = []
    if it.ssv:
        s += ["", "# The SAVE'd scalars pyrec keeps at module level, in one array for the kernel (as engeb's).", "",
              f"SSV_NAMES = ({', '.join(repr(x) for x in it.ssv)},)" if len(it.ssv) < 9 else
              "SSV_NAMES = (" + _wrap_items_simple([repr(x) for x in it.ssv], 13) + ")",
              "_ssv = np.zeros(len(SSV_NAMES), dtype=np.float64)  # Reused at each call.", "", "",
              "def state_in() -> np.ndarray:",
              '    """The SAVE\'d scalars, in the array the kernel takes.',
              "",
              "    Returns",
              "    -------",
              "    np.ndarray, shape: `(len(SSV_NAMES),)`, dtype: ``float64``",
              "        The module-level values of SSV_NAMES, in order (the module's own array, reused at each call).",
              "",
              '    """',
              "    g = globals()",
              "    for i, k in enumerate(SSV_NAMES):",
              "        _ssv[i] = g[k]",
              "    return _ssv", "", "",
              "def state_out(ssv: np.ndarray) -> None:",
              '    """The SAVE\'d scalars back from the kernel\'s array.',
              "",
              "    Parameters",
              "    ----------",
              "    ssv : np.ndarray, shape: `(len(SSV_NAMES),)`, dtype: ``float64``",
              "        The values of SSV_NAMES, in order, as the kernel left them.",
              "",
              '    """',
              "    globals().update(zip(SSV_NAMES, ssv.tolist()))", ""]

    # The kernel.
    k = ["", "", "@accel.njit"]
    hints = it.param_hints()
    rtype = "int" if not rets and not wb_local else "tuple"
    k.append(_wrap_call(f"def _{nm}_nb", [f"{x}: {hints[x][0]}" for x in it.kernel_params()], "").rstrip()
             + f" -> {rtype}:")
    k += kernel_doc(it, nm, hints, rets, wb_local)
    if r["numba"]["compilable"] == "with_status":
        k += _comment(f"TODO(numba): status 1 first, for {'; '.join(r['numba']['reasons'])}", "    ")
    for i, x in enumerate(it.ssv):
        k.append(f"    {x} = ssv[{i}]")
    body, straightforward, reasons = _body(it, fn, kernels, rets, wb_local)
    if not straightforward:
        k += _comment("TODO: not straightforward (" + "; ".join(sorted(set(reasons))) + "): the lines marked "
                      "TODO(numba) below need a status return or a callee's kernel.", "    ")
    body = [x for i, x in enumerate(body) if x.strip() or (i and body[i - 1].strip())]  # no runs of blank lines
    k += body
    return "\n".join(head + w + s + k) + "\n"


def kernel_doc(it, nm: str, hints: dict, rets, wb_local: list) -> list:
    """The kernel's NumPy-style docstring: its parameters (type, shape, dtype, where each comes from) and returns."""
    d = [f'    """{nm}\'s kernel (generated stub): the plain code\'s operations, compiled.', ""]
    d += _comment("The arrays are changed in place; " + ("the kernel returns its status alone." if not rets and not
                  wb_local else "the scalars the routine sets come back in a tuple with a status (the README's "
                  "convention for pyrec's kernels)."), "    ", mark="")
    d += ["", "    Parameters", "    ----------"]
    for x in it.kernel_params():
        typ, desc = hints[x]
        d.append(f"    {x} : {desc}")
    d += ["", "    Returns", "    -------"]
    for x in (rets or []):
        d.append(f"    {x} : {it.ret_type(x)}")
        d.append("        As the plain function returns it.")
    for x in wb_local:
        d.append(f"    {x} : {it.ret_type(x)}")
        d.append("        A module scalar the routine sets, written back by the wrapper.")
    d.append("    status : int")
    d += _comment("0 when done; 1 where the plain code must run instead, decided before anything is changed.",
                  "        ", mark="")
    d += ["", '    """']
    return d


def _comment(text: str, indent: str, mark: str = "# ", width: int = 116) -> list:
    """text as comment lines (or docstring lines, with mark "") wrapped at width."""
    out, line = [], ""
    for word in text.split():
        if line and len(indent) + len(mark) + len(line) + 1 + len(word) > width:
            out.append(indent + mark + line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    return out + [indent + mark + line]


def _wrap_items_simple(items: list, indent: int = 11, width: int = 116) -> str:
    out, line = [], ""
    for x in items:
        piece = x if not line else ", " + x
        if line and indent + len(line) + len(piece) > width:
            out.append(line + ",")
            line = " " * indent + x
        else:
            line += piece
    return "\n".join(out + [line])


def _body(it: Interface, fn, kernels: dict, rets, wb_local: list) -> tuple:
    """The plain body's lines, transformed for the kernel (see the module's notes): (lines, straightforward,
    reasons)."""
    py = it.py
    lines = py.lines
    stmts = fn.body
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(getattr(stmts[0], "value", None), ast.Constant):
        stmts = stmts[1:]  # the docstring
    skip, dedent = set(), set()
    for st in stmts:
        if isinstance(st, ast.Global):
            skip.update(range(st.lineno, st.end_lineno + 1))
        if isinstance(st, ast.If) and "USE_NUMBA" in ast.get_source_segment(py.text, st.test):
            skip.update(range(st.lineno, st.end_lineno + 1))
            if st.orelse:  # `if USE_NUMBA ...: kernel; else: plain` (coefft): the plain branch stays, dedented
                keep = range(st.orelse[0].lineno, st.orelse[-1].end_lineno + 1)
                skip.difference_update(keep)
                dedent.update(keep)
            # comments right after the block that belong to it ("# status 1: ...") are dropped with it
            j = st.end_lineno + 1
            while j <= len(lines) and lines[j - 1].strip().startswith("#") and "status" in lines[j - 1]:
                skip.add(j)
                j += 1
    aliases, local_alias = _mod_ref_re(py, fn)
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in py.mods:
            skip.update(range(node.lineno, node.end_lineno + 1))
    todo = _todo_lines(fn, py, kernels)
    # returns: (line, end line, end column, indent) of each, to give them the write-back and the status
    retinfo, retstart = {}, {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Return):
            retinfo[node.end_lineno] = node
            retstart[node.lineno] = node
    first = stmts[0].lineno if stmts else fn.body[-1].end_lineno + 1
    # the comment block just above the first statement belongs to the body
    while first > 1 and lines[first - 2].strip().startswith("#"):
        first -= 1
    last = fn.end_lineno
    ref = re.compile(r"\b(" + "|".join(sorted(map(re.escape, aliases), key=len, reverse=True)) + r")\.(\w+)\b") \
        if aliases else None
    tail = (", ".join(wb_local) + ", " if wb_local else "") + "0"
    out = []
    # a module reference becomes the kernel's argument (or local, for a scalar written back) of the same name; others
    # (libmvec.exp, another file's function) stay
    plain = set(it.kernel_params()) | set(wb_local)
    sub = ((lambda s: ref.sub(lambda m: m.group(2) if m.group(2) in plain else m.group(0), s)) if ref is not None
           else (lambda s: s))
    ln = first - 1
    while ln < last:
        ln += 1
        if ln in skip:
            continue
        text = lines[ln - 1]
        if ln in dedent and text.startswith("    "):
            text = text[4:]
        if not text.lstrip().startswith("#"):
            text = sub(text)
        node = retstart.get(ln)
        if node is not None and lines[ln - 1][:node.col_offset].strip() == "":
            # the whole return statement, rebuilt: the SAVE'd scalars put back, the write-back and the status added
            ind = " " * (node.col_offset - (4 if ln in dedent else 0))
            for i, x in enumerate(it.ssv):
                out.append(f"{ind}ssv[{i}] = {x}")
            v = node.value
            elts = [] if v is None else (v.elts if isinstance(v, ast.Tuple) else [v])
            items = [" ".join(sub(ast.get_source_segment(py.text, e)).split()) for e in elts]
            items += wb_local + ["0"]
            end = lines[node.end_lineno - 1][node.end_col_offset:]
            comment = end[end.index("#"):] if "#" in end else ""
            for k in range(ln, node.end_lineno + 1):
                if k in todo:
                    out += _comment(f"TODO(numba): {todo[k]}", ind)
            one = f"{ind}return {', '.join(items)}" + (f"  {comment}" if comment else "")
            if len(one) <= 116:
                out.append(one)
            else:
                out += ([ind + comment] if comment else []) + _wrap_call("return ", items, ind).splitlines()
            ln = node.end_lineno
            continue
        if node is not None and it.ssv:
            out += _comment("TODO(numba): put the SAVE'd scalars back into ssv before this return",
                            " " * (len(text) - len(text.lstrip())))
        if ln in retinfo and lines[retinfo[ln].lineno - 1][:retinfo[ln].col_offset].strip() != "":
            node = retinfo[ln]
            if node.value is None:
                text = text[:node.end_col_offset].replace("return", f"return {tail}", 1) + text[node.end_col_offset:]
            else:
                cut = node.end_col_offset
                text = text[:cut] + f", {tail}" + text[cut:]
        if ln in todo:
            ind = len(text) - len(text.lstrip())
            out += _comment(f"TODO(numba): {todo[ln]}", " " * ind)
        out.append(text)
    # a function that falls off its end
    if not isinstance(fn.body[-1], ast.Return):
        for i, x in enumerate(it.ssv):
            out.append(f"    ssv[{i}] = {x}")
        out.append(f"    return {tail}")
    return out, not todo, list(todo.values())


# --- Choosing a group's routines --------------------------------------------------------------------------------------

def group_routines(ctx: Ctx, group: str, min_calls: int) -> list:
    """(routine, why) for the group's routines that Numba can compile, have no kernel, and are hot."""
    out = []
    with open(precheck.QUEUE, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["group"].split("-")[0] == str(group) or r["group"] == group]
    for row in rows:
        if row["routines"] == "(module data)":
            continue
        for name in row["routines"].split():
            stem, u, r = ctx.report(name)
            calls = r["calls_in_run"] or 0
            hot = row["hot"] == "yes"
            if r["numba"]["compilable"] == "no" or r["numba"]["kernels"]:
                continue
            if hot or calls >= min_calls:
                out.append((name.upper(), "queue: hot" if hot else f"{calls} calls in the run"))
    return out


# --- Validation against the hand-written kernels ---------------------------------------------------------------------

HAND = {
    # routine: the functions of its pyrec file that gather the kernel's arguments and write back its state
    "TPGRAD": ["tpgrad"],
    "ENGEB": ["engeb", "kernel_args", "state_in"],
    "COEFFT": ["coefft", "_kernel"],
}


def _hand_refs(py: PySource, funcs: list) -> tuple:
    """(MODULE.NAME read in the gathering functions, MODULE.NAME assigned there) of the hand-written wrapper."""
    reads, writes = set(), set()
    for f in funcs:
        fn = py.func(f)
        if fn is None:
            continue
        aliases, local_alias = _mod_ref_re(py, fn)
        body = fn
        if f == py.func(f).name and f in ("tpgrad", "engeb", "coefft"):
            # only the Numba branch of the plain function
            body = next((s for s in fn.body if isinstance(s, ast.If)
                         and "USE_NUMBA" in ast.get_source_segment(py.text, s.test)), None)
            if body is None:
                continue
        for node in ast.walk(body):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                mod = py.mods.get(local_alias.get(node.value.id, node.value.id), "")
                if not mod.endswith("_mod"):
                    continue
                q = f"{mod.upper()}.{node.attr.upper()}"
                (writes if isinstance(node.ctx, ast.Store) else reads).add(q)
    return reads, writes


def validate(ctx: Ctx) -> str:
    out = ["| Kernel | Item | Hand-written | Generated | Matches | Hand only | Generated only |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    notes = []
    for name, funcs in HAND.items():
        it = Interface(ctx, name)
        py = it.py
        nm = name.lower()
        kfn = py.func(f"_{nm}_nb")
        hand_params = [a.arg for a in kfn.args.args] if kfn else []
        gen_params = it.kernel_params()

        def row(item, hand, gen):
            h, g = set(hand), set(gen)
            out.append(f"| `_{nm}_nb` | {item} | {len(h)} | {len(g)} | {len(h & g)} | "
                       f"{', '.join(sorted(h - g)) or '-'} | {', '.join(sorted(g - h)) or '-'} |")

        args = set(it.pyname.values())
        row("routine arguments", [p for p in hand_params if p in args], [p for p in gen_params if p in args])
        reads, writes = _hand_refs(py, funcs)
        gen_mod = set(it.mod_arrays) | set(it.mod_scalars) | set(it.constants)
        row("module variables passed in", reads - writes, gen_mod)
        row("module scalars written back", {q for q in writes}, set(it.write_back))
        hand_state = []
        if "SSV_NAMES" in py.text:
            m = re.search(r"SSV_NAMES = \(([^)]*)\)", py.text, re.S)
            hand_state += re.findall(r'"(\w+)"', m.group(1))
        for f in funcs:  # pyrec's module-level arrays and numbers the gathering functions pass (not _buf, _ssv)
            fn = py.func(f)
            hand_state += [e.id for e in ast.walk(fn) if isinstance(e, ast.Name) and e.id in py.toplevel
                           and e.id.islower() and not e.id.startswith("_") and e.id != "test_stop"] if fn else []
        row("SAVE'd state (ssv and module-level arrays)", hand_state, it.ssv + it.state_arrays)
        notes.append((nm, it))
    return "\n".join(out)


# --- Main -------------------------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("names", nargs="*", help="routines (Fortran names, any case)")
    p.add_argument("--group", help="a queue group's hot, compilable routines without a kernel "
                   "(from build/solar/queue.csv, a working file of the runs)")
    p.add_argument("--min-calls", type=int, default=10000, help="hot: at least this many calls in the run")
    p.add_argument("--out-dir", help="write <routine>_kernel.py files here instead of printing")
    p.add_argument("--validate", action="store_true", help="compare with the hand-written kernels")
    a = p.parse_args()
    ctx = Ctx()
    if a.validate:
        print(validate(ctx))
        return
    todo = [(n.upper(), "asked") for n in a.names]
    if a.group:
        todo += group_routines(ctx, a.group, a.min_calls)
    if not todo:
        if a.group:
            print(f"group {a.group}: no routine Numba can compile, without a kernel, and hot (--min-calls "
                  f"{a.min_calls})")
            return
        p.error("give routines, --group, or --validate")
    for n, why in todo:
        text = stub(ctx, n)
        if a.out_dir:
            d = Path(a.out_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{n.lower()}_kernel.py").write_text(text)
            print(f"{n.lower():12s} {why}: {d / (n.lower() + '_kernel.py')}")
        else:
            print(text)


if __name__ == "__main__":
    main()
