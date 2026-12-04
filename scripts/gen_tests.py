"""Generate a group's recording commands and its test file's skeleton from precheck.py's static report.

For a queue group (build/solar/queue.csv, a working file of the runs, not part of the repository) or a list of
Fortran file stems, from precheck.py's report (schema "precheck-report/1": each routine's calls in the run,
arguments, module variables with their shapes, state kept between calls, I/O, Numba verdict, and kernels), this
prints:

  1. The recording commands for scripts/record_calls.py (tests/results.md, "How a file is tested"), one target a
     routine, callees first:
       +*        where the routine's callees use modules it does not (modules_via_callees not empty);
       ~VAR,...  the large tables among the module variables it reads, by shape: at least --table-size elements and
                 written by neither the routine nor its callees (per-shell arrays the routine sets are kept);
       @N,S      sampling from calls_in_run: about calls_in_run / --run-models calls a model; N of them a model (at most
                 --cap, or --cap-tables for a target with tables), every S-th;
       X:PARENT  a child target for a routine whose own state is read before it is set in the text's order (the
                 definite kind, in_text_order) and whose calls a model are more than N, so that a window of its calls
                 is replayed in order from a known start inside a recorded caller (the nearest ancestor in the group);
     the group's data modules as snapshot targets (those with variables that are not PARAMETERs), --models, and the
     compare command with --units for routines that write to a unit passed as an argument.
  2. With --out FILE, a test file's skeleton on the pattern of tests/test_structure.py (group 3), built on
     record_calls.replay_sequence() and InitialState: per routine, its calls replayed as one sequence through the
     f2py-isolated Fortran (in a fresh process, from its DATA values) and through pyrec (from its state at import),
     on the Numba path where the routine or its callees have a kernel (no plain side by default;
     PYREC_PLAIN=1 adds it), in the sandbox where precheck.py's io.sandbox says so, the large tables filled from each
     model's first dump (~VAR), the quick tier (PYREC_QUICK=1: a prefix for sequences, a spread for the others).

The skeleton is a start, not a finished test: what pyrec's function returns (RETURNS, read from its source), the
routines a dump cannot replay (EXTERNAL arguments, files f2py cannot build), and the controls are marked TODO.

Usage (from pyrec/; fast: the report takes about 2 s):
    python scripts/gen_tests.py --group 4                                   # the commands
    python scripts/gen_tests.py --group 4 --out ../build/solar/gen/test_evolution.py
    python scripts/gen_tests.py rates kemcom --set g4x                      # files, a recording set's name
    python scripts/gen_tests.py --group 3 --json ../build/solar/precheck-g3.json   # from a saved report
"""

import argparse
import ast
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import precheck  # noqa: E402

PROJ = precheck.ROOT
PYREC = precheck.PYREC
QUEUE = precheck.QUEUE
MODELS = "0,23,30,60,100,150,200,240,270,289"   # the ten models of the EOS recording, used by groups 1-3
RUN_MODELS = 290                                # models 0 (the setup) to 289 in the solar run


REPORTER = {}  # the precheck.Reporter, made once (its index maps a routine to its file)


def reporter():
    if "rep" not in REPORTER:
        REPORTER["rep"] = precheck.Reporter()
    return REPORTER["rep"]


# --- The report -----------------------------------------------------------------------------------------------------

def queue_rows() -> list:
    with open(QUEUE, newline="") as fh:
        return list(csv.DictReader(fh))


def group_of(n: str) -> tuple:
    """(the queue group's full name, its file stems) for group number or name n."""
    rows = [r for r in queue_rows() if r["group"].split("-")[0] == str(n) or r["group"] == str(n)]
    if not rows:
        sys.exit(f"no group {n} in {QUEUE}")
    return rows[0]["group"], [Path(r["file"]).stem for r in rows]


def load_report(stems: list, json_path: str = "") -> dict:
    """{stem: file report} from a saved --json file (if given and it holds every stem) or from precheck.py itself."""
    if json_path:
        files = json.loads(Path(json_path).read_text())["files"]
        if all(s in files for s in stems):
            return {s: files[s] for s in stems}
    rep = reporter()
    groups = precheck.queue_groups()
    return {s: precheck.file_report(rep, s, groups.get(s, "")) for s in stems}


# --- pyrec's side: what a function returns ----------------------------------------------------------------------------

def pyrec_returns(stem: str, name: str):
    """The names pyrec's function returns, in order (lower case), from its source: the first `return` of the
    function's own body whose value is a name or a tuple of names (a kernel path's `return r[:11]` is skipped);
    None if the function returns nothing; "?" if no such return is found."""
    path = PYREC / f"{stem}.py"
    if not path.exists():
        return "?"
    tree = ast.parse(path.read_text())
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name.lower()), None)
    if fn is None:
        return "?"
    found, any_value, single = None, False, True

    def visit(node):
        nonlocal found, any_value, single
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(ch, ast.Return) and ch.value is not None:
                any_value = True
                v = ch.value
                elts = v.elts if isinstance(v, ast.Tuple) else [v]
                single = single and not isinstance(v, ast.Tuple)
                if found is None and all(isinstance(e, ast.Name) for e in elts):
                    found = [e.id for e in elts]
            visit(ch)

    visit(fn)
    if not any_value:
        return None
    if found is None and single:
        return 1  # one value, never a plain name (choose's `return 2`): see returns_entry
    return found if found is not None else "?"


def returns_entry(stem: str, name: str, r: dict):
    """RETURNS' entry for a routine (as tests/test_structure.py has it), and a note when it needs a look."""
    got = pyrec_returns(stem, name)
    if got is None:
        return None, ""
    if got == "?":
        return None, "TODO: pyrec's returns not read from its source"
    if got == 1:
        written = [a["name"].lower() for a in r["args"] if a["written"] and not a["array"]]
        if r["kind"] == "FUNCTION":
            return ["result"], ""
        if len(written) == 1:
            return written, ""
        return None, "TODO: pyrec returns one value; which argument?"
    args = {a["name"].lower() for a in r["args"]}
    out = list(got)
    if r["kind"] == "FUNCTION":
        out[0] = "result"
    odd = [x for x in out[1 if r["kind"] == "FUNCTION" else 0:] if x not in args]
    return out, (f"TODO: not argument names: {', '.join(odd)}" if odd else "")


# --- The recording ------------------------------------------------------------------------------------------------

def size_of(v: dict) -> int:
    if not v.get("shape"):
        return 1 if v.get("shape") == [] else 0
    return math.prod(v["shape"])


def tables_of(r: dict, threshold: int) -> list:
    """The module variables the routine (or a callee) reads that are large tables: at least threshold elements, and
    not dimensioned by the number of shells (JSON: a model's arrays, which change between the calls of a model, as
    scrtch_mod's SEG and oldmod_mod's HCOMPP do); "MODULE.NAME". The EOS's tables count although its readers write
    them (at the first call)."""
    read = {**r["modules"]["read"], **r["modules_via_callees"]["read"]}
    return sorted(k for k, v in read.items() if size_of(v) >= threshold and "JSON" not in v["dims"].upper())


def plus_star(r: dict) -> bool:
    via = set(r["modules_via_callees"]["read"]) | set(r["modules_via_callees"]["written"])
    own = {k.split(".")[0] for k in list(r["modules"]["read"]) + list(r["modules"]["written"])}
    return any(k.split(".")[0] not in own for k in via)


def unit_args(r: dict, name: str = "", _seen=None) -> list:
    """Integer arguments used as unit numbers: in the routine's own READs and WRITEs, or passed where a callee takes a
    unit number (wrtlst's IWRITE, which it gives putmodel2), followed through the callees (precheck's index)."""
    names = {a["name"] for a in r["args"] if a["type"].startswith("INTEGER")}
    used = {x["unit"] for x in r["io"]["reads"] + r["io"]["writes"]}
    out = names & used
    rep = reporter()
    if name and rep is not None and name in rep.index.effects:
        seen = (_seen or set()) | {name}
        for callee, _, actual in rep.index.effects[name].calls:
            if callee in seen or callee not in rep.index.routines:
                continue
            dummies = rep.index.routines[callee][1].args
            cunits = set(unit_args(rep.report(callee), callee, seen)) if callee in rep.index.routines else set()
            for k, act in enumerate(actual):
                if k < len(dummies) and dummies[k].lower() in cunits and act.strip() in names:
                    out.add(act.strip())
    return sorted(n.lower() for n in out)


class Plan:
    """The group's routines and their recording, from the report."""

    def __init__(self, label: str, files: dict, a):
        self.label, self.files, self.a = label, files, a
        self.routines = {}   # NAME -> (stem, report)
        self.modules = []
        for stem, fr in files.items():
            if fr.get("module_variables") is not None and not fr.get("routines"):
                if any(not v["parameter"] for v in fr["module_variables"].values()):
                    self.modules.append(stem)
                continue
            for name, r in (fr.get("routines") or {}).items():
                if r["kind"] == "PROGRAM" or not r["calls_in_run"]:
                    continue
                self.routines[name] = (stem, r)
        self.order = self._order()
        self.tables = {n: tables_of(r, a.table_size) for n, (_, r) in self.routines.items()}
        self.children = self._children()
        self.candidates = self._children(definite_only=False)

    def _order(self) -> list:
        """Callees first (a depth-first order over the callees within the group), then by the queue's order."""
        out, seen = [], set()

        def visit(n):
            if n in seen:
                return
            seen.add(n)
            for c in self.routines[n][1]["callees"]:
                if c["name"] in self.routines:
                    visit(c["name"])
            out.append(n)

        for n in self.routines:
            visit(n)
        return out

    def _children(self, definite_only: bool = True) -> dict:
        """NAME -> (PARENT, window) for the routines replayed inside a recorded caller (see the module's notes); with
        definite_only False, also those whose own state is read before it is set only on some paths (candidates,
        listed in the notes: ratext's tableau, recorded as ratext:envint in group 2, or engeb's rates, sampled in
        group 3)."""
        out = {}
        for n, (_, r) in self.routines.items():
            definite = [x for x in r["state"]["carried"] if not x.get("partial")
                        and (x["in_text_order"] or not definite_only)]
            n_, _s = self.sampling(n)
            if not definite or self.per_model(n) <= n_:
                continue
            parents = [p for p, (_, pr) in self.routines.items() if p != n and n in pr["followed"]
                       and not any(a["procedure"] for a in pr["args"])     # not bsstep: its extension needs callbacks
                       and (pr["calls_in_run"] or 0) < (r["calls_in_run"] or 0)]  # a window of more than one call
            if not parents:
                continue
            # the nearest ancestor: the one called most often (fewer calls of n inside each of its calls)
            p = max(parents, key=lambda x: self.routines[x][1]["calls_in_run"] or 0)
            calls, pcalls = r["calls_in_run"], self.routines[p][1]["calls_in_run"] or 1
            out[n] = (p, min(self.a.window, max(1, math.ceil(calls / pcalls))))
        return out

    def per_model(self, n: str) -> float:
        return (self.routines[n][1]["calls_in_run"] or 0) / self.a.run_models

    def sampling(self, n: str) -> tuple:
        """(N, S): N calls a model, every S-th (S = 1: consecutive)."""
        cpm = self.per_model(n)
        cap = self.a.cap_tables if self.tables[n] and plus_star(self.routines[n][1]) else self.a.cap
        if cpm <= 2:  # about once a model, or less: every call of the recorded models
            calls = self.routines[n][1]["calls_in_run"] or 0
            return (2 if calls <= 10 else 3), 1
        n_ = max(1, min(cap, math.ceil(cpm)))
        return n_, max(1, round(cpm / n_))

    def target(self, n: str) -> str:
        stem, r = self.routines[n]
        t = n.lower()
        if n in self.children:
            p, w = self.children[n]
            t += f":{p.lower()}"
        star = plus_star(r)
        if star:
            t += "+*"
        if n in self.children:
            t += f"@{self.children[n][1]}"
        else:
            n_, s = self.sampling(n)
            t += f"@{n_}" + (f",{s}" if s > 1 else "")
        if self.tables[n] and star:
            t += "$L"
        return t

    def lean(self) -> list:
        return sorted({k for n in self.order if plus_star(self.routines[n][1]) for k in self.tables[n]},
                      key=lambda k: (k.split(".")[0], k))

    def callbacks(self) -> list:
        return [(n, a["name"].lower()) for n, (_, r) in self.routines.items() for a in r["args"] if a["procedure"]]

    def commands(self) -> str:
        a = self.a
        lean = self.lean()
        lines = [f"# {self.label}: generated by scripts/gen_tests.py from precheck.py's report; "
                 f"from build/test-cwd-{a.set}/"]
        if lean:
            lines.append("L='~" + ",".join(k.split(".")[1].lower() for k in lean) + "'")
        targets = [self.target(n) for n in self.order]
        quoted = [f'"{t}"' if "$L" in t else f"'{t}'" for t in targets]
        rec = "python ../../pyrec/scripts/record_calls.py"
        cmd = [f"{rec} --set {a.set} build"] + quoted + self.modules + [f"--models {a.models}"]
        for n, arg in self.callbacks():
            cmd.append(f"--callbacks {arg}=TODO  # {n.lower()}'s EXTERNAL {arg.upper()}: the routine it is given")
        lines.append(wrap(cmd))
        lines.append(f"{rec} --set {a.set} run")
        units = [f"{n.lower()}={','.join(u)}" for n in self.order if (u := unit_args(self.routines[n][1], n))]
        lines.append(f"{rec} --set {a.set} compare" + (f" --units '{';'.join(units)}'" if units else ""))
        notes = []
        for n in self.order:
            stem, r = self.routines[n]
            why = []
            if n in self.children:
                p, w = self.children[n]
                why.append(f"child of {p.lower()} (state read before set in text order: "
                           + ", ".join(x["name"] for x in r["state"]["carried"] if x["in_text_order"]) + ")")
            if self.tables[n] and plus_star(r):
                why.append(f"{len(self.tables[n])} tables in $L")
            elif self.tables[n]:
                why.append("tables of its own modules (not left out: no +*): "
                           + ", ".join(k.split('.')[1].lower() for k in self.tables[n]))
            if n not in self.children and n in self.candidates:
                p, w = self.candidates[n]
                why.append(f"state on some paths: a child {n.lower()}:{p.lower()}@{w} would replay whole windows")
            cpm = self.per_model(n)
            note = (f"{n.lower():12s} {r['calls_in_run']:>9d} calls in the run, {cpm:9.1f} a model"
                    + (f"; {'; '.join(why)}" if why else ""))
            words, line = note.split(" "), "#  "
            for wd in words:
                if len(line) + 1 + len(wd) > 110 and line.strip("# "):
                    notes.append(line)
                    line = "#       "
                line += (" " + wd) if wd else " "
            notes.append(line)
        return "\n".join(lines + ["# Per target:"] + notes)


def wrap(words: list, width: int = 110, indent: str = "    ") -> str:
    out, line = [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            out.append(line + " \\")
            line = indent + w
        else:
            line = f"{line} {w}" if line else w
    return "\n".join(out + [line])


# --- The test file's skeleton ---------------------------------------------------------------------------------------

def _set_literal(names, width=116, indent=""):
    items = [f'"{x}"' for x in names]
    return _wrap_items("{" + ", ".join(items) + "}" if items else "set()", width, indent)


def _list_literal(names, width=116, indent=""):
    return _wrap_items("[" + ", ".join(f'"{x}"' for x in names) + "]", width, indent)


def _wrap_items(text: str, width: int = 116, indent: str = "", lead: int = 16) -> str:
    """text (a literal of comma-separated items) wrapped at width, the first line leaving room for `lead` characters
    before it (an assignment's name), the next lines indented by four spaces."""
    if len(text) + lead <= width:
        return text
    out, line, room = [], "", width - lead
    for part in text.split(", "):
        piece = part if not line else ", " + part
        if line and len(line) + len(piece) + 1 > room:
            out.append(line + ",")
            line, room = "    " + part, width
        else:
            line += piece
    return "\n".join(out + [line])


def skeleton(plan: Plan) -> str:
    a = plan.a
    R = plan.routines
    order = [n.lower() for n in plan.order]
    io = [n.lower() for n in plan.order if R[n][1]["io"]["sandbox"]]
    kernels = [n.lower() for n in plan.order if R[n][1]["numba"]["kernels"]]
    kernels_of = reporter().kernels
    callee_k = [n.lower() for n in plan.order if not R[n][1]["numba"]["kernels"]
                and any(kernels_of.get(c) for c in R[n][1]["followed"])]  # callees' kernels, at any depth
    compilable = [n.lower() for n in plan.order if not R[n][1]["numba"]["kernels"]
                  and R[n][1]["numba"]["compilable"] != "no"]
    seq = [n.lower() for n in plan.order if R[n][1]["state"]["sequence_replay"]]
    partial = [n.lower() for n in plan.order if R[n][1]["state"].get("partial_only")]
    # pyrec files whose module-level state a dump cannot hold: the group's files with state, and the callees' files
    stems_with_state = set()  # restoring a file that keeps nothing is harmless; missing one is not
    for n in plan.order:
        stem, r = R[n]
        if r["state"]["carried"] or r["state"]["saved_not_carried"] or r["kernel_interface"].get("pyrec_globals"):
            stems_with_state.add(stem)
    callee_state = {x["routine"] for n in plan.order for x in R[n][1]["state"]["via_callees"]}
    index = reporter().index
    callee_stems = {index.routines[c][0] for c in callee_state if c in index.routines}
    saved_files = sorted(stems_with_state) + sorted(s for s in callee_stems - stems_with_state
                                                    if (PYREC / f"{s}.py").exists())
    stems = {n.lower(): R[n][0] for n in plan.order if R[n][0] != n.lower()}
    returns, notes = {}, {}
    for n in plan.order:
        ent, note = returns_entry(R[n][0], n, R[n][1])
        if ent:
            returns[n.lower()] = ent
        if note:
            notes[n.lower()] = note
    units = {n.lower(): u for n in plan.order if (u := unit_args(R[n][1], n))}
    lean = plan.lean()
    calls = {n.lower(): R[n][1]["calls_in_run"] for n in plan.order}
    cmds = plan.commands().replace("\\", "\\\\")
    cmd_doc = "\n".join("    " + x for x in cmds.splitlines())
    callbacks = plan.callbacks()
    todo = []
    for n, arg in callbacks:
        todo.append(f"{n}: EXTERNAL {arg.upper()} (record_calls.py build --callbacks; CALLBACKS below)")
    for n, note in notes.items():
        todo.append(f"{n}: {note}")
    for n in partial:
        todo.append(f"{n}: only arrays set element by element are carried (partial); a spread may do")
    todo_doc = "\n".join(f"  - {x}" for x in todo) or "  - none found by the generator"

    ret_lines = []
    for k, v in returns.items():
        ret_lines.append(_wrap_items(f'    "{k}": [' + ", ".join(f'"{x}"' for x in v) + "],", 116, "    "))
    W = "    "
    pyrec_dir = str(PYREC.parent)
    out = f'''"""Tests of {plan.label} on arrays recorded from YREC's solar sample case (a skeleton).

Generated by scripts/gen_tests.py from precheck.py's report, on the pattern of tests/test_structure.py, with
record_calls.replay_sequence(): each routine's recorded calls (scripts/record_calls.py --set {a.set};
build/record/{a.set}, a cache out of git) are replayed as one sequence, in the recorded order, through the Fortran file
isolated by f2py (in a fresh process, from its DATA values) and through pyrec (from its state at import), with the
module variables set from each dump: on its Numba path where the routine or its callees have a kernel (NUMBA_SIDE;
Numba first; PYREC_PLAIN=1 adds the plain path, to locate a mismatch), else plain. Every
output is compared with the run's, NaN-safe (record_calls.diff), and pyrec with the f2py replay, output by output;
routines whose report says io.sandbox (they or a callee read input or write text) are replayed in record_calls.py's
sandbox, their texts compared Fortran against pyrec. Where hidden state makes the f2py side differ from the
recording, pyrec must agree with the f2py side, which ran the same sequence.

Before the first run (generator's TODOs):
{todo_doc}

    python -m pytest tests/test_<group>.py          # from build/test-cwd-{a.set}/; skips without recordings
    PYREC_QUICK=1 python -m pytest tests/test_<group>.py -x -k <routine>   # while iterating on one routine

The recording (generated; check against the group's result file):
{cmd_doc}

Functions
---------
have_dumps : Whether the group's recordings are present.
dumps_of : A routine's recorded dumps, in the recorded order.
subset : The calls replayed (all, or the quick tier's subset).
load : One dump as a dictionary.
expected : What the Fortran left in one recorded call.
filler : The prepare() hook that fills the large tables a dump leaves out.
workdir : Change to the group's working folder.
sequence : One side's replay of a routine's calls, as one sequence.
compare : Each output's largest difference from the expected values.
replay : Every side's replay of a routine, with the worst differences.
check : The assertions of one routine's test.
main : Print the differences, routine by routine (run as a script).

Tests
-----
test_against_fortran : Each routine of ORDER against the recording and the f2py-isolated Fortran.

"""

import glob
import os
import sys
import time
from collections.abc import Callable

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# pyrec/: this file's parent in pyrec/tests/, else (a generated file not yet moved there) PYREC_DIR or the generator's
PYREC = os.path.dirname(HERE)
if os.path.basename(HERE) != "tests":
    PYREC = os.environ.get("PYREC_DIR", "{pyrec_dir}")
PROJ = os.path.dirname(PYREC)
BUILD = os.environ.get("BUILD", os.path.join(PROJ, "build"))
GROUP = os.path.join(BUILD, "record", "{a.set}")
DUMPS = os.path.join(GROUP, "dumps")
WORK = os.path.join(BUILD, "test-cwd-{a.set}")       # the working folder (Fortran's fort.N files land here)
sys.path.insert(0, PYREC)
sys.path.insert(0, os.path.join(PYREC, "scripts"))
sys.path.insert(0, os.path.join(PYREC, "tests"))

import record_calls as rc  # noqa: E402
from conftest import PLAIN, quick_subset  # noqa: E402
from pyrec_oop import accel  # noqa: E402

rc.REC = GROUP                                        # replay()'s sandbox: build/record/{a.set}/replay

# Step 1: The group's constants, generated from precheck.py's report.
# The routines in the order tested (callees first); those replayed in the sandbox (precheck: io.sandbox); those with
# their own kernel; those whose Numba path runs (their own kernel, or their callees').
ORDER = {_list_literal(order, indent=W)}
IO = {_set_literal(io, indent=W)}
KERNELS = {_set_literal(kernels, indent=W)}
NUMBA_SIDE = KERNELS | {_set_literal(callee_k, indent=W)}
# Numba could compile these (precheck), and they have no kernel yet: candidates for scripts/gen_kernel.py.
COMPILABLE = {_set_literal(compilable, indent=W)}
# The Fortran file of a routine whose file has another name.
STEM = {stems!r}
# What pyrec's function returns, in order ('result': a FUNCTION's value), read from its source by the generator.
RETURNS = {{
{chr(10).join(ret_lines)}
}}
# The integer arguments that are unit numbers (record_calls.replay's units=), opened to files by the sandbox.
UNITS = {units!r}
CALLBACKS = {{}}                                        # TODO: {{routine: {{argument: (f2py's, pyrec's)}}}}
LEAN = {_wrap_items("(" + ", ".join(f'"{k.lower()}"' for k in lean) + ("," if len(lean) == 1 else "") + ")", 116, W)}
# The routines whose calls depend on earlier calls (precheck: state.sequence_replay): a prefix in the quick tier.
SEQUENCE = {_set_literal(seq, indent=W)}
# pyrec's files whose SAVE'd locals (module-level names) a dump cannot hold, restored before each pyrec sequence.
SAVED = {_list_literal(saved_files, indent=W)}
# Calls in the whole solar run (gcov; tests/results.md, Nov 14, 2026, The path), for the benchmarks' projection.
RUN_CALLS = {_wrap_items(repr(calls), 116, W)}


def have_dumps() -> bool:
    """Whether the group's recordings are present.

    Returns
    -------
    bool
        True if build/record/<set>/dumps holds any dump.

    """
    return bool(glob.glob(os.path.join(DUMPS, "*_m*.npz")))


def dumps_of(name: str) -> list:
    """A routine's recorded dumps, in the recorded order.

    Parameters
    ----------
    name : str
        The routine, lower case.

    Returns
    -------
    list of str
        The dump paths (`<name>_m<model>_<call>.npz`), sorted.

    """
    return sorted(glob.glob(os.path.join(DUMPS, f"{{name}}_m*.npz")))


def subset(name: str, files: list) -> list:
    """The calls replayed: all, or in the quick tier (PYREC_QUICK=1) about 50 (conftest.quick_subset).

    Parameters
    ----------
    name : str
        The routine; a prefix of its calls if it is in SEQUENCE, else a spread.
    files : list of str
        Its dumps, in the recorded order.

    Returns
    -------
    list of str
        The dumps replayed, in the recorded order.

    """
    return quick_subset(files, prefix=name in SEQUENCE)


def load(path: str) -> dict:
    """One dump as a dictionary ({{'in__<name>' or 'out__<name>': np.ndarray}})."""
    with np.load(path) as d:
        return dict(d)


def expected(d: dict) -> dict:
    """What the Fortran left in one recorded call.

    Parameters
    ----------
    d : dict
        The dump (load()).

    Returns
    -------
    dict
        {{name: value}}: every recorded variable's output, or its input where it did not change.

    """
    exp = {{k[4:]: v for k, v in d.items() if k.startswith("in__")}}
    exp.update({{k[5:]: v for k, v in d.items() if k.startswith("out__")}})
    exp.pop("alt", None)
    return {{k: rc.norm(v, (rc.recorded_run(),)) for k, v in exp.items()}}


def filler() -> Callable:
    """The prepare() hook for replay_sequence that fills the large tables a dump leaves out.

    Returns
    -------
    callable
        fill(d) -> d: the dump with the LEAN tables it leaves out (of the modules it holds) set from the last dump
        of the sequence that held them (the first recorded call of the same model).

    """
    cache = {{}}

    def fill(d: dict) -> dict:
        cache.update({{k: d[f"in__{{k}}"] for k in LEAN if f"in__{{k}}" in d}})
        mods = {{k[4:].split(".")[0] for k in d if k.startswith("in__") and "." in k}}
        for k, v in cache.items():
            if f"in__{{k}}" not in d and k.split(".")[0] in mods:
                d[f"in__{{k}}"] = v
        return d
    return fill


def workdir() -> None:
    """Change to the group's working folder (where a Fortran routine's fort.N files land), made if needed."""
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)


# --- The two sides ---------------------------------------------------------------------------------------------------

INITIAL = rc.InitialState(SAVED)                      # pyrec's SAVE'd state at import, before any call


def sequence(side: str, name: str, files: list) -> list:
    """One side's replay of a routine's recorded calls, as one sequence in the recorded order.

    Parameters
    ----------
    side : str
        'f2py' (the Fortran, in a fresh process), 'plain', or 'numba' (pyrec, from its state at import).
    name : str
        The routine.
    files : list of str
        The dumps replayed.

    Returns
    -------
    list of tuple
        (got, texts) per call, as record_calls.replay() returns them.

    """
    workdir()
    kw = dict(io=name in IO, returns=RETURNS.get(name), units=UNITS.get(name, ()), prepare=filler())
    stem = STEM.get(name, name)
    if side == "f2py":
        if name in CALLBACKS:
            kw["callbacks"] = {{k: v[0] for k, v in CALLBACKS[name].items()}}
        return rc.replay_sequence("f2py", stem, name, files, **kw)
    if name in CALLBACKS:
        kw["callbacks"] = {{k: v[1] for k, v in CALLBACKS[name].items()}}
    accel.USE_NUMBA = side == "numba"
    try:
        return rc.replay_sequence("pyrc", stem, name, files, initial=INITIAL, **kw)
    finally:
        accel.USE_NUMBA = accel.HAVE_NUMBA


def _key(v: tuple) -> tuple:
    """Sort key of an (abs, rel) difference: a reported problem (not a number) above any number."""
    return (1, 0) if not isinstance(v[0], (int, float)) else (0, v[0])


def _num(x) -> np.ndarray:
    """x as an array, booleans as integers (for record_calls.diff)."""
    x = np.asarray(x)
    return x.astype(int) if x.dtype == bool else x


def compare(got: dict, exp: dict) -> dict:
    """Each output's largest difference from the expected values.

    Parameters
    ----------
    got : dict
        {{output: value}} of one call (a '(...)' key: a reported problem).
    exp : dict
        {{output: value}} expected.

    Returns
    -------
    dict
        {{output: (abs, rel)}} for every output in both; a reported problem as (inf, text).

    """
    res = {{}}
    for k, g in got.items():
        if k.startswith("("):
            res[k] = (float("inf"), g)
        elif k in exp and k != "alt":
            e = exp[k]
            if isinstance(g, str) or np.asarray(e).dtype.kind in "SUO":
                res[k] = (0.0, 0.0) if rc.norm(g) == rc.norm(e) else (float("inf"), "strings differ")
            else:
                res[k] = rc.diff(_num(g), _num(e))
    return res


def replay(name: str, limit: int = None, sides: tuple = None) -> tuple:
    """Every side's replay of a routine's recorded calls (a subset in the quick tier), each as one sequence.

    Parameters
    ----------
    name : str
        The routine.
    limit : int, optional
        At most this many calls.
    sides : tuple of str, optional
        The sides; by default f2py and the Numba path (NUMBA_SIDE) or plain, and plain too with PYREC_PLAIN=1.

    Returns
    -------
    worst : dict
        {{side: {{output: worst (abs, rel) against the recording}}}}.
    cross : dict
        {{output: worst (abs, rel) of pyrec against f2py}}.
    n : int
        The number of calls replayed.
    problems : list of str
        Texts that differ, and outputs where Numba and plain differ when both run.

    """
    # Step 1: Replay each side.
    files = subset(name, dumps_of(name))
    if limit:
        files = files[:limit]
    py = "numba" if name in NUMBA_SIDE and accel.HAVE_NUMBA else "plain"
    sides = sides or (("f2py", "plain", "numba") if PLAIN and py == "numba" else ("f2py", py))
    exps = [expected(load(f)) for f in files]
    runs = {{s: sequence(s, name, files) for s in sides}}
    # Step 2: Compare each side with the recording.
    worst = {{s: {{}} for s in sides}}
    for s in sides:
        for (got, _), exp in zip(runs[s], exps):
            for k, v in compare(got, exp).items():
                worst[s][k] = max(worst[s].get(k, (0.0, 0.0)), v, key=_key)
    # Step 3: Compare pyrec with f2py, outputs and texts.
    cross, problems = {{}}, []
    pys = "numba" if "numba" in runs else "plain"
    for i, ((a, ta), (b, tb)) in enumerate(zip(runs["f2py"], runs[pys])):
        for k, v in compare(b, a).items():
            cross[k] = max(cross.get(k, (0.0, 0.0)), v, key=_key)
        for k in set(ta) | set(tb):
            n, first = rc.text_diff(ta.get(k, "(no file)"), tb.get(k, "(no file)"))
            if n:
                problems.append(f"{{os.path.basename(files[i])}} text {{k}}: {{n}} lines differ; {{first}}")
    # Step 4: Compare Numba with plain, when both ran.
    if "plain" in runs and "numba" in runs:
        for i, ((a, _), (b, _)) in enumerate(zip(runs["plain"], runs["numba"])):
            bad = [k for k, v in compare(b, a).items() if v[0] != 0]
            if bad:
                problems.append(f"{{os.path.basename(files[i])}}: Numba and plain differ in {{', '.join(bad[:5])}}")
    return worst, cross, len(files), problems


# --- The tests -------------------------------------------------------------------------------------------------------


def check(name: str) -> None:
    """The assertions of one routine's test.

    pyrec agrees with the recording, or, where the f2py side differs from it (hidden state), with the f2py side
    exactly; pyrec agrees with f2py output by output; the texts agree; Numba agrees with plain to the last bit.

    Parameters
    ----------
    name : str
        The routine.

    """
    worst, cross, n, problems = replay(name)
    assert n > 0
    fbad = {{k for k, v in worst["f2py"].items() if v[0] != 0}}
    for side in ("plain", "numba"):
        if side in worst:
            bad = {{k: v for k, v in worst[side].items()
                   if v[0] != 0 and (k not in fbad or cross.get(k, (1,))[0] != 0)}}
            assert not bad, (side, bad)
    assert not {{k: v for k, v in cross.items() if v[0] != 0}}, ("pyrec against f2py", cross)
    assert not problems, problems[:5]


try:
    import pytest
    skip = pytest.mark.skipif(not have_dumps(), reason="no recordings in build/record/{a.set}/dumps (record_calls.py)")

    @skip
    @pytest.mark.parametrize("name", ORDER)
    def test_against_fortran(name: str) -> None:
        """Each routine of ORDER against the recording and the f2py-isolated Fortran (check())."""
        check(name)

    # TODO: the controls for the kernels (an input changed by one part in 1e12 changes the outputs), as in
    # tests/test_structure.py's test_control, once KERNELS is not empty.
except ImportError:  # run as a script without pytest
    pass


def main() -> None:
    """Print the differences, routine by routine (python <this file> [names] [--max N])."""
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\\n")[0])
    p.add_argument("names", nargs="*", default=ORDER)
    p.add_argument("--max", type=int, default=0, help="at most this many calls of each routine")
    a = p.parse_args()
    if not have_dumps():
        print("no recordings in", DUMPS)
        return
    for n in a.names:
        t0 = time.time()
        worst, cross, calls, problems = replay(n, a.max or None)
        for side, res in list(worst.items()) + [("py-f2py", cross)]:
            bad = {{k: v for k, v in res.items() if v[0] != 0}}
            print(f"{{n:10s}} {{side:7s}} {{calls:6d}} calls {{len(res):6d}} outputs {{len(bad):4d}} differ "
                  f"{{time.time() - t0:6.1f}} s", flush=True)
            for k, v in sorted(bad.items())[:8]:
                print(f"      {{k}}: {{v[0]!s:.60}}, {{v[1]!s:.60}}")
        for x in problems[:6]:
            print("      " + x)


if __name__ == "__main__":
    main()
'''
    return out


# --- Main -------------------------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stems", nargs="*", help="Fortran file stems (else --group)")
    p.add_argument("--group", help="a queue group, by number or name (from build/solar/queue.csv, a working file "
                                    "of the runs)")
    p.add_argument("--set", help="the recording set's name (default g<group>, or gen)")
    p.add_argument("--models", default=MODELS, help=f"record_calls.py's --models (default {MODELS})")
    p.add_argument("--run-models", type=int, default=RUN_MODELS, help="models in the run, for calls a model")
    p.add_argument("--cap", type=int, default=20, help="at most this many calls a model of a target (default 20)")
    p.add_argument("--cap-tables", type=int, default=4, help="the same for a +* target with tables (default 4)")
    p.add_argument("--table-size", type=int, default=10000, help="a table: at least this many elements")
    p.add_argument("--window", type=int, default=2000, help="a child target's window, at most")
    p.add_argument("--json", default="", help="a saved precheck.py --json report to read instead of running it")
    p.add_argument("--out", help="write the test file's skeleton here")
    a = p.parse_args()
    if a.group:
        label, stems = group_of(a.group)
        a.set = a.set or f"g{label.split('-')[0]}"
        label = f"group {label}"
    elif a.stems:
        stems, label = a.stems, "the files " + ", ".join(a.stems)
        a.set = a.set or "gen"
    else:
        p.error("give file stems or --group")
    files = load_report(stems, a.json)
    plan = Plan(label, files, a)
    print(plan.commands())
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(skeleton(plan))
        print(f"# wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
