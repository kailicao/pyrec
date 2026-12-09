"""What pyrec compiles with Numba, and what falls back to plain Python: trees generated from the code.

Reads YREC's call graph (the map site's `callgraph.json`), the routines the 1 Msun run reaches (`path.csv`, with
gprof's self time), pyrec's package (parsed with `ast`, never imported or run), and pyrec's latest profile (a speed
file's "Profile (one run, ... s inside Python): ..." line), and writes:

1. the high-level tree: a model step's stages -> the families they reach -> the top kernels (the kernels called
   from plain Python, each heading a chain of kernels), each node marked compiled or plain, with the run's time;
2. one detailed tree per family: its routines, their kernels, and the kernels those call, across families;
3. with `--plain FAMILY` (repeatable), what falls back to plain Python if that family is plain: A Numba kernel
   cannot call a plain Python function, so every kernel that reaches the family's kernels, directly or through
   others, must run as Python too; the kernels it calls in other families stay compiled but are now entered from
   Python, once per call.

Output: Markdown (`tree.md`, or `plain-<families>.md`) and JSON with the same content, for the map site.

  python scripts/compiled_tree.py --package pyrec --out OUT                   # from the repository
  python scripts/compiled_tree.py --package pyrec --out OUT --plain opacity
  python scripts/compiled_tree.py --out OUT                                  # the routines with no family

The inputs outside the repository (the call graph, the run's path) are looked for in the folder that holds the
repository: the map site's, with YREC's clone and the runs' files (PROJECT below), unless given.

Kernels are found by their decorator (`@accel.njit`, with or without options) or an assignment
(`_x_nb = accel.njit(x, ...)`, `_x_nb = accel.njit(inline='always')(x)`); a kernel's calls are the names in its
body (or its compiled function's body) that resolve, through the module's imports, to other kernels. A call through
`pyrec/support/hook.py`'s accessors (`families.eqstat(...)`, which calls `eos().plain`;
`families.atmosphere().atmosphere_plain`) resolves to what that attribute of the family's default class reaches,
read from the class's code (the families' defaults with `--package`, the translated routines' own bindings without).
Each kernel belongs to a Fortran routine (its name, or the routine whose Python function calls it) and so to a family,
by the routine's file (DESIGN_FILES below, the design page's table, and EXTRA_FILES, placed by hand).

Constants
---------
REPO : The repository (the package, and the default profile's file).
PROJECT : The map site's folder, holding the repository, YREC's clone, and the runs' files (the other inputs'
    default paths; the outputs show the inputs' paths relative to it).
FAMILIES : The families, in the design page's order, with what they cover.
DESIGN_FILES : The design page's family table ("Today's routines").
EXTRA_FILES : The rest of the run's files, placed by hand, each with its reason.
STAGES : A model step's stages (design page, One step), each with its entry routines in the translated main.step.
STAGE_NOTES_PACKAGE : Notes for the Model's stages that wrap no translated routine (the stages are read by
    stages_from_package).
KERNEL_SUFFIXES : Name endings of kernels, stripped to find their routine.

Classes
-------
Func : One top-level function of pyrec (a kernel or plain Python).
Code : pyrec's functions, kernels, and routines, with the call graphs.

Functions
---------
scan_module : The functions, kernels, and namespace of one module.
read_families : The families' hook (`support/hook.py`): chains, bindings, default classes, accessors.
_plain_only : The nodes that run only when Numba is off.
read_path : The run's routines and their gprof self time.
read_profile : pyrec's profile, by Python function.
family_of_file : A Fortran file's family, with the basis of the choice.
family_summary : Each family's routines, compiled share, and time in the run.
stages_from_package : The Model's stages, from its code and the default classes' WRAPS tables.
high_level : The high-level tree, as nested dicts.
family_tree : One family's detailed tree.
what_if : What falls back to Python when some families are plain.
nrt_gaps : Kernels on a no-NRT chain that lack `_nrt=False`.
render_* : Markdown of each.
main : The command line.

"""

import argparse
import ast
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from module_paths import OWN, ModuleDir, PackageDir  # the files of the modules in pyrec's folders

REPO = Path(__file__).resolve().parents[1]
LAYOUT = ModuleDir(REPO)  # the files of the modules (module_paths.py), set again from --pyrec
PROJECT = REPO.parent

DESIGN_FAMILIES = ("eos", "opacity", "atmosphere", "network", "convection", "diffusion", "rotation", "mass_loss",
                   "solver", "timestep", "rezoner")  # The design's families (the rest of FAMILIES: the tree's groups).
FAMILIES = {
    "eos": "the equation of state",
    "opacity": "opacities",
    "atmosphere": "atmospheres, the envelope, and the boundary conditions",
    "network": "nuclear reactions, energy generation, and neutrinos",
    "convection": "convection, overshoot, and the mixing of composition",
    "diffusion": "microscopic diffusion and settling",
    "rotation": "rotation",
    "mass_loss": "angular-momentum loss and mass loss",
    "solver": "the structure equations and the Henyey solver",
    "timestep": "the time step",
    "rezoner": "rezoning",
    "io": "history, input, and output",
    "utilities": "the shared numerical utilities (splines, interpolation, the extrapolation)",
    "driver": "the run's driver and setup",
}

DESIGN_FILES = {
    "eos": ["eqstat", "eqstat2", "oeqos06", "eqscve", "eqsaha"],
    "opacity": ["getopac", "getopal95", "getalex06", "gtpurz", "condopacpint"],
    "atmosphere": ["surfbc", "envint", "qatm", "qenv", "surfp", "alsurfp"],
    "network": ["engeb", "rates", "kemcom", "liburn", "sneut"],
    "convection": ["tpgrad", "convec", "oversh", "sconvec", "mix", "mixcz"],
    "diffusion": ["microdiff", "grsett"],
    "rotation": ["getrot", "getw", "seculr", "rotmix", "vcirc"],
    "mass_loss": ["massloss", "mdot", "wind", "mwind"],
    "solver": ["crrect", "coefft", "hsolve", "reduce"],
    "timestep": ["htimer", "ytime", "xtime"],  # The page's row "timestep, rezoner", split.
    "rezoner": ["hpoint", "getnewenv"],
    "io": ["wrtout", "wrthead", "putstore", "starin", "rscale", "getyrec7", "getmodel2", "parmin"],
}

EXTRA_FILES = {
    "esac06": ("eos", "the 2006 OPAL EOS tables' interpolation"),
    "quadeos06": ("eos", "called only by the OPAL EOS"),
    "t6rinteos06": ("eos", "called only by the OPAL EOS"),
    "gmass06": ("eos", "called only by the OPAL EOS"),
    "radsub06": ("eos", "called only by the OPAL EOS"),
    "rhoofp06": ("eos", "called only by the OPAL EOS"),
    "readcoeos06": ("eos", "reads the OPAL EOS tables"),
    "eqrelv": ("eos", "called only by eqstat2"),
    "eqbound06": ("eos", "called only by eqstat2"),
    "eqscvg": ("eos", "called only by eqscve (SCV EOS)"),
    "mu": ("eos", "called only by oeqos06"),
    "setscv": ("eos", "sets up the SCV EOS (called by starin)"),
    "condopacp": ("opacity", "conductive opacities, called by condopacpint"),
    "op952d": ("opacity", "called only by getopal95"),
    "op953d": ("opacity", "called only by getopal95"),
    "op954d": ("opacity", "called only by getopal95"),
    "op95xtab": ("opacity", "OPAL 95 tables' setup"),
    "op95ztab": ("opacity", "OPAL 95 tables' setup"),
    "ll95tbl": ("opacity", "OPAL 95 tables' setup"),
    "alex06tab": ("opacity", "called only by getalex06"),
    "readalex06": ("opacity", "reads the Alexander tables"),
    "setupopac": ("opacity", "the opacities' setup"),
    "rdzlaol": ("opacity", "called only by setupopac"),
    "zsulaol": ("opacity", "called only by setupopac"),
    "surfopac": ("opacity", "the surface opacity table (called by hpoint and starin)"),
    "hra": ("atmosphere", "the atmosphere's T-tau relation"),
    "kcsurfp": ("atmosphere", "a surface pressure, like surfp"),
    "gettau": ("atmosphere", "the envelope's optical depth (calls envint)"),
    "tauint": ("atmosphere", "called only by gettau"),
    "tauintnew": ("atmosphere", "called only by gettau"),
    "taucal": ("atmosphere", "called only by envint"),
    "bsstep": ("atmosphere", "the envelope's integrator, called only by envint"),
    "mmid": ("atmosphere", "the envelope's integrator (holds the envelope's derivatives, _deriv_k)"),
    "lirate88": ("network", "light-element rates"),
    "dburn": ("network", "deuterium burning, called by mix"),
    "deutrate": ("network", "deuterium rates, called by mix"),
    "eqburn": ("network", "equilibrium burning"),
    "simeqc": ("network", "called only by kemcom"),
    "neutrino": ("network", "called only by engeb"),
    "hsubp": ("convection", "the pressure scale height, called only by oversh"),
    "ovrot": ("convection", "overshoot with rotation (calls convec)"),
    "viscos": ("rotation", "viscosity, for angular-momentum transport (called by physic)"),
    "fpft": ("rotation", "the rotational distortion terms"),
    "momi": ("rotation", "moments of inertia"),
    "ptime": ("timestep", "called only by htimer"),
    "entime": ("timestep", "called only by htimer"),
    "wtime": ("timestep", "called only by htimer"),
    "physic": ("solver", "the physics at every shell, as coefft's (called by hpoint, starin, getw); dropped in the "
               "package: its mean molecular weight a composition module, its shear limit a module rotation calls"),
    "findsh": ("rezoner", "locates the H-burning shell and the convection zones' edges: the rezoner's "
               "locate_zones in the package (the time step and the rezoning read its outputs)"),
    "putmodel2": ("io", "writes the model file"),
    "wrtlst": ("io", "writes the last model"),
    "wrtmil": ("io", "output"),
    "wrtmod": ("io", "output"),
    "stitch": ("io", "joins the envelope to the model for output (called by putstore); split in the package: "
               "its integration the atmosphere's envelope_profile, its lines pyrec's output module"),
    "version": ("io", "the version line"),
    "alfilein": ("io", "file names"),
    "remap": ("io", "called only by parmin"),
    "main": ("driver", "the main program"),
    "setups": ("driver", "the run's setup"),
    "interp": ("utilities", "interpolation, called by eos and opacity"),
    "intrp2": ("utilities", "interpolation, called by opacity and physic"),
    "inter3": ("utilities", "interpolation, called by setscv, surfp, kcsurfp"),
    "kspline": ("utilities", "splines, called by eos and atmosphere"),
    "ksplint": ("utilities", "splines, called by eos and atmosphere"),
    "cspline": ("utilities", "splines"),
    "spline": ("utilities", "splines (meval)"),
    "splinc": ("utilities", "splines (hpoint)"),
    "splintd2": ("utilities", "splines (hpoint)"),
    "osplin": ("utilities", "splines (hpoint)"),
    "meval": ("utilities", "splines (osplin)"),
    "slopes": ("utilities", "splines (osplin)"),
    "cases": ("utilities", "splines (meval)"),
    "choose": ("utilities", "splines (meval)"),
    "search": ("utilities", "splines (meval)"),
    "ratext": ("utilities", "the rational extrapolation, called by bsstep and liburn"),
}

STAGES = [
    ("setup", "Setup, once before the loop", ["main.f:setversion", "parmin.f:parmin", "setups.f:setups",
                                            "starin.f:starin", "wrthead.f:wrthead"], []),
    ("1", "The controls", ["chkcal.f:chkcal", "chkscal.f:chkscal", "setcal.f:setcal", "setscal.f:setscal"], []),
    ("2", "start = state.copy()", [], ["main._step_save_comp_nb"]),
    ("3", "Mass loss or accretion", ["massloss.f:massloss"], []),
    ("4", "Burning, mixing, and settling", ["mix.f:mix"], []),
    ("5", "The shells placed", ["hpoint.f:hpoint"], []),
    ("6", "The structure solved, burning and mixing redone",
     ["crrect.f:crrect", "mixcz.f:mixcz"], ["main._step_first_guess_nb", "main._step_store_rates_nb"]),
    ("7", "Rotation", ["getw.f:getw", "fpft.f:fpft"], []),
    ("7b", "Light elements and the fitting point (main.f, after rotation)",
     ["findsh.f:findsh", "convec.f:convec", "lirate88.f:lirate88", "liburn.f:liburn", "getnewenv.f:getnewenv"], []),
    ("8", "The next step's length, the history, the stopping conditions", ["htimer.f:htimer", "wrtout.f:wrtout"], []),
]

# Notes for stages whose methods wrap no translated routine (the stage list itself is read from the package's own
# modules).
STAGE_NOTES_PACKAGE = {"controls": "plain Python in the driver; no kernel",
                   "start": "a copy of the State's arrays; no kernel"}


def _literal_tables(cls: ast.ClassDef) -> dict:
    """A class body's literal WRAPS and CALLS tables ({} where absent)."""
    out = {"WRAPS": {}, "CALLS": {}}
    for node in cls.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id in out and node.value is not None:
            out[target.id] = ast.literal_eval(node.value)
    return out


def _yrec_defaults(package_dir: Path) -> dict:
    """The default family classes, {family: (module stem, class name)}, from `Physics.yrec()` and `Numerics.yrec()`
    (their local imports and the keyword calls `family=ClassName()`)."""
    out = {}
    for stem, cls_name in (("physics", "Physics"), ("numerics", "Numerics")):
        tree = ast.parse((package_dir / f"{stem}.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "yrec")
        where = {a.asname or a.name: LAYOUT.old_module(n.module).split(".")[-1] for n in ast.walk(fn)
                 if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "cls":
                for kw in n.keywords:
                    if isinstance(kw.value, ast.Call) and isinstance(kw.value.func, ast.Name):
                        out[kw.arg] = (where[kw.value.func.id], kw.value.func.id)
    return out


def _mixing_sequence(package_dir: Path) -> tuple:
    """pyrec.mixing's SEQUENCE (MIX's blocks: lines, what, the family method), read with ast."""
    tree = ast.parse((package_dir / "mixing.py").read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "SEQUENCE" for t in n.targets))


def stages_from_package(package_dir: Path) -> list:
    """The Model's step for the high-level tree, read from the code: the stages in `model.STAGES`' order; in each
    `Model._stage_<name>`, the calls of the families (`self.physics.F(...)`, `self.physics.F.method(...)`, the same
    for `self.numerics`) and of the outputs and controls (`for output in self.outputs`); each call resolved to the
    default class (`Physics.yrec()`, `Numerics.yrec()`) and its `WRAPS` table (method -> translated routines
    `file.f:routine` and stage kernels `module.kernel`), and through its `CALLS` table to other families' methods it
    calls (the solver's). The driver's module-level `WRAPS` gives the default output's and controls' routines. Each
    stage's description, what it does, is its entry in `model.STAGES`.

    Returns
    -------
    list of tuple
        `(stage, title, routines, kernels, note, description)`.

    """
    defaults = _yrec_defaults(package_dir)
    tables = {}
    for fam, (stem, cls_name) in defaults.items():
        tree = ast.parse((package_dir / f"{stem}.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        tables[fam] = _literal_tables(cls)
    driver = ast.parse((package_dir / "driver.py").read_text())
    driver_wraps = next((ast.literal_eval(n.value) for n in driver.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "WRAPS" for t in n.targets)), {})
    model = ast.parse((package_dir / "model.py").read_text())
    order = next(ast.literal_eval(n.value) for n in model.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "STAGES" for t in n.targets))
    cls = next(n for n in model.body if isinstance(n, ast.ClassDef) and n.name == "Model")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    def expand(fam: str, meth: str, seen: set) -> list:
        """A family method's wrapped entries, then those of the family methods it calls (CALLS)."""
        if (fam, meth) in seen or fam not in tables:
            return []
        seen.add((fam, meth))
        got = list(tables[fam]["WRAPS"].get(meth, ()))
        for call in tables[fam]["CALLS"].get(meth, ()):
            f2, _, m2 = call.partition(".")
            got += expand(f2, m2 or "__call__", seen)
        return got

    stages = []
    for name, description in order:
        fn = methods[f"_stage_{name}"]
        calls, entries = [], []
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Attribute) and \
                    isinstance(node.iter.value, ast.Name) and node.iter.value.id == "self" and \
                    node.iter.attr in ("outputs", "controls"):
                calls.append((node.lineno, f"`{node.iter.attr}`"))
                key = "yrec_output" if node.iter.attr == "outputs" else "YRECControl"
                entries.append((node.lineno, list(driver_wraps.get(key, ()))))
            if not isinstance(node, ast.Call):
                continue
            if ast.unparse(node.func) == "advance_composition":
                # The composition operator (pyrec.mixing): MIX's blocks, each a family method (its SEQUENCE).
                seq = [e[2] for e in _mixing_sequence(package_dir) if e[2].partition(".")[0] in tables]
                calls.append((node.lineno, "`advance_composition` (which calls " + ", ".join(
                    f"`{c}`" for c in dict.fromkeys(seq)) + ")"))
                got = []
                for c in seq:
                    f2, _, m2 = c.partition(".")
                    got += expand(f2, m2 or "__call__", set())
                entries.append((node.lineno, got))
                continue
            text = ast.unparse(node.func)
            parts = text.split(".")
            if parts[0] != "self" or len(parts) < 3 or parts[1] not in ("physics", "numerics"):
                continue
            fam, meth = parts[2], parts[3] if len(parts) > 3 else "__call__"
            if fam not in defaults or (len(parts) > 4):
                continue
            inner = tables[fam]["CALLS"].get(meth, ()) if fam in tables else ()
            calls.append((node.lineno, f"`{'.'.join(parts[1:])}`" + (
                f" (which calls {', '.join(f'`{c.removesuffix(".__call__")}`' for c in inner)})" if inner else "")))
            entries.append((node.lineno, expand(fam, meth, set())))
        calls.sort()
        flat = []
        for _, got in sorted(entries, key=lambda e: e[0]):
            flat += [e for e in dict.fromkeys(got) if e not in flat]
        routines = [e for e in flat if ".f:" in e]
        kernels = [e for e in flat if ".f:" not in e]
        title = ", ".join(c for _, c in calls) or "no family"
        stages.append((name, title, routines, kernels, STAGE_NOTES_PACKAGE.get(name, ""), description))
    return stages


KERNEL_SUFFIXES = ("_nb", "_k", "_s", "_c")
FAMILY_GETTER = "_family"  # hook.py's function behind each accessor (`return _family("eos")`).
NJIT_NAMES = {"njit"}  # accel.njit, numba.njit, or a bare njit.
PROFILE_RE = re.compile(r"Profile \(one run, ([\d.]+) s inside Python\): (.*)"
                        r"|Where its ([\d.]+) s went \(`scripts/profile_run.py`\): (.*)")   # docs/speed.md's form
PROFILE_ITEM_RE = re.compile(r"^(.+?) (\d+\.\d+) s$")


@dataclass
class Func:
    """One top-level function of pyrec (or a kernel made by an assignment).

    Attributes
    ----------
    qual : str
        `module.name`.
    line : int
        Its line in the module.
    kernel : bool
        Compiled by Numba (when Numba is on).
    inline : bool
        A kernel with `inline='always'`.
    nrt_free : bool
        A kernel with `_nrt=False` (compiled without reference counting).
    body : str or None
        For a kernel made by an assignment, the function it compiles.
    calls : set of str
        The pyrec functions it calls (resolved qualified names).
    refs : set of str
        The pyrec functions it names without calling (e.g. `f = _x_nb if accel.USE_NUMBA else x`).
    plain_only : set of str
        Those of calls and refs met only where Numba is off (`if accel.USE_NUMBA: ... return`, the rest).
    owner : str
        The Fortran routine it belongs to, `file.f:routine` (set by Code).

    """

    qual: str
    line: int
    kernel: bool = False
    inline: bool = False
    nrt_free: bool = False
    body: str | None = None
    calls: set = field(default_factory=set)
    refs: set = field(default_factory=set)
    plain_only: set = field(default_factory=set)
    owner: str = ""

    @property
    def runs(self) -> set:
        """What it calls or names when Numba is on (its plain-only branches left out)."""
        return (self.calls | self.refs) - self.plain_only

    @property
    def module(self) -> str:
        return self.qual.split(".")[0]

    @property
    def name(self) -> str:
        return self.qual.split(".", 1)[1]


def _njit_options(node: ast.expr) -> dict | None:
    """The options of an `accel.njit` decorator or call (None if the node is not one).

    Parameters
    ----------
    node : ast.expr
        A decorator, or the `func` of a call.

    Returns
    -------
    dict or None
        `{"inline": bool, "nrt_free": bool}`.

    """
    keywords = []
    if isinstance(node, ast.Call):
        keywords, node = node.keywords, node.func
    name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)
    if name not in NJIT_NAMES:
        return None
    options = {"inline": False, "nrt_free": False}
    for kw in keywords:
        if kw.arg == "inline" and isinstance(kw.value, ast.Constant):
            options["inline"] = kw.value.value == "always"
        if kw.arg == "_nrt" and isinstance(kw.value, ast.Constant):
            options["nrt_free"] = kw.value.value is False
    return options


def _kernel_assignment(value: ast.expr) -> tuple[dict, ast.expr] | None:
    """`accel.njit(f, **kw)` or `accel.njit(**kw)(f)`: the options and the compiled function's expression."""
    if not isinstance(value, ast.Call) or not value.args:
        return None
    if isinstance(value.func, ast.Call):  # accel.njit(inline='always')(f)
        options = _njit_options(value.func)
    else:  # accel.njit(f, _nrt=False)
        options = _njit_options(ast.Call(func=value.func, args=[], keywords=value.keywords))
    return (options, value.args[0]) if options is not None else None


def _is_numba_flag(test: ast.expr) -> int:
    """1 for `accel.USE_NUMBA`, -1 for `not accel.USE_NUMBA`, 0 otherwise."""
    if isinstance(test, ast.Attribute) and test.attr == "USE_NUMBA":
        return 1
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_numba_flag(test.operand) == 1:
        return -1
    return 0


def _plain_only(stmts: list, plain: bool = False, out: set | None = None) -> set:
    """The ids of the nodes in some statements that run only when Numba is off.

    Recognized: `if accel.USE_NUMBA:` (its else branch; and, when its body ends in a return or a raise and it has
    no else, the statements after it), `if not accel.USE_NUMBA:` (its body), and `a if accel.USE_NUMBA else b`
    (b). A test that combines the flag with other conditions (`accel.USE_NUMBA and kernel_ok()`) is not, since
    its plain branch may also run with Numba on.

    """
    out = set() if out is None else out
    for i, stmt in enumerate(stmts):
        if plain:
            out |= {id(n) for n in ast.walk(stmt)}
            continue
        flag = _is_numba_flag(stmt.test) if isinstance(stmt, ast.If) else 0
        if flag:
            numba_branch, plain_branch = (stmt.body, stmt.orelse) if flag == 1 else (stmt.orelse, stmt.body)
            _plain_only(numba_branch, False, out)
            _plain_only(plain_branch, True, out)
            if flag == 1 and stmt.body and isinstance(stmt.body[-1], (ast.Return, ast.Raise)) and not stmt.orelse:
                _plain_only(stmts[i + 1:], True, out)
                return out
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.IfExp) and _is_numba_flag(sub.test):
                plain_side = sub.orelse if _is_numba_flag(sub.test) == 1 else sub.body
                out |= {id(n) for n in ast.walk(plain_side)}
        for name in ("body", "orelse", "finalbody"):
            block = getattr(stmt, name, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                _plain_only(block, False, out)
        for handler in getattr(stmt, "handlers", []):
            _plain_only(handler.body, False, out)
    return out


def scan_module(path: Path, mod: str | None = None) -> tuple[dict, dict, dict]:
    """The functions, kernels, and namespace of one module.

    Parameters
    ----------
    path : Path
        The module's file.
    mod : str, optional
        The module's key (default: the file's stem; the package's own modules are `pyrec/<stem>`).

    Returns
    -------
    funcs : dict
        `name -> Func` (calls not yet resolved: `_raw` lists the call and reference expressions).
    namespace : dict
        `name -> ("mod", module)`, `("obj", module, name)`, or `("expr", ast.expr)` (a module-level alias).
    raw : dict
        `name -> (calls, refs)`: the expressions each function calls and names, unresolved.

    """
    mod = mod or path.stem
    tree = ast.parse(path.read_text(), filename=str(path))
    funcs, namespace, raw = {}, {}, {}

    # Imports anywhere in the module (some are inside functions).
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base0 = (node.module or "")
            if node.level:  # from . import x, from .x import y
                base0 = "pyrec" + ("." + base0 if base0 else "")
            for alias in node.names:
                base = LAYOUT.old_from(base0, alias.name)  # the names as the scripts give them (module_paths)
                local = alias.asname or alias.name
                if base == "pyrec":
                    namespace[local] = ("mod", alias.name)
                elif base.startswith("pyrec."):
                    namespace[local] = ("obj", base.split(".", 1)[1], alias.name)
                elif base == OWN:  # The package's own modules (keyed pyrec/<stem>).
                    namespace[local] = ("mod", f"pyrec/{alias.name}")
                elif base.startswith(OWN + "."):
                    namespace[local] = ("obj", "pyrec/" + base.split(".", 1)[1], alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = LAYOUT.old_module(alias.name)
                if name.startswith("pyrec.") and alias.asname:
                    namespace[alias.asname] = ("mod", name.split(".", 1)[1])

    def collect(fn_node: ast.AST) -> tuple[list, list, set]:
        """The expressions a function's body calls, those it names without calling, and the ids of the nodes
        that run only when Numba is off (the plain branch of `if accel.USE_NUMBA`)."""
        called, named = [], []
        callees = set()
        nodes = [sub for stmt in fn_node.body for sub in ast.walk(stmt)]  # Not the decorators.
        for sub in nodes:
            if isinstance(sub, ast.Call):
                called.append(sub.func)
                callees.add(id(sub.func))
        for sub in nodes:
            if isinstance(sub, (ast.Name, ast.Attribute)) and id(sub) not in callees \
                    and isinstance(getattr(sub, "ctx", None), ast.Load):
                named.append(sub)
        return called, named, _plain_only(fn_node.body)

    # Top-level definitions, kernels by decorator or by assignment, module-level aliases.
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            f = Func(f"{mod}.{node.name}", node.lineno)
            for dec in node.decorator_list:
                options = _njit_options(dec)
                if options is not None:
                    f.kernel, f.inline, f.nrt_free = True, options["inline"], options["nrt_free"]
            funcs[node.name] = f
            namespace[node.name] = ("obj", mod, node.name)
            raw[node.name] = collect(node)
        elif isinstance(node, ast.ClassDef):  # Static methods compiled by Numba (the families' kernels).
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    options = [o for o in map(_njit_options, sub.decorator_list) if o is not None]
                    if options:
                        name = f"{node.name}.{sub.name}"
                        funcs[name] = Func(f"{mod}.{name}", sub.lineno, True, options[0]["inline"],
                                           options[0]["nrt_free"])
                        namespace[name] = ("obj", mod, name)
                        raw[name] = collect(sub)
                elif isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    # A class attribute bound to a kernel: `envelope_point = staticmethod(_qenv._qenv_k)`.
                    value = sub.value
                    if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "staticmethod" \
                            and value.args:
                        value = value.args[0]
                    if isinstance(value, (ast.Name, ast.Attribute)):
                        namespace[f"{node.name}.{sub.targets[0].id}"] = ("expr", value)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            made = _kernel_assignment(node.value)
            if made is not None:
                options, compiled = made
                funcs[name] = Func(f"{mod}.{name}", node.lineno, True, options["inline"], options["nrt_free"])
                funcs[name].body = compiled  # Resolved later.
                namespace[name] = ("obj", mod, name)
            elif isinstance(node.value, (ast.Name, ast.Attribute)):
                namespace[name] = ("expr", node.value)
    return funcs, namespace, raw


def read_families(pyrec_dir: Path) -> dict:
    """The families' hook (`support/hook.py`), parsed: its chains, its kernel bindings, each family's default class,
    the translated routines' own bindings, and the accessors through which the translated code calls the installed
    families (`families.eos()`, `families.atmosphere()`, ...).

    Returns
    -------
    dict
        `{"chains": [(module, (kernel, ...)), ...], "kernels": {global: (family, method)},
        "defaults": {family: (pyrec module stem, class)}, "own": {family: class in hook.py},
        "accessors": {function: family}}`; empty if there is no `hook.py`.

    """
    path = pyrec_dir / "hook.py"
    if not path.exists():
        return {}
    tree = ast.parse(path.read_text(), filename=str(path))
    out = {"chains": [], "kernels": {}, "defaults": {}, "own": {}, "accessors": {}}
    for node in tree.body:
        # An accessor: a function whose body returns `_family("<family>")`.
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Call) \
                        and getattr(sub.value.func, "id", None) == FAMILY_GETTER and sub.value.args \
                        and isinstance(sub.value.args[0], ast.Constant):
                    out["accessors"][node.name] = sub.value.args[0].value
        # The translated routines' own bindings: `_default`'s closing `return {"opacity": PyrecOpacity, ...}[name]()`.
        if isinstance(node, ast.FunctionDef) and node.name == "_default":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Call) \
                        and isinstance(sub.value.func, ast.Subscript) and isinstance(sub.value.func.value, ast.Dict):
                    table = sub.value.func.value
                    out["own"] = {k.value: v.id for k, v in zip(table.keys, table.values)
                                  if isinstance(k, ast.Constant) and isinstance(v, ast.Name)}
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "CHAINS":
                out["chains"] = [(LAYOUT.old_module(m), tuple(k)) for m, k in ast.literal_eval(node.value)]
            elif node.targets[0].id == "KERNELS":
                out["kernels"] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "_default":
            for sub in ast.walk(node):  # `if name == "opacity": from pyrec.physics.opacity import Opacity`
                if isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare) \
                        and isinstance(sub.test.comparators[0], ast.Constant):
                    fam = sub.test.comparators[0].value
                    for imp in (x for stmt in sub.body for x in ast.walk(stmt)):
                        if isinstance(imp, ast.ImportFrom) and (imp.module or "").startswith("pyrec."):
                            out["defaults"][fam] = (LAYOUT.old_module(imp.module).split(".", 1)[1], imp.names[0].name)
                            break
    return out


class Code:
    """pyrec's functions and kernels, YREC's routines, and how they call each other.

    Attributes
    ----------
    funcs : dict
        `qual -> Func`, every top-level function and kernel of pyrec.
    namespaces : dict
        `module -> namespace` (scan_module).
    callgraph : dict
        YREC's call graph, as read.
    routines : dict
        `file.f:routine -> {"family", "basis", "calls", "on_path", "self_s", "ncalls", "kernels", "pyfunc"}`.
    anomalies : list of str
        Calls from kernels to plain pyrec functions (Numba would not compile them), and similar surprises.
    hook : dict
        read_families' (empty without `support/hook.py`).
    bindings : dict
        `chain global -> the default family's static method` (the families' chains), as resolved.
    package : bool
        The package's own modules were scanned and the chains' globals bound to the families' static methods.
    members : dict
        `(module, class) -> {attribute: set of qualified names}`: what each attribute of a default family class
        reaches (dispatch_targets), read when first needed.

    Methods
    -------
    resolve : The qualified name an expression stands for in a module.
    targets : The functions an expression stands for: resolve's, or a family dispatch's.
    dispatch_targets : What `families.FAMILY().attribute` reaches in the default family.
    kernels : The kernels' qualified names.
    kernel_callees : A kernel's kernel callees.
    top_kernels : The kernels called from plain Python, with their plain callers.

    """

    def __init__(self, pyrec_dir: Path, callgraph: dict, path_rows: dict, package_dir: Path | None = None) -> None:
        self.funcs, self.namespaces, self.callgraph, self.anomalies = {}, {}, callgraph, []
        self.hook, self.bindings, self.package = {}, {}, False
        self._package_root = Path(package_dir.package).resolve() if package_dir is not None else None
        self.chain_names, self.members, self.paths = {}, {}, {}
        raws = {}

        # Step 1: Parse every module (and the package's own, keyed pyrec/<stem>).
        sources = [(path, path.stem) for path in sorted(pyrec_dir.glob("*.py"))]
        if package_dir is not None:
            sources += [(path, f"pyrec/{name}") for path, name in LAYOUT.package_sources()]
        for path, key in sources:
            funcs, namespace, raw = scan_module(path, key)
            self.namespaces[key] = namespace
            self.paths[key] = path
            for name, f in funcs.items():
                self.funcs[f.qual] = f
            raws[key] = (funcs, raw)

        # Step 1b: The families' hook. `families.chains().NAME` is the chain kernel NAME (in the generated copy
        # of its module, the same source); in the chain modules, each global of KERNELS is the installed family's
        # static method, the default's here (pyrec.support.gen binds it so).
        self.hook = read_families(pyrec_dir)
        for mod, names in self.hook.get("chains", []):
            for name in names:
                self.chain_names[name] = mod.split(".", 1)[1]
        if package_dir is not None and self.hook:
            self.package = True
            defaults = self.hook["defaults"]
            for mod, _ in self.hook["chains"]:
                ns = self.namespaces.get(mod.split(".", 1)[1], {})
                for glob, (fam, attr) in self.hook["kernels"].items():
                    if glob in ns and fam in defaults:
                        stem, cls = defaults[fam]
                        ns[glob] = ("obj", f"pyrec/{stem}", f"{cls}.{attr}")

        # Step 2: Resolve the calls and the compiled bodies.
        for mod, (funcs, raw) in raws.items():
            for name, f in funcs.items():
                if f.body is not None:
                    f.body = self.resolve(mod, f.body)
                if name in raw:
                    called, named, plain_ids = raw[name]
                    f.calls = {q for e in called for q in self.targets(mod, e)} - {f.qual}
                    f.refs = {q for e in named for q in self.targets(mod, e)} - {f.qual} - f.calls
                    with_numba = {q for e in called + named if id(e) not in plain_ids for q in self.targets(mod, e)}
                    f.plain_only = (f.calls | f.refs) - with_numba
        for f in self.funcs.values():
            if f.body and f.body in self.funcs:
                body = self.funcs[f.body]
                f.calls, f.refs = set(body.calls), set(body.refs)

        # Step 3: YREC's routines, their families, and the run's path.
        self.routines = {}
        for file, units in callgraph.items():
            stem = file.rsplit(".", 1)[0]
            family, basis = family_of_file(stem)
            for unit, info in units.items():
                if info["kind"] in ("module",) or (info["kind"] == "file code" and file != "main.f"):
                    continue
                routine = "main" if file == "main.f" else unit.lower()
                key = f"{file}:{routine}"
                entry = self.routines.setdefault(key, {
                    "family": family, "basis": basis, "calls": set(), "on_path": False, "self_s": None,
                    "ncalls": None, "kernels": [], "pyfunc": None})
                entry["calls"] |= {f"{c[0]}:{'main' if c[0] == 'main.f' else c[1].lower()}" for c in info["calls"]}
        for key, (self_s, ncalls) in path_rows.items():
            if key in self.routines:
                self.routines[key].update(on_path=True, self_s=self_s, ncalls=ncalls)
            else:
                self.anomalies.append(f"{key} is on the run's path but not in the call graph")
        for key, entry in self.routines.items():
            file, routine = key.split(":")
            qual = f"{file[:-2]}.{routine}"
            entry["pyfunc"] = qual if qual in self.funcs else None
        if "main.f:main" in self.routines:
            self.routines["main.f:main"]["pyfunc"] = "main.step"

        # Step 4: Each kernel's routine. The package's own compiled static methods belong to their class, which is
        # its family's default class (a routine of its own here, named by its file in the package,
        # `pyrec/physics/eos.py:EOS`); a compiled function at a module's top level is a routine of its own
        # (`pyrec/physics/composition.py:_mu_loop_nb`).
        classes = {(f"pyrec/{stem}", cls): fam for fam, (stem, cls) in self.hook.get("defaults", {}).items()}
        for f in self.funcs.values():
            if f.kernel and f.module.startswith("pyrec/"):
                cls = f.name.split(".")[0]
                path = self.paths.get(f.module)
                where = (f"pyrec/{path.resolve().relative_to(self._package_root).as_posix()}"
                         if path is not None and self._package_root is not None else f"{f.module}.py")
                f.owner = f"{where}:{cls}"
                fam = classes.get((f.module, cls), "unassigned")
                self.routines.setdefault(f.owner, {
                    "family": fam, "basis": "the family's default class" if fam != "unassigned" else "unassigned",
                    "calls": set(), "on_path": False, "self_s": None, "ncalls": None, "kernels": [], "pyfunc": None,
                    "package": True})["kernels"].append(f.qual)
            elif f.kernel:
                f.owner = self._owner(f)
                if f.owner in self.routines:
                    self.routines[f.owner]["kernels"].append(f.qual)
        for glob, (fam, attr) in self.hook.get("kernels", {}).items():
            if self.package and fam in self.hook["defaults"]:
                stem, cls = self.hook["defaults"][fam]
                self.bindings[glob] = self.resolve(f"pyrec/{stem}", ("obj", f"pyrec/{stem}", f"{cls}.{attr}"))
        for f in self.funcs.values():
            if f.kernel:
                for q in f.calls:
                    if q in self.funcs and not self.funcs[q].kernel:
                        self.anomalies.append(f"kernel {f.qual} calls plain {q}")

    def resolve(self, mod: str, expr, depth: int = 0) -> str | None:
        """The qualified name of the pyrec function an expression stands for in a module (None if none).

        Parameters
        ----------
        mod : str
            The module the expression is in.
        expr : ast.expr or tuple
            A Name, an Attribute, or a namespace entry.
        depth : int, default: 0
            The aliases followed so far (stops at 8).

        Returns
        -------
        str or None

        """
        if depth > 8:
            return None
        ns = self.namespaces.get(mod, {})
        if isinstance(expr, ast.Name):
            entry = ns.get(expr.id)
        elif isinstance(expr, ast.Attribute):
            base = expr.value
            if isinstance(base, ast.Name) and ns.get(base.id, ("",))[0] == "mod":
                entry = ("obj", ns[base.id][1], expr.attr)
            elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == "pyrec":
                entry = ("obj", base.attr, expr.attr)  # pyrec.module.name
            elif isinstance(base, ast.Call) and getattr(base.func, "attr", getattr(base.func, "id", None)) == "chains" \
                    and expr.attr in self.chain_names:
                entry = ("obj", self.chain_names[expr.attr], expr.attr)  # families.chains().NAME
            else:
                return None
        elif isinstance(expr, tuple):
            entry = expr
        else:  # A call's result, a subscript, ...
            return None
        if not entry:
            return None
        if entry[0] == "obj":
            target_mod, name = entry[1], entry[2]
            qual = f"{target_mod}.{name}"
            if qual in self.funcs:
                return qual
            target = self.namespaces.get(target_mod, {}).get(name)
            if target and target != entry:
                return self.resolve(target_mod, target, depth + 1)
            return None
        if entry[0] == "expr":
            return self.resolve(mod, entry[1], depth + 1)
        return None

    def targets(self, mod: str, expr: ast.expr) -> set:
        """The pyrec functions an expression stands for in a module: resolve's one, else what a family dispatch
        reaches (dispatch_targets), else none."""
        qual = self.resolve(mod, expr)
        return {qual} if qual else self.dispatch_targets(mod, expr)

    def dispatch_targets(self, mod: str, expr: ast.expr, depth: int = 0) -> set:
        """What `families.FAMILY().attribute` (or `FAMILY().attribute` inside hook.py) reaches: the attribute of
        the family's default class, read from the code.

        The accessors and the default classes are hook.py's (read_families): with the package's own modules scanned,
        the families' defaults; otherwise the translated routines' own bindings (`PyrecEOS`, ...), the classes
        `_default` returns with PYREC_FAMILIES=0. A class attribute bound to a function (`atmosphere_plain =
        staticmethod(_qatm.qatm)`), or set in `__init__` (`self.atmosphere_plain = qatm.qatm`), reaches that
        function; a plain method (`def plain(self, *args): return _eqstat.eqstat(*args)`) reaches what its body calls
        or names.

        Parameters
        ----------
        mod : str
            The module the expression is in.
        expr : ast.expr
            The expression (anything else gives an empty set).
        depth : int, default: 0
            The dispatches followed so far (stops at 4: a method that dispatches again).

        Returns
        -------
        set of str
            Qualified names.

        """
        if depth > 4 or not isinstance(expr, ast.Attribute) or not isinstance(expr.value, ast.Call) \
                or expr.value.args or not self.hook.get("accessors"):
            return set()
        accessor = self.resolve(mod, expr.value.func)
        if not accessor or not accessor.startswith("hook."):
            return set()
        fam = self.hook["accessors"].get(accessor.split(".", 1)[1])
        if self.package and fam in self.hook["defaults"]:
            stem, cls = self.hook["defaults"][fam]
            cls_mod = f"pyrec/{stem}"
        elif not self.package and fam in self.hook["own"]:
            cls_mod, cls = "hook", self.hook["own"][fam]
        else:
            return set()
        if (cls_mod, cls) not in self.members:
            self.members[(cls_mod, cls)] = self._class_members(cls_mod, cls, depth)
        return set(self.members[(cls_mod, cls)].get(expr.attr, ()))

    def _class_members(self, mod: str, cls: str, depth: int) -> dict:
        """`attribute -> set of qualified names` for one class (dispatch_targets)."""
        path = self.paths.get(mod)
        if path is None:
            return {}
        tree = ast.parse(path.read_text(), filename=str(path))
        node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls), None)
        if node is None:
            return {}
        out = {}
        for sub in node.body:
            # A class attribute bound to a function (scan_module's namespace entry `Class.attribute`).
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                qual = self.resolve(mod, ("obj", mod, f"{cls}.{sub.targets[0].id}"))
                if qual:
                    out[sub.targets[0].id] = {qual}
            if not isinstance(sub, ast.FunctionDef):
                continue
            # Attributes set in __init__: `self.attribute = module.function`.
            if sub.name == "__init__":
                for stmt in ast.walk(sub):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                            and isinstance(stmt.targets[0], ast.Attribute) \
                            and isinstance(stmt.targets[0].value, ast.Name) and stmt.targets[0].value.id == "self":
                        qual = self.resolve(mod, stmt.value)
                        if qual:
                            out[stmt.targets[0].attr] = {qual}
                continue
            # A method: what its body calls or names (compiled static methods are kernels of their own).
            qual = f"{mod}.{cls}.{sub.name}"
            if qual in self.funcs:
                out[sub.name] = {qual}
                continue
            got = set()
            for e in (x for stmt in sub.body for x in ast.walk(stmt) if isinstance(x, (ast.Name, ast.Attribute))):
                q = self.resolve(mod, e)
                got |= {q} if q else self.dispatch_targets(mod, e, depth + 1) if isinstance(e, ast.Attribute) \
                    else set()
            out[sub.name] = got
        return out

    def _owner(self, f: Func) -> str:
        """The routine a kernel belongs to, `file.f:routine`."""
        file = f"{f.module}.f"
        names = sorted((k.split(":")[1] for k in self.routines if k.startswith(file + ":")), key=len, reverse=True)
        stems = [f.name.split(".")[-1]]
        if f.body:
            stems.append(f.body.split(".", 1)[1])
        for stem in stems:
            stem = stem.lstrip("_")
            for suffix in KERNEL_SUFFIXES:
                stem = stem.removesuffix(suffix)
            for name in names:
                if stem == name or stem.startswith(name + "_"):
                    return f"{file}:{name}"
        # The routines of the module whose plain functions call it.
        callers = {g.qual.split(".")[1] for g in self.funcs.values()
                   if g.module == f.module and not g.kernel and f.qual in g.runs}
        callers &= set(names)
        if len(callers) == 1:
            return f"{file}:{callers.pop()}"
        if f.module in names:
            return f"{file}:{f.module}"
        if f.module == "main":
            return "main.f:main"
        return f"{file}:{names[-1]}" if names else f"{file}:?"

    def shown(self, text: str) -> str:
        """The text with the package's own modules, keyed by their stem (`pyrec/eos.EOS.point`), named by their
        dotted module (`pyrec.physics.eos.EOS.point`)."""
        if not hasattr(self, "_shown"):
            pairs = []
            for key, path in self.paths.items():
                if key.startswith("pyrec/") and self._package_root is not None:
                    rel = path.resolve().relative_to(self._package_root).with_suffix("")
                    parts = [p for p in rel.parts if p != "__init__"]
                    pairs.append((key, ".".join(["pyrec", *parts])))
            pairs.sort(key=lambda kv: -len(kv[0]))
            alternatives = "|".join(re.escape(k) + r"(?=\.(?!py\b))" for k, _ in pairs)
            self._shown = (re.compile(r"(?<![\w/])(?:" + alternatives + ")"), dict(pairs)) if pairs else None
        if self._shown is None:
            return text
        rx, names = self._shown
        return rx.sub(lambda m: names[m.group(0)], text)

    def kernels(self) -> list[str]:
        return sorted(q for q, f in self.funcs.items() if f.kernel)

    def kernel_callees(self, qual: str) -> list[str]:
        f = self.funcs[qual]
        return sorted(q for q in f.calls | f.refs if q in self.funcs and self.funcs[q].kernel)

    def top_kernels(self) -> dict:
        """`kernel -> sorted plain callers` for every kernel called (or named) from plain Python."""
        tops = {}
        for f in self.funcs.values():
            if f.kernel:
                continue
            for q in f.runs:
                if q in self.funcs and self.funcs[q].kernel:
                    tops.setdefault(q, set()).add(f.qual)
        return {k: sorted(v) for k, v in sorted(tops.items())}

    def chain(self, qual: str) -> list[str]:
        """Every kernel a kernel reaches (itself included), in the order first met."""
        seen, todo = [], [qual]
        while todo:
            q = todo.pop(0)
            if q not in seen:
                seen.append(q)
                todo.extend(self.kernel_callees(q))
        return seen

    def family(self, qual: str) -> str:
        owner = self.funcs[qual].owner
        return self.routines.get(owner, {}).get("family", "unassigned")

    def routine_plain_funcs(self, key: str) -> list[str]:
        """A routine's Python function and the plain helpers of its module it calls (transitively)."""
        start = self.routines[key]["pyfunc"]
        if not start:
            return []
        mod = start.split(".")[0]
        seen, todo = [], [start]
        while todo:
            q = todo.pop()
            if q in seen or q not in self.funcs or self.funcs[q].kernel:
                continue
            seen.append(q)
            todo.extend(c for c in self.funcs[q].runs if c.startswith(mod + "."))
        return seen

    def dispatched(self, key: str) -> list[str]:
        """The kernels a routine's plain Python calls (the chains it heads)."""
        out = set()
        for q in self.routine_plain_funcs(key):
            f = self.funcs[q]
            out |= {c for c in f.runs if c in self.funcs and self.funcs[c].kernel}
        return sorted(out)

    def plain_owner(self, qual: str) -> str | None:
        """The routine a plain function belongs to (its own name in its file, else the file's routine)."""
        mod, name = qual.split(".", 1)
        for key in (f"{mod}.f:{name}", f"{mod}.f:{mod}"):
            if key in self.routines:
                return key
        return "main.f:main" if mod == "main" else None

    def python_walk(self, entries: list[str]) -> tuple[list[str], dict]:
        """pyrec's plain Python reached from some routines, and the kernels it calls (the top kernels).

        Follows the plain functions' calls (any module), skipping functions whose routine the 1 Msun run
        never reaches, and stops at kernels.

        Parameters
        ----------
        entries : list of str
            `file.f:routine` keys.

        Returns
        -------
        routines : list of str
            The routines (on the run's path) whose plain Python runs.
        tops : dict
            `kernel -> sorted routines whose plain Python calls it`.

        """
        starts = [self.routines[e]["pyfunc"] for e in entries
                  if e in self.routines and self.routines[e]["on_path"] and self.routines[e]["pyfunc"]]
        seen, routines, tops, todo = set(), [], {}, list(starts)
        while todo:
            q = todo.pop(0)
            if q in seen or q not in self.funcs:
                continue
            seen.add(q)
            owner = self.plain_owner(q)
            if owner and not self.routines[owner]["on_path"]:
                continue
            if owner and owner not in routines:
                routines.append(owner)
            f = self.funcs[q]
            for c in sorted(f.runs):
                if c not in self.funcs:
                    continue
                if self.funcs[c].kernel:
                    if self.routines.get(self.funcs[c].owner, {}).get("on_path", True):
                        tops.setdefault(c, set()).add(owner or q)
                else:
                    todo.append(c)
        return routines, {k: sorted(v) for k, v in tops.items()}


def read_path(path: Path) -> dict:
    """The run's routines: `file.f:routine -> (gprof self seconds or None, calls or None)`."""
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["routine"].startswith("(module"):
                continue
            routine = row["routine"].split()[0].strip('"').lower()
            key = f"{row['file']}:{routine}"
            self_s = float(row["gprof_self_s"]) if row["gprof_self_s"] else None
            ncalls = int(row["calls"]) if row["calls"].isdigit() else None
            if key in rows:  # main.f's two rows.
                old = rows[key]
                self_s = (old[0] or 0.0) + (self_s or 0.0)
            rows[key] = (self_s, ncalls)
    return rows


def read_profile(path: Path, match: str | None = None) -> dict:
    """pyrec's profile, by Python function: `{"total_s", "items": {name: seconds}, "source"}` (empty if none).

    Parameters
    ----------
    path : Path
        A file holding the profile as a sentence, or profile_run.py's --json output (suffix .json): its routines'
        exclusive seconds, by function name (the Model's and the bridge's own groups left out), or a JSON file
        already in the shape this function returns.
    match : str, optional
        Text that starts the profile's line, followed by "(<total> s): name 1.23 s, ..." (the default: "**After
        items 4–5**"). Without it, the last "Profile (one run, ... s inside Python): ..." line (the speed files'
        form).

    """
    if not path or not path.exists():
        return {}
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if "routines" in data and "items" not in data:  # profile_run.py --json
            skip = {"other", *data.get("model_groups", [])}
            items = {}
            for label, r in data["routines"].items():
                if r["group"] not in skip and "." in label:
                    name = label.split(".", 1)[1]
                    items[name] = items.get(name, 0.0) + r["seconds"]
            data = {"total_s": data["total"], "items": items}
        items = dict(sorted(data["items"].items(), key=lambda kv: -kv[1]))
        return {"total_s": float(data["total_s"]), "items": items, "source": data.get("source", _shown(path))}
    if match:
        line = next((x for x in path.read_text().splitlines() if match in x), None)
        m = re.search(r"\(([\d.]+) s\): (.*)", line.split(match, 1)[1]) if line else None
        if not m:
            return {}
        total, text = float(m.group(1)), m.group(2).replace("`", "")
        text = re.split(r"\. \*\*", text)[0]
    else:
        matches = [m for m in map(PROFILE_RE.search, path.read_text().splitlines()) if m]
        if not matches:
            return {}
        m = matches[-1]
        if m.group(1):
            total, text = float(m.group(1)), m.group(2)
        else:
            total, text = float(m.group(3)), m.group(4).replace("`", "")
    text = re.sub(r"\([^()]*\)", "", text).split(";")[0].rstrip(". ")
    items = {}
    for part in text.split(","):
        m = PROFILE_ITEM_RE.match(part.strip())
        if m:
            items[m.group(1)] = float(m.group(2))
    return {"total_s": total, "items": items, "source": _shown(path) + (f" ({match})" if match else "")}


def family_of_file(stem: str) -> tuple[str, str]:
    """A Fortran file's family, and the basis: "design page", the reason it was placed by hand, or "unassigned"."""
    for family, stems in DESIGN_FILES.items():
        if stem in stems:
            return family, "design page"
    if stem in EXTRA_FILES:
        family, why = EXTRA_FILES[stem]
        return family, f"placed by hand: {why}"
    return "unassigned", "unassigned"


def _status(code: Code, keys: list[str], fallback: set) -> str:
    """compiled / plain / mixed for a set of routines (those with gprof time or kernels)."""
    states = []
    for key in keys:
        kernels = code.routines[key]["kernels"]
        if not kernels:
            states.append("plain")
        elif all(k in fallback for k in kernels):
            states.append("plain")
        else:
            states.append("compiled")
    if not states:
        return "none"
    if all(s == "compiled" for s in states):
        return "compiled"
    if all(s == "plain" for s in states):
        return "plain"
    return f"mixed ({states.count('compiled')} of {len(states)} routines compiled)"


def _seconds(code: Code, keys) -> float:
    return sum(code.routines[k]["self_s"] or 0.0 for k in keys)


def _profile_of(profile: dict, keys) -> dict:
    """pyrec's profile entries that name one of some routines."""
    names = {k.split(":")[1] for k in keys}
    return {n: s for n, s in profile.get("items", {}).items() if n in names}


def family_summary(code: Code, profile: dict, fallback: set = frozenset()) -> list[dict]:
    """Each family's routines on the run's path, how many are compiled, and their time (each routine once).

    Returns
    -------
    list of dict
        `{"family", "routines", "compiled", "seconds", "share", "seconds_compiled", "pyrec_profile_s"}`.

    """
    on_path = [k for k, r in code.routines.items() if r["on_path"]]
    total = _seconds(code, on_path)
    rows = []
    for fam in list(FAMILIES) + ["unassigned"]:
        keys = [k for k in on_path if code.routines[k]["family"] == fam]
        if not keys:
            continue
        compiled = [k for k in keys if _status(code, [k], fallback) == "compiled"]
        rows.append({"family": fam, "routines": len(keys), "compiled": len(compiled),
                     "seconds": _seconds(code, keys), "share": _seconds(code, keys) / total,
                     "seconds_compiled": _seconds(code, compiled), "pyrec_profile_s": _profile_of(profile, keys)})
    return rows


def high_level(code: Code, profile: dict, fallback: set = frozenset(), stage_list: list | None = None) -> list[dict]:
    """The high-level tree: stages -> families -> the plain routines and the top kernels pyrec's Python reaches.

    Parameters
    ----------
    code : Code
    profile : dict
        read_profile's.
    fallback : set of str
        Kernels that run as Python (what_if); empty for the default.

    Returns
    -------
    list of dict
        One per stage: `{"id", "title", "entries", "families": [{"family", "status", "plain_routines",
        "top_kernels": [{"kernel", "from", "chain_size", "status", "families", "chain_in_python"}],
        "pyrec_profile_s"}], "note", "description"}` (the description: what the stage does, `model.STAGES`' entry
        with the families; empty for the routines with no family).

    """
    stages = []
    for st in stage_list or STAGES:
        sid, title, entries, extra_kernels = st[:4]
        note = st[4] if len(st) > 4 else ""
        description = st[5] if len(st) > 5 else ""
        routines, tops = code.python_walk(entries)
        for k in extra_kernels:
            if k in code.funcs:
                tops.setdefault(k, ["main.f:main"])
        families = {}
        for key in routines:
            if code.routines[key]["kernels"] and set(code.routines[key]["kernels"]) - fallback:
                continue  # A routine with kernels shows through them.
            families.setdefault(code.routines[key]["family"], {"plain": [], "tops": []})["plain"].append(key)
        for k, callers in tops.items():
            families.setdefault(code.family(k), {"plain": [], "tops": []})["tops"].append((k, callers))
        fam_nodes = []
        for fam in [f for f in list(FAMILIES) + ["unassigned"] if f in families]:
            plain, top_list = families[fam]["plain"], families[fam]["tops"]
            top_nodes = []
            for k, callers in sorted(top_list):
                chain = code.chain(k)
                top_nodes.append({"kernel": k, "from": callers, "chain_size": len(chain),
                                  "status": "plain" if k in fallback else "compiled",
                                  "families": sorted({code.family(q) for q in chain}),
                                  "chain_in_python": sum(q in fallback for q in chain)})
            states = {t["status"] for t in top_nodes} | ({"plain"} if plain else set())
            status = states.pop() if len(states) == 1 else "mixed"
            owners = set(plain) | {code.funcs[t["kernel"]].owner for t in top_nodes}
            fam_nodes.append({"family": fam, "status": status, "plain_routines": plain, "top_kernels": top_nodes,
                              "pyrec_profile_s": _profile_of(profile, owners)})
        stages.append({"id": sid, "title": title, "entries": entries, "families": fam_nodes, "note": note,
                       "description": description})
    return stages


def family_tree(code: Code, family: str, fallback: set = frozenset()) -> dict:
    """One family's detailed tree: its routines, their kernels, and every kernel those reach.

    Returns
    -------
    dict
        `{"family", "routines": [{"routine", "on_path", "seconds", "ncalls", "status", "basis", "kernels":
        [kernel tree]}], "called_from": [kernels of other families calling this family's kernels]}`; a kernel
        tree is `{"kernel", "family", "inline", "nrt_free", "status", "calls": [kernel trees]}`, a kernel met
        before in the same routine's trees marked `"seen": True` without its calls, and a kernel of another
        family given as `"chain_size"` without its calls (its tree is in its own family's).

    """
    def node(q: str, seen: set) -> dict:
        f = code.funcs[q]
        out = {"kernel": q, "family": code.family(q), "inline": f.inline, "nrt_free": f.nrt_free,
               "status": "plain" if q in fallback else "compiled"}
        if q in seen:
            out["seen"] = True
            return out
        seen.add(q)
        if out["family"] != family:  # Another family's chain: one line, its tree there.
            out["chain_size"] = len(code.chain(q))
            return out
        out["calls"] = [node(c, seen) for c in code.kernel_callees(q)]
        return out

    routines = []
    keys = sorted(k for k, r in code.routines.items() if r["family"] == family)
    for key in keys:
        r = code.routines[key]
        if not r["on_path"] and not r["kernels"]:
            continue
        own = r["kernels"]
        # The kernels the routine's Python dispatches to, then its other kernels (called only from kernels).
        roots = code.dispatched(key)
        roots += [k for k in own if k not in roots and not any(
            k in code.kernel_callees(o) for o in own if o != k)]
        seen = set()
        routines.append({"routine": key, "on_path": r["on_path"], "package": r.get("package", False),
                         "seconds": r["self_s"],
                         "ncalls": r["ncalls"],
                         "status": _status(code, [key], fallback), "basis": r["basis"],
                         "pyfunc": r["pyfunc"], "kernels": [node(k, seen) for k in roots]})
    mine = {q for q in code.kernels() if code.family(q) == family}
    called_from = sorted({q for q in code.kernels() if code.family(q) != family
                          and set(code.kernel_callees(q)) & mine})
    return {"family": family, "description": FAMILIES.get(family, ""), "routines": routines,
            "called_from": called_from}


def seeds(code: Code, plain: list[str]) -> list[str]:
    """The kernels a plain family itself replaces: with the families scanned, its static methods (the kernels the
    chains' globals bind, and its default class's compiled methods); else every kernel of its routines."""
    if not code.package:
        return sorted(q for q in code.kernels() if code.family(q) in plain)
    bound = {q for g, q in code.bindings.items() if q and code.hook["kernels"][g][0] in plain}
    own = {q for q in code.kernels() if code.family(q) in plain
           and code.routines.get(code.funcs[q].owner, {}).get("package")}
    return sorted(bound | own)


def plain_summary(code: Code, profile: dict) -> list[dict]:
    """what_if for each family alone, in brief: `{"family", "seeds", "fallback", "chains", "crossings",
    "seconds_full", "share_full", "pyrec_profile_s"}`."""
    rows = []
    for fam in DESIGN_FAMILIES:
        if not seeds(code, [fam]):
            rows.append({"family": fam, "seeds": [], "fallback": 0, "chains": [], "crossings": 0,
                         "seconds_full": 0.0, "share_full": 0.0, "pyrec_profile_s": {}})
            continue
        w = what_if(code, [fam], profile)
        rows.append({"family": fam, "seeds": w["seeds"], "fallback": len(w["fallback"]),
                     "chains": [c["kernel"] for c in w["chains"]], "crossings": len(w["crossings"]),
                     "seconds_full": w["seconds"]["full"], "share_full": w["shares"]["full"],
                     "pyrec_profile_s": w["pyrec_profile_s"]})
    return rows


def what_if(code: Code, plain: list[str], profile: dict) -> dict:
    """What falls back to Python when some families are plain.

    Parameters
    ----------
    code : Code
    plain : list of str
        The families made plain.
    profile : dict
        read_profile's.

    Returns
    -------
    dict
        `{"plain", "fallback": kernels run as Python, "chains": the fallen top kernels with their plain callers,
        "crossings": kernels still compiled but now entered from Python, "routines": {"full", "part"},
        "seconds": {...}, "shares": {...}, "pyrec_profile_s": {...}}`.

    """
    # Step 1: The family's kernels, then every kernel that reaches one. With the families scanned, a plain family
    # replaces the family's static methods only (those the chains bind, and its default class's compiled ones); the
    # kernels they call stay compiled, entered from Python if the plain family still calls them (crossings).
    fallback = set(seeds(code, plain))
    changed = True
    while changed:
        changed = False
        for q in code.kernels():
            if q not in fallback and set(code.kernel_callees(q)) & fallback:
                fallback.add(q)
                changed = True

    # Step 2: The chains that fall back, and the kernels now entered from Python.
    tops = code.top_kernels()
    chains = [{"kernel": k, "family": code.family(k), "from": tops[k],
               "kernels_in_python": [q for q in code.chain(k) if q in fallback],
               "families_in_python": sorted({code.family(q) for q in code.chain(k) if q in fallback})}
              for k in tops if k in fallback]
    crossings = sorted({c for q in fallback for c in code.kernel_callees(q) if c not in fallback})
    crossing_rows = [{"kernel": c, "family": code.family(c), "owner": code.funcs[c].owner,
                      "owner_calls_in_fortran_run": code.routines.get(code.funcs[c].owner, {}).get("ncalls"),
                      "called_by": sorted(q for q in fallback if c in code.kernel_callees(q))}
                     for c in crossings]

    # Step 3: The run's time that moves into Python.
    on_path = [k for k, r in code.routines.items() if r["on_path"]]
    total = _seconds(code, on_path)
    full = [k for k in on_path if code.routines[k]["kernels"]
            and all(q in fallback for q in code.routines[k]["kernels"])]
    part = [k for k in on_path if code.routines[k]["kernels"] and k not in full
            and any(q in fallback for q in code.routines[k]["kernels"])]
    already = [k for k in on_path if not code.routines[k]["kernels"]]
    names = {k.split(":")[1] for k in full + part}
    return {
        "plain": plain, "seeds": seeds(code, plain), "fallback": sorted(fallback), "chains": chains,
        "crossings": crossing_rows,
        "routines": {"full": sorted(full), "part": sorted(part)},
        "seconds": {"total": total, "full": _seconds(code, full), "part": _seconds(code, part),
                    "plain_already": _seconds(code, already)},
        "shares": {"full": _seconds(code, full) / total, "part": _seconds(code, part) / total,
                   "plain_already": _seconds(code, already) / total},
        "pyrec_profile_s": {n: s for n, s in profile.get("items", {}).items() if n in names},
    }


# Rendering.

def _mark(status: str) -> str:
    return {"compiled": "[C]", "plain": "[P]"}.get(status, "[C/P]")


def _time(seconds: float | None, share: float | None = None) -> str:
    if seconds is None:
        return ""
    if share is None:
        return f" {seconds:.2f} s"
    return f" {seconds:.2f} s ({100 * share:.0f}%)"


def _kernel_label(code: Code, q: str, status: str) -> str:
    f = code.funcs[q]
    flags = [x for x, on in (("inline", f.inline), ("no-NRT", f.nrt_free)) if on]
    flag_text = f" ({', '.join(flags)})" if flags else ""
    return f"{_mark(status)} {code.shown(q)}{flag_text} <{code.family(q)}>"


def render_high_level(code: Code, stages: list[dict], summary: list[dict], profile: dict) -> list[str]:
    total = _seconds(code, [k for k in code.routines if code.routines[k]["on_path"]])
    lines = ["## The families in the run", "",
             f"Each routine on the 1 Msun run's path counted once. Time: the Fortran run's gprof self time "
             f"({total:.2f} s sampled in all); pyrec: its warm-run profile ({profile.get('total_s', 0):.1f} s "
             f"inside Python; a Python function's exclusive time, its kernels' time included), where it names one "
             f"of the family's routines.", "",
             "| Family | Routines on the path | Compiled | Fortran self time | In compiled routines | pyrec |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for row in summary:
        prof = ", ".join(f"{n} {s:.2f} s" for n, s in row["pyrec_profile_s"].items())
        lines.append(f"| `{row['family']}` | {row['routines']} | {row['compiled']} | {row['seconds']:.2f} s "
                     f"({100 * row['share']:.0f}%) | {row['seconds_compiled']:.2f} s | {prof} |")
    lines += ["", "## The high-level tree: a step's stages, the families, the top kernels", "",
              "Under each stage, what pyrec's plain Python reaches from the stage's routines: those the stage's "
              "families wrap, or with no family, `main.step`'s. The walk follows the calls and skips "
              "the routines the run never reaches. Per family it lists the routines that run as plain Python, and "
              "the kernels called from Python (top kernels), each heading a chain of kernels. [C] compiled (Numba), "
              "[P] plain Python, [C/P] both. In the package, each stage's line ends with what the stage does "
              "(`pyrec/model.py`, STAGES).", ""]
    for st in stages:
        routines = ", ".join(e.split(":")[1] for e in st["entries"]) or ("no pyrec routine" if st.get("note")
                                                                           else "main.step")
        what = f": {st['description']}" if st.get("description") else ""
        lines.append(f"- **{st['id']}. {st['title']}** ({routines}){what}")
        if not st["families"]:
            lines.append(f"  - ({st.get('note') or 'not reached in the 1 Msun run'})")
        for fam in st["families"]:
            prof = ", ".join(f"{n} {s:.2f} s" for n, s in fam["pyrec_profile_s"].items())
            lines.append(f"  - {_mark(fam['status'])} `{fam['family']}`" + (f" (pyrec: {prof})" if prof else ""))
            if fam["plain_routines"]:
                lines.append("    - [P] plain: " + ", ".join(k.split(":")[1] for k in fam["plain_routines"]))
            for top in fam["top_kernels"]:
                others = [f for f in top["families"] if f != fam["family"]]
                reach = f"; reaches {', '.join(others)}" if others else ""
                size = top["chain_size"]
                fell = f", {top['chain_in_python']} of them now Python" if top["chain_in_python"] and \
                    top["status"] == "plain" else ""
                lines.append(f"    - {_mark(top['status'])} `{top['kernel']}` from "
                             f"{', '.join(c.split(':')[-1] for c in top['from'])}: chain of {size} "
                             f"kernel{'s' if size > 1 else ''}{fell}{reach}")
    lines.append("")
    return lines


def _render_kernel(code: Code, node: dict, prefix: str, last: bool, lines: list[str]) -> None:
    branch = "`-- " if last else "|-- "
    seen = " (see above)" if node.get("seen") else ""
    if node.get("chain_size", 1) > 1:
        seen = f" (a chain of {node['chain_size']}; see `{node['family']}`)"
    lines.append(prefix + branch + _kernel_label(code, node["kernel"], node["status"]) + seen)
    children = node.get("calls", [])
    for i, child in enumerate(children):
        _render_kernel(code, child, prefix + ("    " if last else "|   "), i == len(children) - 1, lines)


def render_family(code: Code, tree: dict) -> list[str]:
    lines = [f"### `{tree['family']}`: {tree['description']}", ""]
    if tree["called_from"]:
        lines += [f"Kernels of other families that call this family's kernels: "
                  f"{', '.join('`' + q + '`' for q in tree['called_from'])}.", ""]
    lines.append("```text")
    for r in tree["routines"]:
        path_text = _time(r["seconds"]) if r["on_path"] else (
            (" (the family's default class: its compiled static methods)" if r["basis"] != "unassigned"
             else " (a compiled function of the package's own code, in no family)") if r.get("package")
            else " (not reached in the 1 Msun run)")
        calls = f", {r['ncalls']:,} calls" if r["ncalls"] else ""
        lines.append(f"{_mark(r['status'])} {r['routine']}{path_text}{calls}")
        for i, k in enumerate(r["kernels"]):
            _render_kernel(code, k, "", i == len(r["kernels"]) - 1, lines)
    lines += ["```", ""]
    return lines


def render_what_if(code: Code, w: dict) -> list[str]:
    fams = ", ".join(f"`{f}`" for f in w["plain"])
    s, sh = w["seconds"], w["shares"]
    lines = [f"## What if {fams} {'is' if len(w['plain']) == 1 else 'are'} plain Python", "",
             f"{len(w['fallback'])} of {len(code.kernels())} kernels would run as Python: "
             + (f"the family's static methods ({', '.join('`' + q + '`' for q in w['seeds'])}), "
                if code.package else "the family's own, ")
             + "and every kernel that calls one of them (a Numba kernel cannot call a plain function).", "",
             f"- The run's time (the Fortran's gprof self time, {s['total']:.2f} s sampled) in routines all of "
             f"whose kernels fall back: **{s['full']:.2f} s ({100 * sh['full']:.0f}%)**; in routines some of whose "
             f"kernels fall back: {s['part']:.2f} s ({100 * sh['part']:.0f}%); already plain Python today: "
             f"{s['plain_already']:.2f} s ({100 * sh['plain_already']:.0f}%).",
             ]
    if w["pyrec_profile_s"]:
        lines.append("- pyrec's warm-run profile for the routines affected: "
                     + ", ".join(f"{n} {v:.2f} s" for n, v in w["pyrec_profile_s"].items()) + ".")
    lines += ["", "### The chains that fall back (top kernels called from plain Python)", ""]
    for c in w["chains"]:
        others = [f for f in c["families_in_python"] if f not in w["plain"]]
        lines.append(f"- `{c['kernel']}` <{c['family']}>, from {', '.join('`' + x + '`' for x in c['from'])}: "
                     f"{len(c['kernels_in_python'])} kernels would run as Python"
                     + (f", those of {', '.join(others)} listed" if others else ""))
        for q in c["kernels_in_python"]:
            if code.family(q) not in w["plain"]:
                lines.append(f"  - `{q}` <{code.family(q)}>")
    lines += ["", "### Kernels still compiled, but now entered from Python", "",
              "Each call crosses from Python into Numba (Numba's dispatch and the arguments' unboxing: 0.2 to 9.5 us "
              "a crossing for the model iteration's kernels, docs/speed.md, One compiled chain per model "
              "iteration). The last column is the owner routine's "
              "calls in the Fortran run, from all its callers: an upper bound on the crossings, not a count.", "",
              "| Kernel | Family | Called by (now Python) | Owner's calls in the Fortran run |",
              "| --- | --- | --- | ---: |"]
    for c in w["crossings"]:
        n = c["owner_calls_in_fortran_run"]
        lines.append(f"| `{c['kernel']}` | {c['family']} | {', '.join('`' + x + '`' for x in c['called_by'])} | "
                     f"{n:,} |" if n else
                     f"| `{c['kernel']}` | {c['family']} | {', '.join('`' + x + '`' for x in c['called_by'])} | |")
    lines += ["", "### Routines affected", "",
              "All kernels in Python: " + ", ".join(f"`{k}`" for k in w["routines"]["full"]) + ".", "",
              "Some kernels in Python: " + (", ".join(f"`{k}`" for k in w["routines"]["part"]) or "none") + ".", ""]
    return lines


def render_plain_summary(code: Code, rows: list[dict]) -> list[str]:
    lines = ["## Each family in plain Python", "",
             "For each family alone: the static methods a plain family replaces (with no family, all "
             "the family's kernels), how many kernels would then run as "
             "Python (those and every kernel that reaches them), the chains entered from plain Python that fall "
             "back, the kernels still compiled but then entered from Python, and the Fortran run's time in routines "
             "all of whose kernels fall back. `compiled_tree.py --plain FAMILY` gives one family's full what-if.", "",
             f"| Family | {'Static methods replaced' if code.package else 'Its kernels'} | Kernels in Python | "
             f"Chains that fall back | Crossings | "
             "Fortran time in routines wholly in Python | pyrec's profile, routines affected |",
             "| --- | --- | ---: | --- | ---: | ---: | --- |"]
    for r in rows:
        if not r["seeds"]:
            lines.append(f"| `{r['family']}` | none: a stage family, plain Python that calls compiled kernels | 0 "
                         f"| none | 0 | | |")
            continue
        lines.append(f"| `{r['family']}` | {', '.join('`' + q + '`' for q in r['seeds'])} | {r['fallback']} | "
                     f"{', '.join('`' + q + '`' for q in r['chains']) or 'none'} | {r['crossings']} | "
                     f"{r['seconds_full']:.2f} s ({100 * r['share_full']:.0f}%) | "
                     + ", ".join(f"{n} {v:.2f} s" for n, v in r["pyrec_profile_s"].items()) + " |")
    lines.append("")
    return lines


def render_unassigned(code: Code) -> list[str]:
    lines = ["## Routines placed by hand, and those not placed", "",
             "The design page's table names the families' main files; the other files on the run's path were "
             "placed by hand (the reasons in `EXTRA_FILES`); those marked uncertain are for review.", ""]
    uncertain = sorted(k for k, r in code.routines.items() if r["on_path"] and "uncertain" in r["basis"])
    unassigned = sorted(k for k, r in code.routines.items() if r["on_path"] and r["family"] == "unassigned")
    lines.append("- Uncertain: " + (", ".join(f"`{k}` ({code.routines[k]['family']})" for k in uncertain)
                                    or "none") + ".")
    lines.append("- Not placed: " + (", ".join(f"`{k}`" for k in unassigned) or "none") + ".")
    if code.anomalies:
        lines += ["", "Surprises in the parsing:", ""] + [f"- {a}" for a in code.anomalies]
    missing = nrt_gaps(code)
    if missing:
        lines += ["", "Kernels called from a kernel compiled without reference counting (`_nrt=False`) that do not "
                  "set `_nrt=False` themselves (pyrec's rule: every kernel on such a chain sets it; a callee keeps "
                  "whichever version compiled first):", ""]
        lines += [f"- `{q}`, called by {', '.join('`' + c + '`' for c in callers)}" for q, callers in missing.items()]
    lines.append("")
    return lines


def nrt_gaps(code: Code) -> dict:
    """`kernel -> its no-NRT callers` for kernels without `_nrt=False` called by a kernel with it."""
    gaps = {}
    for q in code.kernels():
        f = code.funcs[q]
        if not f.nrt_free:
            continue
        for c in code.kernel_callees(q):
            if not code.funcs[c].nrt_free and not code.funcs[c].inline:
                gaps.setdefault(c, []).append(q)
    return dict(sorted(gaps.items()))


def _shown(path: Path | None) -> str:
    """A path as the outputs show it: relative to PROJECT where it lies inside it, else as given."""
    if path is None:
        return "none"
    try:
        return str(Path(path).resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def _jsonable(obj):
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(type(obj))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pyrec", type=Path, default=REPO, help="the repository, whose pyrec holds the modules")
    parser.add_argument("--callgraph", type=Path, default=PROJECT / "yrec-map" / "callgraph.json",
                        help="YREC's call graph (the map site's)")
    parser.add_argument("--path-csv", type=Path, default=PROJECT / "build" / "solar" / "path.csv",
                        help="the routines the 1 Msun run reaches, with gprof's self time (a working file of the "
                        "run, not part of the repository)")
    parser.add_argument("--profile", type=Path, default=None,
                        help="the file holding pyrec's profile, or profile_run.py's --json output (.json); default: "
                        "the repository's docs/speed.md (the warm run's profile, \"Where its ... s went\")")
    parser.add_argument("--profile-match", default='',
                        help="the text that starts the profile's line ('' for the speed files' form)")
    parser.add_argument("--package", type=Path, default=None,
                        help="the package's folder (pyrec/): its default families' static methods, bound into the "
                        "chains")
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--plain", action="append", default=[], help="a family to make plain (repeatable)")
    args = parser.parse_args()
    for fam in args.plain:
        if fam not in FAMILIES:
            parser.error(f"--plain: {fam} is not a family ({', '.join(FAMILIES)})")

    # Step 1: Read the inputs.
    global LAYOUT
    LAYOUT = ModuleDir(args.pyrec)
    if args.package is not None:
        args.package = PackageDir(args.package)
    code = Code(LAYOUT, json.loads(args.callgraph.read_text()), read_path(args.path_csv), args.package)
    profile = read_profile(args.profile or args.pyrec / "docs" / "speed.md", args.profile_match or None)

    # Step 2: The trees (with the what-if's fallback marked, if any).
    w = what_if(code, args.plain, profile) if args.plain else None
    fallback = set(w["fallback"]) if w else set()
    stages = high_level(code, profile, fallback, stages_from_package(args.package) if code.package else STAGES)
    per_family = plain_summary(code, profile) if not args.plain else []
    summary = family_summary(code, profile, fallback)
    families = [family_tree(code, fam, fallback) for fam in list(FAMILIES) + ["unassigned"]]
    families = [t for t in families if t["routines"]]

    # Step 3: Write Markdown and JSON.
    n_top = len(code.top_kernels())
    head = ["# What pyrec compiles, and what falls back to plain Python", "",
            f"Generated by `compiled_tree.py` from pyrec's code ({_shown(args.pyrec)}), YREC's call graph, the 1 Msun "
            f"run's path (`path.csv`), and pyrec's profile ({profile.get('source', 'none found')}, "
            f"{profile.get('total_s', 0):.1f} s inside Python). {len(code.kernels())} kernels, {n_top} of them "
            f"called from plain Python (top kernels)."
            + (f" The package ({_shown(args.package)}) scanned beside it: the chains call the default families' static "
               f"methods." if code.package else ""), ""]
    body = render_what_if(code, w) if w else []
    if code.package:
        body += ["## The families' bindings", "",
                 "The chains' globals (`families.py`, KERNELS) and the default family's static method each is bound "
                 "to in the generated chains:", ""]
        body += [f"- `{g}` -> `{q}` <{code.family(q) if q in code.funcs else '?'}>"
                 for g, q in code.bindings.items()] + [""]
    body += render_plain_summary(code, per_family) if per_family else []
    body += render_high_level(code, stages, summary, profile)
    body += ["## The families in detail", "",
             "Each routine (`file.f:routine`, its gprof self time and calls in the Fortran run), then its kernels: "
             "first those its Python calls, then those called only from kernels; under each kernel, the kernels "
             "it calls, any family (`<family>`). inline: `inline='always'`; no-NRT: `_nrt=False`.", ""]
    for t in families:
        body += render_family(code, t)
    body += render_unassigned(code)
    stem = "tree" if not args.plain else "plain-" + "-".join(args.plain)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{stem}.md").write_text(code.shown("\n".join(head + body)))
    data = {"inputs": {"pyrec": _shown(args.pyrec), "callgraph": _shown(args.callgraph),
                       "path_csv": _shown(args.path_csv), "profile": profile},
            "kernels": {q: {"line": code.funcs[q].line, "owner": code.funcs[q].owner, "family": code.family(q),
                            "inline": code.funcs[q].inline, "nrt_free": code.funcs[q].nrt_free,
                            "calls": code.kernel_callees(q)} for q in code.kernels()},
            "top_kernels": code.top_kernels(),
            "routines": {k: {kk: vv for kk, vv in r.items() if kk != "calls"}
                         for k, r in code.routines.items() if r["on_path"] or r["kernels"]},
            "bindings": code.bindings, "per_family_plain": per_family,
            "summary": summary, "nrt_gaps": nrt_gaps(code), "stages": stages, "families": families, "what_if": w,
            "anomalies": code.anomalies}
    (args.out / f"{stem}.json").write_text(json.dumps(data, indent=1, default=_jsonable))
    print(f"wrote {args.out / (stem + '.md')} and .json: {len(code.kernels())} kernels, {n_top} top kernels")


if __name__ == "__main__":
    main()
