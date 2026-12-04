"""Time a whole pyrec run by routine group, without a profiler's inflation of Python-heavy code.

cProfile adds a fixed cost to every Python call, so it overstates the parts made of many small calls (the output's
formatting: 50.7 s profiled against 39.8 s for the solar run; tests/results.md, Nov 15, 2026: the whole solar run).
This script instead wraps only the Fortran routines' Python functions (a few thousand calls each in the solar run)
with a perf_counter timer, installed at run time: Before the run starts, each routine's function is replaced by its
timed wrapper in its own module and in every pyrec module that holds a reference to it (`from pyrec.x import x`), so
that every caller in plain Python goes through the timer. Nothing in pyrec's files changes. Calls made inside Numba
kernels are not seen: Their time stays with the routine that called the kernel (the EOS inside coefft's kernel is
structure time).

The object-oriented version (pyrec_oop, the default path) holds its own references to pyrec's routines (`from
pyrec_oop.solver.crrect import crrect`, and class attributes such as `staticmethod(qatm)`): Unless `PYREC_FAMILIES=0`,
its model, driver, and bridge are imported before the timers go in, and every loaded pyrec_oop module's namespace and
classes are patched the same way (the family modules imported later take the timed functions from pyrec's modules, each
timed routine's module being loaded first), so that the routines it calls are timed too; its own Python has two groups,
`model (OOP)` (the Model's step, stages, and copy; the driver's kind-card loop and step) and `bridge (OOP)` (the State's
load, store, bind, and rebind) (Nov 19, 2026; first used on Nov 18, from a wrapper).

Times are exclusive: When a routine of one group calls a routine of another, the time of the call goes to the
callee's group (crrect's call of surfbc is envelope time; wrtout's call of gettau too). Numba's compiling and cache
loading (Dispatcher.compile, which loads from the disk cache or compiles) is a group of its own, and the seconds
spent compiling (Numba's "numba:compile" events, outermost only) are reported apart. `other` is the rest: main's
own lines, unwrapped helpers, and the interpreter's exit.

  # As the EXE of pyrec-map's bugcheck_run.sh, through a two-line wrapper (PYTHONPATH and NUMBA_CACHE_DIR set):
  #   exec python /path/to/pyrec/scripts/profile_run.py --out /abs/path/profile.md "$@"
  python scripts/profile_run.py --out profile.md NML1 NML2

The table (seconds, share of the run, calls, µs a call, by group, then the routines by seconds) goes to --out, and,
with --json, the numbers to a JSON file. The wrapper's own cost a call is measured at the start and the total
reported (the routines are called about 40,000 times in the solar run, a few tens of milliseconds).

Classes
-------
GroupTimer : The exclusive timers: a stack of the routines running, seconds and calls per routine.

Functions
---------
install : Wrap the routines of GROUPS, and Numba's Dispatcher.compile, in a GroupTimer.
wrapper_cost : The wrapper's cost a call, in seconds, measured on a no-op.
report : The table, as Markdown text.
main : The command line: install, run pyrec_oop.control.main.main(), write the table.

Constants
---------
GROUPS : The routines timed, by group: `module.function` (the pyrec module and the Fortran routine's function).
OOP_GROUPS : The object-oriented layer's own methods timed, by group: (module, class, methods, method prefix).
COMPILE : The group of Numba's compiling and cache loading.
OTHER : The group of what no wrapper covers.

"""

import argparse
import importlib
import json
import os
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

# The routines on the solar run's path (gcov; tests/results.md, Nov 14, 2026, The path), by group: the queue's groups,
# with the rezoning split from the structure, the starting model and the table readers counted as setup, and the
# writers as output (Nov 15, 2026); the settling of the test suite's diffusion cases, and op954d, the opacity's
# interpolation in Z (Nov 20, 2026).
GROUPS = {
    "eos": ["eqbound06.eqbound06", "eqrelv.eqrelv", "eqsaha.eqsaha", "eqscve.eqscve", "eqscvg.eqscvg",
            "eqstat.eqstat", "eqstat2.eqstat2", "esac06.esac06", "gmass06.gmass06", "mu.mu", "oeqos06.oeqos06",
            "quadeos06.quadeos06", "radsub06.radsub06", "rhoofp06.rhoofp06", "t6rinteos06.t6rinteos06"],
    "opacity": ["alex06tab.alex06tab", "condopacp.cinterp3", "condopacp.condopacp", "condopacp.hunt",
                "condopacpint.condopacpint", "getalex06.getalex06", "getopac.getopac", "getopal95.getopal95",
                "inter3.inter3", "interp.interp", "intrp2.intrp2", "op952d.op952d", "op953d.op953d",
                "op95xtab.op95xtab", "surfopac.surfopac", "op954d.op954d"],
    "envelope": ["bsstep.bsstep", "envint.envint", "gettau.gettau", "hra.hra", "kspline.kspline",
                 "ksplint.ksplint", "mmid.mmid", "qatm.qatm", "qenv.qenv", "ratext.ratext", "stitch.stitch",
                 "surfbc.surfbc", "tauintnew.tauintnew", "tpgrad.tpgrad"],
    "structure": ["coefft.coefft", "convec.convec", "crrect.crrect", "engeb.engeb", "hsolve.hsolve",
                  "hsubp.hsubp", "oversh.oversh", "ovrot.ovrot", "physic.physic", "reduce.reduce",
                  "slopes.safedivide", "viscos.viscos"],
    "rezoning": ["cases.cases", "choose.choose", "hpoint.hpoint", "meval.meval", "osplin.osplin",
                 "search.search", "slopes.slopes", "splinc.splinc", "spline.spline", "splintd2.splintd2"],
    "evolution": ["dburn.dburn", "deutrate.deutrate", "eqburn.eqburn", "htimer.htimer", "kemcom.kemcom",
                  "liburn.liburn", "liburn.safedivexp", "lirate88.lirate88", "massloss.massloss", "mix.mix",
                  "mixcz.mixcz", "ptime.ptime", "rates.rates", "simeqc.simeqc", "xtime.xtime"],
    "setup": ["cspline.cspline", "esac06.seteos06", "findsh.findsh", "getmodel2.getmodel2", "ll95tbl.ll95tbl",
              "op95ztab.op95ztab", "parmin.parmin", "rdzlaol.rdzlaol", "readalex06.readalex06",
              "readcoeos06.readcoeos06", "remap.remap", "rscale.rscale", "setscv.setscv",
              "setupopac.setupopac", "setups.setups", "starin.starin", "version.setversion",
              "zsulaol.zsulaol"],
    "diffusion": ["microdiff.microdiff", "microdiff_setup.microdiff_setup", "microdiff_mte.microdiff_mte",
                  "microdiff_run.microdiff_run", "microdiff_etm.microdiff_etm", "microdiff_cod.microdiff_cod",
                  "thdiff.thdiff", "lax_wendrof1.lax_wendrof1", "lax_wendrof2.lax_wendrof2",
                  "get_imp_diffco.get_imp_diffco", "tridiag_gs.tridiag_gs"],
    "output": ["putmodel2.putmodel2", "putstore.putstore", "wrthead.wrthead", "wrtlst.wrtlst",
               "wrtout.wrtout"],
}
OOP_GROUPS = {
    "model (OOP)": [("pyrec_oop.model", "Model", ["model", "copy"], "_stage_"),
                    ("pyrec_oop.driver", "YRECDriver", ["run_kind", "_step"], None)],
    "bridge (OOP)": [("pyrec_oop.bridge", "PyrecStorage", ["load", "store", "bind", "rebind"], None)],
}

COMPILE = "numba compile/load"  # Dispatcher.compile: the disk cache's loading, or compiling.
OTHER = "other"  # main's own lines, unwrapped helpers, and what no wrapper covers.
IMPORT = "import"  # Importing pyrec_oop.control.main (and with it Numba and every pyrec module).
N_CALIBRATE = 200_000  # Calls of a no-op to measure the wrapper's cost.


class GroupTimer:
    """The exclusive timers: a stack of the routines running, seconds and calls per routine.

    Attributes
    ----------
    group_of : dict[str, str]
        Each label's group.
    seconds : dict[str, float]
        Exclusive seconds per label (the time no callee's wrapper covers).
    calls : dict[str, int]
        Calls per label.
    entries : dict[str, int]
        Calls per group entered from another group (a group's calls in the table).
    compile_seconds : float
        Seconds in Numba's outermost "numba:compile" events.
    oop_patched : int
        The references to pyrec's routines replaced in pyrec_oop's modules and classes.

    Methods
    -------
    wrap : A timed wrapper of a function, under a label.
    start, stop : Enter and leave a label.

    """

    def __init__(self) -> None:
        self.group_of = {OTHER: OTHER}
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.entries = defaultdict(int)
        self.compile_seconds = 0.0
        self.oop_patched = 0
        self._stack = [OTHER]
        self._last = time.perf_counter()

    def start(self, label: str) -> None:
        """Enter a label: the time since the last switch goes to the label running."""
        now = time.perf_counter()
        top = self._stack[-1]
        self.seconds[top] += now - self._last
        self.calls[label] += 1
        if self.group_of[label] != self.group_of[top]:
            self.entries[self.group_of[label]] += 1
        self._stack.append(label)
        self._last = now

    def stop(self) -> None:
        """Leave the label running: the time since the last switch goes to it."""
        now = time.perf_counter()
        self.seconds[self._stack.pop()] += now - self._last
        self._last = now

    def wrap(self, fn: types.FunctionType, label: str, group: str):
        """A timed wrapper of a function, under a label of a group.

        Parameters
        ----------
        fn : function
            The function to time.
        label : str
            Its label (`module.function`).
        group : str
            Its group.

        Returns
        -------
        function
            The wrapper, which calls fn with the same arguments and returns what it returns.

        """

        self.group_of[label] = group
        start, stop = self.start, self.stop

        def timed(*args, **kwargs):
            start(label)
            try:
                return fn(*args, **kwargs)
            finally:
                stop()

        timed.__wrapped__ = fn
        timed.__name__ = fn.__name__
        timed.__doc__ = fn.__doc__
        return timed


def install(timer: GroupTimer) -> list[str]:
    """Wrap the routines of GROUPS, and Numba's Dispatcher.compile, in a GroupTimer.

    Each routine's function is replaced, by identity, in every loaded pyrec module's namespace that holds it, and,
    on the object-oriented path, in every loaded pyrec_oop module and its classes (functions and static methods);
    the OOP layer's own methods (OOP_GROUPS) are timed as groups of their own. Only plain Python functions are
    wrapped: A Numba dispatcher (a kernel) is left alone, since other kernels call it.

    Parameters
    ----------
    timer : GroupTimer
        The timers.

    Returns
    -------
    list[str]
        The labels not wrapped, each with the reason.

    """
    from pyrec_oop import layout  # where each YREC file's module is

    skipped = []
    oop = os.environ.get("PYREC_FAMILIES", "1") != "0"
    if oop:
        try:
            for name in ("pyrec_oop.model", "pyrec_oop.driver", "pyrec_oop.bridge"):
                importlib.import_module(name)
        except ImportError as err:
            oop = False
            skipped.append(f"pyrec_oop: {err}")
    for labels in GROUPS.values():  # a timed routine's module loaded now, so that a later import takes the wrapper
        for label in labels:
            try:
                importlib.import_module(layout.full(label.split(".")[0]))
            except ImportError:
                pass
    ours = set(layout.MODULES.values())  # the modules of YREC's files
    pyrec_modules = [m for name, m in sys.modules.items() if name in ours and m is not None]
    wrapped = {}  # id(original) -> its timed wrapper
    for group, labels in GROUPS.items():
        for label in labels:
            mod_name, fn_name = label.split(".")
            mod = sys.modules.get(layout.MODULES.get(mod_name, ""))
            fn = getattr(mod, fn_name, None) if mod is not None else None
            if not isinstance(fn, types.FunctionType):
                skipped.append(f"{label}: {'not found' if fn is None else type(fn).__name__}")
                continue
            timed = timer.wrap(fn, label, group)
            wrapped[id(fn)] = timed
            for m in pyrec_modules:
                for key, value in list(vars(m).items()):
                    if value is fn:
                        setattr(m, key, timed)
    if oop:
        timer.oop_patched = _install_oop(timer, wrapped)

    # Numba: Dispatcher.compile (load from the disk cache, or compile), and the compile events.
    try:
        from numba.core import dispatcher, event
    except ImportError:
        return skipped + ["numba: not installed"]
    timer.group_of[COMPILE] = COMPILE
    compile_orig = dispatcher.Dispatcher.compile

    def compile_timed(self, sig):
        timer.start(COMPILE)
        try:
            return compile_orig(self, sig)
        finally:
            timer.stop()

    dispatcher.Dispatcher.compile = compile_timed

    class CompileListener(event.Listener):
        """The seconds of Numba's outermost compile events."""

        depth, t0 = 0, 0.0

        def on_start(self, ev):
            if self.depth == 0:
                self.t0 = time.perf_counter()
            self.depth += 1

        def on_end(self, ev):
            self.depth -= 1
            if self.depth == 0:
                timer.compile_seconds += time.perf_counter() - self.t0

    event.register("numba:compile", CompileListener())
    return skipped


def _install_oop(timer: GroupTimer, wrapped: dict) -> int:
    """The object-oriented layer: pyrec's routines replaced by their timed wrappers in every loaded pyrec_oop module
    and class (functions and static methods), and the OOP layer's own methods (OOP_GROUPS) wrapped.

    Parameters
    ----------
    timer : GroupTimer
        The timers.
    wrapped : dict
        {id(original function): its timed wrapper}, from install().

    Returns
    -------
    int
        The references replaced.

    """

    patched = 0
    for name, m in list(sys.modules.items()):
        if not name.startswith("pyrec_oop.") or m is None:
            continue
        for key, value in list(vars(m).items()):
            if id(value) in wrapped:
                setattr(m, key, wrapped[id(value)])
                patched += 1
            elif isinstance(value, type) and value.__module__ == name:
                for ck, cv in list(vars(value).items()):
                    if isinstance(cv, staticmethod) and id(cv.__func__) in wrapped:
                        setattr(value, ck, staticmethod(wrapped[id(cv.__func__)]))
                        patched += 1
                    elif id(cv) in wrapped:
                        setattr(value, ck, wrapped[id(cv)])
                        patched += 1
    for group, specs in OOP_GROUPS.items():
        labels = GROUPS.setdefault(group, [])
        for mod, cls_name, names, prefix in specs:
            cls = getattr(sys.modules[mod], cls_name)
            for key, fn in list(vars(cls).items()):
                if isinstance(fn, types.FunctionType) and (key in names or (prefix and key.startswith(prefix))):
                    label = f"{cls_name}.{key}"
                    setattr(cls, key, timer.wrap(fn, label, group))
                    labels.append(label)
    return patched


def wrapper_cost() -> float:
    """The wrapper's cost a call, in seconds, measured on a no-op (the median of five rounds).

    Returns
    -------
    float
        Seconds a call of the wrapper adds.

    """

    def noop():
        return None

    timer = GroupTimer()
    timed = timer.wrap(noop, "noop", "calibrate")
    rounds = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(N_CALIBRATE):
            noop()
        t1 = time.perf_counter()
        for _ in range(N_CALIBRATE):
            timed()
        t2 = time.perf_counter()
        rounds.append(((t2 - t1) - (t1 - t0)) / N_CALIBRATE)
    return sorted(rounds)[2]


def report(timer: GroupTimer, total: float, import_s: float, cost: float, skipped: list[str]) -> tuple[str, dict]:
    """The table, as Markdown text, and its numbers.

    Parameters
    ----------
    timer : GroupTimer
        The timers after the run.
    total : float
        The run's seconds, from the import to the end (the wrapper's calibration before it excluded).
    import_s : float
        The import's seconds.
    cost : float
        The wrapper's cost a call (wrapper_cost()).
    skipped : list[str]
        The labels not wrapped (install()).

    Returns
    -------
    text : str
        The Markdown table.
    data : dict
        The numbers (groups, routines, totals).

    """

    groups = defaultdict(float)
    for label, sec in timer.seconds.items():
        groups[timer.group_of[label]] += sec
    groups[IMPORT] = import_s
    order = list(GROUPS) + [COMPILE, IMPORT, OTHER]
    n_calls = sum(c for lab, c in timer.calls.items() if timer.group_of[lab] in GROUPS)
    lines = [f"Whole run: {total:.2f} s (timers' sum {sum(groups.values()):.2f} s); Numba compiling "
             f"(outermost compile events) {timer.compile_seconds:.2f} s, within `{COMPILE}`; wrapper cost "
             f"{cost * 1e6:.2f} µs a call, {n_calls:,} timed calls, about {n_calls * cost:.3f} s in all.", "",
             "| Group | Seconds | Share | Calls (entries) | µs a call |", "| --- | ---: | ---: | ---: | ---: |"]
    for g in order:
        n = timer.entries.get(g, 0) if g in GROUPS or g == COMPILE else 0
        per = f"{groups[g] / n * 1e6:,.0f}" if n else ""
        lines.append(f"| {g} | {groups[g]:.2f} | {groups[g] / total:.1%} | {n:,} | {per} |")
    lines += ["", "| Routine | Group | Seconds (exclusive) | Calls | µs a call |", "| --- | --- | ---: | ---: | ---: |"]
    for label in sorted(timer.calls, key=lambda lab: -timer.seconds[lab]):
        if timer.group_of[label] not in GROUPS or timer.seconds[label] < 0.005:
            continue
        sec, n = timer.seconds[label], timer.calls[label]
        lines.append(f"| {label} | {timer.group_of[label]} | {sec:.3f} | {n:,} | {sec / n * 1e6:,.1f} |")
    if timer.oop_patched:
        lines += ["", f"The object-oriented path: {timer.oop_patched} references to pyrec's routines timed in "
                      "pyrec_oop's modules and classes."]
    if skipped:
        lines += ["", "Not wrapped: " + "; ".join(skipped) + "."]
    data = {"total": total, "compile_events": timer.compile_seconds, "wrapper_cost": cost,
            "oop_groups": [g for g in OOP_GROUPS if g in GROUPS], "oop_patched": timer.oop_patched,
            "groups": {g: {"seconds": groups[g], "entries": timer.entries.get(g, 0)} for g in order},
            "routines": {lab: {"group": timer.group_of[lab], "seconds": timer.seconds[lab],
                               "calls": timer.calls[lab]} for lab in timer.calls}}
    return "\n".join(lines) + "\n", data


def main(argv: list[str] | None = None) -> None:
    """The command line: install the timers, run pyrec_oop.control.main.main() on the namelists, write the table.

    Parameters
    ----------
    argv : list[str] or None
        The arguments (sys.argv[1:] when None): --out FILE, optional --json FILE, then NML1 NML2.

    """

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="the Markdown table's file")
    ap.add_argument("--json", type=Path, help="the numbers' file")
    ap.add_argument("nml", nargs=2, help="the run's two namelists, as pyrec_oop.control.main takes them")
    args = ap.parse_args(argv)
    cost = wrapper_cost()
    t_start = time.perf_counter()

    # Step 1: Import pyrec (Numba and every pyrec module), then install the timers.
    t0 = time.perf_counter()
    import pyrec_oop.control.main
    import_s = time.perf_counter() - t0
    timer = GroupTimer()
    skipped = install(timer)

    # Step 2: The run, as `python -m pyrec_oop.control.main NML1 NML2` (parmin reads sys.argv); it ends with STOP.
    sys.argv = ["pyrec_oop.control.main"] + args.nml
    status = 0
    try:
        pyrec_oop.control.main.main()
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else 0
    finally:
        timer.seconds[timer._stack[-1]] += time.perf_counter() - timer._last
        sys.stdout.flush()
        total = time.perf_counter() - t_start
        text, data = report(timer, total, import_s, cost, skipped)
        args.out.write_text(text)
        if args.json:
            args.json.write_text(json.dumps(data, indent=1))
    sys.exit(status)


if __name__ == "__main__":
    main()
