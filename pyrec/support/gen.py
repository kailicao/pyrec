"""Generated chains: compiled chains that call the installed families' kernels, cached on disk across processes.

Two forms:

- make_chain(body, bindings): one function, written as plain Python with its kernels as parameters (pyrec's own
  loops, such as the opacity family's evaluation on a grid).
- make_chains(chains, bindings): a chain of existing kernels spread over modules (the translated code's: coefft's
  loop, the envelope's), each naming a family's kernel as a module global (`opacity_point`). For each module, a
  generated module copies the module's namespace, binds the globals to the families' kernels, imports the generated
  callees from the generated modules before it, and redefines the chain's kernels from their own source (decorators
  kept), so that they compile against the new bindings; the rest of the module (its other kernels, its constants) is
  shared.

A generated file is rewritten only when its text changes (Numba's cache checks the file's time stamp); its text
holds a SHA-1 of the sources it depends on (_reach: the files of every kernel the chain calls, directly or through
other kernels, and of the modules their global names come from; pyrec's and the user's), so that an edit in them
recompiles the chain
(Numba's own cache does not see a callee's change), and an edit elsewhere does not. The files go in
$NUMBA_CACHE_DIR/generated (else in the user's cache folder, ~/.cache/pyrec/generated). When a bound kernel is plain
Python (not a Numba dispatcher), the chain is generated without its decorators and runs as Python, with a
PlainFamilyWarning.

A bound kernel that is itself one of the chain's kernels (the default atmosphere's integrands are
qatm's and qenv's kernels, which call the opacity and the convection) is bound to its generated copy, in the modules
after its own, so that the families it calls stay routed.

Functions
---------
is_compiled : Whether a kernel is a Numba dispatcher.
make_chain : One function with its kernel parameters bound.
make_chains : A chain of kernels over modules, its kernel globals bound.

"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib
import inspect
import os
import site
import sys
import sysconfig
import textwrap
import warnings
from types import SimpleNamespace

from pyrec.family import PlainFamilyWarning

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)  # the package's folder (this file is in pyrec/support/)


def gen_dir() -> str:
    """Where the generated modules go (on sys.path once used)."""
    base = os.environ.get("NUMBA_CACHE_DIR")
    if base:
        d = os.path.join(base, "generated")
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(cache, "pyrec", "generated")
    os.makedirs(d, exist_ok=True)
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def is_compiled(f) -> bool:
    """True for a Numba dispatcher (a compiled kernel), False for a plain Python callable."""
    try:
        from numba.core.registry import CPUDispatcher
    except ImportError:
        return False
    return isinstance(f, CPUDispatcher)


def _ref(f) -> tuple[str, str, str]:
    """(module, qualname, source file) of a dispatcher or function defined at module level or in a module-level
    class."""
    f = getattr(f, "py_func", f)
    if f.__module__ == "__main__" or "<locals>" in f.__qualname__:
        raise ValueError(f"{f.__qualname__}: a kernel must be importable by name (a module-level function or class "
                         "of an imported module), not defined in __main__ or a function")
    return f.__module__, f.__qualname__, inspect.getsourcefile(f)


def _binding_lines(bindings: dict) -> list[str]:
    lines = []
    for name, kernel in bindings.items():
        mod, qual, _ = _ref(kernel)
        top, _, rest = qual.partition(".")
        alias = f"_{name}_{top}"
        lines.append(f"from {mod} import {top} as {alias}")
        lines.append(f"{name} = {alias}{'.' + rest if rest else ''}")
    return lines


def _digest(paths) -> str:
    """SHA-1 of the files' contents, by their real paths (a package reached through a symlink and directly must give
    the same digest, or two processes would rewrite the generated file in turn and recompile it)."""
    h = hashlib.sha1()
    for p in sorted({os.path.realpath(q) for q in paths}):
        h.update(p.encode())
        with open(p, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def _code_names(code) -> set:
    names = set(code.co_names)
    for c in code.co_consts:
        if inspect.iscode(c):
            names |= _code_names(c)
    return names


@functools.cache
def _imports_from(path: str) -> dict[str, str | None]:
    """{name: the module it is imported from} for a file's top-level `from M import name [as name]` (absolute or
    relative), the first statement for a name winning; parsed once a process."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    pkg = os.path.basename(os.path.dirname(path))
    out: dict[str, str | None] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = ".".join([pkg] + ([node.module] if node.module else [])) if node.level else node.module
            for a in node.names:
                out.setdefault(a.asname or a.name, mod)
    return out


def _import_source(path: str, name: str) -> str | None:
    """The module a file takes the global `name` from (`from M import name [as name]`, absolute or relative), or
    None."""
    return _imports_from(path).get(name)


def _library_folders() -> tuple[str, ...]:
    """The folders of installed libraries and of Python's own, whose files a chain is not checked against."""
    folders = {sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")}
    folders |= {site.getusersitepackages(), *site.getsitepackages()}
    return tuple(os.path.realpath(f) + os.sep for f in folders if f)


def _compile_here(kernel) -> None:
    """A user's compiled function taken from this process's source, never from Numba's cache: The cache follows the
    function's own file alone, so it would give the code compiled before an edit in another file the function reads (a
    constant, say). The chain that calls it is cached, so this costs nothing until the chain is compiled again."""
    from numba.core.caching import NullCache
    if not isinstance(kernel._cache, NullCache):
        kernel._cache = NullCache()
        if kernel.stats.cache_hits:              # already loaded from the cache, by a call before the chain
            kernel.recompile()


def _reach(kernels) -> list[str]:
    """The source files a compiled chain depends on: those of the kernels, of every function they call through a
    global name (Numba compiles a callee's code into its caller), and of the modules their other global names come
    from (a module, or a value imported from one, which Numba freezes into the code as a constant); followed through
    the modules that import a name in turn. A user's files count as pyrec's own do, so that a family's kernel that was
    edited is compiled again; installed libraries' files do not, unless a kernel itself comes from one (its folder)."""
    root = _PKG + os.sep  # the package's folder
    kernels = list(kernels)
    folders = {os.path.dirname(os.path.realpath(_ref(k)[2])) + os.sep for k in kernels}
    folders.add(os.path.realpath(root) + os.sep)
    own, libraries = tuple(folders), _library_folders()

    def ours(path):
        if not path or not path.endswith(".py"):
            return False
        path = os.path.realpath(path)
        return path.startswith(own) or not path.startswith(libraries)

    files, seen, todo = set(), set(), list(kernels)
    while todo:
        k = todo.pop()
        f = getattr(k, "py_func", k)
        if not inspect.isfunction(f) or f in seen:
            continue
        seen.add(f)
        path = inspect.getsourcefile(f)
        if not ours(path):
            continue
        files.add(path)
        if is_compiled(k) and not os.path.realpath(path).startswith((os.path.realpath(root) + os.sep, *libraries)):
            _compile_here(k)
        g = f.__globals__
        for n in _code_names(f.__code__):
            v = g.get(n)
            if v is None:
                continue
            if is_compiled(v) or inspect.isfunction(v):
                todo.append(v)
            elif inspect.ismodule(v):
                if ours(getattr(v, "__file__", None)):
                    files.add(v.__file__)
            else:
                src = path
                for _ in range(8):  # a name imported in turn from module to module
                    mod = _import_source(src, n)
                    src = getattr(sys.modules.get(mod), "__file__", None) if mod else None
                    if not ours(src):
                        break
                    files.add(src)
    # how every kernel compiles (the generated files import it)
    files.add(os.path.join(root, "support", "accel.py"))
    return sorted(files)


def _key(bindings: dict, plain: bool) -> str:
    txt = "|".join(f"{n}={'.'.join(_ref(k)[:2])}" for n, k in bindings.items())
    names = "_".join(_ref(k)[1].split(".")[0] for k in bindings.values())
    return f"{names}_{hashlib.sha1(txt.encode()).hexdigest()[:8]}{'_plain' if plain else ''}"


def _write(path: str, text: str) -> None:
    old = None
    if os.path.exists(path):
        with open(path) as fh:
            old = fh.read()
    if old != text:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)


def _source(f, plain: bool) -> str:
    """A function's source, dedented; without its decorators when plain."""
    src = textwrap.dedent(inspect.getsource(getattr(f, "py_func", f)))
    if not plain:
        return src
    tree = ast.parse(src)
    tree.body[0].decorator_list = []
    return ast.unparse(tree)


def _warn_plain(what: str, bindings: dict) -> None:
    slow = [getattr(k, '__qualname__', repr(k)) for k in bindings.values() if not is_compiled(k)]
    warnings.warn(f"{what}: plain-Python family kernels ({', '.join(slow)}); the chain runs as Python (much slower)",
                  PlainFamilyWarning, stacklevel=3)


def make_chain(body, bindings: dict, options: str = "_nrt=False"):
    """The function `body` with its parameters named in `bindings` (name -> kernel) bound to those kernels: compiled
    (@njit(cache=True), pyrec's options) when every kernel is, else plain Python with a warning. It takes the body's
    other arguments, in order."""
    plain = not all(map(is_compiled, bindings.values()))
    if plain:
        _warn_plain(body.__name__, bindings)
    src = textwrap.dedent(inspect.getsource(body))
    tree = ast.parse(src)
    fn = tree.body[0]
    fn.decorator_list = []
    fn.name = "chain"
    fn.args.args = [a for a in fn.args.args if a.arg not in bindings]
    bmod, bqual, bpath = _ref(body)
    digest = _digest([bpath] + _reach(bindings.values()))
    head = [f"# Generated by pyrec.support.gen.make_chain from {bmod}.{bqual}; do not edit.", f"# sources: {digest}",
            "import importlib as _importlib", f"_src = _importlib.import_module({bmod!r})",
            "globals().update({k: v for k, v in vars(_src).items() if not (k.startswith('__') and k.endswith('__'))})",
            "from pyrec.support import accel", *_binding_lines(bindings), "", ""]
    deco = "" if plain else f"@accel.njit({options})\n"
    text = "\n".join(head) + deco + ast.unparse(fn) + "\n"
    modname = f"_gen_{bqual.replace('.', '_')}__{_key(bindings, plain)}"
    _write(os.path.join(gen_dir(), modname + ".py"), text)
    importlib.invalidate_caches()
    return importlib.import_module(modname).chain


def make_chains(chains, bindings: dict) -> SimpleNamespace:
    """Generate a chain of kernels over modules with the global names in `bindings` (name -> kernel) bound.

    Parameters
    ----------
    chains : sequence of (module name, tuple of function names)
        The chain's modules, callees first, and the kernels in each on a path to a bound name.
    bindings : dict of str to callable
        Global name in the chain modules -> the kernel to bind (a family's static method).

    Returns
    -------
    SimpleNamespace
        The generated kernels by name.

    """
    plain = not all(map(is_compiled, bindings.values()))
    if plain:
        _warn_plain("the generated chains", bindings)
    key = _key(bindings, plain) if not plain else "plain"
    kernels = [getattr(importlib.import_module(mod), n) for mod, names in chains for n in names]
    digest = _digest(_reach(kernels + ([] if plain else list(bindings.values()))))
    home = {n: f"_gen_{mod.rsplit('.', 1)[-1]}__{key}" for mod, names in chains for n in names}
    order = {mod: i for i, (mod, _) in enumerate(chains)}
    # The bindings whose kernel is one of the chain's kernels -> (its module's index, its name).
    member = {}
    for n, k in bindings.items():
        kmod, kqual, _ = _ref(k)
        if kmod in order and kqual in dict(chains)[kmod]:
            member[n] = (order[kmod], kqual)
    outside = {n: k for n, k in bindings.items() if n not in member}
    d = gen_dir()
    for mod, names in chains:
        src_mod = importlib.import_module(mod)
        gen_name = home[names[0]]
        member_lines = [f"from {home[q]} import {q} as _{n}_{q}\n{n} = _{n}_{q}" for n, (i, q) in member.items()
                        if i < order[mod]]
        lines = ["from __future__ import annotations",
                 f"# Generated by pyrec.support.gen.make_chains from {mod} ({', '.join(names)}); do not edit.",
                 f"# sources: {digest}",
                 "import importlib as _importlib",
                 f"_src = _importlib.import_module({mod!r})",
                 "globals().update({k: v for k, v in vars(_src).items() "
                 "if not (k.startswith('__') and k.endswith('__'))})",
                 "# The families' kernels" + (" (plain: set by make_chains after the import)" if plain else ""),
                 *([f"{n} = None" for n in outside] if plain else _binding_lines(outside)),
                 *(["# The families' kernels that are the chain's own (their generated copies)"] + member_lines
                   if member_lines else [])]
        callees = sorted(n for n in vars(src_mod) if n in home and home[n] != gen_name)
        if callees:
            lines.append("# The chain's kernels from the modules before")
            lines += [f"from {home[n]} import {n}" for n in callees]
        lines += ["", ""]
        body = "\n\n".join(_source(getattr(src_mod, n), plain) for n in names)
        _write(os.path.join(d, gen_name + ".py"), "\n".join(lines) + body + "\n")
    importlib.invalidate_caches()
    ns = {}
    for mod, names in chains:
        g = importlib.import_module(home[names[0]])
        if plain:      # a plain kernel need not be importable by name; plain functions read globals at each call
            for n, k in outside.items():
                setattr(g, n, k)
        ns.update({n: getattr(g, n) for n in names})
    return SimpleNamespace(**ns)
