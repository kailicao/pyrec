"""Clear the Numba disk-cache entries that an edit of pyrec has made stale.

Numba invalidates a cached kernel when its own source file changes, not when a kernel it calls from another file
changes: The caller keeps the old callee compiled in (tests/results.md, Nov 15, 2026: the envelope compiled end to
end). After an edit, this script deletes the cache entries of the edited modules and of every pyrec module that
imports them, directly or through other pyrec modules, so that those kernels compile again on their next call. The
import graph is read statically from the package's sources (nothing is imported).

Numba names a cache entry after the module's file and the function: `<stem>.<qualname>-<line>.py313.nbi` (the
index) and `<stem>.<qualname>-<line>.py313.<k>.nbc` (the compiled overloads), in a folder `<folder>_<hash>` of the
cache directory (one per source folder: `eos_<hash>`, ...). An entry belongs to the module whose file stem is the text
before its first dot.

  python scripts/clear_cache.py libmvec ratext --dry-run   # the edited modules, by name or path
  python scripts/clear_cache.py --changed --dry-run        # the modules whose entries are older than a source
  python scripts/clear_cache.py --changed                  # delete them

--changed selects each module with entries in the cache whose own source, or the source of a pyrec module it imports
(directly or not), is newer than its oldest entry. This covers an edit made before or after a run that recompiled the
edited file's own kernels (that run leaves its importers' entries older than the edit).

Functions
---------
import_graph : Each pyrec module's pyrec imports, from the package's sources.
importers : The modules that import any of the given ones, directly or transitively, with the given ones.
dependencies : The modules each module imports, directly or transitively.
cache_entries : The cache entry files of each module, under its folder's folders of a cache directory.
changed_modules : The modules whose entries are older than their own source or a dependency's (--changed).
main : The command line.

Constants
---------
PACKAGE : The modules of YREC's files, in pyrec_oop's folders (module_paths.ModuleDir).
DEFAULT_CACHE : The cache directory when NUMBA_CACHE_DIR is not set (build/numba-cache in the project folder).

"""

import argparse
import ast
import os
import sys
from collections import defaultdict
from pathlib import Path

from module_paths import ModuleDir

PACKAGE = ModuleDir(Path(__file__).resolve().parent.parent)  # the modules of YREC's files, in pyrec_oop's folders
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "build" / "numba-cache"  # The project's shared cache.
PACKAGE_NAME = "pyrec"  # The modules' package as the imports name it once translated (ModuleDir.old_from).
ENTRY_SUFFIXES = (".nbi", ".nbc")  # Numba's index and compiled-overload files.


def import_graph(package: Path = PACKAGE) -> dict[str, set[str]]:
    """Each pyrec module's pyrec imports, read from the package's sources.

    Every import statement counts, at module level or inside a function (pyrec imports some modules lazily):
    `import pyrec.x`, `from pyrec import x`, `from pyrec.x import y`, and the relative forms `from . import x` and
    `from .x import y`.

    Parameters
    ----------
    package : Path
        The package's folder.

    Returns
    -------
    dict[str, set[str]]
        For each module stem in the package, the stems of the package's modules it imports (itself excluded).

    """

    stems = {p.stem for p in package.glob("*.py")}
    graph = {}
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        deps = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = package.old_module(alias.name).split(".")
                    if parts[0] == PACKAGE_NAME and len(parts) > 1:
                        deps.add(parts[1])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:  # each name translated: from pyrec_oop.eos import eqstat_mod was from pyrec
                    mod = package.old_from(node.module or "", alias.name)
                    parts = mod.split(".") if mod else []
                    if node.level == 0 and (not parts or parts[0] != PACKAGE_NAME):
                        continue  # Outside pyrec.
                    if node.level == 0:
                        parts = parts[1:]
                    deps.add(parts[0] if parts else alias.name)  # from pyrec.x import y; from pyrec import x
        graph[path.stem] = {d for d in deps if d in stems and d != path.stem}
    return graph


def importers(graph: dict[str, set[str]], modules: set[str]) -> set[str]:
    """The modules that import any of the given ones, directly or transitively, with the given ones.

    Parameters
    ----------
    graph : dict[str, set[str]]
        The import graph (import_graph()).
    modules : set[str]
        The edited modules' stems.

    Returns
    -------
    set[str]
        The given modules and every module that reaches one of them through imports.

    """

    reverse = defaultdict(set)
    for mod, deps in graph.items():
        for dep in deps:
            reverse[dep].add(mod)
    found, todo = set(modules), list(modules)
    while todo:
        for mod in reverse[todo.pop()]:
            if mod not in found:
                found.add(mod)
                todo.append(mod)
    return found


def dependencies(graph: dict[str, set[str]]) -> dict[str, set[str]]:
    """The modules each module imports, directly or transitively.

    Parameters
    ----------
    graph : dict[str, set[str]]
        The import graph (import_graph()).

    Returns
    -------
    dict[str, set[str]]
        For each module, the closure of its imports (itself excluded).

    """

    closure = {}
    for mod in graph:
        found, todo = set(), list(graph[mod])
        while todo:
            dep = todo.pop()
            if dep not in found:
                found.add(dep)
                todo.extend(graph.get(dep, ()))
        found.discard(mod)
        closure[mod] = found
    return closure


def cache_entries(cache_dir: Path) -> dict[str, list[Path]]:
    """The cache entry files of each module, under the cache directory's folders of the modules' folders.

    Parameters
    ----------
    cache_dir : Path
        The Numba cache directory (NUMBA_CACHE_DIR).

    Returns
    -------
    dict[str, list[Path]]
        For each module stem with entries, its .nbi and .nbc files, sorted.

    """

    entries = defaultdict(list)
    folders = sorted({p.parent.name for p in PACKAGE.glob("*.py")})  # Numba's folder per source folder: eos_<hash>
    for folder in sorted(f for name in folders for f in cache_dir.glob(name + "_*")):
        for path in folder.iterdir():
            if path.suffix in ENTRY_SUFFIXES:
                entries[path.name.split(".", 1)[0]].append(path)
    return {mod: sorted(paths) for mod, paths in entries.items()}


def changed_modules(graph: dict[str, set[str]], entries: dict[str, list[Path]],
                    package: Path = PACKAGE) -> dict[str, list[str]]:
    """The modules whose cache entries are older than their own source or a dependency's (--changed).

    Parameters
    ----------
    graph : dict[str, set[str]]
        The import graph (import_graph()).
    entries : dict[str, list[Path]]
        The cache entries (cache_entries()).
    package : Path
        The package's folder.

    Returns
    -------
    dict[str, list[str]]
        For each stale module, the modules (itself and its dependencies) whose source is newer than its oldest
        entry.

    """

    deps = dependencies(graph)
    mtime = {mod: (package / f"{mod}.py").stat().st_mtime for mod in graph}
    stale = {}
    for mod, paths in entries.items():
        if mod not in graph:
            continue  # An entry of a file no longer in the package; left alone.
        oldest = min(p.stat().st_mtime for p in paths)
        newer = sorted(m for m in {mod} | deps[mod] if mtime[m] > oldest)
        if newer:
            stale[mod] = newer
    return stale


def main(argv: list[str] | None = None) -> int:
    """The command line (see the module's docstring).

    Parameters
    ----------
    argv : list[str] or None
        The arguments (sys.argv[1:] when None).

    Returns
    -------
    int
        The exit status: 0, or 2 for a module not in the package.

    """

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("modules", nargs="*",
                    help="edited modules, by name (libmvec) or path (pyrec_oop/utilities/libmvec.py)")
    ap.add_argument("--changed", action="store_true",
                    help="select the modules whose entries are older than their own or a dependency's source")
    ap.add_argument("--cache-dir", type=Path,
                    default=Path(os.environ.get("NUMBA_CACHE_DIR") or DEFAULT_CACHE),
                    help="the cache directory (default: NUMBA_CACHE_DIR, else build/numba-cache)")
    ap.add_argument("--package", type=Path, default=PACKAGE, help="the package's folder (for tests)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be deleted, delete nothing")
    args = ap.parse_args(argv)
    if not args.modules and not args.changed:
        ap.error("give edited modules, or --changed")

    # Step 1: The import graph and the cache's entries.
    graph = import_graph(args.package)
    entries = cache_entries(args.cache_dir) if args.cache_dir.is_dir() else {}

    # Step 2: The modules to clear: the edited ones' importers, and the stale ones.
    edited = {Path(m).stem for m in args.modules}
    unknown = sorted(edited - set(graph))
    if unknown:
        print(f"not in {args.package}: {', '.join(unknown)}", file=sys.stderr)
        return 2
    selected = importers(graph, edited)
    deps = dependencies(graph)
    reasons = {mod: "imports " + ", ".join(sorted(edited & ({mod} | deps[mod])))
               for mod in selected}
    if args.changed:
        for mod, newer in changed_modules(graph, entries, args.package).items():
            selected.add(mod)
            reasons[mod] = "older than the source of " + ", ".join(newer)

    # Step 3: Delete (or list) the selected modules' entries.
    n_files = 0
    for mod in sorted(selected):
        paths = entries.get(mod, [])
        if not paths:
            continue  # No kernels cached (plain module, or not yet compiled).
        n_files += len(paths)
        print(f"{mod}: {len(paths)} files ({reasons[mod]})")
        if not args.dry_run:
            for path in paths:
                path.unlink()
    verb = "would delete" if args.dry_run else "deleted"
    n_mods = sum(1 for m in selected if entries.get(m))
    print(f"{verb} {n_files} files of {n_mods} modules in {args.cache_dir}"
          f" ({len(selected)} modules selected, {len(selected) - n_mods} with no entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
