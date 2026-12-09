"""The files of pyrec's modules by name, for the scripts that read the code as files (precheck.py, compiled_tree.py,
...): a view of the package as one folder holding one module per YREC file, each under its file's name. Reads
pyrec/support/layout.py's table as text, so that nothing is imported.

`ModuleDir(repo)` answers as that folder would: `d / "eqstat.py"` is pyrec/_translated/eos/eqstat.py, `d / "eos.py"` a
family's default, pyrec/physics/eos.py, `d / "physics.py"` pyrec/physics/__init__.py, any other name the package's own
module of that name; `d.glob("*.py")` lists every module of the table (YREC's files, accel, and the hook); `d.parent`
is the repository.

The scripts name modules as in that folder: a module of the table as `pyrec.<stem>` (`pyrec.eqstat`), and a module of
the package's own as `own.<stem>` (OWN; `own.eos` for a family's default, `own.physics`, `own.model`), so that the two
are told apart (old_module, old_from).
"""

import ast
from pathlib import Path

FAMILIES = ("eos", "opacity", "atmosphere", "network", "convection", "diffusion", "rotation", "mass_loss", "solver",
            "timestep", "rezoner")
NUMERICS = ("solver", "timestep", "rezoner")
OWN = "own"  # the prefix of the package's own modules in the scripts' names
# The package's own modules that are not at its top, by stem.
PLACES = {"physics": "physics/__init__.py", "numerics": "numerics/__init__.py", "profiles": "physics/profiles.py",
          "composition": "physics/composition.py", "shear": "physics/shear.py", "bridge": "support/bridge.py",
          "gen": "support/gen.py", "layout": "support/layout.py"}


def own_path(package: Path, stem: str) -> Path:
    """The file of the package's own module `stem` (a family's default by the family's name)."""
    if stem in FAMILIES:
        return package / ("numerics" if stem in NUMERICS else "physics") / f"{stem}.py"
    return package / PLACES.get(stem, f"{stem}.py")


class ModuleDir:
    def __init__(self, repo: Path) -> None:
        self.parent = Path(repo)
        self.package = self.parent / "pyrec"
        tree = ast.parse((self.package / "support" / "layout.py").read_text())
        table = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "MODULES")
        self.modules = {k: v for k, v in ast.literal_eval(table).items()}
        self.stems = {v: k for k, v in self.modules.items()}
        self.own = {f"pyrec.{p[:-3].replace('/', '.').removesuffix('.__init__')}": s for s, p in PLACES.items()}
        self.own.update({f"pyrec.{'numerics' if f in NUMERICS else 'physics'}.{f}": f for f in FAMILIES})

    def path(self, stem: str) -> Path:
        if stem in self.modules:
            return self.parent.joinpath(*self.modules[stem].split(".")).with_suffix(".py")
        return own_path(self.package, stem)

    def __truediv__(self, name: str) -> Path:
        return self.path(name[:-3]) if name.endswith(".py") else self.package / name

    def glob(self, pattern: str) -> list[Path]:
        if pattern != "*.py":
            raise ValueError(f"ModuleDir.glob: only '*.py', not {pattern!r}")
        return sorted(self.path(s) for s in self.modules)

    def exists(self) -> bool:
        return self.package.exists()

    def __fspath__(self) -> str:
        return str(self.package)

    def __str__(self) -> str:
        return str(self.package)

    def package_sources(self) -> list[tuple[Path, str]]:
        """The package's own modules, each with its stem as the scripts name it: the families' defaults by their
        family (`eos`), physics/__init__.py as `physics`, numerics/__init__.py as `numerics`, the rest by their
        file's stem; not the modules of the table."""
        out = [(own_path(self.package, s), s) for s in (*FAMILIES, *PLACES) if s not in self.modules]
        out += [(p, p.stem) for p in sorted(self.package.glob("*.py")) if p.stem not in self.modules]
        return sorted(out, key=lambda x: x[1])

    def old_module(self, dotted: str) -> str:
        """A module's name as the scripts name it: `pyrec._translated.eos.eqstat` -> `pyrec.eqstat` (a module of
        the table), `pyrec.physics.eos` -> `own.eos`, `pyrec.model` -> `own.model`, `pyrec` -> `own`; any other name
        as it is."""
        parts = dotted.split(".")
        if parts[0] != "pyrec":
            return dotted
        if dotted in self.stems:
            return "pyrec." + self.stems[dotted]
        if dotted in self.own:
            return f"{OWN}.{self.own[dotted]}"
        if len(parts) <= 2:
            return ".".join([OWN, *parts[1:]])
        return dotted

    def old_from(self, base: str, name: str) -> str:
        """The module of `from BASE import NAME` as the scripts name it: `pyrec` where NAME is a module of the table
        in BASE (`from pyrec._translated.eos import eqstat_mod`), OWN where it is one of the package's own modules,
        otherwise BASE's name (old_module)."""
        if self.modules.get(name) == f"{base}.{name}":
            return "pyrec"
        if f"{base}.{name}" in self.own:  # one of the package's own modules (`from pyrec.support import gen`)
            return OWN
        return self.old_module(base)


class PackageDir:
    """The package's own modules by name, for the scripts that read them as files: `d / "eos.py"` is the family's
    default, pyrec/physics/eos.py; `d / "physics.py"` is pyrec/physics/__init__.py; any other name the module of that
    name (own_path)."""

    def __init__(self, package: Path) -> None:
        self.package = Path(package)

    def __truediv__(self, name: str) -> Path:
        return own_path(self.package, name[:-3]) if name.endswith(".py") else self.package / name

    def __fspath__(self) -> str:
        return str(self.package)

    def __str__(self) -> str:
        return str(self.package)
