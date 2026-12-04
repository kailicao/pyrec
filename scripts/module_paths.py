"""The files of pyrec_oop's modules by name, for the scripts that read the code as files (precheck.py,
compiled_tree.py, ...): a stand-in for the folder that held one module per YREC file before the modules moved into
pyrec_oop's folders (Dec 3, 2026). Reads pyrec_oop/layout.py's table as text, so that nothing is imported.

`ModuleDir(repo)` answers as that folder did: `d / "eqstat.py"` is pyrec_oop/eos/eqstat.py, `d / "eos.py"` a family's
default, pyrec_oop/eos/default.py, any other name pyrec_oop/<name>; `d.glob("*.py")` lists every module of YREC's
files; `d.parent` is the repository.
"""

import ast
from pathlib import Path

FAMILIES = ("eos", "opacity", "atmosphere", "network", "convection", "diffusion", "rotation", "mass_loss", "solver",
            "timestep", "rezoner")


class ModuleDir:
    def __init__(self, repo: Path) -> None:
        self.parent = Path(repo)
        self.package = self.parent / "pyrec_oop"
        tree = ast.parse((self.package / "layout.py").read_text())
        table = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "MODULES")
        self.modules = {k: v for k, v in ast.literal_eval(table).items()}

    def path(self, stem: str) -> Path:
        if stem in self.modules:
            return self.parent.joinpath(*self.modules[stem].split(".")).with_suffix(".py")
        if stem in FAMILIES:
            return self.package / stem / "default.py"
        return self.package / f"{stem}.py"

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

    def oop_sources(self) -> list[tuple[Path, str]]:
        """pyrec_oop's own modules, each with its name as it was before the move: the families' defaults by their
        family (`eos`), the rest by their file's stem; not the modules of YREC's files."""
        out = [(self.package / f / "default.py", f) for f in FAMILIES]
        out += [(p, p.stem) for p in sorted(self.package.glob("*.py")) if p.stem not in self.modules]
        return sorted(out, key=lambda x: x[1])

    def old_module(self, dotted: str) -> str:
        """A module's name as it was before the move: `pyrec_oop.eos.eqstat` -> `pyrec.eqstat`, `pyrec_oop.eos.default`
        -> `pyrec_oop.eos`; any other name as it is."""
        parts = dotted.split(".")
        if parts[0] != "pyrec_oop":
            return dotted
        if len(parts) == 3 and parts[2] == "default" and parts[1] in FAMILIES:
            return "pyrec_oop." + parts[1]
        if self.modules.get(parts[-1]) == dotted:
            return "pyrec." + parts[-1]
        return dotted

    def old_from(self, base: str, name: str) -> str:
        """The module of `from BASE import NAME` as it was before the move: `pyrec` where NAME is the module of a
        YREC file in BASE (`from pyrec_oop.eos import eqstat_mod` was `from pyrec import eqstat_mod`)."""
        if self.modules.get(name) == f"{base}.{name}":
            return "pyrec"
        return self.old_module(base)


class OopDir:
    """pyrec_oop's folder as it was before the move, for the scripts that read its own modules by name: `d / "eos.py"`
    is the family's default, pyrec_oop/eos/default.py; any other name pyrec_oop/<name>."""

    def __init__(self, package: Path) -> None:
        self.package = Path(package)

    def __truediv__(self, name: str) -> Path:
        stem = name[:-3] if name.endswith(".py") else None
        return self.package / stem / "default.py" if stem in FAMILIES else self.package / name

    def __fspath__(self) -> str:
        return str(self.package)

    def __str__(self) -> str:
        return str(self.package)
