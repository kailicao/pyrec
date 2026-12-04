"""The OOP version's names, descriptive name to YREC's, exported for the design pages.

Reads State's field metadata (`pyrec_oop.state`, imported: it needs NumPy only) and every family module's `NAMES`
table (parsed with `ast`, not imported, so that no pyrec module or Numba is loaded), and writes:

- `names-state.md`: State's fields, one row each (the table for `state.md`);
- `names-families.md`: one table per family module (the tables for `names.md`);
- `names.json`: both, for tools.

YREC's names are written in lower case, as the translated routines write them; words in a note (SAVE) stay.

  python scripts/export_names.py --out OUT          # from the repository (--oop: another pyrec_oop/)

Functions
---------
family_names : One module's NAMES table, parsed.
state_rows : State's fields, as name_table gives them.
main : The command line.

"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

from module_paths import OopDir  # a family's module, pyrec_oop/<family>/default.py

# The family modules, in the design pages' order, with their family and default class (if any).
MODULES = [
    ("eos", "eos", "EOS"), ("opacity", "opacity", "Opacity"), ("atmosphere", "atmosphere", "Atmosphere"),
    ("network", "network", "Network"), ("convection", "convection", "Convection"),
    ("diffusion", "diffusion", "Diffusion"), ("rotation", "rotation", "Rotation"),
    ("mass_loss", "mass_loss", "MassLoss"), ("solver", "solver", "Solver"), ("timestep", "timestep", "Timestep"),
    ("rezoner", "rezoner", "Rezoner"), ("profiles", "profiles", ""), ("composition", "composition", ""),
    ("shear", "rotation", ""),
]
KEEP_WORDS = {"SAVE"}  # Words in a note, not YREC names.
NO_EXTRA_ELEMENT = {"saha_guess", "network_saved"}  # Arrays without pyrec's unused index 0 (eqsaha.sv, engeb._ssv).


def lower_names(text: str) -> str:
    """YREC's names (upper-case identifiers) in lower case, as pyrec writes them."""
    return re.sub(r"\b[A-Z][A-Z0-9_]*\b", lambda m: m.group() if m.group() in KEEP_WORDS else m.group().lower(),
                  text)


def family_names(path: Path) -> dict:
    """The module's module-level `NAMES = {...}` (descriptive name -> YREC's), parsed; {} if none."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "NAMES" for t in node.targets):
            return ast.literal_eval(node.value)
    return {}


def state_rows(oop: Path) -> list[dict]:
    """State's fields (pyrec_oop.state.name_table), with the module array's name where it is not YREC's."""
    sys.path.insert(0, str(oop.parent))
    from pyrec_oop.state import State, name_table
    rows = name_table()
    metas = dict(State.fields())
    for r in rows:
        r["attr"] = metas[r["name"]].get("attr", "")
        if r["name"] in NO_EXTRA_ELEMENT:  # name_table drops an index-0 element these arrays do not have
            r["shape"] = "(" + ", ".join(str(n) for n in metas[r["name"]]["shape"]) + ")"
    return rows


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--oop", type=Path, default=Path(__file__).resolve().parents[1] / "pyrec_oop",
                        help="the OOP package (pyrec_oop/; default: the repository's)")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()

    # Step 1: State's fields.
    rows = state_rows(args.oop.resolve())
    lines = ["| Descriptive name | YREC name | Meaning | Units | Shape | Role | Not yet checked |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        yrec = ", ".join(f"`{n.strip()}`" for n in lower_names(r["yrec"]).split(","))
        lines.append(f"| `{r['name']}` | {yrec} | {_cell(r['meaning'])} | {_cell(r['units'])} | {r['shape']} | "
                     f"{r['role']} | {_cell(r['unsure'])} |")
    (args.out / "names-state.md").write_text("\n".join(lines) + "\n")

    # Step 2: Each family module's table.
    families, out = {}, []
    for stem, family, cls in MODULES:
        names = family_names(OopDir(args.oop) / f"{stem}.py")
        families[stem] = {"family": family, "class": cls, "names": names}
        title = f"`{cls}` (`pyrec_oop/{stem}.py`)" if cls else f"`pyrec_oop/{stem}.py`"
        out += [f"## {title}", "", "| Descriptive name | YREC name |", "| --- | --- |"]
        for name, yrec in names.items():
            out.append(f"| `{name}` | {_cell(lower_names(yrec))} |")
        out.append("")
    (args.out / "names-families.md").write_text("\n".join(out))
    (args.out / "names.json").write_text(json.dumps({"state": rows, "families": families}, indent=1))
    n = sum(len(f["names"]) for f in families.values())
    print(f"{len(rows)} State fields; {n} family names in {len(families)} modules")


if __name__ == "__main__":
    main()
