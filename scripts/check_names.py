"""The families' name tables checked for one name per variable (a rule of pyrec-map's design pages).

Reads every family module's `NAMES` table (parsed with `ast`, as export_names.py does) and State's field metadata
(`pyrec.state`, imported: NumPy only), and lists:

1. a YREC name with two or more descriptive names in one module (State counts as a module);
2. a YREC name with two or more descriptive names across the modules;
3. a descriptive name with two or more YREC names in one module (in one routine, where the table maps per
   routine); one entry listing several names (`E, SAHEX1, SAHEX2`) is one array packing YREC's scalars, listed
   apart;
4. a descriptive name with two or more YREC names across the modules (listed, not an error: a point routine's
   argument and the model's array of the same quantity, such as `log_density` for DL and HD);
5. a descriptive name that is YREC's own name.

A YREC name is keyed with its routine where a table maps a routine's arguments per routine: a table entry
`X0 (qenv)` or `X0 (qenv: log P)` is X0 in QENV; entries for several routines are separated by `; `. Array
elements with a number (`SDEL(2, :)`, `Y(1)`) are keys of their own; `HCOMP(:, J)` is HCOMP.

  python scripts/check_names.py [--check]           # from the repository (--package: another pyrec/)

With --check, exits 1 if 1, 2, or 3 lists anything (5 is reported; 4 is information).

Functions
---------
entries : One table entry's YREC names, each with its routine (or '').
parts : The routine of each part of an entry.
raw : Every table's entries as written.
tables : Every table, as {module: {descriptive name: [(yrec, routine), ...]}}.
main : The command line.

"""

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from export_names import MODULES, family_names

from module_paths import PackageDir  # a family's module, pyrec/physics/<family>.py

# YREC's sources: its clone beside the repository, or the environment variable YREC (as record_calls.py).
YREC_SRC = Path(os.environ.get("YREC", Path(__file__).resolve().parents[2] / "yrec")) / "src"
ROUTINES = {p.stem.lower() for p in YREC_SRC.glob("*.f") if not p.stem.lower().endswith("_mod")}


def _split_top(text: str, sep: str) -> list[str]:
    """text split at sep outside parentheses."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(text):
        ch = text[i]
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and text.startswith(sep, i):
            out.append(cur)
            cur, i = "", i + len(sep)
            continue
        cur += ch
        i += 1
    return out + [cur]


def entries(value: str) -> list[tuple[str, str]]:
    """The YREC names in one table entry, lower case, each with its routine ('' when none is named)."""
    out = []
    for part in _split_top(value.strip(), "; "):
        part = part.strip()
        if part.startswith("(pyrec"):
            continue                                   # pyrec's own value, no YREC name
        routine = ""
        m = re.search(r" \((\w+)[:)]", part)
        if m and m.group(1).lower() in ROUTINES:
            routine = m.group(1).lower()
        # The names: before the first qualifier in parentheses (after a space) and before " from ".
        head = re.split(r" \(", part, maxsplit=1)[0].split(" from ")[0]
        for tok in _split_top(head, ", "):
            tok = tok.strip().lower()
            if not tok:
                continue
            m = re.fullmatch(r"([a-z]\w*)\((.*)\)", tok)
            if m and not re.search(r"\d", m.group(2)):
                tok = m.group(1)                       # HCOMP(:, J) is HCOMP
            out.append((tok.replace(" ", ""), routine))
    return out


def parts(value: str) -> list[str]:
    """The routine of each of an entry's parts (separated by '; '), '' where none is named."""
    return [(entries(p) or [("", "")])[0][1] for p in _split_top(value.strip(), "; ")]


def raw(package: Path) -> dict:
    """{module: {descriptive name: the table's YREC entry}}, State's included."""
    out = {stem: family_names(PackageDir(package) / f"{stem}.py") for stem, _, _ in MODULES}
    sys.path.insert(0, str(package.parent))
    from pyrec.state import State
    out["state"] = {name: meta["yrec"] for name, meta in State.fields()}
    return out


def tables(package: Path) -> dict:
    """{module: {descriptive name: [(yrec, routine), ...]}}, the families' tables and State's ('state')."""
    out = {}
    for stem, _, _ in MODULES:
        out[stem] = {k: entries(v) for k, v in family_names(PackageDir(package) / f"{stem}.py").items()}
    sys.path.insert(0, str(package.parent))
    from pyrec.state import State
    out["state"] = {name: entries(meta["yrec"]) for name, meta in State.fields()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1] / "pyrec",
                        help="the package (pyrec/; default: the repository's)")
    parser.add_argument("--check", action="store_true", help="exit 1 on a name with two names")
    args = parser.parse_args()
    t = tables(args.package.resolve())

    def key(y, r):
        return f"{y} ({r})" if r else y

    names_raw = raw(args.package.resolve())
    packed = []
    within_y, within_d, across_y, across_d, kept = [], [], defaultdict(set), defaultdict(set), []
    for mod, names in t.items():
        by_y = defaultdict(set)
        for d, ys in names.items():
            keys = {key(y, r) for y, r in ys}
            for y, r in ys:
                by_y[key(y, r)].add(d)
                across_y[key(y, r)].add((d, mod))
                if d.lower() == y:
                    kept.append((mod, d))
            across_d[d].update((k, mod) for k in keys)
            # Within a module, a descriptive name maps to two variables if it stands for YREC names in two
            # entries (separated by '; ') of one routine, or of no named routine.
            routines = [r for r in parts(names_raw[mod][d])]
            if len(routines) != len(set(routines)):
                within_d.append((mod, d, sorted({y for y, _ in ys})))
            if len({y for y, _ in ys}) > 1 and len(routines) == 1:
                packed.append((mod, d, [y for y, _ in ys]))
        for y, ds in by_y.items():
            if len(ds) > 1:
                within_y.append((mod, y, sorted(ds)))
    # Across modules: a YREC name with no routine is one variable, the same in every module.
    across = [(y, sorted(v)) for y, v in across_y.items() if len({d for d, _ in v}) > 1]
    across_desc = [(d, sorted(v)) for d, v in across_d.items() if len({k for k, _ in v}) > 1]

    print(f"== 1. A YREC name with two or more descriptive names in one module: {len(within_y)}")
    for mod, y, ds in within_y:
        print(f"  {mod}: {y} -> {', '.join(ds)}")
    print(f"== 2. A YREC name with two or more descriptive names across the modules: {len(across)}")
    for y, v in across:
        print(f"  {y} -> " + "; ".join(f"{d} ({m})" for d, m in v))
    print(f"== 3. A descriptive name with two or more YREC names in one routine of a module: {len(within_d)}")
    for mod, d, s in within_d:
        print(f"  {mod}: {d} -> {', '.join(s)}")
    print(f"== 3b. (information) One descriptive name for an array packing several YREC names: {len(packed)}")
    for mod, d, ys in packed:
        print(f"  {mod}: {d} -> {', '.join(ys)}")
    print(f"== 4. (information) A descriptive name with two or more YREC names across the modules: "
          f"{len(across_desc)}")
    for d, v in across_desc:
        by = defaultdict(list)
        for k, m in v:
            by[k].append(m)
        print(f"  {d} -> " + "; ".join(f"{k} ({', '.join(ms)})" for k, ms in by.items()))
    print(f"== 5. A descriptive name that is YREC's own: {len(kept)}")
    for mod, d in kept:
        print(f"  {mod}: {d}")
    if args.check and (within_y or across or within_d):
        sys.exit(1)


if __name__ == "__main__":
    main()
