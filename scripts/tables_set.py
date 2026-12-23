"""A set of YREC's input tables that pyrec runs on without a YREC checkout: the binary copies the cases' readers load
(compressed NPZ), the few text files no copy replaces, and a manifest with every file's SHA-256 (for a record such as
Zenodo's; nothing is uploaded here).

  python scripts/tables_set.py build OUT --yrec YREC --cases DIR [DIR ...] [--jobs N]
  python scripts/tables_set.py fetch URL OUT        # every file of a set from its address, each checked
  python scripts/tables_set.py check OUT            # every file of a set against its manifest

`build` runs each case's setup (scripts/tables_to_npy.py, one process a case; a case is a pair NAME.nml1, NAME.nml2
in one of the folders) with the tables folder in OUT/work, so that the set holds exactly the copies the cases' setups
write (a copy's key holds the text's SHA-256 and the module values its parsing reads, which the settings can change);
then writes them compressed into OUT, the text files the namelists name for readers without a copy (the atmosphere
tables, the conductive and the pure-Z opacity: TEXT_MEMBERS) into OUT/text/ under their paths in YREC's input/,
OUT/manifest.json, and OUT/README.md. The cases whose setup fails, and the files the namelists name that do not
exist, are listed in the manifest.

A run on the set: the tables folder is OUT (`PYREC_TABLES`), and YREC's input folder is OUT/text (`yrec_input`, or
YREC_INPUT): a reader whose text file is missing takes the text's SHA-256 from the manifest and loads the copy, and
fetches it first from `PYREC_TABLES_URL` when it is not in the folder (pyrec/support/npyio.py, `fetch`). The start
models are not part of the set.

Functions
---------
build : Make a set.
fetch_all : Fetch every file of a set, each checked against the manifest.
check : Check every file of a set against its manifest.
main : The command line.

"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMAT = 1
# The namelist members whose files no binary copy replaces (read as text by their readers).
TEXT_MEMBERS = ("FATM", "FALLARD", "FPUREZ", "FCONDOPACP")
_MEMBER = re.compile(r'^\s*(F[A-Z0-9_]*)\s*=\s*"\{YREC_INPUT\}/([^"]+)"', re.I)


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _cases(folders: list) -> list:
    out = []
    for d in folders:
        for n1 in sorted(Path(d).glob("*.nml1")):
            n2 = n1.with_suffix(".nml2")
            if n2.exists():
                out.append((n1, n2))
    return out


def _named(cases: list) -> dict:
    """{path under input/: set of members} over the cases' namelists."""
    named: dict = {}
    for pair in cases:
        for f in pair:
            for line in Path(f).read_text(errors="replace").splitlines():
                m = _MEMBER.match(line.split("!")[0])
                if m:
                    named.setdefault(m.group(2), set()).add(m.group(1).upper())
    return named


def _setup(case: tuple, yrec: Path, work: Path) -> tuple:
    env = dict(os.environ, PYREC_TABLES=str(work), YREC_INPUT=str(yrec / "input"),
               YREC_START=str(yrec / "startmodels"), OMP_NUM_THREADS="1", PYREC_TABLES_IO="npy")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables_to_npy.py"), str(case[0]), str(case[1]),
                           "--yrec", str(yrec)], env=env, capture_output=True, text=True)
    return case, done.returncode, done.stderr[-2000:]


def build(out: Path, yrec: Path, folders: list, jobs: int = 4) -> dict:
    """Make a set in `out` from the cases in `folders` (module docstring); its manifest."""
    yrec = yrec.resolve()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    cases = _cases(folders)
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for case, rc, err in pool.map(lambda c: _setup(c, yrec, work), cases):
            if rc != 0:
                failed.append({"case": str(case[0].with_suffix("")), "error": err.strip().splitlines()[-1:]})
    inp = (yrec / "input").resolve()
    files: dict = {}
    copies: dict = {}
    for npz in sorted(work.glob("*.npz")):
        with np.load(npz) as d:
            arrays = {k: d[k] for k in d.files}
        sources = [str(s) for s in arrays.get("source", [])]
        arrays["source"] = np.array([_under(s, inp) for s in sources])
        target = out / npz.name
        np.savez_compressed(target, **arrays)
        copies[npz.name] = {"sha256": _sha(target), "bytes": target.stat().st_size}
        for s in sources:
            rel = _under(s, inp)
            entry = files.setdefault(rel, {"sha256": _sha(Path(s)), "bytes": Path(s).stat().st_size, "copies": []})
            entry["copies"].append(npz.name)
    # A file the namelists name whose bytes are a copied file's (the same table under two paths) shares its copies.
    by_sha = {v["sha256"]: v for v in files.values()}
    text: dict = {}
    absent = []
    for rel, members in sorted(_named(cases).items()):
        src = inp / rel
        if not src.exists():
            absent.append(rel)
            continue
        if rel not in files:
            twin = by_sha.get(_sha(src))
            if twin is not None:
                files[rel] = {"sha256": twin["sha256"], "bytes": twin["bytes"], "copies": list(twin["copies"])}
        if rel in files or not members & set(TEXT_MEMBERS):
            continue
        dst = out / "text" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        text["text/" + rel] = {"sha256": _sha(dst), "bytes": dst.stat().st_size}
        files[rel] = {"sha256": text["text/" + rel]["sha256"], "bytes": dst.stat().st_size, "text": "text/" + rel}
    commit = subprocess.run(["git", "-C", str(yrec), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    man = {"format": FORMAT, "yrec_commit": commit.strip(), "cases": len(cases), "failed_setups": failed,
           "named_but_absent": absent, "files": files, "copies": copies, "text": text}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    shutil.rmtree(work)
    size = sum(v["bytes"] for v in copies.values()) + sum(v["bytes"] for v in text.values())
    (out / "README.md").write_text(_README.format(n_copies=len(copies), n_text=len(text), n_cases=len(cases),
                                                  mib=size / 2 ** 20, commit=man["yrec_commit"] or "unknown"))
    return man


def _under(path: str, inp: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(inp).as_posix()
    except ValueError:
        return Path(path).as_posix()


_README = """# YREC's input tables for pyrec

Binary copies of the tables that the cases' table readers load ({n_copies} compressed NPZ files), the text tables no
copy replaces ({n_text} files, in `text/` under their paths in YREC's `input/`), and `manifest.json`, which lists every
file with its SHA-256: {mib:.1f} MiB in all, for the {n_cases} cases it was made from (YREC at {commit}).

To run pyrec on the set without YREC's tables: set `PYREC_TABLES` to this folder and give the run `text/` as YREC's
input folder (`pyrec.run(..., yrec_input='<this folder>/text')`, or `YREC_INPUT`); a start model is still needed.
A copy missing here is fetched from `PYREC_TABLES_URL` and checked against the manifest. `python
scripts/tables_set.py check <this folder>` checks every file.

The tables are YREC's (https://github.com/yreclab/yrec, `input/`), converted by pyrec's readers; their sources are
those YREC's documentation gives.
"""


def check(out: Path) -> list:
    """The files of a set whose SHA-256 is not the manifest's, or that are missing."""
    man = json.loads((out / "manifest.json").read_text())
    bad = []
    for name, entry in list(man["copies"].items()) + list(man["text"].items()):
        p = out / name
        if not p.exists() or _sha(p) != entry["sha256"]:
            bad.append(name)
    return bad


def fetch_all(url: str, out: Path) -> int:
    """Fetch the manifest and every file of a set from `url` into `out`; the number fetched."""
    import urllib.request
    from pyrec.support import npyio
    out.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url.rstrip("/") + "/manifest.json", headers={"User-Agent": "pyrec"})
    with urllib.request.urlopen(req, timeout=120) as r:
        (out / "manifest.json").write_bytes(r.read())
    npyio._manifests.pop(str(out), None)
    man = npyio.manifest(out)
    names = [n for n in list(man["copies"]) + list(man["text"]) if not (out / n).exists()]
    for name in names:
        npyio.fetch(name, out, url)
    return len(names)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--yrec", type=Path, default=ROOT.parent / "yrec")
    b.add_argument("--cases", type=Path, nargs="+", required=True)
    b.add_argument("--jobs", type=int, default=4)
    f = sub.add_parser("fetch")
    f.add_argument("url")
    f.add_argument("out", type=Path)
    c = sub.add_parser("check")
    c.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    if args.command == "build":
        man = build(args.out, args.yrec, args.cases, args.jobs)
        print(f"{args.out}: {len(man['copies'])} copies, {len(man['text'])} text files; "
              f"{len(man['failed_setups'])} setups failed; {len(man['named_but_absent'])} named files absent")
    elif args.command == "fetch":
        print(f"fetched {fetch_all(args.url, args.out)} files into {args.out}")
    else:
        bad = check(args.out)
        print(f"{args.out}: " + ("every file matches the manifest" if not bad else f"{len(bad)} differ: {bad}"))
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
