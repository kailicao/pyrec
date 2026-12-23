"""Counts from the bench's results: the whole runs against the Fortran, and what of YREC's code the cases
run, by gcov. Each table is printed as Markdown, and written as CSV with
--csv.

    python3 bench/counts.py runs SURVEY.tsv [SURVEY.tsv ...] [--labels "test suite,examples"] [--csv OUT]
    python3 bench/counts.py coverage BUILD [--cases RUNS] [--csv OUT]

runs reads survey.sh's results.tsv files (a set of cases each: the test suite, the examples, the made-up cases) and
counts, for each set and in all: the cases, those identical to the Fortran (every file byte for byte and the same exit
code; a case where the Fortran itself stops counts as identical when pyrec stops the same way), those that differ, the
files compared and those identical, and the Fortran's and pyrec's seconds summed (the survey's, several runs at once:
not the speed table, which is timing.sh's).

coverage reads the .gcda files coverage.sh's runs left in BUILD, through gcov's JSON (gcov --json-format, of the
compiler's version): for each source file, its routines (those run, and all), and its lines (executed, and those with
code); in all, the same over the files, with the files that no case runs counted apart. --cases counts the runs in
the folder RUNS (each with its status.txt). The routines are gcov's functions, a module's routines named
`__<module>_MOD_<name>` and shown as `<module>:<name>`.

"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def _rows(path: Path) -> list[list[str]]:
    with open(path) as fh:
        return [line.rstrip('\n').split('\t') for line in fh if line.strip()]


def runs(paths: list[Path], labels: list[str]) -> list[dict]:
    """A dict a set (and one for all): cases, identical, differ, files, files identical, Fortran s, pyrec s."""
    out = []
    for path, label in zip(paths, labels):
        rows = _rows(path)
        same_files = sum(int(r[6]) for r in rows)
        out.append(dict(set=label, cases=len(rows), identical=sum(r[5] == 'identical' for r in rows),
                        differ=sum(r[5] != 'identical' for r in rows), files=same_files + sum(int(r[7]) for r in rows),
                        files_identical=same_files, fortran_s=sum(int(r[1] or 0) for r in rows),
                        pyrec_s=sum(int(r[2] or 0) for r in rows),
                        not_identical=', '.join(r[0] for r in rows if r[5] != 'identical')))
    if len(out) > 1:
        total = {k: sum(d[k] for d in out) for k in out[0] if k not in ('set', 'not_identical')}
        total['set'] = 'all'
        total['not_identical'] = ', '.join(d['not_identical'] for d in out if d['not_identical'])
        out.append(total)
    return out


def _gcov_json(build: Path) -> list[dict]:
    """gcov's JSON for every .gcda file in BUILD, one dict per source file."""
    files = []
    for gcda in sorted(build.glob('*.gcda')):
        done = subprocess.run(['gcov', '--json-format', '--stdout', gcda.name], cwd=build, capture_output=True,
                              text=True)
        if done.returncode != 0:
            raise SystemExit(f'gcov failed on {gcda}: {done.stderr[-500:]}')
        for line in done.stdout.splitlines():
            if line.strip():
                files.extend(json.loads(line)['files'])
    return files


def _routine(name: str) -> str:
    if name.startswith('__') and '_MOD_' in name:
        module, routine = name[2:].split('_MOD_', 1)
        return f'{module}:{routine}'
    return name.rstrip('_')


def coverage(build: Path) -> list[dict]:
    """A dict a routine: file, routine, calls, lines executed, lines with code (gcov's lines inside the routine)."""
    rows, seen = [], set()
    for f in _gcov_json(build):
        name = Path(f['file']).name
        if name in seen:            # a source compiled into two objects: counted once
            continue
        seen.add(name)
        lines = f.get('lines', [])
        for fn in f.get('functions', []):
            inside = [ln for ln in lines if fn['start_line'] <= ln['line_number'] <= fn['end_line']]
            rows.append(dict(file=name, routine=_routine(fn['name']), calls=fn['execution_count'],
                             lines_executed=sum(ln['count'] > 0 for ln in inside), lines=len(inside)))
        if not f.get('functions'):
            rows.append(dict(file=name, routine='(no routine)', calls=0, lines_executed=0, lines=len(lines)))
    return rows


def _by_file(rows: list[dict]) -> list[dict]:
    files: dict[str, dict] = {}
    for r in rows:
        d = files.setdefault(r['file'], dict(file=r['file'], routines_run=0, routines=0, lines_executed=0, lines=0))
        if r['routine'] != '(no routine)':
            d['routines'] += 1
            d['routines_run'] += r['calls'] > 0
        d['lines_executed'] += r['lines_executed']
        d['lines'] += r['lines']
    return sorted(files.values(), key=lambda d: d['file'])


def _md(rows: list[dict], keys: list[str], heads: list[str]) -> str:
    out = ['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(heads)]
    out += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in rows]
    return '\n'.join(out)


def _csv(path: str, rows: list[dict]) -> None:
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='table', required=True)
    t = sub.add_parser('runs')
    t.add_argument('surveys', nargs='+', type=Path)
    t.add_argument('--labels', help='the sets\' names, comma-separated (default: the files\' folders)')
    t.add_argument('--csv')
    c = sub.add_parser('coverage')
    c.add_argument('build', type=Path)
    c.add_argument('--cases', type=Path, help='the runs\' folder, to count the cases')
    c.add_argument('--csv', help='a row per routine')
    a = ap.parse_args(argv)
    if a.table == 'runs':
        labels = a.labels.split(',') if a.labels else [p.parent.parent.name for p in a.surveys]
        rows = runs(a.surveys, labels)
        print(_md(rows, ['set', 'cases', 'identical', 'differ', 'files', 'files_identical', 'fortran_s', 'pyrec_s'],
                  ['Cases', 'Runs', 'Identical', 'Differ', 'Files', 'Files identical', 'Fortran (s)', 'pyrec (s)']))
        for r in rows:
            if r['not_identical'] and r['set'] != 'all':
                print(f"\n{r['set']}, not identical: {r['not_identical']}")
        if a.csv:
            _csv(a.csv, rows)
        return 0
    rows = coverage(a.build)
    if not rows:
        print(f'no coverage data in {a.build}', file=sys.stderr)
        return 1
    files = _by_file(rows)
    run = [f for f in files if f['lines_executed'] > 0]
    total = dict(file='all', routines_run=sum(f['routines_run'] for f in files),
                 routines=sum(f['routines'] for f in files), lines_executed=sum(f['lines_executed'] for f in files),
                 lines=sum(f['lines'] for f in files))
    if a.cases:
        n = sum(1 for _ in a.cases.glob('*/status.txt'))
        print(f'{n} runs.\n')
    print(f"{len(files)} source files with code, {len(run)} of them run; {total['routines_run']} of "
          f"{total['routines']} routines run; {total['lines_executed']} of {total['lines']} lines with code executed "
          f"({100.0 * total['lines_executed'] / max(total['lines'], 1):.1f}%).\n")
    for f in files + [total]:
        f['share'] = f"{100.0 * f['lines_executed'] / max(f['lines'], 1):.1f}%"
    print(_md(files + [total], ['file', 'routines_run', 'routines', 'lines_executed', 'lines', 'share'],
              ['File', 'Routines run', 'Routines', 'Lines executed', 'Lines', 'Share']))
    if a.csv:
        _csv(a.csv, rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
