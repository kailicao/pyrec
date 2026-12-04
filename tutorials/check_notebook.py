"""check_notebook.py NOTEBOOK: is an executed tutorial notebook a working one?

Working: no cell ended in an error, and the comparison cell lists every output file as "same" or "same but paths"
(no "DIFFERS" or "MISSING"). An "EXTRA" file (one pyrec's run folder has and the Fortran's has not, such as a .last
the case writes into the start tree, which pyrec_oop.run copies back and bugcheck_run.sh deletes with the tree) does not
fail the notebook; it is named in the last column. Prints one line,
"<case>\tworking|not\t<errors>\t<files same>\t<files not>\t<first problem>",
and exits 0 for a working notebook, 1 otherwise.
"""
import json
import re
import sys

nb = json.load(open(sys.argv[1]))
errors, same, bad, first, extra = 0, 0, 0, '-', []
for cell in nb['cells']:
    for out in cell.get('outputs', []):
        if out.get('output_type') == 'error':
            errors += 1
            if first == '-':
                first = f"{out.get('ename')}: {out.get('evalue', '')[:80]}"
        text = out.get('text', '')
        text = ''.join(text) if isinstance(text, list) else text
        for line in text.splitlines():
            m = re.match(r'^(\S+)\s+(same but paths|same|DIFFERS|MISSING|EXTRA)\s*$', line.strip())
            if not m:
                continue
            if m.group(2).startswith('same'):
                same += 1
            elif m.group(2) == 'EXTRA':
                extra.append(m.group(1))
            else:
                bad += 1
                if first == '-':
                    first = f'{m.group(2)} {m.group(1)}'
case = sys.argv[1].rsplit('/', 1)[-1].removesuffix('.ipynb')
ok = errors == 0 and same > 0 and bad == 0
note = first if first != '-' else ('extra: ' + ' '.join(extra) if extra else '-')
print(f"{case}\t{'working' if ok else 'not'}\t{errors}\t{same}\t{bad}\t{note}")
sys.exit(0 if ok else 1)
