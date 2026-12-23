#!/bin/bash
# run_case.sh EXE NML1 NML2 OUTDIR: one YREC case, by the Fortran (EXE is YREC's build) or by pyrec (EXE is a script
# that runs it, as lib.sh's runner writes), with the clone's inputs. The outputs, stdout.txt, and status.txt
# ("exit N seconds S") go to OUTDIR. The start models are a private tree of links to the clone's (OUTDIR/start): a
# start model the case writes (an F...= "{YREC_START}/..." other than FFIRST, such as FLAST) is a real, writable copy
# there, so that no run writes into the clone and no run reads another run's output. Keep OUTDIR's path short: YREC's
# file names hold 256 characters. The clone is $YREC, else ../yrec beside this repository.
Y=${YREC:-$(cd "$(dirname "$0")/../../yrec" && pwd)}
mkdir -p "$4" && cd "$4" || exit 9
# The clone's startmodels/ resolved first: where it is itself a link (a tree of links to the clone, as for a merged
# build), cp -r would copy the link, and the "private" tree would be the clone's own folder.
M=$(readlink -f "$Y/startmodels") || exit 8
[ -d start ] && chmod -R u+w start; rm -rf start && cp -rs "$M" start && find start -type d -exec chmod u+w {} + || exit 8
[ -L start ] && { echo "run_case.sh: start is a link, not a private tree" >&2; exit 8; }
for f in $(grep -hoE '^[[:space:]]*F[A-Z0-9]*[[:space:]]*=[[:space:]]*"\{YREC_START\}/[^"]*"' "$2" "$3" | grep -v '^[[:space:]]*FFIRST' \
           | sed -E 's/.*\{YREC_START\}\/([^"]*)".*/\1/'); do
  [ -L "start/$f" ] && cp --remove-destination "$(readlink "start/$f")" "start/$f" && chmod u+w "start/$f"   # this case writes it
  mkdir -p "start/$(dirname "$f")"
done
export YREC_INPUT=$Y/input YREC_START=$PWD/start YREC_OUTPUT=$PWD
s=$(date +%s); "$1" "$2" "$3" > stdout.txt 2>&1; e=$?
echo "exit $e seconds $(( $(date +%s) - s ))" > status.txt
chmod -R u+w start; rm -rf start
