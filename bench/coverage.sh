#!/bin/bash
# coverage.sh [CASE ...]: what of YREC's code the cases run, by gcov: YREC's src/ built once with coverage (-O0
# --coverage, into $BENCH_OUT/coverage/build), each case of BENCH_CASES (default $YREC/testsuite; all, or those named)
# run by it, the counts summed over the runs (libgcov adds each run's counts into the same .gcda files, with a lock),
# then gcov's JSON read by bench/counts.py coverage. Resumable: a case with a status.txt is not run again; a
# new set of cases takes another BENCH_OUT. The build's track is not the -O3 build's to the last digit (the
# optimization level alone moves it), so the counts are those of a run of the same cases, not of the same models.
#   bench/coverage.sh                        # the test-suite cases (56 at 9568e13)
#   BENCH_CASES=$YREC/examples/... bench/coverage.sh
# Results: $BENCH_OUT/coverage/coverage.csv (a row per routine), coverage.md (the counts by file and in all).
# Needs gfortran and the gcov of the same version on PATH.
. "$(dirname "$0")/lib.sh"
D=${BENCH_CASES:-$YREC/testsuite}; D=$(cd "$D" && pwd) || exit 2
C=$BENCH_OUT/coverage; B=$C/build
JS=${JOBSLOT:-}   # a command prefix that limits how many heavy jobs run at once (empty: each runs directly)
if [ ! -x "$B/yrec" ]; then
  mkdir -p "$B" && cp -r "$YREC/src/." "$B/" || exit 3
  (cd "$B" && make clean > /dev/null 2>&1; make -j "$BENCH_JOBS" REPO_HASH=coverage GNU_REL_FFLAGS="-O0 --coverage" \
     LDFLAGS=--coverage > make.log 2>&1) || { echo "coverage: the build failed; see $B/make.log" >&2; exit 4; }
fi
echo "$(date '+%F %T %Z') coverage runs start: $D, $BENCH_JOBS at once"
for c in $(cases "$D" "$@"); do
  r=$C/runs/$(key "$D" "$c")
  [ -f "$r/status.txt" ] && continue
  throttle
  { $JS bash "$RUN" "$B/yrec" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$r" > /dev/null 2>&1; echo "$c" > "$r/case.txt"; } &
done
wait
python3 "$BENCH/counts.py" coverage "$B" --cases "$C/runs" --csv "$C/coverage.csv" > "$C/coverage.md"
echo "$(date '+%F %T %Z') coverage written: $C/coverage.md"
