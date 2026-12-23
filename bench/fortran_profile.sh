#!/bin/bash
# fortran_profile.sh [CASE ...]: the Fortran's own profile of each case, to compare with profile.sh's: YREC built with
# its release flags plus -pg (YREC_PG_EXE; gprof's build, which the repository does not hold) runs the case, and
# gprof's flat profile and call graph go to $BENCH_OUT/fortran_profile/<case>.txt. The cases of BENCH_CASES (default
# the test suite), all or those named. Resumable: a case with a file is skipped.
. "$(dirname "$0")/lib.sh"
[ -x "${YREC_PG_EXE:-}" ] || { echo "bench: set YREC_PG_EXE to a YREC built with -pg" >&2; exit 2; }
D=${BENCH_CASES:-$YREC/testsuite}; D=$(cd "$D" && pwd) || exit 2; T=$BENCH_OUT/fortran_profile; W=$BENCH_OUT/runs/fortran_profile; mkdir -p "$T" "$W"
one() {
  local c=$1 n
  n=$(key "$D" "$c")
  bash "$RUN" "$YREC_PG_EXE" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$W/$n" > /dev/null 2>&1
  gprof -b "$YREC_PG_EXE" "$W/$n/gmon.out" > "$T/$c.txt" 2> /dev/null
  echo "$(date '+%F %T %Z') $c: $(cat "$W/$n/status.txt")"
}
for c in $(cases "$D" "$@"); do
  [ -s "$T/$c.txt" ] && continue
  throttle; one "$c" &
done
wait
echo "$(date '+%F %T %Z') fortran_profile ended: $(find "$T" -name '*.txt' | wc -l) cases"
