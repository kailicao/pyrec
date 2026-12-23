#!/bin/bash
# profile.sh CASE [CASE ...]: where a pyrec run's time goes, by routine group (scripts/profile_run.py: exclusive timers
# around the Fortran routines' Python functions). Each case of BENCH_CASES (default the test suite) runs once, and its
# files are compared with the Fortran's reference run, so that the profile is of a correct run. Warm Numba's cache
# first (survey.sh). Results: $BENCH_OUT/profile/<case>.md (the table) and <case>.txt (the run's status and its files
# against the Fortran's).
. "$(dirname "$0")/lib.sh"
[ $# -gt 0 ] || { echo "usage: bench/profile.sh CASE [CASE ...]" >&2; exit 2; }
D=${BENCH_CASES:-$YREC/testsuite}; D=$(cd "$D" && pwd) || exit 2; T=$BENCH_OUT/profile; W=$BENCH_OUT/runs/profile; mkdir -p "$T" "$W"
one() {
  local c=$1 n f p
  n=$(key "$D" "$c"); f=$(reference "$D" "$c") || return; p=$W/p-$n
  runner "$W/prof-$n.sh" python3 "$PYREC/scripts/profile_run.py" --out "$T/$c.md"
  bash "$RUN" "$W/prof-$n.sh" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$p" > /dev/null 2>&1
  { cat "$p/status.txt"; $CMP "$f" "$p"; } > "$T/$c.txt"
  echo "$(date '+%F %T %Z') $c: $(cat "$p/status.txt"); $(grep -c '^same' "$T/$c.txt") files same, $(grep -c -E '^(DIFFERS|MISSING)' "$T/$c.txt") not"
}
for c in "$@"; do throttle; one "$c" & done
wait
