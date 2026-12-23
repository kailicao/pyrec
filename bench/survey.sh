#!/bin/bash
# survey.sh [CASE ...]: pyrec, from this repository, on cases of YREC, each compared with the Fortran's run of the
# same case: the exit code, and every file the Fortran wrote, byte for byte. The cases are the namelist pairs of
# BENCH_CASES (default $YREC/testsuite, YREC's test-suite cases (56 at 9568e13)), all of them or those named. The Fortran's
# reference runs are made once, into $BENCH_REF, and reused. The cases where the Fortran itself stops are included:
# identical then means the same stop.
#   bench/survey.sh                                    # the test suite
#   BENCH_CASES=path/to/namelists bench/survey.sh      # another folder of cases, such as made-up ones
#   BENCH_CASES=$YREC/sample_cases/lowerMS bench/survey.sh SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS
# Results: $BENCH_OUT/survey/results.tsv (case, Fortran s, pyrec s, Fortran exit, pyrec exit, verdict, files same,
# files not) and $BENCH_OUT/survey/<case>.txt (compare.py's lines and the run's last screen lines). Resumable: a
# case with a line in results.tsv is skipped; BENCH_OUT names another pass.
. "$(dirname "$0")/lib.sh"
D=${BENCH_CASES:-$YREC/testsuite}; D=$(cd "$D" && pwd) || exit 2   # absolute: run_case.sh reads the namelists from its run folder
T=$BENCH_OUT/survey; W=$BENCH_OUT/runs
mkdir -p "$T" "$W"; touch "$T/results.tsv"; runner "$W/pyrec.sh"
one() {
  local c=$1 n f p fe fs pe ps
  n=$(key "$D" "$c"); f=$(reference "$D" "$c") || return; p=$W/p-$n
  bash "$RUN" "$W/pyrec.sh" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$p" > /dev/null 2>&1
  read -r _ fe _ fs < "$f/status.txt"; read -r _ pe _ ps < "$p/status.txt"
  $CMP "$f" "$p" > "$T/$c.txt"
  { echo "--- the screen's last lines"; tail -n 15 "$p/stdout.txt"; } >> "$T/$c.txt"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$c" "$fs" "$ps" "$fe" "$pe" "$(verdict "$T/$c.txt" "$fe" "$pe")" \
    "$(grep -c '^same' "$T/$c.txt")" "$(grep -c -E '^(DIFFERS|MISSING)' "$T/$c.txt")" >> "$T/results.tsv"
}
echo "$(date '+%F %T %Z') survey starts: $D, $BENCH_JOBS at once"
for c in $(cases "$D" "$@"); do
  grep -q "^$c	" "$T/results.tsv" && continue
  throttle; one "$c" &
done
wait
echo "$(date '+%F %T %Z') survey ended: $(grep -c '	identical	' "$T/results.tsv") identical of $(wc -l < "$T/results.tsv")"
