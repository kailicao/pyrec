#!/bin/bash
# timing.sh [CASE ...]: the speed table. On each case the Fortran ($YREC_EXE) and pyrec (this repository) start
# together, so that both see the same load on a shared machine: the ratio means more than the seconds. Run it after
# survey.sh, so that Numba's cache is warm, and with nothing else running. Half as many pairs at once as BENCH_JOBS
# (or BENCH_PAIRS); the cases of BENCH_CASES (default the test suite), all or those named, the longest first where a
# reference run gives the time. For the setting that times only the computation, set PYREC_IO=npy
# (docs/conventions.md, The NPY path). Results: $BENCH_OUT/timing/times.tsv (case, Fortran s, pyrec s, ratio, files same, files not, exit
# codes) and <case>.txt. Resumable: a case with a line there is skipped.
. "$(dirname "$0")/lib.sh"
D=${BENCH_CASES:-$YREC/testsuite}; D=$(cd "$D" && pwd) || exit 2; T=$BENCH_OUT/timing; W=$BENCH_OUT/runs/timing
mkdir -p "$T" "$W"; touch "$T/times.tsv"; runner "$W/pyrec.sh"
P=${BENCH_PAIRS:-$(( BENCH_JOBS / 2 ))}; [ "$P" -ge 1 ] || P=1
[ -x "$YREC_EXE" ] || { echo "bench: no Fortran build at '$YREC_EXE'; set YREC_EXE" >&2; exit 2; }
pair() {
  local c=$1 n fe fs pe ps
  n=$(key "$D" "$c")
  bash "$RUN" "$YREC_EXE" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$W/f-$n" > /dev/null 2>&1 &
  bash "$RUN" "$W/pyrec.sh" "$D/$c.nml1" "$(nml2 "$D" "$c")" "$W/p-$n" > /dev/null 2>&1 &
  wait
  read -r _ fe _ fs < "$W/f-$n/status.txt"; read -r _ pe _ ps < "$W/p-$n/status.txt"
  $CMP "$W/f-$n" "$W/p-$n" > "$T/$c.txt"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s/%s\n' "$c" "$fs" "$ps" \
    "$(awk -v p="$ps" -v f="$fs" 'BEGIN{printf "%.2f", p / (f > 0 ? f : 1)}')" \
    "$(grep -c '^same' "$T/$c.txt")" "$(grep -c -E '^(DIFFERS|MISSING)' "$T/$c.txt")" "$fe" "$pe" >> "$T/times.tsv"
}
# the longest first, by the reference run's seconds where there is one
order() {
  local c r
  for c in $(cases "$D" "$@"); do
    r=$BENCH_REF/$(key "$D" "$c")/status.txt
    printf '%s\t%s\n' "$( [ -f "$r" ] && awk '{print $4}' "$r" || echo 0)" "$c"
  done | sort -k1,1nr | cut -f2
}
echo "$(date '+%F %T %Z') timing starts: $D, $P pairs at once"
for c in $(order "$@"); do
  grep -q "^$c	" "$T/times.tsv" && continue
  throttle "$P"; pair "$c" &
done
wait
echo "$(date '+%F %T %Z') timing ended: $(wc -l < "$T/times.tsv") cases"
