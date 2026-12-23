# lib.sh: sourced by bench/'s scripts. The settings, each an environment variable with a default:
#   YREC        YREC's clone (its testsuite/, sample_cases/, input/, startmodels/); default ../yrec beside this repository
#   YREC_EXE    the Fortran build that the references and the timing pairs run; default $YREC/src/yrec (make in src/)
#   BENCH_OUT   where runs and results go, outside the repository; default ${TMPDIR:-/tmp}/pyrec-bench
#   BENCH_REF   the Fortran's reference runs, made on demand; default $BENCH_OUT/ref
#   BENCH_JOBS  runs at once; default the cores the process may use
#   PYREC_CAP   each pyrec run's limit in seconds; default 7200
# Everything else in the environment (PYREC_IO, PYREC_TABLES, NUMBA_CACHE_DIR, NUMBA_BOUNDSCHECK, ...) passes through
# to pyrec's runs.
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYREC=$(dirname "$BENCH")
export YREC=${YREC:-$(cd "$PYREC/../yrec" 2> /dev/null && pwd)}
[ -d "$YREC/testsuite" ] || { echo "bench: no YREC clone at '$YREC'; set YREC" >&2; exit 2; }
YREC_EXE=${YREC_EXE:-$YREC/src/yrec}
BENCH_OUT=${BENCH_OUT:-${TMPDIR:-/tmp}/pyrec-bench}
BENCH_REF=${BENCH_REF:-$BENCH_OUT/ref}
BENCH_JOBS=${BENCH_JOBS:-$(nproc)}
RUN="$BENCH/run_case.sh"
CMP="python3 $BENCH/compare.py"
# The branch's run: pyrec_oop.control.main where it exists (main), else pyrec.main (legacy).
if [ -f "$PYREC/pyrec_oop/control/main.py" ]; then MAIN=pyrec_oop.control.main; else MAIN=pyrec.main; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

# runner FILE [CMD ...]: writes FILE, a script that runs pyrec from this repository on its two namelists (or CMD
# with the namelists appended, for a tool that wraps the run).
runner() {
  local f=$1; shift
  local cmd=${*:-python3 -m $MAIN}
  mkdir -p "$(dirname "$f")"
  { echo '#!/bin/bash'
    echo "export PYTHONPATH=$PYREC\${PYTHONPATH:+:\$PYTHONPATH}"
    echo "exec timeout ${PYREC_CAP:-7200} $cmd \"\$@\""; } > "$f"
  chmod +x "$f"
}

# key DIR CASE: a short folder name for a case (YREC's file names hold 256 characters, so run folders stay short).
key() { echo "$1/$2" | md5sum | cut -c1-8; }

# reference DIR CASE: the Fortran's run of a case, made once into $BENCH_REF and reused; prints its folder.
reference() {
  local r=$BENCH_REF/$(key "$1" "$2")
  if [ ! -f "$r/status.txt" ]; then
    [ -x "$YREC_EXE" ] || { echo "bench: no Fortran build at '$YREC_EXE'; set YREC_EXE" >&2; return 2; }
    bash "$RUN" "$YREC_EXE" "$1/$2.nml1" "$(nml2 "$1" "$2")" "$r" > /dev/null 2>&1
    echo "$2" > "$r/case.txt"
  fi
  echo "$r"
}

# verdict FILES EXIT_F EXIT_P: identical, differs, exit differs, or timeout, from compare.py's lines.
verdict() {
  local bad; bad=$(grep -c -E '^(DIFFERS|MISSING)' "$1")
  if [ "$3" = 124 ]; then echo timeout; elif [ "$3" != "$2" ]; then echo "exit differs"
  elif [ "$bad" -gt 0 ]; then echo differs; else echo identical; fi
}

# throttle: wait until fewer than $BENCH_JOBS of this script's runs are going.
throttle() { while [ "$(jobs -rp | wc -l)" -ge "${1:-$BENCH_JOBS}" ]; do wait -n; done; }

# nml2 DIR CASE: the case's physics namelist: CASE.nml2, else the one its folder's cases share, named after the
# folder, as in YREC's examples (examples/run_from_start_to_dbl/run_from_start_to_dbl.nml2).
nml2() { if [ -f "$1/$2.nml2" ] || [ ! -f "$1/$(basename "$1").nml2" ]; then echo "$1/$2.nml2"
         else echo "$1/$(basename "$1").nml2"; fi; }

# cases DIR [CASE ...]: the given cases, or every case (.nml1) in DIR.
cases() { local d=$1; shift; if [ $# -gt 0 ]; then echo "$@"; else (cd "$d" && ls *.nml1 | sed 's/\.nml1$//'); fi; }
