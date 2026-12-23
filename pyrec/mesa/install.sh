#!/bin/bash
# install.sh: the modules of a MESA installation that pyrec's MESA wrappers need, built as shared libraries; then
# build.sh builds the wrappers against them. Written for MESA r26.04.1 with the MESA SDK 26.3.2, unpacked from their
# Zenodo records (19722306, mesa-26.04.1.zip; 19210930, mesasdk-x86_64-linux-26.3.2.tar.gz).
#
#   PYREC_MESA_DIR   the unpacked MESA (MESA_DIR is never read: a login shell's own MESA stays out of it)
#   PYREC_MESA_SDK   the unpacked MESA SDK, set up for this script's own commands only
#   NPROCS           the build's processes (default 2)
#
# MESA's own ./install, with shared libraries (USE_SHARED = YES), as far as its atm module: const through atm but
# colors, with their tables unpacked and each module's own unit test, as ./install runs them; not turb, sample,
# star_data, gyre, adipls, star, binary, or astero, and no stellar model is run. Its log is build-pyrec.log in
# PYREC_MESA_DIR.
set -u
: "${PYREC_MESA_DIR:?set PYREC_MESA_DIR to the unpacked MESA}"
: "${PYREC_MESA_SDK:?set PYREC_MESA_SDK to the unpacked MESA SDK}"
# The login shell's MESA and SDK are taken out of this process's environment.
unset MESA_DIR MESASDK_ROOT MESASDK_VERSION PGPLOT_DIR VALGRIND_LIB
PATH=$(echo "$PATH" | tr ':' '\n' | grep -v -i '/mesa' | paste -sd:)
MANPATH=$(echo "${MANPATH:-}" | tr ':' '\n' | grep -v -i '/mesa' | paste -sd:)
export PATH MANPATH
# A folder on LD_LIBRARY_PATH with its own liblzma (a Python's lib/, for one) can hold one older than the SDK's xz
# needs ("version XZ_5.6.0 not found"), and MESA's data archives would not unpack: such folders are taken out.
keep=()
IFS=: read -r -a dirs <<< "${LD_LIBRARY_PATH:-}"
for d in "${dirs[@]}"; do [ -n "$d" ] && [ ! -e "$d/liblzma.so.5" ] && keep+=("$d"); done
LD_LIBRARY_PATH=$(IFS=:; echo "${keep[*]}")
export LD_LIBRARY_PATH
export MESASDK_ROOT=$PYREC_MESA_SDK
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh" || exit 3
export MESA_DIR=$PYREC_MESA_DIR NPROCS=${NPROCS:-2} OMP_NUM_THREADS=${NPROCS:-2}
echo "gfortran: $(command -v gfortran) ($(gfortran --version | head -n 1)); MESA_DIR=$MESA_DIR"
cd "$MESA_DIR" || exit 3
export BUILD_LOG=build-pyrec.log
# MESA's step 9 (utils/makefile_header: "Build shared libraries? Needed if you want mesa to be usable in python"):
# USE_SHARED = YES, so that the modules are built as lib*.so, which the wrappers' shared library links (the static
# libraries' objects are not position-independent). Each module is cleaned before it is built.
sed -i 's/^USE_SHARED = NO$/USE_SHARED = YES/' utils/makefile_header
grep -q '^USE_SHARED = YES$' utils/makefile_header || exit 3
./help > $BUILD_LOG 2>&1
{
check_okay() { [ $? -eq 0 ] || exit 1; }
do_one_parallel() { cd "$1" || exit 1; echo; echo "building $1"; ./clean > /dev/null 2>&1; ./i1p; check_okay; cd ..; }
do_one() { cd "$1" || exit 1; echo; echo "building $1"; ./clean > /dev/null 2>&1; ./i1; check_okay; cd ..; }
do_input_data() { cd "$1" || exit 1; echo "installing $1 data"; ./build_data_and_export; check_okay; cd ..; }
[ -r lib ] || mkdir lib
[ -r include ] || mkdir include
for m in const; do do_one_parallel $m; done
do_one utils
for m in math mtx auto_diff forum; do do_one_parallel $m; done
# forum's export copies libforum.a into lib/ but not the libforum.so it builds, which eos's shared library needs:
# copied here, as the export does the static one.
cp -p forum/forum/lib/libforum.so lib/ || exit 1
for m in num interp_1d interp_2d; do do_one_parallel $m; done
[ -r data/chem_data ] || do_input_data chem
do_one_parallel chem
[ -r data/colors_data/.extraction_complete ] || do_input_data colors
# colors is not built: its makefile lists colors_def.f90 twice among its sources, which a static archive takes
# but a shared library's link refuses (multiple definitions); the wrappers do not use it, and no module they use
# links it. Its data stay installed.
[ -r data/eosDT_data ] || do_input_data eos
do_one_parallel eos
[ -r data/kap_data ] || do_input_data kap
do_one_parallel kap
for m in rates neu net; do do_one_parallel $m; done
[ -r data/ionization_data ] || do_input_data ionization
do_one_parallel ionization
[ -r data/atm_data ] || do_input_data atm
do_one atm
echo "the wrappers' modules built: $(ls lib | tr '\n' ' ')"
} 2>&1 | tee -a $BUILD_LOG
exit "${PIPESTATUS[0]}"
