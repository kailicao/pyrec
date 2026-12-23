#!/bin/bash
# build.sh OUT: pyrec's MESA wrappers (shim_*.f90 beside this script, compiled in the order of their names:
# shim_common.f90 first) built into OUT/libpyrec_mesa.so, against a MESA
# installation whose modules are built (its lib/ and include/), with the MESA SDK's compiler.
#
#   PYREC_MESA_DIR   the MESA installation (MESA_DIR is never read: a login shell's own MESA stays out of it)
#   PYREC_MESA_SDK   the MESA SDK's root, set up for this script's own commands only
#
# The modules must be built as shared libraries (lib*.so), MESA's own setting for using it from Python
# (utils/makefile_header, step 9: USE_SHARED = YES, before ./install): the static libraries' objects are not
# position-independent, so a shared library cannot link them.
# Python then loads OUT/libpyrec_mesa.so from PYREC_MESA_LIB (pyrec.mesa).
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh OUT}
: "${PYREC_MESA_DIR:?set PYREC_MESA_DIR to the MESA installation}"
: "${PYREC_MESA_SDK:?set PYREC_MESA_SDK to the MESA SDK root}"
# The login shell's MESA and SDK are taken out of this process's environment, and the SDK set up for it alone.
unset MESA_DIR MESASDK_ROOT MESASDK_VERSION PGPLOT_DIR VALGRIND_LIB
PATH=$(echo "$PATH" | tr ':' '\n' | grep -v -i '/mesa' | paste -sd:)
export PATH
export MESASDK_ROOT=$PYREC_MESA_SDK
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh" || exit 3
mkdir -p "$out/obj" || exit 3
libs="kap eos rates neu chem interp_2d interp_1d num auto_diff forum mtx const math utils"
ext="$(mesasdk_crmath_link) $(mesasdk_lapack_link) $(mesasdk_blas_link) $(mesasdk_hdf5_link)"
flags="-fPIC -O2 -ffree-form -ffree-line-length-none -fopenmp -fno-range-check -I$PYREC_MESA_DIR/include"
for f in "$here"/shim_*.f90; do
    echo "compile $(basename "$f")"
    # shellcheck disable=SC2086
    gfortran $flags -J "$out/obj" -c "$f" -o "$out/obj/$(basename "$f" .f90).o" || exit 1
done
# shellcheck disable=SC2086
gfortran -shared -fopenmp -o "$out/libpyrec_mesa.so" "$out"/obj/shim_*.o -L"$PYREC_MESA_DIR/lib" \
    $(for l in $libs; do echo -n "-l$l "; done) $ext \
    -Wl,-rpath,"$PYREC_MESA_DIR/lib" -Wl,-rpath,"$MESASDK_ROOT/lib" -Wl,-rpath,"$MESASDK_ROOT/lib64" || exit 1
echo "built $out/libpyrec_mesa.so"
