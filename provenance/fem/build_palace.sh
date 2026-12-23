#!/bin/bash
# Build Palace v0.20.0 on an Apple-silicon Mac, entirely inside open_solver/, and test it.
#
# Uses (read only) Homebrew's cmake, gcc (for gfortran), open-mpi and openblas,
# and Apple's clang. Nothing is installed system-wide; delete open_solver/vendor
# and open_solver/build to remove every trace.
#
#   ./build_palace.sh                        # into build/palace; clones Palace if it is not there
#   DEST=build/second ./build_palace.sh      # a complete second copy, source included, to prove it still builds
#
# The source is checked against the commit below, and Palace pins every library it downloads to a
# commit of its own (cmake/ExternalGitTags.cmake). Homebrew's tools are not pinned; the versions used are
# written to BUILD.txt. Worked on 15 December 2026 with cmake 4.0.2, gcc 15.2.0, open-mpi 5.0.7,
# openblas 0.3.32, Apple clang 21.0.0, macOS SDK 27.0.
set -euo pipefail
COMMIT=517fb78665f824d9603a1efd0a5f2f494685f924        # tag v0.20.0
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${DEST:-}" ]; then
  mkdir -p "$HERE/$DEST"; ROOT="$(cd "$HERE/$DEST" && pwd)"
  SRC="$ROOT/source"; BLD="$ROOT/work"; PREFIX="$ROOT/palace"
else
  SRC="$HERE/vendor/palace"; BLD="$HERE/build/palace-build"; PREFIX="$HERE/build/palace"
fi
JOBS="${JOBS:-4}"
BREW="$(brew --prefix)"

if [ ! -d "$SRC" ]; then
  git clone --depth 1 --branch v0.20.0 https://github.com/awslabs/palace.git "$SRC"
fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "not the pinned source: $SRC"; exit 1; }
# PETSc and SLEPc ignore -j and pick their own job count (8 of 10 cores here).
SLEPC="$SRC/cmake/ExternalSLEPc.cmake"
grep -q "with-make-np" "$SLEPC" || sed -i '' "s|^  \"--with-cc=|  \"--with-make-np=$JOBS\"\n&|" "$SLEPC"

# Some bundled dependencies still ask for a pre-3.5 CMake, which CMake 4 rejects.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

# An old copy of the C++ headers (libc++ 13, October 2023) is still in
# /Library/Developer/CommandLineTools/usr/include/c++/v1 on this Mac and hides the
# current ones in the SDK, so C++20 code does not compile. Name the SDK ones.
CXXFLAGS_SDK="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"

cmake -S "$SRC" -B "$BLD" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_CXX_FLAGS="$CXXFLAGS_SDK" \
  -DCMAKE_Fortran_COMPILER="$BREW/bin/gfortran" \
  -DOPENBLAS_DIR="$BREW/opt/openblas" \
  -DPALACE_WITH_MUMPS=ON \
  -DPALACE_WITH_SUPERLU=ON \
  -DPALACE_WITH_SLEPC=ON

cmake --build "$BLD" -j "$JOBS"
{ date; echo "palace $COMMIT"; for t in cmake gcc open-mpi openblas; do brew list --versions $t; done
  /usr/bin/clang --version | head -1; echo "SDK $(xcrun --show-sdk-version)"; } > "$PREFIX/BUILD.txt"
echo "Palace installed in $PREFIX"

# The shipped example against the reference energies in Palace's repository. Waits for any solve that is running.
if [ -x "$HERE/build/venv/bin/python" ]; then
  cd "$HERE" && PALACE="$PREFIX/bin/palace" build/venv/bin/python -B run.py example > /dev/null && build/venv/bin/python -B check_example.py | tail -1
fi
