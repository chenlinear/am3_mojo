#!/usr/bin/env bash
# Build the original C++ AM3 v1.2.0 (commit 04d63d9, gitlab.desy.de/am3/am3),
# the reference for tests/reference and the benchmark:
#   work/build/serial/libpython   the unmodified original (serial build)
#   work/build/fixed/libpython    the same with am3_fixes.patch (the AM3 bugs
#                                 that am3_mojo fixes): the like-for-like
#                                 reference for the comparisons
# The script downloads GSL 2.8, Eigen 3.4.0 and, on macOS, LLVM libomp 19.1.7,
# and builds them into work/deps. It keeps an archive only if the archive has
# the SHA-256 that the script pins (fetch). The Python environment (`uv sync`)
# provides cmake, ninja and pybind11. The script skips a step whose result
# exists and is current, so you can run it again.
#
# Environment variables:
#   AM3_REFERENCE_DIR   work directory (default: tests/reference/work)
#   AM3_SOURCE_DIR      an existing AM3 source tree to use instead of cloning
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${AM3_REFERENCE_DIR:-$HERE/work}"
COMMIT=04d63d9cfe2f0dc9725dfe9c5dfc46cbf50eab68
PY="$ROOT/.venv/bin/python"
export PATH="$ROOT/.venv/bin:$PATH"
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
DEPS="$WORK/deps"
PREFIX="$DEPS/install"
# GSL's libtool and the compiler flags of the AM3 build split a path at a
# space.
case "$WORK" in
    *[[:space:]]*)
        echo "the work directory ($WORK) holds a space, which the builds of" \
            "GSL and AM3 cannot take: set AM3_REFERENCE_DIR to a folder" \
            "without one"
        exit 1 ;;
esac
mkdir -p "$WORK" "$DEPS"

say() { printf '\n==> %s\n' "$*"; }
sha256() {  # Linux has sha256sum, and macOS has shasum.
    if command -v sha256sum >/dev/null; then
        sha256sum "$1"
    else
        shasum -a 256 "$1"
    fi | cut -d' ' -f1
}
# fetch keeps a file only if it has the pinned SHA-256. So the scripts of a
# wrong file never run. A wrong file is an interrupted download, a page that a
# proxy or a broken mirror sends with HTTP 200, or another file under the name
# of the archive.
fetch() {
    if [ -f "$2" ]; then
        if [ "$(sha256 "$2")" = "$3" ]; then return; fi
        echo "$2 does not have the pinned SHA-256: downloading it again" >&2
        rm -f "$2"
    fi
    curl -fL --retry 3 -o "$2.part" "$1"
    if [ "$(sha256 "$2.part")" != "$3" ]; then
        rm -f "$2.part"
        echo "error: $1 sent a file without the pinned SHA-256 $3 (a proxy or" \
            "mirror page?); deleted it instead of keeping it as $2" >&2
        return 1
    fi
    mv "$2.part" "$2"
}
[ -x "$PY" ] \
    || { echo "Python environment not found: run 'uv sync' first"; exit 1; }
command -v cmake >/dev/null && command -v ninja >/dev/null \
    || { echo "cmake/ninja missing: run 'uv sync'"; exit 1; }

SRC="${AM3_SOURCE_DIR:-$WORK/am3}"
if [ ! -f "$SRC/CMakeLists.txt" ]; then
    [ ! -e "$SRC" ] \
        || { echo "$SRC holds no AM3 source: remove it, or set AM3_SOURCE_DIR"
             exit 1; }
    say "cloning AM3 ($COMMIT)"
    # The clone moves into place only at the commit, so the script does not
    # keep an interrupted clone.
    rm -rf "$SRC.part"
    git clone -q https://gitlab.desy.de/am3/am3.git "$SRC.part"
    git -C "$SRC.part" checkout -q "$COMMIT"
    mv "$SRC.part" "$SRC"
fi
# Without these checks, the script builds and patches a git checkout at another
# commit, or with changes to its files, as AM3 v1.2.0. A worktree or submodule,
# whose .git is a file, is also a git checkout.
if [ -e "$SRC/.git" ]; then
    if [ "$(git -C "$SRC" rev-parse HEAD)" != "$COMMIT" ]; then
        echo "$SRC is not at AM3 commit $COMMIT: check it out there"
        exit 1
    fi
    if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]; then
        echo "$SRC has local changes: AM3 must be built unmodified"
        exit 1
    fi
fi

# Change these versions together with the SHA-256 of each archive. Other
# versions install every dependency again. They also build AM3 again, because
# the stamps of the AM3 builds hold the versions.
DEP_VERSIONS="gsl-2.8 eigen-3.4.0 llvm-19.1.7"
if [ "$(cat "$PREFIX/.stamp" 2>/dev/null)" != "$DEP_VERSIONS" ]; then
    rm -rf "$PREFIX"
fi
if [ ! -f "$PREFIX/lib/libgsl.a" ]; then
    say "building GSL 2.8"
    fetch https://ftp.gnu.org/gnu/gsl/gsl-2.8.tar.gz "$DEPS/gsl-2.8.tar.gz" \
        6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190
    tar -xzf "$DEPS/gsl-2.8.tar.gz" -C "$DEPS"
    (cd "$DEPS/gsl-2.8" && CFLAGS="-O2 -fPIC" ./configure --prefix="$PREFIX" \
        --disable-shared --enable-static >/dev/null \
        && make -j"$JOBS" >/dev/null && make install >/dev/null)
fi
if [ ! -d "$PREFIX/share/eigen3/cmake" ]; then
    say "installing Eigen 3.4.0"
    # GitLab makes this archive on request. If its bytes change, fetch stops
    # and does not install them.
    fetch \
        https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
        "$DEPS/eigen-3.4.0.tar.gz" \
        8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    tar -xzf "$DEPS/eigen-3.4.0.tar.gz" -C "$DEPS"
    cmake -S "$DEPS/eigen-3.4.0" -B "$DEPS/eigen-build" -G Ninja \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" >/dev/null
    cmake --install "$DEPS/eigen-build" >/dev/null
fi
# AM3's CMakeLists requires OpenMP, but the reference is serial. The OpenMP
# flags leave out -fopenmp (on macOS they only point at the headers), so the
# compiler ignores the pragmas.
if [ "$(uname)" = Darwin ]; then
    if [ ! -f "$PREFIX/lib/libomp.dylib" ]; then
        say "building LLVM libomp 19.1.7"
        R=https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7
        fetch "$R/openmp-19.1.7.src.tar.xz" "$DEPS/openmp-19.1.7.src.tar.xz" \
            bd7e6901ab086fd268750363017935fd4a717c153dad3c2aab86cb0140d9e3fe
        fetch "$R/cmake-19.1.7.src.tar.xz" "$DEPS/cmake-19.1.7.src.tar.xz" \
            11c5a28f90053b0c43d0dec3d0ad579347fc277199c005206b963c19aae514e3
        mkdir -p "$DEPS/llvm"
        # One command per line, because inside an && list, set -e stops only
        # at a failure of the last command.
        tar -xJf "$DEPS/openmp-19.1.7.src.tar.xz" -C "$DEPS/llvm"
        rm -rf "$DEPS/llvm/openmp"
        mv "$DEPS/llvm/openmp-19.1.7.src" "$DEPS/llvm/openmp"
        tar -xJf "$DEPS/cmake-19.1.7.src.tar.xz" -C "$DEPS/llvm"
        rm -rf "$DEPS/llvm/cmake"
        mv "$DEPS/llvm/cmake-19.1.7.src" "$DEPS/llvm/cmake"
        cmake -S "$DEPS/llvm/openmp" -B "$DEPS/omp-build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
            -DLIBOMP_INSTALL_ALIASES=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF \
            >/dev/null
        cmake --build "$DEPS/omp-build" >/dev/null
        cmake --install "$DEPS/omp-build" >/dev/null
    fi
    OMP_ARGS=(-DOpenMP_CXX_FLAGS="-I$PREFIX/include" -DOpenMP_CXX_LIB_NAMES=omp
              -DOpenMP_omp_LIBRARY="$PREFIX/lib/libomp.dylib")
else
    GOMP="$(c++ -print-file-name=libgomp.so)"
    OMP_ARGS=(-DOpenMP_CXX_FLAGS="-DAM3_SERIAL_REFERENCE"
              -DOpenMP_CXX_LIB_NAMES=gomp -DOpenMP_gomp_LIBRARY="$GOMP")
fi
printf '%s\n' "$DEP_VERSIONS" >"$PREFIX/.stamp"

PYBIND="$("$PY" -c 'import pybind11; print(pybind11.get_cmake_dir())')"
EXT="$("$PY" -c \
    'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
build() {
    local out="$WORK/build/$1"
    local args=(-S "$2" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
        -DCMAKE_INSTALL_RPATH="$PREFIX/lib" -DCMAKE_PREFIX_PATH="$PREFIX"
        -DEigen3_DIR="$PREFIX/share/eigen3/cmake" -DGSL_ROOT_DIR="$PREFIX"
        "${OMP_ARGS[@]}" -DPython_EXECUTABLE="$PY" -Dpybind11_DIR="$PYBIND")
    # A module from before a change of COMMIT, of the dependencies or of the
    # flags has another stamp, so the script builds it again.
    local stamp="$COMMIT $DEP_VERSIONS ${args[*]}"
    if [ -f "$out/libpython/am3$EXT" ] \
            && [ "$(cat "$out/.stamp" 2>/dev/null)" = "$stamp" ]; then
        return
    fi
    # The folder holds no module for this Python (the module of another Python,
    # or an unfinished build), or it has another stamp. The script configures
    # it from the start, because CMake caches the Python that it found.
    rm -rf "$out"
    say "building AM3 ($1)"
    cmake "${args[@]}" >/dev/null
    # ninja prints the compiler's errors to its standard output.
    cmake --build "$out" >"$out.log" 2>&1 \
        || { tail -n 40 "$out.log"
             echo "AM3 ($1) failed to build: see $out.log"; exit 1; }
    # The module loads libomp through @rpath, so it needs a copy next to it.
    if [ "$(uname)" = Darwin ]; then
        cp "$PREFIX/lib/libomp.dylib" "$out/libpython/"
    fi
    printf '%s\n' "$stamp" >"$out/.stamp"
}
build serial "$SRC"
# The fixed source is only current for one patch and one COMMIT.
if [ ! -f "$WORK/src-fixed/.patch" ] \
        || ! cmp -s "$HERE/am3_fixes.patch" "$WORK/src-fixed/.patch" \
        || [ "$(cat "$WORK/src-fixed/.commit" 2>/dev/null)" != "$COMMIT" ]; then
    rm -rf "$WORK/src-fixed" "$WORK/build/fixed"
    # Without the /., cp -R copies a symlinked $SRC as the link. The steps
    # below then change the checkout that it points to.
    mkdir "$WORK/src-fixed"
    cp -R "$SRC/." "$WORK/src-fixed"
    rm -rf "$WORK/src-fixed/.git"
    # With fuzz 0, a hunk whose context differs fails. It does not land
    # elsewhere.
    patch -F0 -d "$WORK/src-fixed" -p1 < "$HERE/am3_fixes.patch"
    printf '%s\n' "$COMMIT" >"$WORK/src-fixed/.commit"
    cp "$HERE/am3_fixes.patch" "$WORK/src-fixed/.patch"
fi
build fixed "$WORK/src-fixed"

"$PY" - "$WORK" <<'PYEOF'
import os, subprocess, sys
ok = True
for b in ('serial', 'fixed'):
    d = os.path.join(sys.argv[1], 'build', b, 'libpython')
    r = subprocess.run(
        [sys.executable, '-c',
         f'import sys; sys.path.insert(0, {d!r}); import am3; am3.AM3()'],
        capture_output=True, text=True)
    ok &= r.returncode == 0
    print(f'reference {b:7s}',
          'OK' if r.returncode == 0 else 'FAILED\n' + r.stderr[-2000:])
sys.exit(0 if ok else 1)
PYEOF
