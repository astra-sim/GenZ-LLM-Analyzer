#!/usr/bin/env bash
# Fetch, patch and build the Ramulator 2 submodule (third_party/ramulator2) for GenZ's
# memory_engine="ramulator" and GenZ.memory_trace.
#
# GenZ's changes to Ramulator live outside the submodule, as third_party/patches/ramulator2-*.patch.
# They are applied before building; a patch that is already applied is skipped. To return the
# submodule to upstream: git -C third_party/ramulator2 checkout .
#
#   scripts/build_ramulator.sh            # build (skips if already built)
#   scripts/build_ramulator.sh --force    # rebuild
#
# Environment:
#   PYTHON  Python to build the bindings for (default: python3 on PATH). Must be the
#           interpreter you run GenZ with, Python >= 3.10, with pyyaml installed.
#   CXX     C++20 compiler (default: first of g++ >= 12, gcc-toolset-1x, clang++ >= 16).
#   JOBS    parallel build jobs (default: nproc).
#
# GenZ runs this script by itself the first time Ramulator is needed
# (set GENZ_RAMULATOR_AUTOBUILD=0 to disable that).
set -euo pipefail

REPO=$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SUB=third_party/ramulator2
RAM="$REPO/$SUB"
PY=${PYTHON:-python3}
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

die() { echo "build_ramulator: $*" >&2; exit 1; }

check_import() {  # built, and built with the patches (StepSimulation comes from one)
  PYTHONPATH="$RAM/python" "$PY" -c "import ramulator._ramulator as m; m.StepSimulation" >/dev/null 2>&1
}

# 1. Python
command -v "$PY" >/dev/null 2>&1 || die "Python '$PY' not found (set PYTHON=...)"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || die "Ramulator's Python bindings need Python >= 3.10 ($PY is $("$PY" -V 2>&1))"
"$PY" -c 'import yaml' 2>/dev/null \
  || die "pyyaml is missing for $PY (pip install pyyaml)"

if [ "$FORCE" = 0 ] && [ -f "$RAM/CMakeLists.txt" ] && check_import; then
  echo "Ramulator 2 is already built ($RAM)"; exit 0
fi

# 2. Source: initialize the submodule if it was cloned without --recurse-submodules
if [ ! -f "$RAM/CMakeLists.txt" ]; then
  echo "Fetching the $SUB submodule"
  git -C "$REPO" submodule update --init "$SUB" \
    || die "could not fetch $SUB (run: git submodule update --init $SUB)"
fi

# 3. GenZ's patches
PATCHES="$REPO/third_party/patches"
for p in "$PATCHES"/ramulator2-*.patch; do
  [ -e "$p" ] || continue
  name=$(basename "$p")
  if git -C "$RAM" apply --reverse --check "$p" >/dev/null 2>&1; then
    echo "Patch $name: already applied"
  elif git -C "$RAM" apply --check "$p" >/dev/null 2>&1; then
    git -C "$RAM" apply "$p"
    echo "Patch $name: applied"
  else
    die "patch $name does not apply to $SUB (restore it with: git -C $SUB checkout . ; or update the patch)"
  fi
done

# 4. Tools
command -v cmake >/dev/null 2>&1 || die "cmake >= 3.14 is required"

cxx_ok() {  # $1 = compiler; accepts g++ >= 12 or clang++ >= 16
  local v major
  command -v "$1" >/dev/null 2>&1 || return 1
  v=$("$1" -dumpfullversion -dumpversion 2>/dev/null | head -1) || return 1
  major=${v%%.*}
  case "$("$1" --version 2>/dev/null | head -1)" in
    *clang*) [ "${major:-0}" -ge 16 ] ;;
    *)       [ "${major:-0}" -ge 12 ] ;;
  esac
}

if [ -z "${CXX:-}" ]; then
  for c in g++ g++-15 g++-14 g++-13 g++-12 \
           /opt/rh/gcc-toolset-15/root/usr/bin/g++ /opt/rh/gcc-toolset-14/root/usr/bin/g++ \
           /opt/rh/gcc-toolset-13/root/usr/bin/g++ /opt/rh/gcc-toolset-12/root/usr/bin/g++ \
           clang++; do
    if cxx_ok "$c"; then CXX=$(command -v "$c"); break; fi
  done
  [ -n "${CXX:-}" ] || die "no C++20 compiler found (need g++ >= 12 or clang++ >= 16; set CXX=...)"
else
  cxx_ok "$CXX" || echo "build_ramulator: warning: $CXX may not support C++20" >&2
fi
export CXX

# 5. Build (a build directory configured with another compiler/Python is reset)
BUILD="$RAM/build"
if [ -f "$BUILD/CMakeCache.txt" ]; then
  if ! grep -q "CMAKE_CXX_COMPILER:[A-Z]*=$CXX\$" "$BUILD/CMakeCache.txt" \
     || ! grep -q "CMAKE_HOME_DIRECTORY:INTERNAL=$RAM\$" "$BUILD/CMakeCache.txt"; then
    rm -rf "$BUILD"
  fi
fi
echo "Building Ramulator 2 with $CXX for $("$PY" -V 2>&1) ($("$PY" -c 'import sys; print(sys.executable)'))"
BUILD_DIR="$BUILD" sh "$RAM/build.sh" -DCMAKE_CXX_COMPILER="$CXX" \
  -DPython_EXECUTABLE="$(command -v "$PY")"

check_import || die "build finished but 'import ramulator' fails with $PY"
echo "Ramulator 2 built: $RAM/python"
