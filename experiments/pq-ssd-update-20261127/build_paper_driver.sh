#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 BUILD_DIR" >&2
    exit 2
fi

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$experiment/../.." && pwd)
mkdir -p -- "$1"
build=$(cd -- "$1" && pwd)
compiler=${CXX:-g++-11}

if [[ $(uname -s) != Linux ]] || ! grep -qw avx512f /proc/cpuinfo; then
    echo "The formal benchmark driver requires Linux on an AVX-512 host." >&2
    exit 1
fi

cmake_options=()
blas_flags=()
if [[ -n ${OPENBLAS_ROOT:-} ]]; then
    blas=$(cd -- "$OPENBLAS_ROOT" && pwd)
    cmake_options+=("-DCMAKE_PREFIX_PATH=$blas" "-DCMAKE_CXX_FLAGS=-I\"$blas/include\"")
    blas_flags+=("-I$blas/include" "-L$blas/lib" "-Wl,-rpath,$blas/lib")
fi

ADDITIONAL_DEFINITIONS="-DREORDER_COMPUTE_PQ -DUSE_TOPO_DISK" \
    cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_CXX_COMPILER=$compiler" -DBUILD_WITH_PQ=ON -DUSE_AIO=ON \
        -DBLA_VENDOR=OpenBLAS "${cmake_options[@]}"
cmake --build "$build" --target pipeann --parallel "${BUILD_JOBS:-4}"

"$compiler" -std=gnu++17 -Ofast -march=native -mtune=native -g \
    -ftree-vectorize -funroll-loops -fno-fast-math -ffp-contract=off \
    -static-libstdc++ -static-libgcc -fopenmp -fopenmp-simd \
    -DNDEBUG -DHVS_PROFILE_PHASES -DDELTA_PRUNING -DDYN_PIPE_WIDTH \
    -DENABLE_PQ_GEN -DOVERLAP_INIT -DUSE_AIO -DUSE_AVX512 \
    -DREORDER_COMPUTE_PQ -DUSE_TOPO_DISK \
    "-I$experiment/implementation" \
    "-I$repo/experiments/update-beam-v3-2026-11-17/implementation" \
    "-I$repo/experiments/update-io-v2-2026-11-17/implementation" \
    "-I$repo/experiments/update-basic-2026-11-16/implementation" \
    "-I$repo/include" "-I$repo/include/tsl/include" \
    "-I$repo/third_party/liburing/src/include" "${blas_flags[@]}" \
    "$experiment/implementation/update_store.cpp" \
    "$experiment/implementation/deg_prune.cpp" \
    "$experiment/implementation/dual_update.cpp" \
    "$experiment/dram_driver.cpp" "$build/src/libpipeann.a" \
    -laio -ljemalloc -lopenblas -pthread -o "$build/paper-driver"

printf 'Built %s\n' "$build/paper-driver"
