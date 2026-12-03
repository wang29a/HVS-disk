#!/usr/bin/env python3
"""Build and run all 6 concurrent-query gates on node3 NUMA1 / PMEM0.

Strictly isolated from NUMA2 (hvs-full-steady) and NUMA3 / NVMe3.
"""

import os
from pathlib import Path
import subprocess
import sys
import time

REMOTE_ROOT = Path("/mnt/pmem0/wz-hvs-concurrent-query-20261201")
SRC_IMPL = REMOTE_ROOT / "implementation"
SRC_CQ = REMOTE_ROOT / "concurrent-query-20261201"
FROZEN_IMPL = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/implementation")
SMALL_FIXTURE = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/small")
BUILD_ROOT = Path("/mnt/nvme3/wz/hvs-disk-build-20261027")
OPENBLAS_ROOT = Path("/mnt/nvme2/wz/disk/local/openblas")

NUMA_PREFIX = ["numactl", "--physcpubind=24-39", "--membind=1"]

COMMON_FLAGS = [
    "-DDELTA_PRUNING",
    "-DDYN_PIPE_WIDTH",
    "-DENABLE_PQ_GEN",
    "-DOVERLAP_INIT",
    "-DUSE_AIO",
    "-DUSE_AVX512",
    "-DREORDER_COMPUTE_PQ",
    "-DUSE_TOPO_DISK",
    f"-I{BUILD_ROOT}/experiments/update-beam-v3-2026-11-17/implementation",
    f"-I{BUILD_ROOT}/experiments/update-io-v2-2026-11-17/implementation",
    f"-I{BUILD_ROOT}/experiments/update-basic-2026-11-16/implementation",
    f"-I{BUILD_ROOT}/source/include",
    f"-I{BUILD_ROOT}/source/include/tsl/include",
    "-I/usr/include/mkl",
    f"-I{BUILD_ROOT}/source/third_party/liburing/src/include",
    f"-I{OPENBLAS_ROOT}/include",
    "-fopenmp",
    "-fopenmp-simd",
    "-Wall",
    "-Wextra",
    "-Wfatal-errors",
    "-Wno-class-memaccess",
    "-Wno-unused-variable",
    "-Wno-unused-parameter",
    "-Wno-unused-but-set-variable",
    "-g",
    "-std=gnu++17",
    "-march=native",
    "-mtune=native",
    "-fno-fast-math",
    "-ffp-contract=off",
]

LINK_TAIL = [
    f"{BUILD_ROOT}/build-separated/src/libpipeann.a",
    f"-L{OPENBLAS_ROOT}/lib",
    "-laio",
    "-lopenblas",
    "-pthread",
]


def run(cmd, log_path=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.monotonic()
    res = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env)
    dt = time.monotonic() - t0
    if log_path is not None:
        Path(log_path).write_text(res.stdout)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}, {dt:.2f}s): {cmd[0]}")
    print(f"  [OK in {dt:.2f}s]", flush=True)
    return res.stdout


def build_component(name, extra_flags):
    out = REMOTE_ROOT / f"check-pages-{name}"
    cmd = NUMA_PREFIX + [
        "g++-11", "-std=gnu++17", "-Wall", "-Wextra", "-Wfatal-errors", "-g",
        *extra_flags,
        str(SRC_CQ / "page_versions.cpp"),
        str(SRC_CQ / "check_page_versions.cpp"),
        "-pthread", "-o", str(out),
    ]
    run(cmd)
    return out


def build_gates(name, extra_flags, use_jemalloc=True):
    out = REMOTE_ROOT / f"check-gates-{name}"
    libs = list(LINK_TAIL)
    if use_jemalloc:
        libs.insert(-1, "-ljemalloc")
    cmd = NUMA_PREFIX + [
        "g++-11",
        f"-I{SRC_IMPL}",
        f"-I{SRC_CQ}",
        "-DHVS_CONCURRENT_QUERY",
        *COMMON_FLAGS,
        *extra_flags,
        str(SRC_IMPL / "update_store.cpp"),
        str(SRC_IMPL / "deg_prune.cpp"),
        str(SRC_IMPL / "dual_update.cpp"),
        str(SRC_CQ / "direct_aio.cpp"),
        str(SRC_CQ / "page_versions.cpp"),
        str(SRC_CQ / "dual_update_concurrent.cpp"),
        str(SRC_CQ / "check_concurrent_gates.cpp"),
        *libs,
        "-o", str(out),
    ]
    run(cmd)
    return out


def build_baseline_parity():
    out = REMOTE_ROOT / "check-baseline-parity"
    cmd = NUMA_PREFIX + [
        "g++-11",
        f"-I{SRC_IMPL}",
        *COMMON_FLAGS,
        "-O3", "-DNDEBUG",
        str(SRC_IMPL / "update_store.cpp"),
        str(SRC_IMPL / "deg_prune.cpp"),
        str(SRC_IMPL / "dual_update.cpp"),
        str(SRC_CQ / "check_baseline_parity.cpp"),
        *LINK_TAIL,
        "-ljemalloc",
        "-o", str(out),
    ]
    run(cmd)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    logs = REMOTE_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    work = REMOTE_ROOT / "gate-work"
    work.mkdir(parents=True, exist_ok=True)

    # 1. Component tests: ordinary, ASan, TSan
    if only in ("all", "components"):
        for name, flags in [
            ("ordinary", ["-O2"]),
            ("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
            ("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"]),
        ]:
            bin_path = build_component(name, flags)
            run(NUMA_PREFIX + [bin_path, str(work)], log_path=logs / f"component-v2-{name}.log")

    # 2. Gate 4 frozen baseline binary vs new binary (concurrent_query=false)
    if only in ("all", "ordinary"):
        baseline_bin = build_baseline_parity()
        ordinary_bin = build_gates("ordinary", ["-O3", "-DNDEBUG"], use_jemalloc=True)
        baseline_txt = work / "baseline-parity.txt"
        new_txt = work / "new-disabled-parity.txt"
        run(NUMA_PREFIX + [baseline_bin, str(SMALL_FIXTURE), str(work / "base"), str(baseline_txt)],
            log_path=logs / "gate4-baseline.log")
        run(NUMA_PREFIX + [ordinary_bin, str(SMALL_FIXTURE), str(work / "ord-all"), "all", str(new_txt)],
            log_path=logs / "gates-ordinary-all.log")

        b_text = baseline_txt.read_text()
        n_text = new_txt.read_text()
        if b_text != n_text:
            raise RuntimeError(f"Gate 4 byte-for-byte parity MISMATCH!\nBaseline:\n{b_text}\nNew:\n{n_text}")
        print("[PASS] Gate 4 EXACT BYTE-FOR-BYTE PARITY with frozen pre-existing executor verified!\n" + b_text, flush=True)

    # 3. ASan + UBSan build (DRAM + PMEM0 O_DIRECT)
    if only in ("all", "asan"):
        asan_bin = build_gates("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"], use_jemalloc=False)
        asan_env = dict(os.environ)
        asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=1"
        run(NUMA_PREFIX + [asan_bin, str(SMALL_FIXTURE), str(work / "asan-all"), "all"],
            log_path=logs / "gates-asan-all.log", env=asan_env)

    # 4. TSan build (DRAM + PMEM0 O_DIRECT)
    if only in ("all", "tsan"):
        tsan_bin = build_gates("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"], use_jemalloc=False)
        tsan_env = dict(os.environ)
        tsan_env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
        run(NUMA_PREFIX + [tsan_bin, str(SMALL_FIXTURE), str(work / "tsan-all"), "all"],
            log_path=logs / "gates-tsan-all.log", env=tsan_env)

    print(f"\n=== CONCURRENT GATES ({only}) PASSED ===", flush=True)


if __name__ == "__main__":
    main()
