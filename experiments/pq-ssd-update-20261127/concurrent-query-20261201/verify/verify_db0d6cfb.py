#!/usr/bin/env python3
"""Exact verification suite on node3 /var/tmp (zero PMEM, zero /mnt/nvme3) for commit db0d6cfb."""

import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/var/tmp/wz-hvs-verify-db0d6cfb")
SRC_NEW = ROOT / "db0d6cfb"
SRC_OLD = ROOT / "faf8238a"
IMPL_NEW = SRC_NEW / "experiments/pq-ssd-update-20261127/implementation"
CQ_NEW = SRC_NEW / "experiments/pq-ssd-update-20261127/concurrent-query-20261201"
IMPL_OLD = SRC_OLD / "experiments/pq-ssd-update-20261127/implementation"
SMALL_FIXTURE = Path("/var/tmp/wz-hvs-concurrent-query-20261201/small-fixture-5k")
OPENBLAS_ROOT = Path("/mnt/nvme2/wz/disk/local/openblas")
BUILD_PIPEANN = ROOT / "build-pipeann"
LOGS = ROOT / "logs"
WORK = ROOT / "work"

NUMA_PREFIX = ["numactl", "--physcpubind=24-39", "--membind=1"]


def run(cmd, log_path=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.monotonic()
    res = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env)
    dt = time.monotonic() - t0
    if log_path is not None:
        Path(log_path).write_text(res.stdout)
    if res.stdout:
        tail = "\n".join(res.stdout.splitlines()[-25:])
        print(tail, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}, {dt:.2f}s): {cmd[0]} (log={log_path})")
    print(f"  [OK in {dt:.2f}s] -> {log_path or 'stdout'}", flush=True)
    return res.stdout


def ensure_libpipeann():
    lib = BUILD_PIPEANN / "src/libpipeann.a"
    if lib.exists():
        return lib
    env = dict(os.environ)
    env["ADDITIONAL_DEFINITIONS"] = "-DREORDER_COMPUTE_PQ -DUSE_TOPO_DISK"
    env["CMAKE_PREFIX_PATH"] = str(OPENBLAS_ROOT)
    run(
        NUMA_PREFIX + [
            "cmake", "-S", str(SRC_NEW), "-B", str(BUILD_PIPEANN),
            "-DBUILD_WITH_PQ=ON",
            "-DCMAKE_CXX_COMPILER=g++-11",
            "-DCMAKE_C_COMPILER=gcc-11",
            f"-DCMAKE_INCLUDE_PATH={OPENBLAS_ROOT}/include",
            f"-DCMAKE_LIBRARY_PATH={OPENBLAS_ROOT}/lib",
        ],
        log_path=LOGS / "00-cmake-configure.log",
        env=env,
    )
    run(
        NUMA_PREFIX + ["cmake", "--build", str(BUILD_PIPEANN), "--target", "pipeann", "-j", "8"],
        log_path=LOGS / "00-cmake-build-pipeann.log",
        env=env,
    )
    assert lib.exists(), f"missing built {lib}"
    return lib


def common_flags():
    return [
        "-DDELTA_PRUNING",
        "-DDYN_PIPE_WIDTH",
        "-DENABLE_PQ_GEN",
        "-DOVERLAP_INIT",
        "-DUSE_AIO",
        "-DUSE_AVX512",
        "-DREORDER_COMPUTE_PQ",
        "-DUSE_TOPO_DISK",
        f"-I{SRC_NEW}/experiments/update-beam-v3-2026-11-17/implementation",
        f"-I{SRC_NEW}/experiments/update-io-v2-2026-11-17/implementation",
        f"-I{SRC_NEW}/experiments/update-basic-2026-11-16/implementation",
        f"-I{SRC_NEW}/include",
        f"-I{SRC_NEW}/include/tsl/include",
        "-I/usr/include/mkl",
        f"-I{SRC_NEW}/third_party/liburing/src/include",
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


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    lib = ensure_libpipeann()
    link_tail = [str(lib), f"-L{OPENBLAS_ROOT}/lib", "-laio", "-lopenblas", "-pthread"]
    cflags = common_flags()

    # 1. Parity: faf8238a vs db0d6cfb (all new switches OFF, HVS_CONCURRENT_QUERY OFF)
    print("\n=== CHECK 1: faf8238a vs db0d6cfb (HVS_CONCURRENT_QUERY=OFF, all switches OFF) ===", flush=True)
    for tag, impl_dir in [("faf8238a", IMPL_OLD), ("db0d6cfb-off", IMPL_NEW)]:
        out_bin = ROOT / f"parity-{tag}"
        run(
            NUMA_PREFIX + [
                "g++-11", f"-I{impl_dir}", *cflags, "-O3", "-DNDEBUG",
                str(impl_dir / "update_store.cpp"),
                str(impl_dir / "deg_prune.cpp"),
                str(impl_dir / "dual_update.cpp"),
                str(CQ_NEW / "check_baseline_parity.cpp"),
                *link_tail, "-ljemalloc", "-o", str(out_bin),
            ],
            log_path=LOGS / f"01-build-parity-{tag}.log",
        )
        run(
            NUMA_PREFIX + [str(out_bin), str(SMALL_FIXTURE), str(WORK / f"parity-{tag}"), str(WORK / f"parity-{tag}.txt")],
            log_path=LOGS / f"01-run-parity-{tag}.log",
        )
    t_old = (WORK / "parity-faf8238a.txt").read_text()
    t_new = (WORK / "parity-db0d6cfb-off.txt").read_text()
    if t_old != t_new:
        raise RuntimeError(f"PARITY MISMATCH faf8238a vs db0d6cfb-off!\nfaf8238a:\n{t_old}\ndb0d6cfb:\n{t_new}")
    print("[PASS] CHECK 1: db0d6cfb (HVS_CONCURRENT_QUERY=OFF) == faf8238a BYTE-FOR-BYTE!\n" + t_old, flush=True)

    # 2. Parity: coord_page_bytes=4096 vs 8192 on db0d6cfb (G1 & G3-final, DRAM & DISK)
    print("\n=== CHECK 2: db0d6cfb coord_page_bytes=4096 vs 8192 BYTE-FOR-BYTE ===", flush=True)
    c4_bin = ROOT / "check-coord4k-parity"
    run(
        NUMA_PREFIX + [
            "g++-11", f"-I{IMPL_NEW}", f"-I{CQ_NEW}", "-DHVS_CONCURRENT_QUERY",
            *cflags, "-O3", "-DNDEBUG",
            str(IMPL_NEW / "update_store.cpp"),
            str(IMPL_NEW / "deg_prune.cpp"),
            str(IMPL_NEW / "dual_update.cpp"),
            str(CQ_NEW / "direct_aio.cpp"),
            str(CQ_NEW / "page_versions.cpp"),
            str(CQ_NEW / "dual_update_concurrent.cpp"),
            str(ROOT / "check_coord4k_parity.cpp"),
            *link_tail, "-ljemalloc", "-o", str(c4_bin),
        ],
        log_path=LOGS / "02-build-coord4k-parity.log",
    )
    run(
        NUMA_PREFIX + [str(c4_bin), str(SMALL_FIXTURE), str(WORK / "coord4k-parity")],
        log_path=LOGS / "02-run-coord4k-parity.log",
    )

    # 3. Component + 8 Gates under Ordinary (-O3), ASan+UBSan+LSan, TSan
    print("\n=== CHECK 3: db0d6cfb Component + 8 Gates (Ordinary / ASan / TSan) ===", flush=True)
    for name, flags in [
        ("ordinary", ["-O2"]),
        ("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
        ("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"]),
    ]:
        pbin = ROOT / f"check-pages-{name}"
        run(
            NUMA_PREFIX + [
                "g++-11", "-std=gnu++17", "-Wall", "-Wextra", "-Wfatal-errors", "-g",
                *flags, str(CQ_NEW / "page_versions.cpp"), str(CQ_NEW / "check_page_versions.cpp"),
                "-pthread", "-o", str(pbin),
            ],
            log_path=LOGS / f"03-build-pages-{name}.log",
        )
        run(NUMA_PREFIX + [str(pbin), str(WORK / f"pages-{name}")], log_path=LOGS / f"03-run-pages-{name}.log")

    def build_gates(name, extra_flags, use_jemalloc):
        out = ROOT / f"check-gates-{name}"
        libs = list(link_tail)
        if use_jemalloc:
            libs.insert(-1, "-ljemalloc")
        run(
            NUMA_PREFIX + [
                "g++-11", f"-I{IMPL_NEW}", f"-I{CQ_NEW}", "-DHVS_CONCURRENT_QUERY",
                *cflags, *extra_flags,
                str(IMPL_NEW / "update_store.cpp"),
                str(IMPL_NEW / "deg_prune.cpp"),
                str(IMPL_NEW / "dual_update.cpp"),
                str(CQ_NEW / "direct_aio.cpp"),
                str(CQ_NEW / "page_versions.cpp"),
                str(CQ_NEW / "dual_update_concurrent.cpp"),
                str(CQ_NEW / "check_concurrent_gates.cpp"),
                *libs, "-o", str(out),
            ],
            log_path=LOGS / f"04-build-gates-{name}.log",
        )
        return out

    ord_bin = build_gates("ordinary", ["-O3", "-DNDEBUG"], True)
    ord_parity = WORK / "parity-db0d6cfb-cq-compiled-disabled.txt"
    run(
        NUMA_PREFIX + [str(ord_bin), str(SMALL_FIXTURE), str(WORK / "gates-ordinary"), "all", str(ord_parity)],
        log_path=LOGS / "04-run-gates-ordinary-all.log",
    )
    if ord_parity.read_text() != t_old:
        raise RuntimeError("Gate 4 parity mismatch against faf8238a!")
    print("[PASS] Gate 4 (cq compiled, disabled) == faf8238a BYTE-FOR-BYTE!", flush=True)

    asan_bin = build_gates("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"], False)
    asan_env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1")
    run(
        NUMA_PREFIX + [str(asan_bin), str(SMALL_FIXTURE), str(WORK / "gates-asan"), "dram"],
        log_path=LOGS / "04-run-gates-asan-dram.log",
        env=asan_env,
    )

    tsan_bin = build_gates("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"], False)
    tsan_env = dict(os.environ, TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1")
    run(
        NUMA_PREFIX + [str(tsan_bin), str(SMALL_FIXTURE), str(WORK / "gates-tsan"), "dram"],
        log_path=LOGS / "04-run-gates-tsan-dram.log",
        env=tsan_env,
    )

    print("\n================ ALL db0d6cfb PRE-MERGE VERIFICATIONS PASSED ================", flush=True)


if __name__ == "__main__":
    main()
