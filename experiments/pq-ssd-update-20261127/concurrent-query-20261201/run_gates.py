#!/usr/bin/env python3
"""Build and run all 8 concurrent-query + space-reclamation gates on node3 NUMA1 / /var/tmp.

Zero PMEM usage; isolated from NUMA2/NUMA3/NVMe3 timed workloads.
"""

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

REMOTE_ROOT = Path("/var/tmp/wz-hvs-concurrent-query-20261201")
SRC_IMPL = REMOTE_ROOT / "implementation"
SRC_CQ = REMOTE_ROOT / "concurrent-query-20261201"
SMALL_FIXTURE = REMOTE_ROOT / "small-fixture-5k"
FROZEN_INITIAL = Path("/mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs/initial")
FROZEN_REPORT = Path("/mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs/report-cohort")
BUILDER_BIN = Path("/mnt/nvme3/wz/hvs-laion-full-20261119/bin/build-B")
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


def _pack_range(intervals):
    result = []
    for lo, hi in sorted(intervals):
        start, end = math.floor(lo * 100), math.ceil(hi * 100)
        if start == end == 0:
            end = 1
        if result and result[-1][1] >= start:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    while len(result) > 2:
        i = min(range(len(result) - 1), key=lambda j: result[j + 1][0] - result[j][1])
        result[i : i + 2] = [(result[i][0], result[i + 1][1])]
    return bytes(x for r in result for x in r)


def ensure_small_fixture():
    if (SMALL_FIXTURE / "compact" / "graph.pages").exists() and (SMALL_FIXTURE / "report" / "x.bin").exists():
        return
    print(f"[setup] Building 5K small fixture at {SMALL_FIXTURE} (zero PMEM)...", flush=True)
    if SMALL_FIXTURE.exists():
        shutil.rmtree(SMALL_FIXTURE)
    SMALL_FIXTURE.mkdir(parents=True)
    base, extra = 5000, 1000
    total = base + extra
    dx = dy = 512
    # Read first 6000 dual vectors from frozen-inputs/initial/coordinates.pages (2 records per 8192B page)
    init_x = bytearray()
    init_y = bytearray()
    ins_x = bytearray()
    ins_y = bytearray()
    coord_pages_out = bytearray()
    with (FROZEN_INITIAL / "coordinates.pages").open("rb") as f:
        pages_needed = (total + 1) // 2
        raw = f.read(pages_needed * 8192)
    coord_pages_out.extend(raw[: ((base + 1) // 2) * 8192])
    if base % 2 == 1:
        coord_pages_out[-4096:] = b"\x00" * 4096
    for i in range(total):
        page_off = (i // 2) * 8192 + (i % 2) * 4096
        vx = raw[page_off : page_off + 2048]
        vy = raw[page_off + 2048 : page_off + 4096]
        if i < base:
            init_x.extend(vx)
            init_y.extend(vy)
        else:
            ins_x.extend(vx)
            ins_y.extend(vy)

    def write_mat(path, n, d, payload):
        with path.open("wb") as out:
            out.write(struct.pack("<II", n, d))
            out.write(payload)

    write_mat(SMALL_FIXTURE / "initial-x.bin", base, dx, init_x)
    write_mat(SMALL_FIXTURE / "initial-y.bin", base, dy, init_y)
    write_mat(SMALL_FIXTURE / "insert-x.bin", extra, dx, ins_x)
    write_mat(SMALL_FIXTURE / "insert-y.bin", extra, dy, ins_y)

    # Build a deterministic strongly-connected 5000-node graph (degree=20, max_degree=40)
    # directly with mixed alpha ranges so alpha filtering, pruning, and BFS reachability all work.
    import random

    rng = random.Random(20261203)
    compact = SMALL_FIXTURE / "compact"
    compact.mkdir()
    degree = 40
    stride = 8
    width = 4 + stride * degree
    per_page = 8192 // width
    entries = [0, 1250, 2500, 3750]
    meta = bytearray(8192)
    struct.pack_into("<5I", meta, 0, base, dx, dy, degree, 2)
    struct.pack_into("<Q", meta, 20, per_page)
    struct.pack_into("<I", meta, 28, len(entries))
    for i, e in enumerate(entries):
        struct.pack_into("<I", meta, 32 + 4 * i, e)
    (compact / "index.meta").write_bytes(meta)

    with (compact / "graph.pages").open("wb") as pages:
        page = bytearray(8192)
        for node in range(base):
            nbrs = []
            seen = {node}
            # 4 deterministic ring neighbors for guaranteed strong connectivity
            for delta in (1, -1, 7, -7):
                t = (node + delta) % base
                if t not in seen:
                    seen.add(t)
                    nbrs.append((t, bytes([0, 100, 0, 0])))
            # 16 deterministic random shortcuts with varied alpha ranges
            while len(nbrs) < 20:
                t = rng.randrange(base)
                if t not in seen:
                    seen.add(t)
                    mode = len(nbrs) % 3
                    if mode == 0:
                        rbytes = bytes([0, 100, 0, 0])
                    elif mode == 1:
                        rbytes = bytes([0, 55, 70, 100])
                    else:
                        rbytes = bytes([15, 85, 0, 0])
                    nbrs.append((t, rbytes))
            offset = (node % per_page) * width
            struct.pack_into("<I", page, offset, len(nbrs))
            for j, (t, rbytes) in enumerate(nbrs):
                pos = offset + 4 + j * stride
                struct.pack_into("<I", page, pos, t)
                page[pos + 4 : pos + 8] = rbytes
            if node % per_page == per_page - 1 or node == base - 1:
                pages.write(page)
                page = bytearray(8192)

    (compact / "coordinates.pages").write_bytes(coord_pages_out)
    # PQ codes: 128B each (64B emb + 64B loc), 64 records per 8192B page (zero intra-page padding).
    pq_pages_needed = (base + 63) // 64
    with (FROZEN_INITIAL / "pq.pages").open("rb") as f:
        pq_raw = bytearray(f.read(base * 128))
    pq_raw.extend(b"\x00" * (pq_pages_needed * 8192 - len(pq_raw)))
    (compact / "pq.pages").write_bytes(pq_raw)
    for name in ("centers.bin", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
        shutil.copyfile(FROZEN_INITIAL / name, compact / name)

    rep = SMALL_FIXTURE / "report"
    rep.mkdir()
    shutil.copyfile(FROZEN_REPORT / "x.bin", rep / "x.bin")
    shutil.copyfile(FROZEN_REPORT / "y.bin", rep / "y.bin")
    print(f"[setup] Small fixture ready at {SMALL_FIXTURE}", flush=True)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    ensure_small_fixture()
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

    # 3. ASan + UBSan + LSan build (DRAM mode, all 8 gates)
    if only in ("all", "asan"):
        asan_bin = build_gates("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"], use_jemalloc=False)
        asan_env = dict(os.environ)
        asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=1"
        run(NUMA_PREFIX + [asan_bin, str(SMALL_FIXTURE), str(work / "asan-dram"), "dram"],
            log_path=logs / "gates-asan-dram.log", env=asan_env)

    # 4. TSan build (DRAM mode, all 8 gates, zero suppressions)
    if only in ("all", "tsan"):
        tsan_bin = build_gates("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"], use_jemalloc=False)
        tsan_env = dict(os.environ)
        tsan_env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
        run(NUMA_PREFIX + [tsan_bin, str(SMALL_FIXTURE), str(work / "tsan-dram"), "dram"],
            log_path=logs / "gates-tsan-dram.log", env=tsan_env)

    print(f"\n=== CONCURRENT GATES ({only}) PASSED ===", flush=True)


if __name__ == "__main__":
    main()
