#!/usr/bin/env python3
"""Run Step A (build mixed_workload_driver + 10K DRAM smoke) and Step B (2M 0.5% GT + tune L).

Strictly uses NUMA1 CPUs (24-39) and writes ONLY under /var/tmp/wz-hvs-concurrent-query-20261201 (NVMe0).
NEVER writes to PMEM0, PMEM2, PMEM3, or NVMe3.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK_ROOT = Path("/var/tmp/wz-hvs-concurrent-query-20261201")
SRC_IMPL = WORK_ROOT / "implementation"
SRC_CQ = WORK_ROOT / "concurrent-query-20261201"
BUILD_ROOT = Path("/mnt/nvme3/wz/hvs-disk-build-20261027")
OPENBLAS_ROOT = Path("/mnt/nvme2/wz/disk/local/openblas")
SMALL_FIXTURE = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/small")
STEADY_RAM = Path("/mnt/pmem2/wz-pq-ssd-update-steady-20261201/ram-archive-20261201")
PMEM3_ARCHIVE = Path("/mnt/pmem3/wz-pq-ssd-update-20261127")

NUMA1 = ["numactl", "--physcpubind=24-39", "--membind=1"]

COMMON_FLAGS = [
    "-DDELTA_PRUNING",
    "-DDYN_PIPE_WIDTH",
    "-DENABLE_PQ_GEN",
    "-DOVERLAP_INIT",
    "-DUSE_AIO",
    "-DUSE_AVX512",
    "-DREORDER_COMPUTE_PQ",
    "-DUSE_TOPO_DISK",
    "-DHVS_CONCURRENT_QUERY",
    "-DHVS_PROFILE_PHASES",
    f"-I{SRC_IMPL}",
    f"-I{SRC_CQ}",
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
    "-O3",
    "-DNDEBUG",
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
    "-ljemalloc",
    "-pthread",
]


def run(cmd, log_path=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.monotonic()
    res = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env)
    dt = time.monotonic() - t0
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(res.stdout)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}, {dt:.2f}s): {cmd[0]}")
    print(f"  [OK in {dt:.2f}s]", flush=True)
    return res.stdout


def build_driver():
    out = WORK_ROOT / "mixed-workload-driver"
    cmd = NUMA1 + [
        "g++-11",
        *COMMON_FLAGS,
        str(SRC_IMPL / "update_store.cpp"),
        str(SRC_IMPL / "deg_prune.cpp"),
        str(SRC_IMPL / "dual_update.cpp"),
        str(SRC_CQ / "direct_aio.cpp"),
        str(SRC_CQ / "page_versions.cpp"),
        str(SRC_CQ / "dual_update_concurrent.cpp"),
        str(SRC_CQ / "mixed_workload_driver.cpp"),
        *LINK_TAIL,
        "-o", str(out),
    ]
    run(cmd, log_path=WORK_ROOT / "logs/build-driver.log")
    return out


def step_a_smoke(driver: Path):
    print("\n================ STEP A: 10K DRAM MIXED-WORKLOAD SMOKE ================\n", flush=True)
    smoke_root = WORK_ROOT / "smoke-10k"
    run(NUMA1 + ["python3", "-u", str(SRC_CQ / "prepare_mixed_inputs.py"), "smoke10k", str(smoke_root)],
        log_path=WORK_ROOT / "logs/smoke-prepare.log")

    idx_dir = SMALL_FIXTURE / "compact"
    q_dir = smoke_root / "queries"
    gt0 = smoke_root / "gt/cp-00"

    # 1. tune-l
    run(NUMA1 + [
        driver, "--mode", "tune-l", "--index", idx_dir, "--queries", q_dir, "--gt", gt0,
        "--out", smoke_root / "out-tune-l", "--dram", "1", "--concurrent-query", "1",
        "--max-points", "6000", "--pq-page-kib", "4", "--query-threads", "4",
        "--query-cpus", "32-35", "--l-list", "20,40,60,80,100",
    ], log_path=WORK_ROOT / "logs/smoke-tune-l.log")
    chosen_l = json.loads((smoke_root / "out-tune-l/tune-l-summary.json").read_text())["chosen_L"] or 60

    # 2. query-only paired check (concurrent_query=0 vs 1)
    for cq in (0, 1):
        run(NUMA1 + [
            driver, "--mode", "query-only", "--index", idx_dir, "--queries", q_dir, "--gt", gt0,
            "--out", smoke_root / f"out-query-cq{cq}", "--dram", "1", "--concurrent-query", str(cq),
            "--max-points", "6000", "--pq-page-kib", "4", "--query-threads", "4",
            "--query-cpus", "32-35", "--L", str(chosen_l), "--query-rounds", "2",
        ], log_path=WORK_ROOT / f"logs/smoke-query-cq{cq}.log")

    # 3. saturate (short 2s warmup + 3s run)
    run(NUMA1 + [
        driver, "--mode", "saturate", "--index", idx_dir, "--queries", q_dir, "--gt", gt0,
        "--out", smoke_root / "out-saturate", "--dram", "1", "--concurrent-query", "1",
        "--max-points", "6000", "--pq-page-kib", "4", "--query-threads", "4",
        "--query-cpus", "32-35", "--L", str(chosen_l), "--warmup-sec", "1", "--duration-sec", "3",
    ], log_path=WORK_ROOT / "logs/smoke-saturate.log")

    # 4. update-only (G3-final)
    run(NUMA1 + [
        driver, "--mode", "update-only", "--index", idx_dir, "--trace", smoke_root / "trace",
        "--out", smoke_root / "out-update-only", "--method", "G3-final", "--dram", "1",
        "--concurrent-query", "1", "--max-points", "6000", "--pq-page-kib", "4",
        "--rounds", "2", "--refresh-every", "2", "--update-threads", "4", "--update-cpus", "24-27",
    ], log_path=WORK_ROOT / "logs/smoke-update-only.log")

    # 5. mixed (G1, G3-final, G3-lite) with structural audit enabled!
    for method in ("G1", "G3-final", "G3-lite"):
        run(NUMA1 + [
            driver, "--mode", "mixed", "--index", idx_dir, "--trace", smoke_root / "trace",
            "--queries", q_dir, "--gt", smoke_root / "gt",
            "--out", smoke_root / f"out-mixed-{method}", "--method", method, "--dram", "1",
            "--concurrent-query", "1", "--max-points", "6000", "--pq-page-kib", "4",
            "--rounds", "2", "--refresh-every", "2", "--update-threads", "4", "--query-threads", "4",
            "--update-cpus", "24-27", "--query-cpus", "32-35",
            "--L", str(chosen_l), "--target-qps", "200", "--probe-qps", "20", "--window-sec", "2",
            "--audit",
        ], log_path=WORK_ROOT / f"logs/smoke-mixed-{method}.log")

    print("\n[PASS] Step A: ALL 10K DRAM smoke modes (tune-l, query-only, saturate, update-only, mixed G1/G3-final/G3-lite + audit) PASSED!",
          flush=True)


def tune_l_2m(driver: Path):
    gt_root = WORK_ROOT / "laion2m-gt"
    # Tune initial L on the frozen 2M tuning cohort (never touching report queries!), in DRAM on NUMA1.
    tune_candidates = [
        PMEM3_ARCHIVE / "tune-truth/delete-initial",
        PMEM3_ARCHIVE / "tune-truth/delete-000000",
        PMEM3_ARCHIVE / "tune-truth",
    ]
    tune_dir = None
    for cand in tune_candidates:
        if (cand / "x.bin").exists() and (cand / "gt-0.5.bin").exists():
            tune_dir = cand
            break
    if tune_dir is None:
        for p in sorted((PMEM3_ARCHIVE / "tune-truth").glob("**/gt-0.5.bin")):
            if (p.parent / "x.bin").exists():
                tune_dir = p.parent
                break
    if tune_dir is None:
        raise RuntimeError(f"Could not locate 2M tuning cohort under {PMEM3_ARCHIVE / 'tune-truth'}")
    print(f"Using frozen 2M tuning cohort: {tune_dir}", flush=True)

    initial_dir = STEADY_RAM / "initial"
    run(NUMA1 + [
        driver, "--mode", "tune-l", "--index", initial_dir,
        "--pq-order", initial_dir / "positions.u32",
        "--center-state", initial_dir / "center.sum",
        "--queries", tune_dir, "--gt", tune_dir,
        "--out", gt_root / "tune-l-2m", "--dram", "1", "--concurrent-query", "1",
        "--max-points", "2200000", "--pq-page-kib", "4",
        "--query-threads", "8", "--query-cpus", "24-31",
        "--l-list", "40,50,60,62,64,65,66,67,68,69,70,80,90,100,120,140,160,180,200",
    ], log_path=WORK_ROOT / "logs/laion2m-tune-l.log")


def step_b_prepare_2m(driver: Path):
    print("\n================ STEP B: 2M 0.5% GT SNAPSHOTS + INITIAL L TUNING (DRAM) ================\n", flush=True)
    gt_root = WORK_ROOT / "laion2m-gt"
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    run(NUMA1 + ["python3", "-u", str(SRC_CQ / "prepare_mixed_inputs.py"), "laion2m", str(gt_root)],
        log_path=WORK_ROOT / "logs/laion2m-gt-prepare.log", env=env)
    tune_l_2m(driver)
    print("\n[PASS] Step B: 2M 0.5% GT snapshots (41 checkpoints x 5 alphas) + initial L tuning COMPLETE!",
          flush=True)


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    driver = build_driver()
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target in ("all", "a"):
        step_a_smoke(driver)
    if target in ("all", "b"):
        step_b_prepare_2m(driver)
    if target == "tune-l-2m":
        tune_l_2m(driver)
    if target == "a+tune":
        step_a_smoke(driver)
        tune_l_2m(driver)


if __name__ == "__main__":
    main()
