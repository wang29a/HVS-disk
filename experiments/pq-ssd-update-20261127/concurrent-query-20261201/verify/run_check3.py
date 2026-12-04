#!/usr/bin/env python3
import os, sys, time, subprocess
from pathlib import Path
sys.path.insert(0, "/var/tmp/wz-hvs-verify-db0d6cfb")
import verify_db0d6cfb as v

v.LOGS.mkdir(parents=True, exist_ok=True)
v.WORK.mkdir(parents=True, exist_ok=True)
lib = v.ensure_libpipeann()
link_tail = [str(lib), f"-L{v.OPENBLAS_ROOT}/lib", "-laio", "-lopenblas", "-pthread"]
cflags = v.common_flags()
t_old = (v.WORK / "parity-faf8238a.txt").read_text()

print("\n=== CHECK 3: db0d6cfb Component + 8 Gates (Ordinary / ASan / TSan) ===", flush=True)
for name, flags in [
    ("ordinary", ["-O2"]),
    ("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
    ("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"]),
]:
    pbin = v.ROOT / f"check-pages-{name}"
    pdir = v.WORK / f"pages-{name}"
    pdir.mkdir(parents=True, exist_ok=True)
    v.run(
        v.NUMA_PREFIX + [
            "g++-11", "-std=gnu++17", "-Wall", "-Wextra", "-Wfatal-errors", "-g",
            *flags, str(v.CQ_NEW / "page_versions.cpp"), str(v.CQ_NEW / "check_page_versions.cpp"),
            "-pthread", "-o", str(pbin),
        ],
        log_path=v.LOGS / f"03-build-pages-{name}.log",
    )
    v.run(v.NUMA_PREFIX + [str(pbin), str(pdir)], log_path=v.LOGS / f"03-run-pages-{name}.log")

def build_gates(name, extra_flags, use_jemalloc):
    out = v.ROOT / f"check-gates-{name}"
    libs = list(link_tail)
    if use_jemalloc:
        libs.insert(-1, "-ljemalloc")
    v.run(
        v.NUMA_PREFIX + [
            "g++-11", f"-I{v.IMPL_NEW}", f"-I{v.CQ_NEW}", "-DHVS_CONCURRENT_QUERY",
            *cflags, *extra_flags,
            str(v.IMPL_NEW / "update_store.cpp"),
            str(v.IMPL_NEW / "deg_prune.cpp"),
            str(v.IMPL_NEW / "dual_update.cpp"),
            str(v.CQ_NEW / "direct_aio.cpp"),
            str(v.CQ_NEW / "page_versions.cpp"),
            str(v.CQ_NEW / "dual_update_concurrent.cpp"),
            str(v.CQ_NEW / "check_concurrent_gates.cpp"),
            *libs, "-o", str(out),
        ],
        log_path=v.LOGS / f"04-build-gates-{name}.log",
    )
    return out

ord_bin = build_gates("ordinary", ["-O3", "-DNDEBUG"], True)
ord_parity = v.WORK / "parity-db0d6cfb-cq-compiled-disabled.txt"
v.run(
    v.NUMA_PREFIX + [str(ord_bin), str(v.SMALL_FIXTURE), str(v.WORK / "gates-ordinary"), "all", str(ord_parity)],
    log_path=v.LOGS / "04-run-gates-ordinary-all.log",
)
if ord_parity.read_text() != t_old:
    raise RuntimeError("Gate 4 parity mismatch against faf8238a!")
print("[PASS] Gate 4 (cq compiled, disabled) == faf8238a BYTE-FOR-BYTE!", flush=True)

asan_bin = build_gates("asan", ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"], False)
asan_env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1")
v.run(
    v.NUMA_PREFIX + [str(asan_bin), str(v.SMALL_FIXTURE), str(v.WORK / "gates-asan"), "dram"],
    log_path=v.LOGS / "04-run-gates-asan-dram.log",
    env=asan_env,
)

tsan_bin = build_gates("tsan", ["-O1", "-fsanitize=thread", "-fno-omit-frame-pointer"], False)
tsan_env = dict(os.environ, TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1")
v.run(
    v.NUMA_PREFIX + [str(tsan_bin), str(v.SMALL_FIXTURE), str(v.WORK / "gates-tsan"), "dram"],
    log_path=v.LOGS / "04-run-gates-tsan-dram.log",
    env=tsan_env,
)
print("\n================ ALL db0d6cfb CHECK 3 GATES PASSED ================", flush=True)
