#!/usr/bin/env python3
"""Round 2 (rate-limited updates) formal NVMe3 O_DIRECT benchmark orchestrator.

Appends to the concurrent-query-20261201 protocol (2026-12-02):
  - Reads EXCLUSIVELY from /mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs (ZERO PMEM access).
  - Preserves Step C results in results/ untouched; writes Round 2 to results-round2/.
  - Stage 1: Rate-limited pure-update baselines (G1, G3-final, G3-lite x 57, 114 pts/s; 2 rounds).
  - Stage 2: Rate-limited mixed workload (G1, G3-final, G3-lite x 57, 114 pts/s x 25%, 50% QPS_sat; 2 rounds).
  - Stage 3: Sustainable QPS binary search at 60 pts/s delete rate (5-min delete-phase p99 <= 50 ms)
             for G1, G3-final, G3-lite.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

NVME3_ROOT = Path("/mnt/nvme3/wz/mixed-workload-20261201")
FROZEN = NVME3_ROOT / "frozen-inputs"
ACTIVE_WORK = NVME3_ROOT / "active-work"
STEP_C_RESULTS = NVME3_ROOT / "results"
RESULTS_ROOT = NVME3_ROOT / "results-round2"
MIRROR_ROOT = Path("/var/tmp/wz-hvs-concurrent-query-20261201/round2-results")
DRIVER = Path("/var/tmp/wz-hvs-concurrent-query-20261201/mixed-workload-driver")
STAT_PATH = Path("/sys/block/nvme3n1/stat")

L_TUNE = 69
UPDATE_CPUS = "72-79"     # NUMA3 8 physical cores
QUERY_CPUS = "48-55"      # NUMA2 8 physical cores
PACER_CPUS = "56-57"      # NUMA2 2 dedicated physical cores for pacer + 20/s freshness probe

NUMA3_CMD = ["numactl", f"--physcpubind={UPDATE_CPUS}", "--membind=3"]
MIXED_NUMA_CMD = ["numactl", f"--physcpubind={QUERY_CPUS},{PACER_CPUS},{UPDATE_CPUS}", "--localalloc"]

METHODS = ("G1", "G3-final", "G3-lite")
# 30% and 60% of G1 pure-update throughput (189.49 ops/s -> ~57 and ~114 pts/s).
UPDATE_RATES = [
    ("u30_57", 57.0),
    ("u60_114", 114.0),
]


class NvmeSampler:
    """1 Hz sampler for /sys/block/nvme3n1/stat recording IOPS, bandwidth, %util, and cumulative r_ios/w_ios."""

    def __init__(self, out_jsonl: Path):
        self.out_jsonl = out_jsonl
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = []
        self.start_stat = None
        self.end_stat = None

    @staticmethod
    def _read_stat():
        parts = STAT_PATH.read_text().split()
        return {
            "t": time.monotonic(),
            "wall": time.time(),
            "r_ios": int(parts[0]),
            "r_sec": int(parts[2]),
            "r_ms": int(parts[3]),
            "w_ios": int(parts[4]),
            "w_sec": int(parts[6]),
            "w_ms": int(parts[7]),
            "in_flight": int(parts[8]),
            "io_ms": int(parts[9]),
        }

    def start(self):
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.stop_event.clear()
        self.start_stat = self._read_stat()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        prev = self.start_stat
        t0 = prev["t"]
        with self.out_jsonl.open("w") as f:
            while not self.stop_event.wait(1.0):
                cur = self._read_stat()
                dt = max(1e-6, cur["t"] - prev["t"])
                dr = cur["r_ios"] - prev["r_ios"]
                dw = cur["w_ios"] - prev["w_ios"]
                d_rsec = cur["r_sec"] - prev["r_sec"]
                d_wsec = cur["w_sec"] - prev["w_sec"]
                d_ioms = cur["io_ms"] - prev["io_ms"]
                rec = {
                    "t_rel_s": round(cur["t"] - t0, 3),
                    "wall_ts": round(cur["wall"], 3),
                    "dr_ios": dr,
                    "dw_ios": dw,
                    "read_iops": round(dr / dt, 2),
                    "write_iops": round(dw / dt, 2),
                    "total_iops": round((dr + dw) / dt, 2),
                    "read_mib_s": round(d_rsec * 512.0 / (1 << 20) / dt, 2),
                    "write_mib_s": round(d_wsec * 512.0 / (1 << 20) / dt, 2),
                    "util_pct": round(min(100.0, d_ioms / (dt * 10.0)), 2),
                    "in_flight": cur["in_flight"],
                }
                self.samples.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                prev = cur

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)
        self.end_stat = self._read_stat()
        summary = {}
        if self.samples:
            n = len(self.samples)
            summary = {
                "samples": n,
                "total_read_ios": self.end_stat["r_ios"] - self.start_stat["r_ios"],
                "total_write_ios": self.end_stat["w_ios"] - self.start_stat["w_ios"],
                "mean_read_iops": round(sum(s["read_iops"] for s in self.samples) / n, 2),
                "mean_write_iops": round(sum(s["write_iops"] for s in self.samples) / n, 2),
                "mean_total_iops": round(sum(s["total_iops"] for s in self.samples) / n, 2),
                "max_total_iops": round(max(s["total_iops"] for s in self.samples), 2),
                "mean_util_pct": round(sum(s["util_pct"] for s in self.samples) / n, 2),
                "max_util_pct": round(max(s["util_pct"] for s in self.samples), 2),
                "mean_read_mib_s": round(sum(s["read_mib_s"] for s in self.samples) / n, 2),
                "mean_write_mib_s": round(sum(s["write_mib_s"] for s in self.samples) / n, 2),
            }
        (self.out_jsonl.parent / "nvme3-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def slice_nvme_window(jsonl_path: Path, wall_start: float, wall_end: float):
    if not jsonl_path.exists():
        return {}
    rows = []
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if wall_start <= r["wall_ts"] <= wall_end:
            rows.append(r)
    if not rows:
        return {}
    n = len(rows)
    return {
        "samples": n,
        "mean_read_iops": round(sum(r["read_iops"] for r in rows) / n, 2),
        "mean_write_iops": round(sum(r["write_iops"] for r in rows) / n, 2),
        "mean_total_iops": round(sum(r["total_iops"] for r in rows) / n, 2),
        "max_total_iops": round(max(r["total_iops"] for r in rows), 2),
        "mean_util_pct": round(sum(r["util_pct"] for r in rows) / n, 2),
        "total_read_ios": sum(r.get("dr_ios", 0) for r in rows),
    }


def mirror_results(out_dir: Path):
    rel = out_dir.relative_to(RESULTS_ROOT)
    dst = MIRROR_ROOT / rel
    dst.mkdir(parents=True, exist_ok=True)
    for p in out_dir.iterdir():
        if p.is_file():
            shutil.copy2(str(p), str(dst / p.name))


def prepare_work_copy(src_dir: Path) -> Path:
    if ACTIVE_WORK.exists():
        shutil.rmtree(str(ACTIVE_WORK))
    ACTIVE_WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for item in sorted(src_dir.iterdir()):
        if item.is_file():
            shutil.copyfile(str(item), str(ACTIVE_WORK / item.name))
    subprocess.run(["sync"], check=True)
    print(f"  [work-copy ready from {src_dir.name} in {time.monotonic() - t0:.1f}s]", flush=True)
    return ACTIVE_WORK


def cleanup_work_copy():
    if ACTIVE_WORK.exists():
        shutil.rmtree(str(ACTIVE_WORK))


def other_users_cpu_pct() -> float:
    me = os.environ.get("USER", "wz")
    out = subprocess.check_output(["ps", "-eo", "user=,pcpu="], universal_newlines=True)
    total = 0.0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] != me:
            try:
                total += float(parts[1])
            except ValueError:
                pass
    return round(total, 1)


def wait_host_quiet(label: str, max_other_cpu: float = 300.0, max_wait_s: int = 900):
    t0 = time.monotonic()
    while True:
        other = other_users_cpu_pct()
        if other <= max_other_cpu:
            print(f"  [host-quiet OK for {label}: other_users_cpu={other:.1f}%]", flush=True)
            return other
        waited = time.monotonic() - t0
        if waited >= max_wait_s:
            print(f"  [host-quiet WARN for {label}: waited {waited:.0f}s, proceeding with other_users_cpu={other:.1f}%]",
                  flush=True)
            return other
        print(f"  [host-quiet WAIT for {label}: other_users_cpu={other:.1f}% > {max_other_cpu:.0f}%, sleeping 15s...]",
              flush=True)
        time.sleep(15.0)


def run_timed(cmd, out_dir: Path, label: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    other_before = wait_host_quiet(label)
    log_path = out_dir / "driver.log"
    print(f"\n>>> [{label}] " + " ".join(str(x) for x in cmd), flush=True)
    sampler = NvmeSampler(out_dir / "nvme3-1hz.jsonl")
    t0 = time.monotonic()
    sampler.start()
    try:
        res = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True)
    finally:
        nvme_sum = sampler.stop()
    dt = time.monotonic() - t0
    other_after = other_users_cpu_pct()
    nvme_sum["other_cpu_before_pct"] = other_before
    nvme_sum["other_cpu_after_pct"] = other_after
    (out_dir / "nvme3-summary.json").write_text(json.dumps(nvme_sum, indent=2) + "\n")
    log_path.write_text(res.stdout)
    tail = "\n".join(res.stdout.splitlines()[-15:])
    if tail:
        print(tail, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"[{label}] failed (rc={res.returncode}, {dt:.1f}s). See {log_path}")
    print(f"<<< [{label}] DONE in {dt:.1f}s | NVMe3: mean_iops={nvme_sum.get('mean_total_iops')} util={nvme_sum.get('mean_util_pct')}%",
          flush=True)
    mirror_results(out_dir)
    return nvme_sum


def stage_precheck():
    print("================ ROUND 2 PRECHECK ================", flush=True)
    assert DRIVER.is_file(), f"missing driver: {DRIVER}"
    assert (FROZEN / "manifest.sha256.json").is_file(), "missing frozen manifest"
    assert (STEP_C_RESULTS / "stage3c/saturate.json").is_file(), "missing Step C saturate.json"
    st = os.statvfs(str(NVME3_ROOT))
    free_gib = st.f_bavail * st.f_frsize / (1 << 30)
    print(f"NVMe3 free space: {free_gib:.1f} GiB", flush=True)
    if free_gib < 35.0:
        raise RuntimeError(f"Insufficient NVMe3 free space: {free_gib:.1f} GiB")
    s0 = NvmeSampler._read_stat()
    time.sleep(2.0)
    s1 = NvmeSampler._read_stat()
    dt = max(1e-6, s1["t"] - s0["t"])
    iops = ((s1["r_ios"] - s0["r_ios"]) + (s1["w_ios"] - s0["w_ios"])) / dt
    util = (s1["io_ms"] - s0["io_ms"]) / (dt * 10.0)
    print(f"NVMe3 2s idle check: total_iops={iops:.1f}, util={util:.2f}%", flush=True)
    if iops > 100 or util > 3.0:
        raise RuntimeError(f"NVMe3 is NOT idle! iops={iops:.1f}, util={util:.2f}%")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    print("[PASS] Round 2 Precheck OK.", flush=True)


def stage_pure_update():
    print("\n================ STAGE R2-1: RATE-LIMITED PURE UPDATE (6 RUNS, 2 ROUNDS) ================", flush=True)
    out_base = RESULTS_ROOT / "pure-update"
    for rtag, rate in UPDATE_RATES:
        for method in METHODS:
            job_dir = out_base / f"{method}-{rtag}"
            if (job_dir / "summary.json").exists():
                print(f"  [CACHED] pure-update/{method}-{rtag}", flush=True)
                continue
            work = prepare_work_copy(FROZEN / "initial")
            try:
                cmd = NUMA3_CMD + [
                    DRIVER, "--mode", "update-only",
                    "--index", work,
                    "--pq-order", work / "positions.u32",
                    "--center-state", work / "center.sum",
                    "--trace", FROZEN / "trace-10r",
                    "--out", job_dir,
                    "--method", method,
                    "--dram", "0",
                    "--concurrent-query", "1",
                    "--max-points", "2050000",
                    "--pq-page-kib", "4",
                    "--rounds", "2",
                    "--refresh-every", "0",
                    "--update-threads", "8",
                    "--update-cpus", UPDATE_CPUS,
                    "--update-rate", f"{rate:.2f}",
                ]
                run_timed(cmd, job_dir, f"R2-pure/{method}-{rtag}@{rate:.0f}pts/s")
            finally:
                cleanup_work_copy()
    print("[PASS] Stage R2-1: All 6 rate-limited pure-update runs complete!", flush=True)


def stage_mixed():
    print("\n================ STAGE R2-2: RATE-LIMITED MIXED WORKLOAD (12 RUNS, 2 ROUNDS) ================", flush=True)
    sat = json.loads((STEP_C_RESULTS / "stage3c/saturate.json").read_text())
    q_tiers = [
        ("25pct", sat["qps_25pct"]),
        ("50pct", sat["qps_50pct"]),
    ]
    out_base = RESULTS_ROOT / "mixed"
    for rtag, rate in UPDATE_RATES:
        for qtag, qps in q_tiers:
            for method in METHODS:
                job_dir = out_base / f"{method}-{rtag}-{qtag}"
                if (job_dir / "summary.json").exists():
                    print(f"  [CACHED] mixed/{method}-{rtag}-{qtag}", flush=True)
                    continue
                work = prepare_work_copy(FROZEN / "initial")
                try:
                    cmd = MIXED_NUMA_CMD + [
                        DRIVER, "--mode", "mixed",
                        "--index", work,
                        "--pq-order", work / "positions.u32",
                        "--center-state", work / "center.sum",
                        "--trace", FROZEN / "trace-10r",
                        "--queries", FROZEN / "report-cohort",
                        "--gt", FROZEN / "gt-mixed/gt",
                        "--out", job_dir,
                        "--method", method,
                        "--dram", "0",
                        "--concurrent-query", "1",
                        "--max-points", "2050000",
                        "--pq-page-kib", "4",
                        "--rounds", "2",
                        "--refresh-every", "0",
                        "--update-threads", "8",
                        "--query-threads", "8",
                        "--update-cpus", UPDATE_CPUS,
                        "--query-cpus", QUERY_CPUS,
                        "--pacer-cpus", PACER_CPUS,
                        "--L", str(L_TUNE),
                        "--target-qps", f"{qps:.4f}",
                        "--update-rate", f"{rate:.2f}",
                        "--probe-qps", "20",
                        "--window-sec", "10",
                    ]
                    run_timed(cmd, job_dir, f"R2-mixed/{method}-{rtag}-{qtag}@{rate:.0f}pts,{qps:.1f}qps")
                finally:
                    cleanup_work_copy()
    print("[PASS] Stage R2-2: All 12 rate-limited mixed runs complete!", flush=True)


def stage_binsearch():
    print("\n================ STAGE R2-3: SUSTAINABLE QPS BINARY SEARCH (60 pts/s DELETE, p99 <= 50ms) ================",
          flush=True)
    out_base = RESULTS_ROOT / "binsearch-60pts"
    out_base.mkdir(parents=True, exist_ok=True)
    target_rate = 60.0
    all_summary = {}

    for method in METHODS:
        m_dir = out_base / method
        m_dir.mkdir(parents=True, exist_ok=True)
        final_file = m_dir / "binsearch-summary.json"
        if final_file.exists():
            print(f"  [CACHED] binsearch/{method}", flush=True)
            all_summary[method] = json.loads(final_file.read_text())
            continue

        work = prepare_work_copy(FROZEN / "initial")
        lo, hi = 40.0, 440.0
        best_pass = 0.0
        min_fail = None
        probes = []
        step = 0

        try:
            while hi - lo > 8.0 and step < 8:
                step += 1
                mid = float(int(round((lo + hi) / 2.0)))
                probe_dir = m_dir / f"step{step:02d}-q{int(mid)}"
                if not (probe_dir / "summary.json").exists():
                    cmd = MIXED_NUMA_CMD + [
                        DRIVER, "--mode", "delete-probe",
                        "--index", work,
                        "--pq-order", work / "positions.u32",
                        "--center-state", work / "center.sum",
                        "--trace", FROZEN / "trace-3a",
                        "--r5-trace",
                        "--queries", FROZEN / "report-cohort",
                        "--gt", FROZEN / "gt-mixed/gt/cp-00",
                        "--out", probe_dir,
                        "--method", method,
                        "--dram", "0",
                        "--concurrent-query", "1",
                        "--max-points", "2000000",
                        "--pq-page-kib", "4",
                        "--update-threads", "8",
                        "--query-threads", "8",
                        "--update-cpus", UPDATE_CPUS,
                        "--query-cpus", QUERY_CPUS,
                        "--pacer-cpus", PACER_CPUS,
                        "--L", str(L_TUNE),
                        "--target-qps", f"{mid:.2f}",
                        "--update-rate", f"{target_rate:.2f}",
                        "--warmup-sec", "10",
                        "--duration-sec", "300",
                        "--window-sec", "10",
                    ]
                    run_timed(cmd, probe_dir, f"R2-bs/{method}#step{step}@{mid:.0f}qps")

                s = json.loads((probe_dir / "summary.json").read_text())
                nv_win = slice_nvme_window(probe_dir / "nvme3-1hz.jsonl", s["measure_wall_start"], s["measure_wall_end"])
                if s.get("del_write_pages", 0) > 0 or s.get("early_finish", False):
                    # Safety: if anything unexpectedly wrote pages, refresh working copy.
                    print(f"  [WARN] probe wrote {s.get('del_write_pages')} pages or early_finish={s.get('early_finish')}; refreshing work copy",
                          flush=True)
                    work = prepare_work_copy(FROZEN / "initial")

                ok = bool(s["sustainable_p99_50ms"])
                probes.append({
                    "step": step,
                    "target_qps": mid,
                    "achieved_qps": s["achieved_qps"],
                    "actual_delete_pts_per_s": s["actual_delete_pts_per_s"],
                    "lat_p50_ms": s["lat_p50_ms"],
                    "lat_p99_ms": s["lat_p99_ms"],
                    "lat_p999_ms": s["lat_p999_ms"],
                    "svc_p50_ms": s["svc_p50_ms"],
                    "svc_p99_ms": s["svc_p99_ms"],
                    "dropped_queries": s["dropped_queries"],
                    "recall10": s["recall10"],
                    "del_read_pages_per_pt": s["del_read_pages_per_pt"],
                    "nvme3_window": nv_win,
                    "sustainable": ok,
                })
                print(
                    f"  [BS {method} step {step}] QPS={mid:.0f} -> p50={s['lat_p50_ms']:.1f}ms p99={s['lat_p99_ms']:.1f}ms "
                    f"svc_p99={s['svc_p99_ms']:.1f}ms del_rate={s['actual_delete_pts_per_s']:.1f}/60 "
                    f"drop={s['dropped_queries']} => {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
                if ok:
                    best_pass = mid
                    lo = mid
                else:
                    min_fail = mid
                    hi = mid

            # Edge check: if best_pass == 0, check lower bound (lo = 40 QPS).
            if best_pass == 0.0:
                step += 1
                probe_dir = m_dir / f"step{step:02d}-q{int(lo)}"
                if not (probe_dir / "summary.json").exists():
                    cmd = MIXED_NUMA_CMD + [
                        DRIVER, "--mode", "delete-probe",
                        "--index", work,
                        "--pq-order", work / "positions.u32",
                        "--center-state", work / "center.sum",
                        "--trace", FROZEN / "trace-3a",
                        "--r5-trace",
                        "--queries", FROZEN / "report-cohort",
                        "--gt", FROZEN / "gt-mixed/gt/cp-00",
                        "--out", probe_dir,
                        "--method", method,
                        "--dram", "0",
                        "--concurrent-query", "1",
                        "--max-points", "2000000",
                        "--pq-page-kib", "4",
                        "--update-threads", "8",
                        "--query-threads", "8",
                        "--update-cpus", UPDATE_CPUS,
                        "--query-cpus", QUERY_CPUS,
                        "--pacer-cpus", PACER_CPUS,
                        "--L", str(L_TUNE),
                        "--target-qps", f"{lo:.2f}",
                        "--update-rate", f"{target_rate:.2f}",
                        "--warmup-sec", "10",
                        "--duration-sec", "300",
                        "--window-sec", "10",
                    ]
                    run_timed(cmd, probe_dir, f"R2-bs/{method}#step{step}@{lo:.0f}qps")
                s = json.loads((probe_dir / "summary.json").read_text())
                nv_win = slice_nvme_window(probe_dir / "nvme3-1hz.jsonl", s["measure_wall_start"], s["measure_wall_end"])
                ok = bool(s["sustainable_p99_50ms"])
                probes.append({
                    "step": step,
                    "target_qps": lo,
                    "achieved_qps": s["achieved_qps"],
                    "actual_delete_pts_per_s": s["actual_delete_pts_per_s"],
                    "lat_p50_ms": s["lat_p50_ms"],
                    "lat_p99_ms": s["lat_p99_ms"],
                    "lat_p999_ms": s["lat_p999_ms"],
                    "svc_p50_ms": s["svc_p50_ms"],
                    "svc_p99_ms": s["svc_p99_ms"],
                    "dropped_queries": s["dropped_queries"],
                    "recall10": s["recall10"],
                    "del_read_pages_per_pt": s["del_read_pages_per_pt"],
                    "nvme3_window": nv_win,
                    "sustainable": ok,
                })
                if ok:
                    best_pass = lo
        finally:
            cleanup_work_copy()

        res = {
            "method": method,
            "target_update_rate": target_rate,
            "p99_threshold_ms": 50.0,
            "max_sustainable_qps": best_pass,
            "min_failing_qps": min_fail,
            "bracket": [lo, hi],
            "probes": probes,
        }
        final_file.write_text(json.dumps(res, indent=2) + "\n")
        mirror_results(m_dir)
        all_summary[method] = res
        print(f"<<< [BS {method} DONE] max_sustainable_qps={best_pass:.0f} QPS (bracket [{lo:.0f}, {hi:.0f}])",
              flush=True)

    (out_base / "all-binsearch.json").write_text(json.dumps(all_summary, indent=2) + "\n")
    mirror_results(out_base)
    print("[PASS] Stage R2-3: Sustainable QPS binary search COMPLETE for all 3 methods!", flush=True)


def main():
    only = set(sys.argv[1:])
    if not only or "precheck" in only:
        stage_precheck()
    if not only or "pure" in only:
        stage_pure_update()
    if not only or "mixed" in only:
        stage_mixed()
    if not only or "binsearch" in only:
        stage_binsearch()
    print("\n================ ROUND 2 COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
