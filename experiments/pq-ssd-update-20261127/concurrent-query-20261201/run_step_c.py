#!/usr/bin/env python3
"""Step C formal NVMe3 O_DIRECT benchmark orchestrator for concurrent query + dynamic updates.

Reads EXCLUSIVELY from /mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs (ZERO PMEM0-3 access).
Records 1 Hz NVMe3 IOPS & utilization (/sys/block/nvme3n1/stat) alongside every run.
Enforces <= 5% overhead gates on 3a (update overhead) and 3b (query-path overhead) before continuing.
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
RESULTS_ROOT = NVME3_ROOT / "results"
MIRROR_ROOT = Path("/var/tmp/wz-hvs-concurrent-query-20261201/step-c-results")
DRIVER = Path("/var/tmp/wz-hvs-concurrent-query-20261201/mixed-workload-driver")
STAT_PATH = Path("/sys/block/nvme3n1/stat")

L_TUNE = 69
UPDATE_CPUS = "72-79"     # NUMA3 8 physical cores
QUERY_CPUS = "48-55"      # NUMA2 8 physical cores
PACER_CPUS = "56-57"      # NUMA2 2 dedicated physical cores for pacer + 20/s freshness probe

NUMA3_CMD = ["numactl", f"--physcpubind={UPDATE_CPUS}", "--membind=3"]
NUMA2_CMD = ["numactl", f"--physcpubind={QUERY_CPUS}", "--membind=2"]
NUMA2_OPEN_CMD = ["numactl", f"--physcpubind={QUERY_CPUS},{PACER_CPUS}", "--membind=2"]
MIXED_NUMA_CMD = ["numactl", f"--physcpubind={QUERY_CPUS},{PACER_CPUS},{UPDATE_CPUS}", "--localalloc"]


class NvmeSampler:
    """1 Hz sampler for /sys/block/nvme3n1/stat recording IOPS, bandwidth, and %util."""

    def __init__(self, out_jsonl: Path):
        self.out_jsonl = out_jsonl
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = []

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
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        prev = self._read_stat()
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
        summary = {}
        if self.samples:
            n = len(self.samples)
            summary = {
                "samples": n,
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


def mirror_results(out_dir: Path):
    rel = out_dir.relative_to(RESULTS_ROOT)
    dst = MIRROR_ROOT / rel
    dst.mkdir(parents=True, exist_ok=True)
    for p in out_dir.iterdir():
        if p.is_file():
            shutil.copy2(str(p), str(dst / p.name))


def prepare_work_copy(src_dir: Path, readonly_coords: bool = False) -> Path:
    """Create a fresh mutable working directory on NVMe3 from frozen-inputs."""
    if ACTIVE_WORK.exists():
        shutil.rmtree(str(ACTIVE_WORK))
    ACTIVE_WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        dst = ACTIVE_WORK / item.name
        if readonly_coords and item.name in ("coordinates.pages", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
            shutil.copyfile(str(item), str(dst))
        else:
            shutil.copyfile(str(item), str(dst))
    # Sync so copy writes finish before timed measurement starts.
    subprocess.run(["sync"], check=True)
    print(f"  [work-copy ready from {src_dir.name} in {time.monotonic() - t0:.1f}s]", flush=True)
    return ACTIVE_WORK


def cleanup_work_copy():
    if ACTIVE_WORK.exists():
        shutil.rmtree(str(ACTIVE_WORK))


def other_users_cpu_pct() -> float:
    """Total CPU% across all processes owned by users other than current user (wz)."""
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
    # Print tail of stdout so progress is visible.
    tail = "\n".join(res.stdout.splitlines()[-20:])
    if tail:
        print(tail, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"[{label}] failed (rc={res.returncode}, {dt:.1f}s). See {log_path}")
    print(f"<<< [{label}] DONE in {dt:.1f}s | NVMe3: {nvme_sum}", flush=True)
    mirror_results(out_dir)
    return nvme_sum


def stage_precheck():
    print("================ STEP C PRECHECK ================", flush=True)
    assert DRIVER.is_file(), f"missing driver: {DRIVER}"
    manifest_p = FROZEN / "manifest.sha256.json"
    assert manifest_p.is_file(), f"missing frozen manifest: {manifest_p}"
    m = json.loads(manifest_p.read_text())
    print(f"Frozen manifest OK: {m['file_count']} files, {m['unique_gib']} GiB unique", flush=True)

    # Check NVMe3 idle over 2 seconds.
    s0 = NvmeSampler._read_stat()
    time.sleep(2.0)
    s1 = NvmeSampler._read_stat()
    dt = max(1e-6, s1["t"] - s0["t"])
    iops = ((s1["r_ios"] - s0["r_ios"]) + (s1["w_ios"] - s0["w_ios"])) / dt
    util = (s1["io_ms"] - s0["io_ms"]) / (dt * 10.0)
    print(f"NVMe3 2s idle check: total_iops={iops:.1f}, util={util:.2f}%", flush=True)
    if iops > 50 or util > 2.0:
        raise RuntimeError(f"NVMe3 is NOT idle! iops={iops:.1f}, util={util:.2f}%")

    # Check disk free space on NVMe3.
    st = os.statvfs(str(NVME3_ROOT))
    free_gib = st.f_bavail * st.f_frsize / (1 << 30)
    print(f"NVMe3 free space: {free_gib:.1f} GiB", flush=True)
    if free_gib < 40.0:
        raise RuntimeError(f"Insufficient NVMe3 free space: {free_gib:.1f} GiB")

    # Record ps snapshot of active CPU consumers.
    ps_out = subprocess.check_output(
        ["ps", "-eo", "pid,psr,pcpu,pmem,etime,args", "--sort=-pcpu"],
        universal_newlines=True,
    )
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULTS_ROOT / "precheck-ps.txt").write_text("\n".join(ps_out.splitlines()[:25]) + "\n")
    print("\n".join(ps_out.splitlines()[:10]), flush=True)
    print("[PASS] Precheck OK: NVMe3 idle, >=40 GiB free, frozen manifest present.", flush=True)


def stage_3a():
    print("\n================ STAGE 3a: CONCURRENT UPDATE OVERHEAD (NO QUERIES) ================", flush=True)
    out_3a = RESULTS_ROOT / "stage3a"
    out_3a.mkdir(parents=True, exist_ok=True)
    refs = {
        "G1-delete": json.loads((FROZEN / "ref-baselines/r2-G1-delete-results.json").read_text()),
        "G3-final-delete": json.loads((FROZEN / "ref-baselines/r11-G3-final-delete-results.json").read_text()),
        "G1-insert": json.loads((FROZEN / "ref-baselines/r2-G1-insert-results.json").read_text()),
        "G3-final-insert": json.loads((FROZEN / "ref-baselines/r2-G3-insert-results.json").read_text()),
    }

    jobs = [
        ("G1-delete", "G1", FROZEN / "initial", True, False, 2000000),
        ("G3-final-delete", "G3-final", FROZEN / "initial", True, False, 2000000),
        ("G1-insert", "G1", FROZEN / "insert-1m-initial", False, True, 2000000),
        ("G3-final-insert", "G3-final", FROZEN / "insert-1m-initial", False, True, 2000000),
    ]

    report = {}
    violations = []
    for name, method, src_idx, only_del, only_ins, max_pts in jobs:
        job_dir = out_3a / name
        if not (job_dir / "summary.json").exists():
            work = prepare_work_copy(src_idx)
            cmd = NUMA3_CMD + [
                DRIVER, "--mode", "update-only",
                "--index", work,
                "--pq-order", work / "positions.u32",
                "--center-state", work / "center.sum",
                "--trace", FROZEN / "trace-3a",
                "--r5-trace",
                "--queries", FROZEN / "report-cohort",
                "--gt", FROZEN / "gt-3a",
                "--eval-L", "100",
                "--out", job_dir,
                "--method", method,
                "--dram", "0",
                "--concurrent-query", "1",
                "--max-points", str(max_pts),
                "--pq-page-kib", "4",
                "--rounds", "2",
                "--refresh-every", "5",
                "--update-threads", "8",
                "--query-threads", "8",
                "--update-cpus", UPDATE_CPUS,
            ]
            if only_del:
                cmd.append("--only-delete")
            if only_ins:
                cmd.append("--only-insert")
            try:
                run_timed(cmd, job_dir, f"3a/{name}")
            finally:
                cleanup_work_copy()

        # Compare batch 1 & 2 seconds, throughput, and alpha=0.5 L=100 recall against r2/r11 reference.
        rounds = [json.loads(line) for line in (job_dir / "rounds.jsonl").read_text().splitlines() if line.strip()]
        ref = refs[name]
        ref_b1 = float(ref["updates"][0]["seconds"])
        ref_b2 = float(ref["updates"][1]["seconds"])
        ref_tot = ref_b1 + ref_b2
        new_b1 = float(rounds[0]["delete_s"] if only_del else rounds[0]["insert_s"])
        new_b2 = float(rounds[1]["delete_s"] if only_del else rounds[1]["insert_s"])
        new_tot = new_b1 + new_b2
        time_diff_pct = (new_tot - ref_tot) / ref_tot * 100.0
        tp_diff_pct = ((40000.0 / new_tot) - (40000.0 / ref_tot)) / (40000.0 / ref_tot) * 100.0

        ref_rec1 = float(ref["queries"][0]["recall"])
        ref_rec2 = float(ref["queries"][1]["recall"])
        new_rec1 = float(rounds[0]["eval_alpha05_recall10"])
        new_rec2 = float(rounds[1]["eval_alpha05_recall10"])
        rec2_diff_pp = (new_rec2 - ref_rec2) * 100.0

        entry = {
            "ref_b1_s": round(ref_b1, 3), "ref_b2_s": round(ref_b2, 3), "ref_total_s": round(ref_tot, 3),
            "new_b1_s": round(new_b1, 3), "new_b2_s": round(new_b2, 3), "new_total_s": round(new_tot, 3),
            "time_diff_pct": round(time_diff_pct, 2),
            "throughput_diff_pct": round(tp_diff_pct, 2),
            "ref_rec_b1": round(ref_rec1, 4), "ref_rec_b2": round(ref_rec2, 4),
            "new_rec_b1": round(new_rec1, 4), "new_rec_b2": round(new_rec2, 4),
            "rec_b2_diff_pp": round(rec2_diff_pp, 3),
            "locks": rounds[-1]["locks"],
        }
        report[name] = entry
        print(f"  [3a COMPARE] {name}: ref={ref_tot:.2f}s vs new={new_tot:.2f}s "
              f"(time {time_diff_pct:+.2f}%, tp {tp_diff_pct:+.2f}%) | "
              f"b2 recall10: ref={ref_rec2:.4f} vs new={new_rec2:.4f} ({rec2_diff_pp:+.3f} pp)", flush=True)
        if abs(tp_diff_pct) > 5.0 or abs(rec2_diff_pp) > 1.0:
            violations.append(f"{name}: tp_diff={tp_diff_pct:+.2f}%, rec_diff={rec2_diff_pp:+.3f}pp")

    (out_3a / "compare-3a.json").write_text(json.dumps({"results": report, "violations": violations}, indent=2) + "\n")
    mirror_results(out_3a)
    if violations:
        raise RuntimeError("STAGE 3a >5% GATE VIOLATION — STOP & ANALYZE: " + "; ".join(violations))
    print("[PASS] Stage 3a: ALL 4 concurrent update-only baselines within <= 5% of r2/r11!", flush=True)


def stage_3b():
    print("\n================ STAGE 3b: QUERY-PATH OVERHEAD (PAIRED 3 ROUNDS, L=69) ================", flush=True)
    out_3b = RESULTS_ROOT / "stage3b"
    out_3b.mkdir(parents=True, exist_ok=True)
    work = prepare_work_copy(FROZEN / "initial")
    try:
        # 3 alternating pairs: (cq0, cq1), (cq1, cq0), (cq0, cq1)
        schedule = [
            (1, 0), (1, 1),
            (2, 1), (2, 0),
            (3, 0), (3, 1),
        ]
        for rep, cq in schedule:
            run_dir = out_3b / f"rep{rep}-cq{cq}"
            if (run_dir / "query-only.jsonl").exists():
                continue
            cmd = NUMA2_CMD + [
                DRIVER, "--mode", "query-only",
                "--index", work,
                "--pq-order", work / "positions.u32",
                "--center-state", work / "center.sum",
                "--queries", FROZEN / "report-cohort",
                "--gt", FROZEN / "gt-mixed/gt/cp-00",
                "--out", run_dir,
                "--dram", "0",
                "--concurrent-query", str(cq),
                "--max-points", "2000000",
                "--pq-page-kib", "4",
                "--query-threads", "8",
                "--query-cpus", QUERY_CPUS,
                "--L", str(L_TUNE),
                "--query-rounds", "1",
            ]
            run_timed(cmd, run_dir, f"3b/rep{rep}-cq{cq}")
    finally:
        cleanup_work_copy()

    # Aggregate 3 paired rounds by alpha.
    by_cq_alpha = {0: {}, 1: {}}
    for rep in (1, 2, 3):
        for cq in (0, 1):
            for line in (out_3b / f"rep{rep}-cq{cq}/query-only.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                a = str(d["alpha"])
                by_cq_alpha[cq].setdefault(a, []).append(d)

    summary = {}
    violations = []
    for a in ("0.1", "0.3", "0.5", "0.7", "0.9"):
        r0 = by_cq_alpha[0][a]
        r1 = by_cq_alpha[1][a]
        def avg(rows, key):
            return sum(float(x[key]) for x in rows) / len(rows)
        lat0, lat1 = avg(r0, "lat_mean_ms"), avg(r1, "lat_mean_ms")
        p50_0, p50_1 = avg(r0, "lat_p50_ms"), avg(r1, "lat_p50_ms")
        p99_0, p99_1 = avg(r0, "lat_p99_ms"), avg(r1, "lat_p99_ms")
        pq0, pq1 = avg(r0, "mean_pq_pages"), avg(r1, "mean_pq_pages")
        rec0, rec1 = avg(r0, "recall10"), avg(r1, "recall10")
        lat_diff_pct = (lat1 - lat0) / lat0 * 100.0
        pq_diff_pct = (pq1 - pq0) / pq0 * 100.0
        summary[a] = {
            "cq0_lat_mean_ms": round(lat0, 4), "cq1_lat_mean_ms": round(lat1, 4),
            "lat_mean_diff_pct": round(lat_diff_pct, 2),
            "cq0_p50_ms": round(p50_0, 4), "cq1_p50_ms": round(p50_1, 4),
            "cq0_p99_ms": round(p99_0, 4), "cq1_p99_ms": round(p99_1, 4),
            "cq0_pq_pages": round(pq0, 2), "cq1_pq_pages": round(pq1, 2),
            "pq_diff_pct": round(pq_diff_pct, 4),
            "cq0_recall10": round(rec0, 4), "cq1_recall10": round(rec1, 4),
        }
        print(f"  [3b COMPARE] alpha={a}: lat_mean {lat0:.3f}ms -> {lat1:.3f}ms ({lat_diff_pct:+.2f}%) | "
              f"pq_pages {pq0:.2f} -> {pq1:.2f} ({pq_diff_pct:+.4f}%) | recall {rec0:.4f} vs {rec1:.4f}",
              flush=True)
        if abs(lat_diff_pct) > 5.0 or abs(pq_diff_pct) > 0.1:
            violations.append(f"alpha={a}: lat_diff={lat_diff_pct:+.2f}%, pq_diff={pq_diff_pct:+.4f}%")

    (out_3b / "compare-3b.json").write_text(json.dumps({"results": summary, "violations": violations}, indent=2) + "\n")
    mirror_results(out_3b)
    if violations:
        raise RuntimeError("STAGE 3b >5% GATE VIOLATION — STOP & ANALYZE: " + "; ".join(violations))
    print("[PASS] Stage 3b: search_concurrent vs legacy search within <= 5% across all 5 alphas!", flush=True)


def stage_3c():
    print("\n================ STAGE 3c: NUMA2 8-CORE SATURATION POINT ================", flush=True)
    out_3c = RESULTS_ROOT / "stage3c"
    if (out_3c / "saturate.json").exists():
        sat = json.loads((out_3c / "saturate.json").read_text())
        print(f"  [CACHED] QPS_sat={sat['qps_sat']:.2f} (25%={sat['qps_25pct']:.1f}, 50%={sat['qps_50pct']:.1f}, 80%={sat['qps_80pct']:.1f})",
              flush=True)
        return sat
    work = prepare_work_copy(FROZEN / "initial")
    try:
        cmd = NUMA2_CMD + [
            DRIVER, "--mode", "saturate",
            "--index", work,
            "--pq-order", work / "positions.u32",
            "--center-state", work / "center.sum",
            "--queries", FROZEN / "report-cohort",
            "--gt", FROZEN / "gt-mixed/gt/cp-00",
            "--out", out_3c,
            "--dram", "0",
            "--concurrent-query", "1",
            "--max-points", "2000000",
            "--pq-page-kib", "4",
            "--query-threads", "8",
            "--query-cpus", QUERY_CPUS,
            "--L", str(L_TUNE),
            "--warmup-sec", "15",
            "--duration-sec", "60",
        ]
        run_timed(cmd, out_3c, "3c/saturate")
    finally:
        cleanup_work_copy()
    sat = json.loads((out_3c / "saturate.json").read_text())
    print(f"[PASS] Stage 3c: QPS_sat={sat['qps_sat']:.2f} | 25%={sat['qps_25pct']:.2f}, "
          f"50%={sat['qps_50pct']:.2f}, 80%={sat['qps_80pct']:.2f}", flush=True)
    return sat


def stage_4a():
    print("\n================ STAGE 4a: PURE UPDATE 10-ROUND BASELINE (G1, G3-final, G3-lite) ================", flush=True)
    out_4a = RESULTS_ROOT / "stage4a-pure-update"
    for method in ("G1", "G3-final", "G3-lite"):
        job_dir = out_4a / method
        if (job_dir / "summary.json").exists():
            print(f"  [CACHED] 4a/{method}", flush=True)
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
                "--max-points", "2200000",
                "--pq-page-kib", "4",
                "--rounds", "10",
                "--refresh-every", "5",
                "--refresh-min-stale", "3",
                "--update-threads", "8",
                "--update-cpus", UPDATE_CPUS,
            ]
            run_timed(cmd, job_dir, f"4a/{method}")
        finally:
            cleanup_work_copy()
    print("[PASS] Stage 4a: Pure 10-round update baselines complete!", flush=True)


def stage_4b():
    print("\n================ STAGE 4b: PURE OPEN-LOOP QUERY BASELINE (25%/50%/80% x 10 min) ================", flush=True)
    sat = json.loads((RESULTS_ROOT / "stage3c/saturate.json").read_text())
    tiers = [
        ("25pct", sat["qps_25pct"]),
        ("50pct", sat["qps_50pct"]),
        ("80pct", sat["qps_80pct"]),
    ]
    out_4b = RESULTS_ROOT / "stage4b-pure-query"
    need_any = any(not (out_4b / tier / "summary.json").exists() for tier, _ in tiers)
    if not need_any:
        print("  [CACHED] All 4b pure open-loop query tiers complete.", flush=True)
        return
    work = prepare_work_copy(FROZEN / "initial")
    try:
        for tier, qps in tiers:
            job_dir = out_4b / tier
            if (job_dir / "summary.json").exists():
                print(f"  [CACHED] 4b/{tier}", flush=True)
                continue
            cmd = NUMA2_OPEN_CMD + [
                DRIVER, "--mode", "open-query-only",
                "--index", work,
                "--pq-order", work / "positions.u32",
                "--center-state", work / "center.sum",
                "--queries", FROZEN / "report-cohort",
                "--gt", FROZEN / "gt-mixed/gt/cp-00",
                "--out", job_dir,
                "--dram", "0",
                "--concurrent-query", "1",
                "--max-points", "2000000",
                "--pq-page-kib", "4",
                "--query-threads", "8",
                "--query-cpus", QUERY_CPUS,
                "--pacer-cpus", PACER_CPUS,
                "--L", str(L_TUNE),
                "--target-qps", f"{qps:.4f}",
                "--warmup-sec", "15",
                "--duration-sec", "600",
                "--window-sec", "10",
            ]
            run_timed(cmd, job_dir, f"4b/{tier}@{qps:.1f}qps")
    finally:
        cleanup_work_copy()
    print("[PASS] Stage 4b: Pure open-loop query baselines (25%/50%/80% x 10 min) complete!", flush=True)


def stage_3d():
    print("\n================ STAGE 3d: 3-TIER OPEN-LOOP MIXED WORKLOAD (G1, G3-final, G3-lite) ================", flush=True)
    sat = json.loads((RESULTS_ROOT / "stage3c/saturate.json").read_text())
    tiers = [
        ("25pct", sat["qps_25pct"]),
        ("50pct", sat["qps_50pct"]),
        ("80pct", sat["qps_80pct"]),
    ]
    out_3d = RESULTS_ROOT / "stage3d-mixed"
    for tier, qps in tiers:
        for method in ("G1", "G3-final", "G3-lite"):
            job_dir = out_3d / f"{method}-{tier}"
            if (job_dir / "summary.json").exists():
                print(f"  [CACHED] 3d/{method}-{tier}", flush=True)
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
                    "--max-points", "2200000",
                    "--pq-page-kib", "4",
                    "--rounds", "10",
                    "--refresh-every", "5",
                    "--refresh-min-stale", "3",
                    "--update-threads", "8",
                    "--query-threads", "8",
                    "--update-cpus", UPDATE_CPUS,
                    "--query-cpus", QUERY_CPUS,
                    "--pacer-cpus", PACER_CPUS,
                    "--L", str(L_TUNE),
                    "--target-qps", f"{qps:.4f}",
                    "--probe-qps", "20",
                    "--window-sec", "10",
                ]
                run_timed(cmd, job_dir, f"3d/{method}-{tier}@{qps:.1f}qps")
            finally:
                cleanup_work_copy()
    print("[PASS] Stage 3d: ALL 9 mixed-workload runs (3 methods x 3 tiers) COMPLETE!", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "precheck":
        stage_precheck()
    elif cmd == "3a":
        stage_3a()
    elif cmd == "3b":
        stage_3b()
    elif cmd == "3ab":
        stage_precheck()
        stage_3a()
        stage_3b()
    elif cmd == "3c":
        stage_3c()
    elif cmd == "4a":
        stage_4a()
    elif cmd == "4b":
        stage_4b()
    elif cmd == "3d":
        stage_3d()
    elif cmd == "post-3ab":
        stage_3c()
        stage_4a()
        stage_4b()
        stage_3d()
    elif cmd == "all":
        stage_precheck()
        stage_3a()
        stage_3b()
        stage_3c()
        stage_4a()
        stage_4b()
        stage_3d()
    else:
        raise RuntimeError(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()
