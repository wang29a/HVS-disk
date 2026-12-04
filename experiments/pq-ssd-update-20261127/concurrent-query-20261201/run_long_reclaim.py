#!/usr/bin/env python3
"""Long-running space-reclamation + mixed-workload + NVMe3 fio benchmark orchestrator.

Appends to the concurrent-query-20261201 protocol (2026-12-03):
  - ZERO PMEM usage; reads exclusively from /mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs.
  - Preserves Step C (results/) and Round 2 (results-round2/) untouched.
  - Writes to /mnt/nvme3/wz/mixed-workload-20261201/results-long-reclaim/ and mirrors to /var/tmp.

Stages (select via CLI arg: fio | tune-l | smoke | long | all):
  1. fio    : NVMe3 4 KiB random read ceiling (iodepth=32/64/128 x numjobs=8/16, readonly).
  2. tune-l : 5-alpha initial-graph L calibration (mean Recall@10 ~ 95%) for G1, G3-final, G3-lite.
  3. smoke  : Part 2 — 2M, 2 rounds, refresh_every=1 (forces refresh + PQ repack), reclaim_slots=1,
              update_rate=114 pts/s, target_qps=25% QPS_sat, full structural audit.
  4. long   : Part 3 — 2M, 10 rounds, refresh_every=5 (2 refreshes + 2 repacks for G3),
              update_rate=114 pts/s, target_qps=25% QPS_sat, window_sec=1, full audit:
                - G1, G3-final, G3-lite x 3 repeats with reclaim_slots=1
                - G3-final x 1 control with reclaim_slots=0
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
RESULTS_ROOT = NVME3_ROOT / "results-long-reclaim"
MIRROR_ROOT = Path("/var/tmp/wz-hvs-concurrent-query-20261201/long-reclaim-results")
DRIVER = Path("/var/tmp/wz-hvs-concurrent-query-20261201/mixed-workload-driver")
STAT_PATH = Path("/sys/block/nvme3n1/stat")

UPDATE_CPUS = "72-79"     # NUMA3 8 physical cores
QUERY_CPUS = "48-55"      # NUMA2 8 physical cores
PACER_CPUS = "56-57"      # NUMA2 2 dedicated physical cores
FIO_CPUS = "48-55,72-79"  # 16 physical cores across NUMA2+NUMA3

QUERY_NUMA_CMD = ["numactl", f"--physcpubind={QUERY_CPUS}", "--membind=2"]
MIXED_NUMA_CMD = ["numactl", f"--physcpubind={QUERY_CPUS},{PACER_CPUS},{UPDATE_CPUS}", "--localalloc"]
FIO_NUMA_CMD = ["numactl", f"--physcpubind={FIO_CPUS}", "--localalloc"]

METHODS = ("G1", "G3-final", "G3-lite")
UPDATE_RATE = 114.0
REPEATS = 3


class NvmeSampler:
    """1 Hz sampler for /sys/block/nvme3n1/stat."""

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
            r_iops = [s["read_iops"] for s in self.samples]
            t_iops = [s["total_iops"] for s in self.samples]
            utils = [s["util_pct"] for s in self.samples]
            summary = {
                "samples": n,
                "mean_read_iops": round(sum(r_iops) / n, 2),
                "max_read_iops": round(max(r_iops), 2),
                "mean_write_iops": round(sum(s["write_iops"] for s in self.samples) / n, 2),
                "mean_total_iops": round(sum(t_iops) / n, 2),
                "max_total_iops": round(max(t_iops), 2),
                "mean_read_mib_s": round(sum(s["read_mib_s"] for s in self.samples) / n, 2),
                "mean_write_mib_s": round(sum(s["write_mib_s"] for s in self.samples) / n, 2),
                "mean_util_pct": round(sum(utils) / n, 2),
                "max_util_pct": round(max(utils), 2),
                "total_read_ios": self.end_stat["r_ios"] - self.start_stat["r_ios"],
                "total_write_ios": self.end_stat["w_ios"] - self.start_stat["w_ios"],
                "duration_s": round(self.end_stat["t"] - self.start_stat["t"], 3),
            }
        return summary


def mirror_results(out_dir: Path):
    rel = out_dir.relative_to(RESULTS_ROOT)
    dst = MIRROR_ROOT / rel
    dst.mkdir(parents=True, exist_ok=True)
    for f in out_dir.iterdir():
        if f.is_file() and f.suffix in (".json", ".jsonl", ".log"):
            shutil.copy2(f, dst / f.name)


def other_users_cpu_pct() -> float:
    res = subprocess.run(["ps", "-eo", "user=,pcpu="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         universal_newlines=True)
    total = 0.0
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] != "wz" and parts[0] != "root":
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


def prepare_work_copy(src_dir: Path) -> Path:
    if ACTIVE_WORK.exists():
        shutil.rmtree(ACTIVE_WORK)
    ACTIVE_WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for p in src_dir.iterdir():
        if p.is_file():
            shutil.copy2(p, ACTIVE_WORK / p.name)
    subprocess.run(["sync"], check=False)
    print(f"  [work-copy] staged {src_dir.name} -> {ACTIVE_WORK} in {time.monotonic() - t0:.1f}s", flush=True)
    return ACTIVE_WORK


def cleanup_work_copy():
    if ACTIVE_WORK.exists():
        shutil.rmtree(ACTIVE_WORK)
    subprocess.run(["sync"], check=False)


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
    print("================ LONG-RECLAIM PRECHECK ================", flush=True)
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
    print("[PASS] Precheck OK.", flush=True)


def stage_fio():
    print("\n================ STAGE 1: NVMe3 FIO 4 KiB RANDOM READ CEILING ================", flush=True)
    out_base = RESULTS_ROOT / "fio-4k"
    out_base.mkdir(parents=True, exist_ok=True)
    target_file = FROZEN / "initial" / "coordinates.pages"
    assert target_file.is_file(), f"missing fio target: {target_file}"
    rows = []
    for numjobs in (8, 16):
        for iodepth in (32, 64, 128):
            tag = f"j{numjobs}_qd{iodepth}"
            job_dir = out_base / tag
            fio_json = job_dir / "fio.json"
            if fio_json.exists():
                print(f"  [CACHED] fio-4k/{tag}", flush=True)
            else:
                cmd = FIO_NUMA_CMD + [
                    "fio",
                    f"--name=nvme3_randread_4k_{tag}",
                    f"--filename={target_file}",
                    "--ioengine=libaio",
                    "--rw=randread",
                    "--bs=4k",
                    "--direct=1",
                    "--invalidate=0",
                    "--readonly",
                    "--runtime=30",
                    "--time_based=1",
                    "--thread=1",
                    f"--numjobs={numjobs}",
                    f"--iodepth={iodepth}",
                    "--group_reporting=1",
                    "--output-format=json",
                    f"--output={fio_json}",
                ]
                run_timed(cmd, job_dir, f"fio-4k/{tag}")
            data = json.loads(fio_json.read_text())
            rd = data["jobs"][0]["read"]
            clat = rd.get("clat_ns", {})
            pcts = clat.get("percentile", {})
            nvme_sum = json.loads((job_dir / "nvme3-summary.json").read_text()) if (job_dir / "nvme3-summary.json").exists() else {}
            row = {
                "numjobs": numjobs,
                "iodepth": iodepth,
                "iops": round(rd["iops"], 2),
                "bw_mib_s": round(rd["bw_bytes"] / (1 << 20), 2),
                "lat_mean_us": round(clat.get("mean", 0.0) / 1e3, 2),
                "lat_p50_us": round(pcts.get("50.000000", 0.0) / 1e3, 2),
                "lat_p99_us": round(pcts.get("99.000000", 0.0) / 1e3, 2),
                "lat_p999_us": round(pcts.get("99.900000", 0.0) / 1e3, 2),
                "nvme3_mean_read_iops": nvme_sum.get("mean_read_iops", 0.0),
                "nvme3_mean_util_pct": nvme_sum.get("mean_util_pct", 0.0),
            }
            rows.append(row)
            print(f"  [FIO {tag}] IOPS={row['iops']:,.0f} BW={row['bw_mib_s']:.1f} MiB/s "
                  f"p50={row['lat_p50_us']:.1f}us p99={row['lat_p99_us']:.1f}us util={row['nvme3_mean_util_pct']}%",
                  flush=True)
    (out_base / "fio-summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    mirror_results(out_base)
    print("[PASS] Stage 1 (fio 4 KiB) complete!", flush=True)


def stage_tune_l():
    print("\n================ STAGE 2: 5-ALPHA INITIAL-GRAPH L CALIBRATION ================", flush=True)
    out_base = RESULTS_ROOT / "tune-l-5alpha"
    out_base.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for method in METHODS:
        job_dir = out_base / method
        sum_file = job_dir / "tune-l-5alpha-summary.json"
        if sum_file.exists():
            print(f"  [CACHED] tune-l-5alpha/{method}", flush=True)
        else:
            cmd = QUERY_NUMA_CMD + [
                DRIVER, "--mode", "tune-l-5alpha",
                "--index", FROZEN / "initial",
                "--pq-order", FROZEN / "initial" / "positions.u32",
                "--center-state", FROZEN / "initial" / "center.sum",
                "--queries", FROZEN / "report-cohort",
                "--gt", FROZEN / "gt-mixed/gt/cp-00",
                "--out", job_dir,
                "--method", method,
                "--dram", "0",
                "--concurrent-query", "1",
                "--pq-page-kib", "4",
                "--query-threads", "8",
                "--query-cpus", QUERY_CPUS,
                "--l-list", "85,90,94,96,98,100,105,110",
            ]
            run_timed(cmd, job_dir, f"tune-l-5alpha/{method}")
        s = json.loads(sum_file.read_text())
        chosen[method] = s
        print(f"  [TUNE {method}] chosen_L={s['chosen_L']} ({s['chosen_mean_recall10']:.4f}), "
              f"closest_L={s['closest_L']} ({s['closest_mean_recall10']:.4f})", flush=True)
    (out_base / "chosen-l.json").write_text(json.dumps(chosen, indent=2) + "\n")
    mirror_results(out_base)
    return chosen


def get_calibrated_l() -> dict:
    p = RESULTS_ROOT / "tune-l-5alpha" / "chosen-l.json"
    if not p.exists():
        return stage_tune_l()
    return json.loads(p.read_text())


def stage_smoke():
    print("\n================ STAGE 3 (PART 2): 2M RECLAIM SMOKE (2 ROUNDS, FORCED REFRESH+REPACK) ================",
          flush=True)
    sat = json.loads((STEP_C_RESULTS / "stage3c/saturate.json").read_text())
    qps_25 = sat["qps_25pct"]
    cal = get_calibrated_l()
    L_val = int(cal["G3-final"]["chosen_L"] or cal["G3-final"]["closest_L"])
    job_dir = RESULTS_ROOT / "smoke-2m"
    if (job_dir / "summary.json").exists():
        print("  [CACHED] smoke-2m", flush=True)
        return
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
            "--method", "G3-final",
            "--dram", "0",
            "--concurrent-query", "1",
            "--reclaim-slots", "1",
            "--max-points", "2050000",
            "--pq-page-kib", "4",
            "--rounds", "2",
            "--refresh-every", "1",
            "--update-threads", "8",
            "--query-threads", "8",
            "--update-cpus", UPDATE_CPUS,
            "--query-cpus", QUERY_CPUS,
            "--pacer-cpus", PACER_CPUS,
            "--L", str(L_val),
            "--target-qps", f"{qps_25:.4f}",
            "--update-rate", f"{UPDATE_RATE:.2f}",
            "--probe-qps", "20",
            "--window-sec", "1",
            "--seed", "202612030",
            "--audit",
        ]
        run_timed(cmd, job_dir, f"smoke-2m/G3-final(L={L_val},reclaim=1,refresh_every=1)")
    finally:
        cleanup_work_copy()
    s = json.loads((job_dir / "summary.json").read_text())
    audit = s.get("audit") or {}
    if not audit.get("passed"):
        raise RuntimeError(f"2M smoke audit FAILED: {audit}")
    if s["allocated_ids"] > 2020000 or s["reclaimed_reused"] < 20000:
        raise RuntimeError(f"2M smoke slot reuse check failed: alloc={s['allocated_ids']} reused={s['reclaimed_reused']}")
    print(f"[PASS] Part 2 2M smoke verified! alloc={s['allocated_ids']}, live={s['live_ids']}, "
          f"reused={s['reclaimed_reused']}, audit={audit}", flush=True)


def stage_long():
    print("\n================ STAGE 4 (PART 3): LONG MIXED WORKLOAD (10 RUNS, 10 ROUNDS EACH) ================",
          flush=True)
    sat = json.loads((STEP_C_RESULTS / "stage3c/saturate.json").read_text())
    qps_25 = sat["qps_25pct"]
    cal = get_calibrated_l()
    out_base = RESULTS_ROOT / "long-10r"
    out_base.mkdir(parents=True, exist_ok=True)

    # Plan: 3 repeats of (G1, G3-final, G3-lite) with reclaim=1, plus 1 control of G3-final with reclaim=0.
    schedule = []
    for rep in range(1, REPEATS + 1):
        for method in METHODS:
            schedule.append((method, True, rep))
    schedule.append(("G3-final", False, 1))

    for method, reclaim, rep in schedule:
        tag = f"{method}-reclaim{'1' if reclaim else '0'}-r{rep}"
        job_dir = out_base / tag
        if (job_dir / "summary.json").exists():
            print(f"  [CACHED] long-10r/{tag}", flush=True)
            continue
        L_val = int(cal[method]["chosen_L"] or cal[method]["closest_L"])
        max_pts = 2050000 if reclaim else 2250000
        seed = 2026120300 + rep * 10 + (0 if reclaim else 9)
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
                "--reclaim-slots", "1" if reclaim else "0",
                "--max-points", str(max_pts),
                "--pq-page-kib", "4",
                "--rounds", "10",
                "--refresh-every", "5",
                "--update-threads", "8",
                "--query-threads", "8",
                "--update-cpus", UPDATE_CPUS,
                "--query-cpus", QUERY_CPUS,
                "--pacer-cpus", PACER_CPUS,
                "--L", str(L_val),
                "--target-qps", f"{qps_25:.4f}",
                "--update-rate", f"{UPDATE_RATE:.2f}",
                "--probe-qps", "20",
                "--window-sec", "1",
                "--seed", str(seed),
                "--audit",
            ]
            run_timed(cmd, job_dir, f"long-10r/{tag}(L={L_val})")
        finally:
            cleanup_work_copy()
        s = json.loads((job_dir / "summary.json").read_text())
        audit = s.get("audit") or {}
        if not audit.get("passed"):
            raise RuntimeError(f"Long run {tag} audit FAILED: {audit}")
        print(f"  [VERIFIED] {tag}: alloc={s['allocated_ids']} reused={s['reclaimed_reused']} "
              f"p99={s['lat_p99_ms']:.2f}ms recall={s['recall10']:.4f} audit=PASS", flush=True)
    print("\n================ ALL 10 LONG-RECLAIM RUNS COMPLETE ================", flush=True)


def stage_refthrottle():
    print("\n================ STAGE 5: G3-FINAL 10-ROUND WITH REFRESH RATE LIMITING ================", flush=True)
    sat = json.loads((STEP_C_RESULTS / "stage3c/saturate.json").read_text())
    qps_25 = sat["qps_25pct"]
    cal = get_calibrated_l()
    L_val = int(cal["G3-final"]["chosen_L"] or cal["G3-final"]["closest_L"])
    job_dir = RESULTS_ROOT / "long-10r" / "G3-final-reclaim1-refthrottle-r1"
    if (job_dir / "summary.json").exists():
        print("  [CACHED] long-10r/G3-final-reclaim1-refthrottle-r1", flush=True)
        return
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
            "--method", "G3-final",
            "--dram", "0",
            "--concurrent-query", "1",
            "--reclaim-slots", "1",
            "--max-points", "2050000",
            "--pq-page-kib", "4",
            "--rounds", "10",
            "--refresh-every", "5",
            "--refresh-max-threads", "2",
            "--refresh-chunk-groups", "32",
            "--refresh-rate", "1200",
            "--update-threads", "8",
            "--query-threads", "8",
            "--update-cpus", UPDATE_CPUS,
            "--query-cpus", QUERY_CPUS,
            "--pacer-cpus", PACER_CPUS,
            "--L", str(L_val),
            "--target-qps", f"{qps_25:.4f}",
            "--update-rate", f"{UPDATE_RATE:.2f}",
            "--probe-qps", "20",
            "--window-sec", "1",
            "--seed", "2026120401",
            "--audit",
        ]
        run_timed(cmd, job_dir, f"long-10r/G3-final-refthrottle(L={L_val},rth=2,chk=32,rate=1200)")
    finally:
        cleanup_work_copy()
    s = json.loads((job_dir / "summary.json").read_text())
    audit = s.get("audit") or {}
    if not audit.get("passed"):
        raise RuntimeError(f"G3-final-refthrottle audit FAILED: {audit}")
    print(f"[VERIFIED] G3-final-refthrottle: p50={s['lat_p50_ms']:.2f}ms p99={s['lat_p99_ms']:.2f}ms "
          f"recall={s['recall10']:.4f} audit=PASS", flush=True)


def stage_coord4k():
    print("\n================ STAGE 6: 2M COORD HALF-PAGE (4 KiB vs 8 KiB) INSERT/DELETE BENCHMARK ================",
          flush=True)
    driver_4k = Path("/var/tmp/wz-hvs-concurrent-query-20261201/mixed-workload-driver-coord4k")
    assert driver_4k.is_file(), f"missing {driver_4k}"
    out_base = RESULTS_ROOT / "coord4k-2m"
    out_base.mkdir(parents=True, exist_ok=True)
    numa3 = ["numactl", f"--physcpubind={UPDATE_CPUS}", "--membind=3"]
    for method in ("G1", "G3-final"):
        for ckib in (8, 4):
            tag = f"{method}-coord{ckib}k"
            job_dir = out_base / tag
            if (job_dir / "summary.json").exists():
                print(f"  [CACHED] coord4k-2m/{tag}", flush=True)
                continue
            work = prepare_work_copy(FROZEN / "initial")
            try:
                cmd = numa3 + [
                    driver_4k, "--mode", "update-only",
                    "--index", work,
                    "--pq-order", work / "positions.u32",
                    "--center-state", work / "center.sum",
                    "--trace", FROZEN / "trace-10r",
                    "--out", job_dir,
                    "--method", method,
                    "--dram", "0",
                    "--concurrent-query", "1",
                    "--reclaim-slots", "1",
                    "--max-points", "2050000",
                    "--pq-page-kib", "4",
                    "--coord-page-kib", str(ckib),
                    "--rounds", "2",
                    "--refresh-every", "0",
                    "--update-threads", "8",
                    "--update-cpus", UPDATE_CPUS,
                    "--update-rate", "0",
                ]
                run_timed(cmd, job_dir, f"coord4k-2m/{tag}")
            finally:
                cleanup_work_copy()
    print("[PASS] Stage 6 (2M coord 4 KiB vs 8 KiB) complete!", flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    stage_precheck()
    if stage in ("all", "fio"):
        stage_fio()
    if stage in ("all", "tune-l"):
        stage_tune_l()
    if stage in ("all", "smoke"):
        stage_smoke()
    if stage in ("all", "long"):
        stage_long()
    if stage == "refthrottle":
        stage_refthrottle()
    if stage == "coord4k":
        stage_coord4k()


if __name__ == "__main__":
    main()
