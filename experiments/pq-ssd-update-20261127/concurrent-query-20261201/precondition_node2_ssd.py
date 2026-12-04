#!/usr/bin/env python3
"""Safe SSD preconditioning helper for node2 data disk (/vol00/WUS4BB076D7P3E3, nvme0n1 WUS4BB076D7P3E3).

Safety invariants:
  - Operates EXCLUSIVELY on a dedicated temporary file inside a dedicated scratch directory
    (<scratch_dir>/precond.tmp). NEVER reads, writes, or modifies any index or dataset file.
  - Verifies disk exclusivity (iostat + lsof) and free-space safety margin (>= 100 GiB beyond scratch size)
    before touching the disk.
  - Unlinks precond.tmp in a finally block and waits for post-unlink settle so SSD GC finishes cleanly.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

DEFAULT_MOUNT = Path("/vol00/WUS4BB076D7P3E3")
DEFAULT_SCRATCH = DEFAULT_MOUNT / "wangzheng/.ssd-precond-tmp"
DEFAULT_DEV_STAT = Path("/sys/block/nvme0n1/stat")
DEFAULT_NUMA_CPUS = "16,18,20,22,24,26,28,30"


def read_stat(stat_path: Path):
    parts = stat_path.read_text().split()
    return {
        "t": time.monotonic(),
        "r_ios": int(parts[0]),
        "w_ios": int(parts[4]),
        "io_ms": int(parts[9]),
    }


def check_idle(stat_path: Path, seconds: float = 3.0, max_iops: float = 100.0, max_util: float = 5.0):
    s0 = read_stat(stat_path)
    time.sleep(seconds)
    s1 = read_stat(stat_path)
    dt = max(1e-6, s1["t"] - s0["t"])
    iops = ((s1["r_ios"] - s0["r_ios"]) + (s1["w_ios"] - s0["w_ios"])) / dt
    util = min(100.0, (s1["io_ms"] - s0["io_ms"]) / (dt * 10.0))
    return round(iops, 2), round(util, 2), (iops <= max_iops and util <= max_util)


def check_lsof(mount_path: Path):
    res = subprocess.run(["lsof", "+f", "--", str(mount_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         universal_newlines=True)
    lines = [ln for ln in res.stdout.splitlines()[1:] if ln.strip()]
    return lines


def run_fio(cmd, out_json: Path):
    res = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True)
    if res.returncode != 0:
        raise RuntimeError(f"fio failed (rc={res.returncode}):\n{res.stdout}")
    return json.loads(out_json.read_text())


def main():
    ap = argparse.ArgumentParser(description="Safe temporary-file SSD preconditioning on node2 nvme0n1")
    ap.add_argument("--mount", type=Path, default=DEFAULT_MOUNT)
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    ap.add_argument("--stat-path", type=Path, default=DEFAULT_DEV_STAT)
    ap.add_argument("--cpus", default=DEFAULT_NUMA_CPUS)
    ap.add_argument("--membind", default="0")
    ap.add_argument("--size-gib", type=int, default=32, help="Temporary preconditioning file size (GiB)")
    ap.add_argument("--randwrite-sec", type=int, default=60, help="4 KiB random-write conditioning duration (s)")
    ap.add_argument("--settle-sec", type=int, default=30, help="Post-unlink GC settle wait (s)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    ap.add_argument("--allow-nonempty-lsof", action="store_true")
    args = ap.parse_args()

    # 1. Safety & exclusivity precheck
    st = os.statvfs(str(args.mount))
    free_gib = st.f_bavail * st.f_frsize / (1 << 30)
    if free_gib < args.size_gib + 100.0:
        raise RuntimeError(f"Insufficient free space on {args.mount}: {free_gib:.1f} GiB < {args.size_gib + 100} GiB")

    open_files = check_lsof(args.mount)
    if open_files and not args.allow_nonempty_lsof:
        raise RuntimeError(f"Disk {args.mount} is NOT exclusive ({len(open_files)} open handles):\n" + "\n".join(open_files[:10]))

    iops0, util0, idle0 = check_idle(args.stat_path)
    if not idle0:
        raise RuntimeError(f"Disk is NOT idle before preconditioning: iops={iops0}, util={util0}%")

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = args.scratch_dir / "precond.tmp"
    seq_json = args.scratch_dir / "step1_seqwrite.json"
    rw_json = args.scratch_dir / "step2_randwrite4k.json"
    rr_json = args.scratch_dir / "step3_randread4k.json"
    numa = ["numactl", f"--physcpubind={args.cpus}", f"--membind={args.membind}"]

    summary = {
        "mount": str(args.mount),
        "scratch_file": str(tmp_file),
        "free_gib_before": round(free_gib, 2),
        "pre_idle_iops": iops0,
        "pre_idle_util_pct": util0,
        "size_gib": args.size_gib,
        "randwrite_sec": args.randwrite_sec,
        "settle_sec": args.settle_sec,
    }

    try:
        # 2. Sequential 1 MiB O_DIRECT fill of temporary file only
        print(f"[1/4] Sequential 1 MiB O_DIRECT fill ({args.size_gib} GiB) -> {tmp_file}", flush=True)
        d_seq = run_fio(numa + [
            "fio", "--name=precond_seqwrite", f"--filename={tmp_file}",
            "--ioengine=libaio", "--rw=write", "--bs=1m", "--direct=1",
            f"--size={args.size_gib}G", "--iodepth=32", "--numjobs=1",
            "--group_reporting=1", "--output-format=json", f"--output={seq_json}",
        ], seq_json)
        summary["seq_write_mib_s"] = round(d_seq["jobs"][0]["write"]["bw_bytes"] / (1 << 20), 2)

        # 3. Controlled 4 KiB random-write pass to settle FTL/SLC cache
        print(f"[2/4] 4 KiB random-write conditioning ({args.randwrite_sec}s) on {tmp_file}", flush=True)
        d_rw = run_fio(numa + [
            "fio", "--name=precond_randwrite4k", f"--filename={tmp_file}",
            "--ioengine=libaio", "--rw=randwrite", "--bs=4k", "--direct=1",
            f"--runtime={args.randwrite_sec}", "--time_based=1", "--iodepth=32",
            "--numjobs=4", "--thread=1", "--group_reporting=1",
            "--output-format=json", f"--output={rw_json}",
        ], rw_json)
        summary["rand_write4k_iops"] = round(d_rw["jobs"][0]["write"]["iops"], 2)

        # 4. Verify 4 KiB random-read stability on the conditioned temporary file
        print(f"[3/4] 4 KiB random-read stability verification (15s) on {tmp_file}", flush=True)
        d_rr = run_fio(numa + [
            "fio", "--name=precond_randread4k_check", f"--filename={tmp_file}",
            "--ioengine=libaio", "--rw=randread", "--bs=4k", "--direct=1",
            "--invalidate=0", "--readonly", "--runtime=15", "--time_based=1",
            "--iodepth=32", "--numjobs=8", "--thread=1", "--group_reporting=1",
            "--output-format=json", f"--output={rr_json}",
        ], rr_json)
        rd = d_rr["jobs"][0]["read"]
        summary["post_randread4k_iops"] = round(rd["iops"], 2)
        summary["post_randread4k_p99_us"] = round(rd["clat_ns"]["percentile"]["99.000000"] / 1e3, 2)
    finally:
        # 5. Always delete temporary file and sync
        if tmp_file.exists():
            tmp_file.unlink()
        subprocess.run(["sync"], check=False)

    print(f"[4/4] Temporary file removed; waiting {args.settle_sec}s for SSD settle...", flush=True)
    time.sleep(args.settle_sec)
    iops1, util1, idle1 = check_idle(args.stat_path)
    summary["post_idle_iops"] = iops1
    summary["post_idle_util_pct"] = util1
    summary["post_idle_ok"] = idle1

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not idle1:
        raise RuntimeError(f"Disk still busy after settle: iops={iops1}, util={util1}%")
    print("[PASS] node2 SSD preconditioning complete.", flush=True)


if __name__ == "__main__":
    main()
