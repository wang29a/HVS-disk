#!/usr/bin/env python3
"""NVMe3 fio request-size sweep: 512B/1K/2K/4K/8K/16K x 8/16 threads x QD 32/64 (O_DIRECT readonly)."""

import json
from pathlib import Path
import shutil
import subprocess
import time

NVME3_ROOT = Path("/mnt/nvme3/wz/mixed-workload-20261201")
TARGET_FILE = NVME3_ROOT / "frozen-inputs/initial/coordinates.pages"
OUT_BASE = NVME3_ROOT / "results-long-reclaim/fio-bs-sweep"
MIRROR_BASE = Path("/var/tmp/wz-hvs-concurrent-query-20261201/long-reclaim-results/fio-bs-sweep")
STAT_PATH = Path("/sys/block/nvme3n1/stat")
FIO_NUMA = ["numactl", "--physcpubind=48-55,72-79", "--localalloc"]

BLOCK_SIZES = [
    ("512B", 512, "512"),
    ("1K", 1024, "1k"),
    ("2K", 2048, "2k"),
    ("4K", 4096, "4k"),
    ("8K", 8192, "8k"),
    ("16K", 16384, "16k"),
]
NUMJOBS_LIST = (8, 16)
IODEPTH_LIST = (32, 64)
RUNTIME_S = 15


def read_stat():
    parts = STAT_PATH.read_text().split()
    return {
        "t": time.monotonic(),
        "r_ios": int(parts[0]),
        "r_sec": int(parts[2]),
        "io_ms": int(parts[9]),
    }


def main():
    assert TARGET_FILE.is_file(), f"missing {TARGET_FILE}"
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    MIRROR_BASE.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, bs_bytes, bs_arg in BLOCK_SIZES:
        for nj in NUMJOBS_LIST:
            for qd in IODEPTH_LIST:
                tag = f"bs{label}_j{nj}_qd{qd}"
                job_dir = OUT_BASE / tag
                job_dir.mkdir(parents=True, exist_ok=True)
                fio_json = job_dir / "fio.json"
                nvme_json = job_dir / "nvme3.json"
                if not fio_json.exists():
                    s0 = read_stat()
                    cmd = FIO_NUMA + [
                        "fio",
                        f"--name=nvme3_rr_{tag}",
                        f"--filename={TARGET_FILE}",
                        "--ioengine=libaio",
                        "--rw=randread",
                        f"--bs={bs_arg}",
                        "--direct=1",
                        "--invalidate=0",
                        "--readonly",
                        f"--runtime={RUNTIME_S}",
                        "--time_based=1",
                        "--thread=1",
                        f"--numjobs={nj}",
                        f"--iodepth={qd}",
                        "--group_reporting=1",
                        "--output-format=json",
                        f"--output={fio_json}",
                    ]
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
                    s1 = read_stat()
                    if res.returncode != 0:
                        raise RuntimeError(f"fio failed for {tag}: {res.stdout}")
                    dt = max(1e-6, s1["t"] - s0["t"])
                    nv = {
                        "duration_s": round(dt, 3),
                        "dev_read_iops": round((s1["r_ios"] - s0["r_ios"]) / dt, 2),
                        "dev_read_mib_s": round((s1["r_sec"] - s0["r_sec"]) * 512.0 / (1 << 20) / dt, 2),
                        "dev_util_pct": round(min(100.0, (s1["io_ms"] - s0["io_ms"]) / (dt * 10.0)), 2),
                    }
                    nvme_json.write_text(json.dumps(nv, indent=2) + "\n")
                data = json.loads(fio_json.read_text())
                nv = json.loads(nvme_json.read_text()) if nvme_json.exists() else {}
                rd = data["jobs"][0]["read"]
                clat = rd.get("clat_ns", {})
                pcts = clat.get("percentile", {})
                row = {
                    "bs_label": label,
                    "bs_bytes": bs_bytes,
                    "numjobs": nj,
                    "iodepth": qd,
                    "iops": round(rd["iops"], 2),
                    "bw_mib_s": round(rd["bw_bytes"] / (1 << 20), 2),
                    "lat_mean_us": round(clat.get("mean", 0.0) / 1e3, 2),
                    "lat_p50_us": round(pcts.get("50.000000", 0.0) / 1e3, 2),
                    "lat_p99_us": round(pcts.get("99.000000", 0.0) / 1e3, 2),
                    "lat_p999_us": round(pcts.get("99.900000", 0.0) / 1e3, 2),
                    "dev_read_iops": nv.get("dev_read_iops", 0.0),
                    "dev_read_mib_s": nv.get("dev_read_mib_s", 0.0),
                    "dev_util_pct": nv.get("dev_util_pct", 0.0),
                }
                rows.append(row)
                print(
                    f"[FIO {tag:16s}] IOPS={row['iops']:9,.0f} | BW={row['bw_mib_s']:7.1f} MiB/s | "
                    f"p50={row['lat_p50_us']:6.1f}us p99={row['lat_p99_us']:7.1f}us | util={row['dev_util_pct']:5.1f}%",
                    flush=True,
                )

    summary_path = OUT_BASE / "fio-bs-summary.json"
    summary_path.write_text(json.dumps(rows, indent=2) + "\n")
    shutil.copy2(summary_path, MIRROR_BASE / summary_path.name)
    print(f"[PASS] All 24 fio bs-sweep configs complete -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
