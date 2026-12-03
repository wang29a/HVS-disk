#!/usr/bin/env python3
"""Freeze and SHA-256 verify all Step C inputs from PMEM2/PMEM3/var-tmp onto NVMe3.

After this completes, Step C reads EXCLUSIVELY from /mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs
and has ZERO dependency on /mnt/pmem0..3.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

STEADY_ROOT = Path("/mnt/pmem2/wz-pq-ssd-update-steady-20261201")
STEADY_RAM = STEADY_ROOT / "ram-archive-20261201"
PMEM3 = Path("/mnt/pmem3/wz-pq-ssd-update-20261127")
R5 = PMEM3 / "measurements/pq-update-round5-20261129"
R2 = PMEM3 / "measurements/laion2m-paper-20261130-r2"
R11 = PMEM3 / "measurements/delete-pq-round11-20261130"
VAR_GT = Path("/var/tmp/wz-hvs-concurrent-query-20261201/laion2m-gt")

DST_ROOT = Path("/mnt/nvme3/wz/mixed-workload-20261201/frozen-inputs")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def copy_and_verify(src: Path, dst: Path, manifest: dict):
    real_src = src.resolve()
    if not real_src.is_file():
        raise RuntimeError(f"missing source file: {src} (resolved: {real_src})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(real_src)
    # Copy dereferenced bytes (overwrite if size/hash differs).
    if dst.is_file() and not dst.is_symlink():
        if sha256_file(dst) == src_sha:
            rel = str(dst.relative_to(DST_ROOT))
            manifest[rel] = {"sha256": src_sha, "bytes": dst.stat().st_size, "source": str(real_src)}
            print(f"  [CACHED OK] {rel} ({dst.stat().st_size / (1<<20):.1f} MiB)", flush=True)
            return
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(str(real_src), str(tmp))
    os.replace(str(tmp), str(dst))
    dst_sha = sha256_file(dst)
    if dst_sha != src_sha:
        raise RuntimeError(f"SHA-256 mismatch after copy: {src} -> {dst}")
    rel = str(dst.relative_to(DST_ROOT))
    manifest[rel] = {"sha256": dst_sha, "bytes": dst.stat().st_size, "source": str(real_src)}
    print(f"  [VERIFIED] {rel} ({dst.stat().st_size / (1<<20):.1f} MiB, sha256={dst_sha[:12]})", flush=True)


def main():
    t0 = time.monotonic()
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}

    print("1/6 Freezing 2M initial graph (dereferenced from steady-quality initial/)...", flush=True)
    for name in (
        "graph.pages", "index.meta", "coordinates.pages", "pq.pages",
        "positions.u32", "centers.bin", "center.sum",
        "emb_pq_pivots.bin", "loc_pq_pivots.bin",
    ):
        copy_and_verify(STEADY_RAM / "initial" / name, DST_ROOT / "initial" / name, manifest)

    print("2/6 Freezing 1M insert-initial graph for 3a r2 insert baseline...", flush=True)
    copy_and_verify(PMEM3 / "insert-initial/off/graph.pages", DST_ROOT / "insert-1m-initial/graph.pages", manifest)
    copy_and_verify(PMEM3 / "insert-initial/off/index.meta", DST_ROOT / "insert-1m-initial/index.meta", manifest)
    copy_and_verify(R5 / "insert-dense/pq.pages", DST_ROOT / "insert-1m-initial/pq.pages", manifest)
    copy_and_verify(R5 / "insert-dense/positions.u32", DST_ROOT / "insert-1m-initial/positions.u32", manifest)
    copy_and_verify(PMEM3 / "insert-centers.bin", DST_ROOT / "insert-1m-initial/centers.bin", manifest)
    copy_and_verify(R5 / "seed-insert.sum", DST_ROOT / "insert-1m-initial/center.sum", manifest)
    # Hardlink shared read-only coordinates.pages and pivots inside NVMe3 (zero extra disk space!).
    for shared_name in ("coordinates.pages", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
        link_dst = DST_ROOT / "insert-1m-initial" / shared_name
        link_src = DST_ROOT / "initial" / shared_name
        if link_dst.exists() or link_dst.is_symlink():
            link_dst.unlink()
        os.link(str(link_src), str(link_dst))
        rel = str(link_dst.relative_to(DST_ROOT))
        manifest[rel] = dict(manifest[f"initial/{shared_name}"], hardlink_of=f"initial/{shared_name}")

    print("3/6 Freezing 10-round mixed workload trace + report cohort...", flush=True)
    copy_and_verify(STEADY_ROOT / "trajectory.json", DST_ROOT / "trace-10r/trajectory.json", manifest)
    copy_and_verify(STEADY_ROOT / "input-identity.json", DST_ROOT / "trace-10r/input-identity.json", manifest)
    for r in range(1, 11):
        copy_and_verify(STEADY_RAM / f"x-{r:02d}.bin", DST_ROOT / f"trace-10r/x-{r:02d}.bin", manifest)
        copy_and_verify(STEADY_RAM / f"y-{r:02d}.bin", DST_ROOT / f"trace-10r/y-{r:02d}.bin", manifest)
        copy_and_verify(STEADY_RAM / f"delete-{r:02d}.bin", DST_ROOT / f"trace-10r/delete-{r:02d}.bin", manifest)
    for name in ("x.bin", "y.bin"):
        copy_and_verify(STEADY_RAM / "report-cohort" / name, DST_ROOT / "report-cohort" / name, manifest)

    print("4/6 Freezing 3a r2/r11 exact prefix trace + GT + reference result JSONs...", flush=True)
    for name in (
        "delete-01-0.bin", "delete-02-0.bin",
        "insert-01-0.bin", "insert-01-1.bin",
        "insert-02-0.bin", "insert-02-1.bin",
    ):
        copy_and_verify(R5 / name, DST_ROOT / "trace-3a" / name, manifest)
    for sub in ("delete-000000", "delete-020000", "delete-040000",
                "insert-000000", "insert-020000", "insert-040000"):
        for p in sorted((PMEM3 / "ground-truth" / sub).glob("*.bin")):
            copy_and_verify(p, DST_ROOT / "gt-3a" / sub / p.name, manifest)
    for src, rel_dst in (
        (R2 / "G1-delete-results.json", "ref-baselines/r2-G1-delete-results.json"),
        (R2 / "G1-insert-results.json", "ref-baselines/r2-G1-insert-results.json"),
        (R2 / "G3-insert-results.json", "ref-baselines/r2-G3-insert-results.json"),
        (R11 / "G3-final-delete-results.json", "ref-baselines/r11-G3-final-delete-results.json"),
        (R11 / "G3-lite-delete-results.json", "ref-baselines/r11-G3-lite-delete-results.json"),
    ):
        copy_and_verify(src, DST_ROOT / rel_dst, manifest)

    print("5/6 Copying 41x5 mixed GT snapshots + 2M tune-l summary to NVMe3...", flush=True)
    for p in sorted(VAR_GT.glob("gt/cp-*/*.bin")):
        copy_and_verify(p, DST_ROOT / "gt-mixed" / p.relative_to(VAR_GT), manifest)
    copy_and_verify(VAR_GT / "mixed-gt-identity.json", DST_ROOT / "gt-mixed/mixed-gt-identity.json", manifest)
    for p in sorted((VAR_GT / "tune-l-2m").glob("*")):
        if p.is_file():
            copy_and_verify(p, DST_ROOT / "gt-mixed/tune-l-2m" / p.name, manifest)

    print("6/6 Writing manifest.sha256.json...", flush=True)
    total_bytes = sum(v["bytes"] for v in manifest.values() if "hardlink_of" not in v)
    out_manifest = {
        "created_at_epoch": time.time(),
        "file_count": len(manifest),
        "unique_bytes": total_bytes,
        "unique_gib": round(total_bytes / (1 << 30), 3),
        "files": manifest,
    }
    (DST_ROOT / "manifest.sha256.json").write_text(json.dumps(out_manifest, indent=2) + "\n")
    print(f"[PASS] Froze & SHA-256 verified {len(manifest)} files ({total_bytes / (1<<30):.2f} GiB unique) "
          f"into {DST_ROOT} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
