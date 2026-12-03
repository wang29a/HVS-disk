#!/usr/bin/env python3
"""Prepare 0.5% GT snapshots for:
  1) 10K mixed-workload smoke test (2 rounds x 200 insert + 200 delete, 9 checkpoints)
  2) 2M Laion formal mixed-workload (10 rounds x 20,000 insert + 20,000 delete, 41 checkpoints)

Read-only from PMEM2/PMEM3/PMEM0; writes ONLY to the specified --out directory on /var/tmp (NVMe0).
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np

ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
ALPHA_NAMES = ("0.1", "0.3", "0.5", "0.7", "0.9")

STEADY_ROOT = Path("/mnt/pmem2/wz-pq-ssd-update-steady-20261201")
STEADY_RAM = STEADY_ROOT / "ram-archive-20261201"
PMEM3_ARCHIVE = Path("/mnt/pmem3/wz-pq-ssd-update-20261127")
SMALL_FIXTURE = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/small")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_matrix(path: Path, dtype):
    with path.open("rb") as f:
        header = f.read(8)
        n, d = struct.unpack("<II", header)
        arr = np.fromfile(f, dtype=dtype)
    if arr.size != n * d:
        raise RuntimeError(f"matrix size mismatch for {path}: expected {n}x{d}, got {arr.size}")
    return arr.reshape((n, d))


def write_matrix(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n, d = arr.shape
    with path.open("wb") as f:
        f.write(struct.pack("<II", n, d))
        arr.tofile(f)


def compute_gt_snapshots(out_gt_dir: Path, qx: np.ndarray, qy: np.ndarray,
                         all_x: np.ndarray, all_y: np.ndarray, live_masks):
    """Compute exact 5-alpha top-10 tag GT for every checkpoint mask in `live_masks`.

    For each (query, alpha) pair, we extract all points within the K_cand-th smallest
    distance (including any ties at the boundary) and sort them once by (dist, tag).
    For every checkpoint where at least 10 candidates are live, the first 10 live
    candidates are provably identical to an exact full-array sort; otherwise we fall
    back to an exact full-array partition over that checkpoint's live set.
    """
    t0 = time.monotonic()
    n_q = qx.shape[0]
    n_pts = all_x.shape[0]
    k_cand = min(512, n_pts)
    print(f"Computing exact GT: {n_q} queries x {n_pts} vectors x {len(live_masks)} checkpoints x 5 alphas...",
          flush=True)

    # Precompute squared norms in float64 (matching prepare_steady_quality.py).
    qx64 = qx.astype(np.float64, copy=False)
    qy64 = qy.astype(np.float64, copy=False)
    x64 = all_x.astype(np.float64, copy=True)
    y64 = all_y.astype(np.float64, copy=True)
    nx = np.einsum("ij,ij->i", x64, x64)
    ny = np.einsum("ij,ij->i", y64, y64)
    qnx = np.einsum("ij,ij->i", qx64, qx64)
    qny = np.einsum("ij,ij->i", qy64, qy64)

    # Allocate output arrays in RAM (41 * 5 * 500 * 10 * 4B = ~4.1 MB).
    outputs = [
        [np.empty((n_q, 10), dtype="<u4") for _ in range(5)]
        for _ in range(len(live_masks))
    ]
    fallbacks = 0

    # Process queries in blocks of 16 to keep working set compact and BLAS efficient.
    block = 16
    for start in range(0, n_q, block):
        end = min(n_q, start + block)
        dx = qnx[start:end, None] + nx[None, :] - 2.0 * (qx64[start:end] @ x64.T)
        np.maximum(dx, 0.0, out=dx)
        np.sqrt(dx, out=dx)

        dy = qny[start:end, None] + ny[None, :] - 2.0 * (qy64[start:end] @ y64.T)
        np.maximum(dy, 0.0, out=dy)
        np.sqrt(dy, out=dy)

        for ai, alpha in enumerate(ALPHAS):
            scores = alpha * dx + (1.0 - alpha) * dy
            for j in range(end - start):
                s = scores[j]
                thresh = np.partition(s, k_cand - 1)[k_cand - 1]
                cand = np.flatnonzero(s <= thresh)
                order = np.lexsort((cand, s[cand]))
                cand_sorted = cand[order]
                for cp_idx, mask in enumerate(live_masks):
                    live_cand = cand_sorted[mask[cand_sorted]]
                    if live_cand.size >= 10:
                        outputs[cp_idx][ai][start + j] = live_cand[:10].astype("<u4")
                    else:
                        fallbacks += 1
                        live = np.flatnonzero(mask)
                        d = s[live]
                        boundary = np.partition(d, 9)[9]
                        eligible = np.flatnonzero(d <= boundary)
                        selected = eligible[np.lexsort((live[eligible], d[eligible]))[:10]]
                        outputs[cp_idx][ai][start + j] = live[selected].astype("<u4")

        if end % 80 == 0 or end == n_q:
            print(f"  GT progress: {end}/{n_q} queries ({time.monotonic() - t0:.1f}s, fallbacks={fallbacks})",
                  flush=True)

    for cp_idx in range(len(live_masks)):
        cp_dir = out_gt_dir / f"cp-{cp_idx:02d}"
        cp_dir.mkdir(parents=True, exist_ok=True)
        for ai, aname in enumerate(ALPHA_NAMES):
            write_matrix(cp_dir / f"gt-{aname}.bin", outputs[cp_idx][ai])

    print(f"GT snapshots written to {out_gt_dir} in {time.monotonic() - t0:.1f}s (fallbacks={fallbacks})",
          flush=True)
    return outputs


def prepare_10k_smoke(out_root: Path):
    """Build 2-round (200 insert + 200 delete per round) 10K smoke trace + 9 exact 0.5% GT snapshots."""
    out_root.mkdir(parents=True, exist_ok=True)
    trace_dir = out_root / "trace"
    gt_dir = out_root / "gt"
    trace_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    init_x = read_matrix(SMALL_FIXTURE / "initial-x.bin", "<f4")
    init_y = read_matrix(SMALL_FIXTURE / "initial-y.bin", "<f4")
    ins_x = read_matrix(SMALL_FIXTURE / "insert-x.bin", "<f4")
    ins_y = read_matrix(SMALL_FIXTURE / "insert-y.bin", "<f4")
    qx = read_matrix(SMALL_FIXTURE / "report/x.bin", "<f4")[:100]
    qy = read_matrix(SMALL_FIXTURE / "report/y.bin", "<f4")[:100]

    q_dir = out_root / "queries"
    q_dir.mkdir(parents=True, exist_ok=True)
    write_matrix(q_dir / "x.bin", qx)
    write_matrix(q_dir / "y.bin", qy)

    base = init_x.shape[0]  # 5000
    rounds = 2
    batch = 200
    half = batch // 2
    all_x = np.concatenate((init_x, ins_x[:rounds * batch]), axis=0)
    all_y = np.concatenate((init_y, ins_y[:rounds * batch]), axis=0)

    rng = np.random.RandomState(20261201)
    total_pts = base + rounds * batch
    live_mask = np.zeros(total_pts, dtype=bool)
    live_mask[:base] = True
    live_masks = [live_mask.copy()]  # cp-00

    for r in range(1, rounds + 1):
        lo = base + (r - 1) * batch
        write_matrix(trace_dir / f"x-{r:02d}.bin", ins_x[(r - 1) * batch:r * batch])
        write_matrix(trace_dir / f"y-{r:02d}.bin", ins_y[(r - 1) * batch:r * batch])

        # Half insert
        live_mask[lo:lo + half] = True
        live_masks.append(live_mask.copy())
        # Full insert
        live_mask[lo + half:lo + batch] = True
        live_masks.append(live_mask.copy())

        # Choose 200 distinct live tags to delete in round r (preserving draw order).
        live_ids = np.flatnonzero(live_mask).astype("<u4")
        victims_idx = rng.choice(len(live_ids), size=batch, replace=False)
        removed = live_ids[victims_idx].astype("<u4")
        write_matrix(trace_dir / f"delete-{r:02d}.bin", removed)

        # Half delete (first `half` erased)
        live_mask[removed[:half]] = False
        live_masks.append(live_mask.copy())

        # Full delete
        live_mask[removed[half:]] = False
        live_masks.append(live_mask.copy())

    compute_gt_snapshots(gt_dir, qx, qy, all_x, all_y, live_masks)
    print(f"10K smoke inputs ready in {out_root} ({len(live_masks)} checkpoints)", flush=True)


def prepare_2m_gt(out_root: Path):
    """Verify frozen 2M steady-quality first-10-round inputs and compute 41 exact 0.5% GT snapshots."""
    out_root.mkdir(parents=True, exist_ok=True)
    gt_dir = out_root / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    traj = json.loads((STEADY_ROOT / "trajectory.json").read_text())
    identity = json.loads((STEADY_ROOT / "input-identity.json").read_text())
    base = int(traj["initial"])
    batch = int(traj["batch"])
    rounds = 10
    half = batch // 2
    if base != 2_000_000 or batch != 20_000:
        raise RuntimeError(f"unexpected steady trajectory base={base} batch={batch}")

    # Verify frozen first 10 rounds of inserts and deletes against trajectory/input-identity SHA-256.
    print("Verifying SHA-256 of frozen 10-round insert/delete files from steady-quality archive...", flush=True)
    deletes = []
    for r in range(1, rounds + 1):
        dname = f"delete-{r:02d}.bin"
        dpath = STEADY_RAM / dname
        if sha256_file(dpath) != traj["sha256"][dname]:
            raise RuntimeError(f"SHA-256 mismatch for {dpath}")
        deletes.append(read_matrix(dpath, "<u4").ravel())
        for axis in ("x", "y"):
            vname = f"{axis}-{r:02d}.bin"
            vpath = STEADY_RAM / vname
            if sha256_file(vpath) != identity["truth_and_inserts"][vname]:
                raise RuntimeError(f"SHA-256 mismatch for {vpath}")

    # Read first 2,200,000 vectors directly from frozen steady-quality memmap files.
    total_pts = base + rounds * batch
    all_x = np.memmap(STEADY_RAM / "x.u32float", mode="r", dtype="<f4", shape=(base + 50 * batch, 512))[:total_pts]
    all_y = np.memmap(STEADY_RAM / "y.u32float", mode="r", dtype="<f4", shape=(base + 50 * batch, 512))[:total_pts]

    # Spot-check that round 1 and round 10 insert binaries match x.u32float / y.u32float identically.
    for r in (1, 10):
        lo = base + (r - 1) * batch
        rx = read_matrix(STEADY_RAM / f"x-{r:02d}.bin", "<f4")
        ry = read_matrix(STEADY_RAM / f"y-{r:02d}.bin", "<f4")
        if not np.array_equal(all_x[lo:lo + batch], rx) or not np.array_equal(all_y[lo:lo + batch], ry):
            raise RuntimeError(f"x/y-{r:02d}.bin disagrees with memmap vectors")

    report_dir = STEADY_RAM / "report-cohort"
    qx = read_matrix(report_dir / "x.bin", "<f4")
    qy = read_matrix(report_dir / "y.bin", "<f4")

    # Build exact live tag masks for all 41 checkpoints (0 + 4 per round).
    live_mask = np.zeros(total_pts, dtype=bool)
    live_mask[:base] = True
    live_masks = [live_mask.copy()]  # cp-00

    for r in range(1, rounds + 1):
        lo = base + (r - 1) * batch
        # Half insert: cp 4*(r-1) + 1
        live_mask[lo:lo + half] = True
        live_masks.append(live_mask.copy())
        # Full insert: cp 4*(r-1) + 2
        live_mask[lo + half:lo + batch] = True
        live_masks.append(live_mask.copy())
        # Half delete: cp 4*(r-1) + 3
        rem = deletes[r - 1]
        if not np.all(live_mask[rem]):
            raise RuntimeError(f"round {r} delete contains non-live tag")
        live_mask[rem[:half]] = False
        live_masks.append(live_mask.copy())
        # Full delete: cp 4*(r-1) + 4
        live_mask[rem[half:]] = False
        live_masks.append(live_mask.copy())

    outputs = compute_gt_snapshots(gt_dir, qx, qy, all_x, all_y, live_masks)

    # Cross-check against existing frozen steady-quality GT at round 0 (all 5 alphas), round 5 & round 10 (alpha 0.5).
    for ai, aname in enumerate(ALPHA_NAMES):
        frozen0 = read_matrix(STEADY_RAM / f"queries/q-00/gt-{aname}.bin", "<u4")
        if not np.array_equal(outputs[0][ai], frozen0):
            raise RuntimeError(f"cp-00 GT disagrees with frozen q-00 for alpha={aname}")
    for r, cp_idx in ((5, 20), (10, 40)):
        frozen_r = read_matrix(STEADY_RAM / f"queries/q-{r:02d}/gt-0.5.bin", "<u4")
        if not np.array_equal(outputs[cp_idx][2], frozen_r):
            raise RuntimeError(f"cp-{cp_idx:02d} GT disagrees with frozen q-{r:02d} for alpha=0.5")
    print("[PASS] Cross-check against frozen q-00 (5 alphas), q-05 (alpha=0.5), q-10 (alpha=0.5) EXACT MATCH!",
          flush=True)

    manifest = {
        "source_steady_root": str(STEADY_ROOT),
        "base_points": base,
        "batch_size": batch,
        "rounds": rounds,
        "checkpoints": len(live_masks),
        "report_queries": int(qx.shape[0]),
        "cross_checked": ["q-00 (all 5 alphas)", "q-05 (alpha=0.5)", "q-10 (alpha=0.5)"],
        "gt_sha256": {
            str(p.relative_to(gt_dir)): sha256_file(p)
            for p in sorted(gt_dir.glob("cp-*/*.bin"))
        },
    }
    (out_root / "mixed-gt-identity.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"2M 0.5% GT manifest written to {out_root / 'mixed-gt-identity.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["smoke10k", "laion2m"])
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    if args.target == "smoke10k":
        prepare_10k_smoke(args.out_dir)
    else:
        prepare_2m_gt(args.out_dir)


if __name__ == "__main__":
    main()
