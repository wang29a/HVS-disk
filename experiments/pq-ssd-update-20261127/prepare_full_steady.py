"""Freeze the full Laion replacement trace and exact checkpoint ground truth."""

import argparse
import json
from collections import deque
from pathlib import Path
import shutil

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_smoke import write

BASE = 10_142_155
UNIVERSE = 10_642_155
BATCH = 100_000
ROUNDS = 50
DELETION_SEED = 20261202
WEIGH_ALL = {0, 25, ROUNDS}
FROZEN = Path("/mnt/pmem2/wz-laion-full-20261119")
CAMPAIGN = Path("/mnt/pmem2/wz-pq-update-laion-full-20261201")


def load(path):
    return json.loads(path.read_text())


def verify(path, expected):
    resolved = path.resolve(strict=True)
    if Path("/mnt/nvme3") in resolved.parents or digest(resolved) != expected:
        raise RuntimeError("invalid frozen input: " + str(path))
    return resolved


def save_ids(path, ids):
    write_matrix(path, np.asarray(ids, dtype="<u4").reshape(-1, 1))


def freeze_trace(root, base, universe, batch, rounds):
    if (universe - base) % batch or not (0 < batch <= universe - base and base > batch):
        raise ValueError("invalid FIFO trajectory dimensions")
    capacity = base + batch * rounds
    source = np.empty(capacity, dtype="<u4")
    source[:universe] = np.arange(universe, dtype="<u4")
    death = np.full(capacity, rounds + 1, dtype="<u2")
    live = np.arange(base, dtype="<u4")
    fifo = deque()
    rng = np.random.RandomState(DELETION_SEED)
    checkpoints = {0: live}
    for step in range(1, rounds + 1):
        low = base + (step - 1) * batch
        high = low + batch
        if low >= universe:
            if len(fifo) != universe - base:
                raise RuntimeError("unexpected FIFO length")
            source[low:high] = np.fromiter((fifo.popleft() for _ in range(batch)), "<u4", batch)
        live = np.concatenate((live, np.arange(low, high, dtype="<u4")))
        indices = rng.choice(len(live), batch, replace=False)
        victims = live[indices]
        fifo.extend(source[victims].tolist())
        death[victims] = step
        take = np.ones(len(live), dtype=bool)
        take[indices] = False
        live = live[take]
        save_ids(root / ("delete-%02d.bin" % step), victims)
        if step % 5 == 0 or step == rounds:
            occupied = np.bincount(source[live], minlength=universe)
            if occupied.max() != 1 or len(live) != base:
                raise RuntimeError("live tags are not unique by original vector row")
            checkpoints[step] = live
    save_ids(root / "tag-to-ln-row.bin", source)
    write_matrix(root / "death-round.bin", death.reshape(-1, 1))
    save_ids(root / "final-live-tags.bin", live)
    initial_live = int(np.count_nonzero(live < base))
    absent = base - int(np.count_nonzero(source[live] < base))
    write(root, "trajectory", dict(initial=base, universe=universe, capacity=capacity, batch=batch, rounds=rounds,
          deletion_seed=DELETION_SEED, rng="numpy RandomState MT19937, draws preserve order",
          recycling="FIFO by deletion round then draw order, originals consumed after unique tail",
          initial_points_still_live=initial_live, initial_source_rows_absent=absent,
          initial_source_rows_recycled_live=base-absent-initial_live, recycled_insertions=capacity-universe,
          sha256={p.name: digest(p) for p in sorted(root.glob("*.bin"))}))
    return source, checkpoints


def stage(root, source, coords):
    initial = root / "initial"
    initial.mkdir()
    campaign = CAMPAIGN / "inputs/initial"
    identity = load(campaign / "identity.json")
    if identity["n"] != BASE or identity["connectivity"]["dims"] != [512, 512]:
        raise RuntimeError("unexpected initial graph identity")
    for name, sha in identity["hashes"].items():
        archived = verify(campaign / name, sha)
        if name != "pack.log":
            (initial / name).symlink_to(archived)
    # The initial frontier is odd. Pad the final half-page so the first
    # recycled or fresh allocation encounters the same frontier as the SSD run.
    with (initial / "coordinates.pages").open("xb") as stream:
        for start in range(0, BASE, 16384):
            coords[start:min(start + 16384, BASE)].tofile(stream)
        if BASE % 2:
            stream.write(bytes(4096))
    for step in range(1, ROUNDS + 1):
        tags = source[BASE + (step-1)*BATCH:BASE + step*BATCH]
        for axis, rows in (("x", slice(0, 512)), ("y", slice(512, 1024))):
            write_matrix(root / ("%s-%02d.bin" % (axis, step)), coords[tags, rows])


def exact_top10(values, tags):
    cutoff = np.partition(values, 9)[9]
    keep = np.flatnonzero(values <= cutoff)
    best = np.lexsort((tags[keep], values[keep]))[:10]
    return tags[keep[best]]


def snapshot_top10(score, pool, tag_by_row, live, ln_rows, missing):
    tags = tag_by_row[pool]
    keep = tags != missing
    if np.count_nonzero(keep) >= 10:
        return exact_top10(score[pool[keep]], tags[keep])
    return exact_top10(score[ln_rows], live)


def exact_truth(root, shared, canonical, source, checkpoints):
    identity = load(shared / "identity.json")["files_sha256"]
    qroot = root / "queries"
    qroot.mkdir(exist_ok=True)
    for step in checkpoints:
        dst = qroot / ("q-%02d" % step)
        dst.mkdir(exist_ok=True)
        for axis, space in (("x", "img"), ("y", "text")):
            filename = "query_%s_emb.fvecs" % space
            origin = verify(shared / filename, identity[filename])
            link = dst / (axis + ".bin")
            if link.is_symlink():
                if link.resolve(strict=True) != origin:
                    raise RuntimeError("frozen queries changed")
            else:
                link.symlink_to(origin)
    for a in ALPHAS:
        name = "gt-{}-{}.bin".format(BASE, a)
        shutil.copyfile(verify(shared / name, identity[name]), qroot / "q-00" / ("gt-%s.bin" % a))
    qx, qy = (matrix(qroot / "q-00" / (axis + ".bin"), "<f4").astype("f8") for axis in ("x", "y"))
    if qx.shape != (500, 512) or qy.shape != qx.shape:
        raise RuntimeError("unexpected report cohort")
    x = np.ascontiguousarray(canonical[:, :512], dtype="f8")
    y = np.ascontiguousarray(canonical[:, 512:], dtype="f8")
    nx, ny = (np.einsum("ij,ij->i", v, v) for v in (x, y))
    # Remove round zero from the new output schedule but verify the canonical
    # computation against its archived oracle during the same exhaustive scan.
    scheduled = {}
    oracle = {}
    missing = np.iinfo(np.uint32).max
    for step, live in checkpoints.items():
        ln_rows = source[live]
        tag_by_row = np.full(len(canonical), missing, dtype="<u4")
        tag_by_row[ln_rows] = live
        for a in ALPHAS if step in WEIGH_ALL else (0.5,):
            target = qroot / ("q-%02d" % step) / ("gt-%s.bin" % a)
            if step == 0:
                oracle[a] = np.asarray(matrix(target, "<u4"))
                result = np.empty_like(oracle[a])
            else:
                result = np.empty((len(qx), 10), "<u4")
            scheduled.setdefault(a, []).append((step, result, target, live, ln_rows, tag_by_row))

    def distances(queries, points, norms):
        dist = queries @ points.T
        dist *= 2
        np.subtract(np.einsum("ij,ij->i", queries, queries)[:, None] + norms, dist, out=dist)
        for i, values in enumerate(dist):
            near = np.flatnonzero(values < 1e-8)
            delta = points[near] - queries[i]
            values[near] = np.einsum("ij,ij->i", delta, delta)
        return np.sqrt(dist, out=dist)

    for start in range(0, len(qx), 8):
        dx = distances(qx[start:start+8], x, nx)
        dy = distances(qy[start:start+8], y, ny)
        for a, targets in scheduled.items():
            alpha = float(np.float32(a))
            blend = alpha * dx + (1-alpha) * dy
            for j, score in enumerate(blend):
                cutoff = np.partition(score, 127)[127]
                # Keep all ties at the pool boundary. Once ten rows in this
                # pool are live, no unscanned row can beat its tenth result.
                pool = np.flatnonzero(score <= cutoff)
                for _, result, _, live, ln_rows, tag_by_row in targets:
                    result[start + j] = snapshot_top10(score, pool, tag_by_row, live, ln_rows, missing)
        if start % 32 == 0 or start + 8 >= len(qx):
            write(root, "truth-progress", dict(queries=min(start+8, len(qx)), total=len(qx)))
    for a, targets in scheduled.items():
        for step, result, target, live, _, _ in targets:
            if step == 0:
                if not np.array_equal(result, oracle[a]):
                    mismatch = int(np.any(result != oracle[a], axis=1).sum())
                    raise RuntimeError("round-zero archived truth differs at alpha {} on {} queries".format(a, mismatch))
            else:
                pos = np.searchsorted(live, result)
                if pos.max() >= len(live) or not np.array_equal(live[pos], result):
                    raise RuntimeError("ground truth contains an inactive tag")
                write_matrix(target, result)


def prepare(root, resume_truth=False):
    shared = FROZEN / "shared"
    coordinate_sha = load(shared / "coordinate-identity.json")["coordinates_sha256"]
    if resume_truth:
        trace = load(root / "trajectory.json")
        coord_path = verify(shared / "xy.pages", coordinate_sha)
        for name, expected in trace["sha256"].items():
            verify(root / name, expected)
        source = matrix(root / "tag-to-ln-row.bin", "<u4").ravel()
        death = matrix(root / "death-round.bin", "<u2").ravel()
        checkpoints = {s: np.flatnonzero(death[:BASE+s*BATCH] > s).astype("<u4") for s in range(0, ROUNDS+1, 5)}
    else:
        root.mkdir()
        write(root, "status", dict(state="FREEZING_TRAJECTORY"))
        source, checkpoints = freeze_trace(root, BASE, UNIVERSE, BATCH, ROUNDS)
        write(root, "status", dict(state="VERIFYING_AND_STAGING_INPUTS"))
        coord_path = verify(shared / "xy.pages", coordinate_sha)
        coords = np.memmap(coord_path, mode="r", dtype="<f4", shape=(UNIVERSE, 1024))
        stage(root, source, coords)
    coords = np.memmap(coord_path, mode="r", dtype="<f4", shape=(UNIVERSE, 1024))
    write(root, "status", dict(state="EXACT_TRUTH"))
    exact_truth(root, shared, coords, source, checkpoints)
    proof = {str(p.relative_to(root)): digest(p) for p in sorted(root.glob("queries/*/*.bin"))}
    proof.update({p.name: digest(p) for p in sorted(root.glob("[xy]-*.bin"))})
    write(root, "input-identity", dict(truth_and_inserts=proof, canonical_coordinates=coordinate_sha,
          initial_coordinates=digest(root / "initial/coordinates.pages"),
          initial_graph=load(CAMPAIGN / "inputs/initial/identity.json")["hashes"]["graph.pages"]))
    write(root, "status", dict(state="INPUTS_READY"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume-truth", action="store_true")
    args = parser.parse_args()
    try:
        prepare(args.root, args.resume_truth)
    except Exception as error:
        if args.root.is_dir():
            write(args.root, "status", dict(state="STOPPED_INPUTS", error=str(error)))
        raise
