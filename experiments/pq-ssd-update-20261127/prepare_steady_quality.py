"""Freeze the 50-round replacement trace and exact checkpoint truth in tmpfs."""

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_smoke import write

BASE = 2_000_000
UNIVERSE = 10_642_155
ROUNDS = 50
BATCH = 20_000
SOURCE_SEED = 20261201
DELETE_SEED = 20261202
SOURCE_ROOT = Path("/mnt/nvme2/wz/disk/dataset/Laion")
SOURCE_IDS = Path("/mnt/nvme2/wz/hvs-u-shape-20261113/subset-2m/source_ids.bin")
ARCHIVE = Path("/mnt/pmem3/wz-pq-ssd-update-20261127")


def freeze_trace(root, n, batch, rounds, source_ids, universe):
    pool = np.setdiff1d(np.arange(universe, dtype="<u4"), source_ids)
    new = np.random.RandomState(SOURCE_SEED).choice(pool, size=batch * rounds, replace=False)
    source_ids = np.concatenate((source_ids, new)).astype("<u4", copy=False)
    write_matrix(root / "tag-to-ln-row.bin", source_ids.reshape(-1, 1))
    death = np.full(len(source_ids), rounds + 1, dtype="<u2")
    live = np.arange(n, dtype="<u4")
    rng = np.random.RandomState(DELETE_SEED)
    for step in range(1, rounds + 1):
        lo = n + (step - 1) * batch
        live = np.concatenate((live, np.arange(lo, lo + batch, dtype="<u4")))
        mask = np.ones(len(live), dtype=bool)
        victims = rng.choice(len(live), batch, replace=False)
        mask[victims] = False
        removed = live[victims]
        death[removed] = step
        write_matrix(root / ("delete-%02d.bin" % step), removed.reshape(-1, 1))
        live = live[mask]
    write_matrix(root / "death-round.bin", death.reshape(-1, 1))
    write_matrix(root / "final-live-tags.bin", live.reshape(-1, 1))
    write(root, "trajectory", dict(initial=n, batch=batch, rounds=rounds,
          source_seed=SOURCE_SEED, deletion_seed=DELETE_SEED, rng="numpy RandomState MT19937",
          initial_points_still_live=int(np.sum(live < n)),
          newly_inserted_deleted=int(np.sum((death[n:] <= rounds))),
          sha256={p.name: digest(p) for p in sorted(root.glob("*.bin"))}))
    return source_ids, death, live


def freeze_vectors(root, source_ids, n, batch, rounds, shared):
    vectors = []
    for i, (axis, space) in enumerate(zip(("x", "y"), ("img", "text"))):
        source = matrix(SOURCE_ROOT / ("base_%s_emb.fvecs" % space), "<f4")
        if source.shape != (UNIVERSE, 512):
            raise RuntimeError("unexpected full LN input shape")
        dst = root / ("%s.u32float" % axis)
        coords = np.memmap(dst, mode="w+", dtype="<f4", shape=(len(source_ids), 512))
        # Fetch full inputs in source-row order, then scatter into stable tag order.
        perm = np.argsort(source_ids)
        for begin in range(0, len(source_ids), 16384):
            ids = perm[begin:begin+16384]
            coords[ids] = source[source_ids[ids]]
        coords.flush()
        if shared is not None:
            for begin in range(0, n, 16384):
                stop = begin + 16384
                if not np.array_equal(coords[begin:min(stop,n)],
                                      shared[begin:min(stop,n), i*512:(i+1)*512]):
                    raise RuntimeError("LN rows disagree with the initial 2M coordinates")
        for step in range(1, rounds + 1):
            lo = n + (step - 1) * batch
            write_matrix(root / ("%s-%02d.bin" % (axis, step)), coords[lo:lo+batch])
        vectors.append(coords)
    return vectors


def exact_truth(root, src_query, vectors, death, n, batch, rounds):
    schedule = {}
    for step in sorted(set(range(0, rounds+1, 5)) | {rounds}):
        weights = ALPHAS if step in {0, 25, rounds} else (0.5,)
        path = root / ("q-%02d" % step)
        path.mkdir()
        for axis in ("x", "y"):
            os.link(str(src_query / (axis + ".bin")), str(path / (axis + ".bin")))
        limit = n + step * batch
        live = np.flatnonzero(death[:limit] > step)
        for alpha in weights:
            schedule.setdefault(alpha, []).append((path, live))
    qx, qy = (matrix(src_query / (axis + ".bin"), "<f4").astype("f8") for axis in ("x", "y"))
    for alpha, cells in schedule.items():
        for path, _ in cells:
            write_matrix(path / ("gt-%s.bin" % alpha), np.empty((len(qx), 10), dtype="<u4"))
    x, y = (np.array(v, dtype="f8", order="C") for v in vectors)
    nx, ny = (np.einsum("ij,ij->i", a, a) for a in (x, y))

    def distance(a, b, norms):
        squares = np.einsum("ij,ij->i", a, a)[:, None] + norms - 2 * (a @ b.T)
        return np.sqrt(np.maximum(squares, 0., out=squares), out=squares)

    for start in range(0, len(qx), 8):
        dx = distance(qx[start:start+8], x, nx)
        dy = distance(qy[start:start+8], y, ny)
        for alpha, cells in schedule.items():
            scores = alpha*dx + (1-alpha)*dy
            for path, live in cells:
                output = np.memmap(path / ("gt-%s.bin" % alpha), mode="r+", offset=8,
                                   dtype="<u4", shape=(len(qx), 10))
                for j, score in enumerate(scores):
                    d = score[live]
                    boundary = np.partition(d, 9)[9]
                    eligible = np.flatnonzero(d <= boundary)
                    selected = eligible[np.lexsort((live[eligible], d[eligible]))[:10]]
                    output[start+j] = live[selected]
        if start % 40 == 0:
            print("exact GT queries", min(start+8, len(qx)), "/", len(qx), flush=True)


def run(root, status):
    identity = json.loads((ARCHIVE / "identity.json").read_text())
    if digest(SOURCE_IDS) != identity["source"]["identity"]["source_ids_sha256"]:
        raise RuntimeError("initial graph source ID hash mismatch")
    base_ids = matrix(SOURCE_IDS, "<u4").ravel()
    if len(base_ids) != BASE or len(np.unique(base_ids)) != BASE or max(base_ids) >= UNIVERSE:
        raise RuntimeError("invalid initial Laion source ID map")
    root.mkdir(exist_ok=False)
    write(status, "status", dict(state="FREEZING_TRAJECTORY"))
    source_ids, death, live = freeze_trace(root, BASE, BATCH, ROUNDS, base_ids, UNIVERSE)
    shutil.copyfile(root / "trajectory.json", status / "trajectory.json")
    shared = np.memmap(ARCHIVE / "shared/xy.pages", mode="r", dtype="<f4", shape=(BASE, 1024))
    write(status, "status", dict(state="STAGING_DRAM_INPUTS"))
    vectors = freeze_vectors(root, source_ids, BASE, BATCH, ROUNDS, shared)
    q = root / "queries"
    q.mkdir()
    report = root / "report-cohort"
    shutil.copytree(ARCHIVE / "ground-truth/delete-000000", report)
    write(status, "status", dict(state="EXACT_TRUTH"))
    exact_truth(q, report, vectors, death, BASE, BATCH, ROUNDS)
    for alpha in ALPHAS:
        filename = "gt-%s.bin" % alpha
        got = matrix(q / "q-00" / filename, "<u4")
        want = matrix(report / filename, "<u4")
        if not np.array_equal(got, want):
            raise RuntimeError("round-zero GT differs from the frozen exact GT for alpha " + str(alpha))
    # These two matrices will be the input to the frozen B builder.
    rebuild = root / "rebuild"
    rebuild.mkdir()
    for axis, coords in zip(("x", "y"), vectors):
        with (rebuild / (axis + ".bin")).open("wb") as handle:
            np.array((BASE, 512), dtype="<u4").tofile(handle)
            for lo in range(0, BASE, 16384):
                coords[live[lo:lo+16384]].tofile(handle)
    proof = {str(p.relative_to(root)): digest(p) for p in sorted(q.glob("*/*.bin"))}
    proof.update({p.name: digest(p) for p in sorted(root.glob("[xy]-*.bin"))})
    write(status, "input-identity", dict(truth_and_inserts=proof,
          initial_coordinates=identity["source"]["files"]["xy.pages"]["sha256"],
          source_ids=identity["source"]["identity"]["source_ids_sha256"]))
    write(status, "status", dict(state="INPUTS_READY"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("status", type=Path)
    args = parser.parse_args()
    try:
        run(args.root, args.status)
    except Exception as error:
        write(args.status, "status", dict(state="STOPPED_INPUTS", error=str(error)))
        raise
