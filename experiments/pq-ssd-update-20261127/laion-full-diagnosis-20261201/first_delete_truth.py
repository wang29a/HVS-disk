"""Complete the first delete report cohort from exact full-set truth."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from delete_summary import digest
from prepare_smoke import ALPHAS, matrix, write_matrix


def top10(x, y, ids, query_x, query_y, alpha):
    n = len(query_x)
    selected = np.full((n, 10), np.iinfo(np.uint32).max, dtype="<u4")
    distances = np.full((n, 10), np.inf)
    xnorm = np.einsum("ij,ij->i", query_x, query_x)[:, None]
    ynorm = np.einsum("ij,ij->i", query_y, query_y)[:, None]
    for first in range(0, len(ids), 32_768):
        indices = ids[first:first + 32_768]
        a = np.ascontiguousarray(x[indices], dtype="f8")
        b = np.ascontiguousarray(y[indices], dtype="f8")
        ax = xnorm + np.einsum("ij,ij->i", a, a)[None, :] - 2 * (query_x @ a.T)
        by = ynorm + np.einsum("ij,ij->i", b, b)[None, :] - 2 * (query_y @ b.T)
        scores = (alpha * np.sqrt(np.maximum(ax, 0)) +
                  (1 - alpha) * np.sqrt(np.maximum(by, 0)))
        kth = np.partition(scores, 9, axis=1)[:, 9]
        for q, row in enumerate(scores):
            least = np.flatnonzero(row <= min(kth[q], distances[q, -1]))
            if not len(least):
                continue
            values = np.concatenate((distances[q], row[least]))
            labels = np.concatenate((selected[q], indices[least]))
            order = np.lexsort((labels, values))[:10]
            distances[q] = values[order]
            selected[q] = labels[order]
    if not np.isfinite(distances).all():
        raise ValueError("first delete exact top-10 is incomplete")
    return selected


def run(args):
    first = args.campaign / "inputs/delete-report-01"
    full = args.campaign / "inputs/insert-report-05"
    n = 10_642_155
    first_deleted = args.campaign / "inputs/delete-01.bin"
    trajectory = json.loads((args.campaign / "inputs/trajectory.json").read_text())
    if digest(first_deleted) != trajectory["sha256"][first_deleted.name]:
        raise ValueError("first delete IDs changed")
    original = json.loads((args.campaign / "STAGE1-MANIFEST.json").read_text())["artifacts"]
    if digest(args.coordinates) != original["shared/xy.pages"]["sha256"]:
        raise ValueError("full coordinates changed")
    live = np.ones(n, dtype=bool)
    gone = matrix(first_deleted, "<u4").ravel()
    live[gone] = False
    ids = np.flatnonzero(live).astype("<u4")
    if len(ids) != n - len(gone):
        raise ValueError("invalid first delete ID set")
    coords = np.memmap(args.coordinates, mode="r", dtype="<f4", shape=(n, 1024))
    args.output.mkdir()
    for name in ("x.bin", "y.bin", "query-original-ids.txt"):
        if digest(first / name) != digest(full / name):
            raise ValueError("report query cohorts do not match")
        shutil.copyfile(first / name, args.output / name)
    qx, qy = (matrix(first / (d + ".bin"), "<f4").astype("f8") for d in ("x", "y"))
    compare = {}
    truth_stamp = json.loads((args.campaign / "inputs/truth-identity.json").read_text())["files"]
    for alpha in ALPHAS:
        filename = "gt-{}.bin".format(alpha)
        source = full / filename
        if digest(source) != original["shared/gt-{}-{}.bin".format(n, alpha)]["sha256"]:
            raise ValueError("full exact query truth changed")
        top = matrix(source, "<u4").copy()
        replace = np.flatnonzero(np.any(~live[top], axis=1))
        if alpha == .5:
            checkpoint = first / filename
            if digest(checkpoint) != truth_stamp["delete-report-01/" + filename]:
                raise ValueError("archived first checkpoint truth changed")
            top = matrix(checkpoint, "<u4").copy()
            method = "archived exhaustive first checkpoint"
        else:
            if len(replace):
                top[replace] = top10(coords[:, :512], coords[:, 512:], ids, qx[replace], qy[replace], alpha)
            method = "retain unaffected exact rows; exhaustively recompute impacted rows"
        if np.any(~live[top]):
            raise ValueError("first delete query truth contains a removed ID")
        write_matrix(args.output / filename, top)
        compare[str(alpha)] = dict(affected_queries=len(replace), queries=len(top), method=method,
                                   sha256=digest(args.output / filename))
        print(alpha, compare[str(alpha)], flush=True)
    (args.output / "truth.json").write_text(json.dumps(compare, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("campaign", "coordinates", "output"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
