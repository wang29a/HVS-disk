"""Read-only Recall@10 tie audit for archived 2M and full Laion graphs."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix

FULL = 10_642_155


def read_flags(image):
    flags = ["--pq-page-kib", "4", "--pq-order", image / "positions.u32"]
    for flag, file in (("--tags-in", "tags.u64"), ("--deleted-in", "deleted.u32"),
                       ("--center-state", "center.sum")):
        if (image / file).is_file():
            flags += [flag, image / file]
    return flags


def cases(archive):
    two = archive / "pmem3/wz-pq-ssd-update-20261127"
    full = archive / "pmem2/wz-pq-update-laion-full-20261201"
    retest = archive / "pmem0/wz-pq-laion-full-diagnosis-20261201"
    vectors = archive / "pmem2/wz-laion-full-20261119/shared/xy.pages"
    paths = two / "measurements"
    r2 = paths / "laion2m-paper-20261130-r2"
    g4 = paths / "g4-insert-20261130"
    r11 = paths / "delete-pq-round11-20261130"
    for phase in ("insert", "delete"):
        q = two / "ground-truth" / (phase + "-200000")
        paired = g4 if phase == "insert" else r11
        names = ["G1", "G2", "G3", "G4"] if phase == "insert" else ["G1", "G2", "G3-final", "G3-lite"]
        for method in names:
            name = method + "-" + phase
            if method == "G2":
                parent, results = r2, r2
            elif phase == "insert":
                parent, results = (g4 if method == "G4" else r2), paired
            else:
                parent, results = (r2 if method == "G1" else r11), paired
            yield "2M", phase, name, parent / ("final-" + name), q, \
                results / f"static-{phase}-main-{name}-r1.jsonl", None
    for phase in ("insert", "delete"):
        q = full / "inputs" / (phase + "-report-05")
        for method in ("G1", "G3-final"):
            name = method + "-" + phase
            raw = (retest / f"static-{name}-r1.jsonl" if phase == "insert"
                   else full / f"static-{name}-paired-r1.jsonl")
            yield "10.64M", phase, name, full / "final" / name, q, raw, vectors
    yield "10.64M", "insert", "full-B", full / "inputs/full", full / "inputs/insert-report-05", \
        retest / "static-full-B-r1.jsonl", vectors


def positions(image):
    n = int.from_bytes((image / "index.meta").read_bytes()[:4], "little")
    tags = image / "tags.u64"
    deleted = image / "deleted.u32"
    tags = np.fromfile(tags, dtype="<u8").astype("<u4") if tags.exists() else np.arange(n, dtype="<u4")
    dead = np.fromfile(deleted, dtype="<u4") if deleted.exists() else np.empty(0, dtype="<u4")
    if len(tags) != n or len(np.unique(tags)) != n or (dead.size and dead.max() >= n):
        raise RuntimeError(f"invalid tags or tombstones in {image}")
    active = np.ones(n, dtype=bool)
    active[dead] = False
    pos = np.empty(int(tags.max())+1, dtype="<u4")
    pos.fill(np.iinfo(np.uint32).max)
    pos[tags[active]] = np.flatnonzero(active)
    return tags, active, pos


def coordinate_view(root, image, source, tags):
    if source is None:
        coord = image / "coordinates.pages"
        return coord, np.memmap(coord, mode="r", dtype="<f4", shape=(len(tags), 1024))
    canonical = np.memmap(source, mode="r", dtype="<f4", shape=(FULL, 1024))
    if len(tags) != FULL:
        raise RuntimeError("full-scale final topology does not cover expected IDs")
    if np.array_equal(tags, np.arange(FULL, dtype="<u4")):
        return source, canonical
    coord = root / "coordinates.pages"
    expected = json.loads((image / "identity.json").read_text())["coordinates_sha256"]
    if not coord.is_file() or digest(coord) != expected:
        tmp = coord.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            for i in range(0, FULL, 16384):
                canonical[tags[i:i+16384]].tofile(stream)
            stream.write(bytes(4096))
        if digest(tmp) != expected:
            raise RuntimeError(f"coordinate reconstruction differs from archive for {image}")
        tmp.replace(coord)
    return coord, np.memmap(coord, mode="r", dtype="<f4", shape=(FULL, 1024))


def brackets(path):
    rows = [row for row in map(json.loads, path.read_text().splitlines()) if row["phase"] == "query"]
    result = {}
    for alpha in ALPHAS:
        grid = sorted((row for row in rows if row["alpha"] == alpha), key=lambda row: row["L"])
        equal = next((row for row in grid if row["recall"] == .95), None)
        if equal:
            result[alpha] = equal, equal, 0.0
            continue
        for lo, hi in zip(grid, grid[1:]):
            if lo["recall"] < .95 < hi["recall"]:
                result[alpha] = lo, hi, (.95-lo["recall"])/(hi["recall"]-lo["recall"])
                break
    return result


def exact(x, y, vectors, alpha):
    dx = vectors[:, :512] - x
    dy = vectors[:, 512:] - y
    return (alpha*np.sqrt(np.einsum("ij,ij->i", dx, dx)) +
            (1-alpha)*np.sqrt(np.einsum("ij,ij->i", dy, dy)))


def thresholds(qx, qy, gt, coords, index):
    kth = np.empty((len(ALPHAS), len(qx)))
    for a, alpha in enumerate(ALPHAS):
        top10 = index[gt[a]]
        if top10.max() >= len(coords):
            raise RuntimeError("ground truth includes an inactive tag")
        for i in range(len(qx)):
            kth[a,i] = exact(qx[i], qy[i], coords[top10[i]], alpha).max()
    return kth


def tie_counts(qx, qy, kth, coords, active, tag):
    less = np.zeros_like(kth, dtype=np.int64)
    equal = np.zeros_like(less)
    qnx, qny = (np.einsum("ij,ij->i", q, q) for q in (qx, qy))
    eps = 2e-8
    for offset in range(0, len(coords), 65536):
        block = coords[offset:offset+65536][active[offset:offset+65536]]
        x = np.ascontiguousarray(block[:, :512], dtype="f8")
        y = np.ascontiguousarray(block[:, 512:], dtype="f8")
        nx, ny = (np.einsum("ij,ij->i", v, v) for v in (x, y))
        for s in range(0, len(qx), 16):
            stop = min(s + 16, len(qx))
            dx = qx[s:stop] @ x.T
            dy = qy[s:stop] @ y.T
            for d, norms, qnorm in ((dx, nx, qnx), (dy, ny, qny)):
                d *= -2
                d += norms
                d += qnorm[s:stop, None]
                np.sqrt(np.maximum(d, 0, out=d), out=d)
            for a, alpha in enumerate(ALPHAS):
                scores = alpha*dx + (1-alpha)*dy
                limits = kth[a,s:stop,None]
                less[a,s:stop] += np.count_nonzero(scores < limits-eps, axis=1)
                for j, candidates in enumerate(np.abs(scores-limits) <= eps):
                    if candidates.any():
                        i = s + j
                        exact_scores = exact(qx[i], qy[i], block[candidates], alpha)
                        less[a,i] += np.count_nonzero(exact_scores < kth[a,i])
                        equal[a,i] += np.count_nonzero(exact_scores == kth[a,i])
        if offset % (16 * 65536) == 0:
            print(f"{tag} exact tie scan {offset:,}/{len(coords):,}", flush=True)
    if (less >= 10).any() or (less + equal < 10).any():
        raise RuntimeError(f"exact scan did not reproduce archived top-10 distance boundary for {tag}")
    return ((less + equal > 10) & (less < 10)).sum(axis=1), (equal > 1).sum(axis=1)


def query(root, driver, original, coord, cohort, raw):
    selected = brackets(raw)
    depths = sorted({(alpha, row["L"]) for alpha, (lo, hi, _) in selected.items() for row in (lo, hi)})
    if not depths:
        return selected, {}
    image = root / "image"
    image.mkdir(exist_ok=True)
    for name in ("index.meta", "graph.pages", "pq.pages", "positions.u32", "tags.u64", "deleted.u32",
                 "center.sum", "centers.bin", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
        f = original / name
        if f.is_file() and not (image / name).exists():
            (image / name).symlink_to(f.resolve(strict=True))
    if not (image / "coordinates.pages").is_file():
        (image / "coordinates.pages").symlink_to(coord.resolve(strict=True))
    plan = root / "plan"
    plan.write_text("".join(f"0 query {cohort} {depth} {alpha}\n" for alpha, depth in depths))
    results = root / "queries.jsonl"
    cmd = [driver, "--ssd-replay", image, 0, 0, 0, "-", plan, "-", results, 0,
           "--dram", "--query-threads", 4, *read_flags(image)]
    with (root / "query.log").open("w") as log:
        subprocess.run(list(map(str, cmd)), stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    return selected, {(r["alpha"], r["L"]): r for r in rows if r["phase"] == "query"}


def distance_recall(answers, gt, exact_cutoff, coords, idx, qx, qy, alpha):
    tags = np.asarray(answers, dtype="<u4").reshape(gt.shape)
    ids = idx[tags]
    if ids.max() >= len(coords):
        raise RuntimeError("query returned an inactive ID")
    id_matches = (tags[:,:,None] == gt[:,None,:]).any(axis=2)
    score_hits = np.array([exact(x, y, coords[row], alpha) <= cutoff
                           for x, y, row, cutoff in zip(qx, qy, ids, exact_cutoff)])
    if (id_matches & ~score_hits).any():
        raise RuntimeError("exact distance recomputation excluded an archived GT ID")
    return float(id_matches.mean()), float(score_hits.mean())


def main(root, driver):
    archive = Path.home() / "node3-pmem-backup-20261201/data"
    root.mkdir(exist_ok=True)
    tie_by_cohort = {}
    table = []
    for scale, phase, name, image, cohort, raw, vectors in cases(archive):
        target = root / (scale + "-" + name)
        target.mkdir(exist_ok=True)
        print(f"processing {scale} {name}", flush=True)
        tags, active, idx = positions(image)
        coord, coords = coordinate_view(target, image, vectors, tags)
        qx, qy = (matrix(cohort / (axis + ".bin"), "<f4").astype("f8") for axis in ("x", "y"))
        gt = [np.array(matrix(cohort / f"gt-{a}.bin", "<u4")) for a in ALPHAS]
        kth = thresholds(qx, qy, gt, coords, idx)
        scope = (scale, phase)
        if scope not in tie_by_cohort:
            tie_by_cohort[scope] = tie_counts(qx, qy, kth, coords, active, scope)
        selected, results = query(target, driver, image, coord, cohort, raw)
        for a, alpha in enumerate(ALPHAS):
            fields = dict(dataset=scale, workload=phase, graph=name, alpha=alpha, queries=len(qx),
                          cutoff_tie_queries=int(tie_by_cohort[scope][0][a]),
                          cutoff_tie_rate=float(tie_by_cohort[scope][0][a]/len(qx)),
                          any_tie_at_rank10_queries=int(tie_by_cohort[scope][1][a]),
                          any_tie_at_rank10_rate=float(tie_by_cohort[scope][1][a]/len(qx)))
            if alpha not in selected:
                table.append(dict(fields, status="archived 95% bracket unavailable"))
                continue
            lo, hi, fraction = selected[alpha]
            recalls = []
            for recorded in (lo, hi):
                observed = results[alpha, recorded["L"]]
                id_recall, d_recall = distance_recall(observed["returned_tags"], gt[a], kth[a],
                                                     coords, idx, qx, qy, alpha)
                observed_matches_archive = abs(id_recall - recorded["recall"]) < 5e-6
                recalls.append((id_recall, d_recall, observed_matches_archive))
            left, right = (r[0] for r in recalls)
            d0, d1 = (r[1] for r in recalls)
            matched_id = left + (right-left)*fraction
            matched_distance = d0 + (d1-d0)*fraction
            table.append(dict(fields, status="ok" if all(r[2] for r in recalls) else "archived ID recall differs",
                lower_L=lo["L"], upper_L=hi["L"], L95=lo["L"]+(hi["L"]-lo["L"])*fraction,
                lower_id_recall=left, upper_id_recall=right, id_recall=matched_id,
                distance_recall=matched_distance, difference_pp=100*(matched_distance-matched_id)))
        (root / "tie-results.json").write_text(json.dumps(table, indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (root / "tie-results.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
