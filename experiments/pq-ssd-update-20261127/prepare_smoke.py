"""Build a frozen Laion 10K-cohort fixture for the original ACTIVE parity gate."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np


PAGE = 8192
ALPHAS = (.1, .3, .5, .7, .9)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def matrix(path, dtype):
    n, d = np.fromfile(path, dtype="<u4", count=2)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def write_matrix(path, records):
    with path.open("wb") as out:
        out.write(struct.pack("<II", *records.shape))
        np.ascontiguousarray(records).tofile(out)


def pack_range(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if not 0 <= lo <= hi <= 1:
            raise RuntimeError("invalid frozen float range")
        start, end = math.floor(lo * 100), math.ceil(hi * 100)
        if start == end == 0:
            end = 1
        if result and result[-1][1] >= start:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    while len(result) > 2:
        i = min(range(len(result)-1), key=lambda j: result[j+1][0] - result[j][1])
        result[i:i+2] = [(result[i][0], result[i+1][1])]
    return bytes(x for r in result for x in r)


def pack_graph(raw, raw_meta, output, legacy, x, y, stored_distances=False):
    meta = bytearray(raw_meta.read_bytes())
    n, dx, dy, degree, _ = struct.unpack_from("<5I", meta)
    ne, = struct.unpack_from("<I", meta, 28)
    stride = 16 if stored_distances else 8
    width = 4 + stride * degree
    per_page = PAGE // width
    struct.pack_into("<IQ", meta, 16, 2, per_page)
    (output / "index.meta").write_bytes(meta)
    with raw.open("rb") as source, (output / "graph.pages").open("wb") as pages, legacy.open("wb") as original:
        if struct.unpack("<QII", source.read(16)) != (n, dx, dy):
            raise RuntimeError("float graph header disagrees with metadata")
        original.write(meta[28:32 + 4 * ne])
        page = bytearray(PAGE)
        for node in range(n):
            count, = struct.unpack("<I", source.read(4))
            if count > degree:
                raise RuntimeError("initial degree exceeds cap")
            offset = node % per_page * width
            struct.pack_into("<I", page, offset, count)
            original.write(struct.pack("<II", node, count))
            for j in range(count):
                target, num = struct.unpack("<II", source.read(8))
                raw_ranges = source.read(8 * num)
                if target >= n or target == node:
                    raise RuntimeError("bad edge in frozen graph")
                ranges = pack_range(struct.iter_unpack("<ff", raw_ranges))
                position = offset + 4 + j * stride
                struct.pack_into("<I", page, position, target)
                page[position+4:position+4+len(ranges)] = ranges
                if stored_distances:
                    a = np.linalg.norm(x[node] - x[target])
                    b = np.linalg.norm(y[node] - y[target])
                    struct.pack_into("<ff", page, position+8, a, b)
                original.write(struct.pack("<II", target, len(ranges)//2) + ranges)
            if node % per_page == per_page - 1 or node == n - 1:
                pages.write(page)
                page = bytearray(PAGE)
        if source.read(1):
            raise RuntimeError("trailing graph bytes")
    return n


def write_pages(path, records):
    per_page = PAGE // records.shape[1] // records.dtype.itemsize
    width = records.shape[1] * records.dtype.itemsize
    if not per_page:
        raise RuntimeError("unsupported record geometry")
    with path.open("wb") as out:
        for first in range(0, len(records), per_page * 1024):
            subset = records[first:first+per_page*1024].view("u1")
            part = np.zeros(((len(subset) + per_page - 1)//per_page, PAGE), "u1")
            full = len(subset) // per_page
            if full:
                part[:full, :width*per_page] = subset[:full*per_page].reshape(full, -1)
            if full < len(part):
                tail = subset[full*per_page:].ravel()
                part[-1, :len(tail)] = tail
            part.tofile(out)


def sqdist(q, x):
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    squares = np.einsum("ij,ij->i", q, q)[:, None] + np.einsum("ij,ij->i", x, x) - 2 * q @ x.T
    return np.sqrt(np.maximum(0., squares), out=squares)


def query_set(output, original, cohort, x, y, before, after):
    output.mkdir()
    qx, qy = [matrix(original / f"query_{space}_emb.fvecs", "<f4")[cohort]
              for space in ("img", "text")]
    write_matrix(output / "x.bin", qx)
    write_matrix(output / "y.bin", qy)
    for alpha in ALPHAS:
        write_matrix(output / f"alpha-{alpha}.bin", np.full((len(cohort), 1), alpha, "<f4"))
    for first in range(0, len(qx), 25):
        qdist_x = sqdist(qx[first:first+25], x)
        qdist_y = sqdist(qy[first:first+25], y)
        for alpha in ALPHAS:
            distances = alpha * qdist_x + (1-alpha) * qdist_y
            for label, points in (("before", before), ("", after)):
                filename = output / (f"gt-{label}-{alpha}.bin" if label else f"gt-{alpha}.bin")
                with filename.open("ab") as dst:
                    if first == 0:
                        dst.write(struct.pack("<II", len(qx), 10))
                    np.argsort(distances[:, :points], axis=1, kind="stable")[:, :10].astype("<u4").tofile(dst)


def run(args):
    out = args.output
    out.mkdir(exist_ok=False)
    n, base, end = 10000, 5000, 6000
    x, y = (matrix(args.g2 / f"base-{space}.bin", "<f4")[:n] for space in ("img", "text"))
    for axis, values in (("x", x), ("y", y)):
        write_matrix(out / (axis + ".bin"), values)
        write_matrix(out / ("initial-" + axis + ".bin"), values[:base])
        write_matrix(out / ("insert-" + axis + ".bin"), values[base:end])
    with (out / "insert.ids").open("wb") as dst:
        dst.write(struct.pack("<I", end-base))
        np.arange(base, end, dtype="<u4").tofile(dst)
    graph = out / "source"
    graph.mkdir()
    env = dict(os.environ, HVS_SOURCE_ONLY="1", HVS_FULL_ONLY="1", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1")
    with (out / "build-5000.log").open("w") as log:
        subprocess.run(list(map(str, (args.builder, "dual", out / "initial-x.bin", out / "initial-y.bin",
                  base, 512, 512, 4, graph))), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    for store, with_distances in (("compact", False), ("with-distances", True)):
        fixture = out / store
        fixture.mkdir()
        pack_graph(graph / "float-graph.bin", graph / "full.meta", fixture, out / (store + ".legacy"), x, y,
                   with_distances)
        for name in ("centers.bin", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
            shutil.copyfile(args.g2 / "exact" / name, fixture / name)
        write_pages(fixture / "coordinates.pages", np.concatenate((x[:base], y[:base]), axis=1))
        code = [matrix(args.g2 / "exact" / f"{axis}_pq_compressed.bin", "u1")[:base]
                for axis in ("emb", "loc")]
        write_pages(fixture / "pq.pages", np.concatenate(code, axis=1))
    tune = np.loadtxt(args.tune, dtype=np.int64)
    report = np.loadtxt(args.query / "report-ids.txt", dtype=np.int64)
    if len(tune) != 500 or len(report) != 500 or set(tune).intersection(report):
        raise RuntimeError("invalid query split")
    query_set(out / "tune", args.query, tune, x[:end], y[:end], base, end)
    query_set(out / "report", args.query, report, x[:end], y[:end], base, end)
    identity = dict(nodes=n, initial=base, final=end, builder=digest(args.builder),
                    tune_ids_sha256=digest(args.tune), report_ids_sha256=digest(args.query / "report-ids.txt"),
                    files={str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()})
    (out / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for p in ("output", "builder", "g2", "query", "tune"):
        parser.add_argument(p, type=Path)
    run(parser.parse_args())
