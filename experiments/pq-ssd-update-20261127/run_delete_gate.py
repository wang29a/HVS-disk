"""Compare original and migrated CA-PFR graphs after the same deletion batch."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import struct

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, pack_graph, sqdist, write_matrix, write_pages
from run_matched_gate import DEPTHS, SIDE, intervals, read_port_layout, write_port_layout
from run_native_backlinks import evaluate
from run_smoke import execute, original_matrix, write


def deletion_inputs(out, fixture, g2, builder, bind, env):
    source = out / "source-graph"
    source.mkdir()
    packed = out / "initial"
    packed.mkdir()
    env_build = dict(env, HVS_SOURCE_ONLY="1", HVS_FULL_ONLY="1", OMP_NUM_THREADS="4")
    x, y = (matrix(fixture / f"{axis}.bin", "<f4") for axis in ("x", "y"))
    count = len(x)
    identity = json.loads((fixture / "identity.json").read_text())
    if count != 10000 or digest(builder) != identity["builder"]:
        raise RuntimeError("delete input builder or count differs from frozen fixture")
    execute(out / "build.log", [*bind, builder, "dual", fixture / "x.bin", fixture / "y.bin",
                               count, 512, 512, 4, source], env_build)
    pack_graph(source / "float-graph.bin", source / "full.meta", packed, out / "initial.legacy", x, y, False)
    write_pages(packed / "coordinates.pages", np.concatenate((x,y), axis=1))
    codes = [matrix(g2 / "exact" / (name + "_pq_compressed.bin"), "u1")[:count] for name in ("emb", "loc")]
    write_pages(packed / "pq.pages", np.concatenate(codes, axis=1))
    for name in SIDE:
        shutil.copyfile(fixture / "compact" / name, packed / name)
    dead = np.sort(np.random.RandomState(20261127).choice(count, count // 100, replace=False)).astype("<u4")
    write_matrix(out / "delete.bin", dead.reshape(-1,1))
    with (out / "delete.ids").open("wb") as f:
        f.write(struct.pack("<I", len(dead)))
        dead.tofile(f)
    live = np.setdiff1d(np.arange(count, dtype="<u4"), dead)
    qdir, remapped = out / "live-query-original-ids", out / "live-query-compact-ids"
    qdir.mkdir()
    remapped.mkdir()
    report = fixture / "report"
    for name in ("x.bin", "y.bin", *(f"alpha-{a}.bin" for a in ALPHAS)):
        for d in (qdir, remapped):
            os.link(report / name, d / name)
    qx,qy = (matrix(report / f"{a}.bin", "<f4") for a in ("x","y"))
    before = {a: [] for a in ALPHAS}
    after = {a: [] for a in ALPHAS}
    for start in range(0,len(qx),25):
        dx,dy = sqdist(qx[start:start+25],x),sqdist(qy[start:start+25],y)
        for a in ALPHAS:
            fused = a*dx+(1-a)*dy
            before[a].append(np.argsort(fused, axis=1, kind="stable")[:,:10])
            after[a].append(np.argsort(fused[:,live], axis=1, kind="stable")[:,:10])
    for a in ALPHAS:
        compact = np.concatenate(after[a]).astype("<u4")
        write_matrix(remapped / f"gt-{a}.bin", compact)
        write_matrix(qdir / f"gt-{a}.bin", live[compact])
        write_matrix(qdir / f"gt-before-{a}.bin",np.concatenate(before[a]).astype("<u4"))
    np.save(out / "live.npy", live)
    write(out, "fixture", dict(initial=count, deleted=len(dead), seed=20261127,
                               hashes={str(file.relative_to(out)):digest(file)
                                       for d in (packed, qdir, remapped) for file in d.iterdir()},
                               builder_sha256=digest(builder), trace_sha256=digest(out/"delete.ids")))
    return live, dead


def run_original(out, fixture, original, bind, env):
    base = fixture.parent
    prior = base / "matched-small"
    flags = []
    src = original / "build/test/CMakeFiles/insert.dir/flags.make"
    for line in src.read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            flags.extend(shlex.split(line.split("=", 1)[1]))
    dst = out / "original-driver"
    execute(out / "compile-original.log", [*bind, "g++-11", *flags, "-rdynamic", prior / "active-insert-export.cpp",
            original / "build/src/libSTKQ.a", "-ltbb", "-o", dst], env)
    packed = out / "live-query-original-ids"
    before, after = [original_matrix(packed / (name + ".bin"), out / (name + ".ivecs"), "<u4")
                     for name in ("gt-before-0.1", "gt-0.1")]
    inputs = base / "legacy-inputs"
    graph = out / "original-final.legacy"
    arm = dict(env, HVS_ACTIVE_EXPORT_GRAPH=str(graph), OMP_NUM_THREADS="1")
    execute(out / "original-delete.log", [*bind, dst, out / "initial.legacy",
            inputs / "x.fvecs", inputs / "y.fvecs", out / "delete.ids", before, after, 200, 40, 1, 1, 8,
            100, 10, 10, inputs / "alpha-0.1.fvecs", inputs / "query-x.fvecs", inputs / "query-y.fvecs"], arm)
    return graph


def read_deleted_original(path, total):
    rows = []
    with path.open("rb") as handle:
        n, = struct.unpack("<I", handle.read(4))
        entries = struct.unpack(f"<{n}I", handle.read(n*4))
        for node in range(total):
            id, count = struct.unpack("<II", handle.read(8))
            if id != node or count > 40:
                raise RuntimeError("invalid original deletion row")
            row = {}
            for _ in range(count):
                target, num = struct.unpack("<II", handle.read(8))
                if target == node or target in row or target >= total:
                    raise RuntimeError("invalid original deletion neighbor")
                row[target] = intervals(struct.iter_unpack("<BB", handle.read(num*2)))
            rows.append(row)
        if handle.read(1):
            raise RuntimeError("unexpected trailing original graph data")
    return entries, rows


def compact(out, name, source, live, indices, coordinate, pq):
    entries, rows = source
    if any(i not in indices for i in entries) or any(row for i, row in enumerate(rows) if i not in indices):
        raise RuntimeError("deleted slot retained a row or entry")
    packed = out / (name + "-compact")
    write_port_layout(packed, [indices[i] for i in entries],
                      [{indices[e]:r for e,r in rows[i].items()} for i in live])
    for path in (coordinate,pq,*(out / "initial" / file for file in SIDE)):
        os.link(path, packed / path.name)
    return packed


def run(args):
    out, gate = args.output, args.insertion
    if json.loads((gate / "status.json").read_text())["state"] != "NATIVE_INSERT_PASSED":
        raise RuntimeError("insertion gate has not passed")
    fixture = gate.parent / "small"
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, LC_ALL="C", TMPDIR=str(tmp), OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", "10", "numactl", "--physcpubind=56-59", "--membind=2"]
    write(out, "status", dict(state="PREPARING_DELETE_FIXTURE"))
    if (out / "fixture.json").is_file():
        identity = json.loads((out / "fixture.json").read_text())
        if not all(digest(out / path) == sha for path, sha in identity["hashes"].items()):
            raise RuntimeError("delete fixture changed")
        if digest(out / "delete.ids") != identity["trace_sha256"]:
            raise RuntimeError("delete trace changed")
        live, dead = np.load(out / "live.npy"), matrix(out / "delete.bin", "<u4").ravel()
    else:
        live, dead = deletion_inputs(out, fixture, args.g2, args.builder, bind, env)
    orig = out / "original-final.legacy"
    if not orig.is_file():
        orig = run_original(out, fixture, args.original, bind, env)
    port = out / "port"
    write(out, "status", dict(state="CA_PFR_DELETE_STRUCTURE"))
    if not (out / "port.json").is_file():
        execute(out / "port.log", [*bind, args.driver, out / "initial", 10, 0, 0, "-", "delete", out / "delete.bin",
                "-", out / "live-query-original-ids", 100, out / "port.json", "-", 1, 1, port], env)
    indices = {int(node): i for i,node in enumerate(live)}
    compact_coords, compact_pq = out / "coordinates.pages", out / "pq.pages"
    coords = np.fromfile(port / "coordinates.pages", dtype="<f4").reshape(-1,1024)
    pq = np.fromfile(port / "pq.pages", dtype="u1").reshape(-1,128)
    write_pages(compact_coords, coords[live])
    write_pages(compact_pq, pq[live])
    results = {}
    arms = {"original": read_deleted_original(orig, len(live)+len(dead)), "port": read_port_layout(port)}
    depths = tuple(depth for depth in DEPTHS if depth >= max(len(graph[0]) for graph in arms.values()))
    for name, source in arms.items():
        write(out, "status", dict(state="CA_PFR_DELETE_QUERY", arm=name))
        graph = out / (name + "-compact")
        if not graph.exists():
            graph = compact(out, name, source, live, indices, compact_coords, compact_pq)
        folder = out / ("eval-common-depths-" + name)
        folder.mkdir(exist_ok=True)
        entries, rows = read_port_layout(graph)
        results[name] = evaluate(folder, args, graph, out / "live-query-compact-ids", env, bind, entries, rows, depths)
    changes = {method: {a: m["expanded"]/results["original"][method][a]["expanded"] - 1
                        if m["expanded"] is not None and results["original"][method][a]["expanded"] is not None else None
                        for a,m in results["port"][method].items()} for method in results["port"]}
    passed = all(v is not None and v <= .10 for arm in changes.values() for v in arm.values())
    write(out, "result", dict(metrics=results, changes=changes, passed=passed, depths=depths,
                              entry_counts={k:len(g[0]) for k,g in arms.items()},
                              original_graph_sha256=digest(orig), port_graph_sha256=digest(port/"graph.pages")))
    write(out, "status", dict(state="CA_PFR_DELETE_PASSED" if passed else "STOPPED_CA_PFR_QUALITY"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("output","insertion","driver","exact","g2","builder","original"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output, "status", dict(state="STOPPED_CA_PFR_ERROR", reason=str(error)))
        raise
