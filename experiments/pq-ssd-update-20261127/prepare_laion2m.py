"""Freeze Laion2M update traces and rebuild inputs outside the NVMe timing window."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, pack_graph, write_matrix
from run_followup_gates import progress
from run_smoke import execute, write


N = 2_000_000
SEED = 20261127
BATCHES = (2000, 20_000, 200_000)
CHECKPOINTS = (0, 20_000, 40_000, 60_000, 80_000, 100_000, 120_000, 140_000, 160_000, 180_000, 200_000)
BUILDS = (("insert-initial",1_000_000),("insert-full",1_200_000),("delete-full",1_800_000),
          ("delete-initial",2_000_000))
GIB = 2**30


def make_truth(root, coords, frozen_query, removed, checkpoints=CHECKPOINTS):
    query = {}
    for phase in ("insert", "delete"):
        for step in checkpoints:
            folder = root / f"{phase}-{step:06d}"
            folder.mkdir(exist_ok=True)
            for axis in ("x", "y"):
                destination = folder / (axis + ".bin")
                if not destination.exists():
                    shutil.copyfile(frozen_query / destination.name, destination)
            query[phase, step] = folder
    qx, qy = (matrix(frozen_query / (axis + ".bin"), "<f4") for axis in ("x","y"))
    x = np.ascontiguousarray(coords[:, :512], dtype="f8")
    y = np.ascontiguousarray(coords[:, 512:], dtype="f8")
    x_norm, y_norm = (np.einsum("ij,ij->i", axis, axis) for axis in (x,y))
    initial = [np.arange(N//2, dtype="<u4")]
    initial.extend(np.arange(N//2+lo, N//2+hi, dtype="<u4") for lo,hi in zip(checkpoints, checkpoints[1:]))
    delete_groups = [removed[lo:hi] for lo,hi in zip(checkpoints, checkpoints[1:])]
    delete_groups.append(np.setdiff1d(np.arange(N, dtype="<u4"), removed[:checkpoints[-1]]))

    def distance(q, vectors, norms):
        q = q.astype("f8")
        squares = np.einsum("ij,ij->i", q, q)[:, None] + norms - 2 * q @ vectors.T
        return np.sqrt(np.maximum(0., squares), out=squares)

    def top10(row, ids):
        scores = row[ids]
        threshold = np.partition(scores, 9)[9]
        keep = np.flatnonzero(scores <= threshold)
        return ids[keep[np.lexsort((ids[keep], scores[keep]))][:10]]

    for start in range(0, len(qx), 4):
        dx = distance(qx[start:start+4], x, x_norm)
        dy = distance(qy[start:start+4], y, y_norm)
        for a in ALPHAS:
            scores = float(a)*dx + (1-float(a))*dy
            for phase, collection, steps in (("insert", initial, checkpoints),
                                               ("delete", delete_groups[::-1], checkpoints[::-1])):
                current = None
                for ids, step in zip(collection, steps):
                    candidates = [top10(row, ids) for row in scores]
                    if current is not None:
                        candidates = [top10(row, np.concatenate((old,new)))
                                      for row,old,new in zip(scores,current,candidates)]
                    current = candidates
                    target = query[phase,step] / f"gt-{a}.bin"
                    if start == 0:
                        write_matrix(target, np.zeros((len(qx),10), dtype="<u4"))
                    target_data = np.memmap(target, dtype="<u4", mode="r+", offset=8, shape=(len(qx),10))
                    target_data[start:start+len(current)] = current


def run(args):
    base, out = args.experiment, args.output
    ready = json.loads((args.followup / "status.json").read_text())
    if ready["state"] != "ALL_DRAM_GATES_COMPLETE":
        write(out, "status", dict(state="WAITING_FOR_100K_GATE", previous=ready["state"]))
        return
    raw_upper = int(1.5 * max(f.stat().st_size for f in args.reference.glob("graphs/*/float-graph.bin")))
    persistent_raw = sum(raw_upper * count // N for name,count in BUILDS if name != "delete-initial")
    largest_vectors = 1_800_000 * 4096 + 16
    packed = sum(8192 * ((count + 24)//25 + (((count + 11)//12) if name.endswith("initial") else 0))
                 for name,count in BUILDS)
    traces_and_scratch = 2 * GIB
    frozen_sources = N * (4096 + 128) + raw_upper + 256 * 2**20
    peak = persistent_raw + largest_vectors + packed + traces_and_scratch + frozen_sources
    floor = 6 * GIB
    available = shutil.disk_usage(out).free
    write(out, "space", dict(peak_bytes=peak, safety_floor_bytes=floor, available_bytes=available,
                             persistent_raw_bytes=persistent_raw, temporary_vectors_bytes=largest_vectors,
                             packed_bytes=packed, traces_and_scratch_bytes=traces_and_scratch,
                             frozen_sources_bytes=frozen_sources))
    if available < peak + floor:
        raise RuntimeError("PMEM preparation would leave less than the 6 GiB operating margin")
    manifest = json.loads((args.shared / "shared.json").read_text())
    history = json.loads((args.reference / "graphs-summary.json").read_text())["B1"]["build"]
    if history["signature"]["data"] != manifest["identity"]["subset_manifest_sha256"]:
        raise RuntimeError("B1 graph uses a different coordinate order")
    cold = out / "shared"
    b1 = out / "archived-B1"
    cold.mkdir(exist_ok=True)
    b1.mkdir(exist_ok=True)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, entry in manifest["files"].items():
            if not (cold / name).exists():
                shutil.copyfile(args.shared / name, cold / name)
            if digest(cold / name) != entry["sha256"]:
                raise RuntimeError("Laion 2M shared archive identity mismatch: " + name)
        for name in ("float-graph.bin","full.meta"):
            if not (b1 / name).exists():
                shutil.copyfile(args.reference / "graphs/B1" / name, b1 / name)
        if not (b1 / "build-B").exists():
            shutil.copy2(args.builder, b1 / "build-B")
    if digest(b1 / "build-B") != history["signature"]["binary"]:
        raise RuntimeError("builder differs from frozen 2M B variant")
    if digest(b1 / "float-graph.bin") != history["graph_sha256"]:
        raise RuntimeError("frozen full B1 raw graph identity mismatch")
    frozen_query = base / "small/report"
    coord_file = cold / "xy.pages"
    coords = np.memmap(coord_file, mode="r", dtype="<f4", shape=(N,1024))
    removed = np.random.RandomState(SEED).permutation(N)[:N//10].astype("<u4")
    live = np.setdiff1d(np.arange(N, dtype="<u4"), removed)
    write_matrix(out / "delete-order.bin", removed.reshape(-1,1))
    write_matrix(out / "delete-final-live.bin", live.reshape(-1,1))
    for name, axis in (("insert-x.bin", 0), ("insert-y.bin", 512)):
        write_matrix(out / name, coords[N//2:N//2+N//10,axis:axis+512])
    write(out, "identity", dict(source=manifest, full_graph=history, seed=SEED, max_points=N,
                                 workloads=BATCHES, checkpoints=CHECKPOINTS,
                                 delete_trace_sha256=digest(out / "delete-order.bin")))
    write(out, "status", dict(state="PREPARING_2M_GT"))
    query = out / "ground-truth"
    query.mkdir(exist_ok=True)
    make_truth(query, coords, frozen_query, removed)
    tune = out / "tune-truth"
    tune.mkdir(exist_ok=True)
    make_truth(tune, coords, base / "small/tune", removed, (0,N//10))
    for operation, count in (("insert", N//2), ("delete",N)):
        center = np.mean(coords[:count], axis=0, dtype="f8").astype("<f4")
        write_matrix(out / (operation + "-centers.bin"), center.reshape(1,-1))
    progress(base, "200 万真值", "生成插入与删除检查点的五档 GT。三种单批大小共享 20 万点轨迹和最终点集。")

    build_env = dict(os.environ, LC_ALL="C", HVS_SOURCE_ONLY="1", HVS_FULL_ONLY="1",
                     OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="8")
    for name, count in BUILDS:
        temporary = count * 4096 + raw_upper * count // N if name != "delete-initial" else 0
        if shutil.disk_usage(out).free < temporary + 2 * GIB + floor:
            raise RuntimeError("insufficient PMEM free space before preparing " + name)
        write(out, "status", dict(state="PREPARING_2M_GRAPHS", graph=name))
        folder = out / name
        folder.mkdir()
        builder_output = b1
        if name != "delete-initial":
            builder_output = folder / "float"
            builder_output.mkdir()
            index_ids = live if name == "delete-full" else slice(0,count)
            for label, axis in (("x",0),("y",512)):
                dst = folder / (label + ".bin")
                with dst.open("wb") as handle:
                    np.asarray((count,512),dtype="<u4").tofile(handle)
                    for part in range(0,count,4096):
                        ids = index_ids[part:part+4096] if name == "delete-full" else slice(part,min(part+4096,count))
                        np.ascontiguousarray(coords[ids,axis:axis+512]).tofile(handle)
            execute(folder / "build.log", ["nice","-n",10,"numactl","--physcpubind=48-55","--membind=2",
                    b1/"build-B", "dual", folder/"x.bin", folder/"y.bin", count, 512, 512, 8, builder_output], build_env)
            stats = json.loads((builder_output / "reverse-insert-stats.json").read_text())
            if stats["reverse_always_prune"] != 1 or stats["B_reprunes"] != stats["reverse_targets"]:
                raise RuntimeError("rebuilt graph did not use the verified B policy")
        graph, meta = builder_output/"float-graph.bin", builder_output/"full.meta"
        off = folder/"off"
        off.mkdir()
        pack_graph(graph, meta, off, Path(os.devnull), None, None)
        if name.endswith("initial"):
            on = folder/"on"
            on.mkdir()
            pack_graph(graph, meta, on, Path(os.devnull), coords[:count,:512], coords[:count,512:], True)
        if builder_output != b1:
            for label in ("x","y"):
                (folder / (label + ".bin")).unlink()
        write(folder, "identity", dict(n=count, raw_graph_sha256=digest(graph),
                                        packed={str(f.relative_to(folder)):digest(f)
                                                for arm in ("off","on") if (folder/arm).exists()
                                                for f in (folder/arm).iterdir()}))
        progress(base, "200 万构图 · " + name, "B 图已准备并校验，规模 {}。".format(count))
    write(out, "status", dict(state="LAION2M_INPUTS_READY"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("output","followup","shared","reference","builder","experiment","lock"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output, "status", dict(state="STOPPED_2M_PREPARATION", reason=str(error)))
        raise
