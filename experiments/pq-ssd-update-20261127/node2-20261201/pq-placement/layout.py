"""Generate compact PQ page orders and simulate frozen within-cluster placements."""
from collections import deque
from pathlib import Path

import numpy as np

SLOTS = 32
CLUSTER = 1024
SPARES = 3


def inverse(order):
    n = len(order)
    if not np.array_equal(np.sort(order), np.arange(n, dtype="<u4")):
        raise ValueError("layout is not a node permutation")
    positions = np.empty(n, dtype="<u4")
    positions[order] = np.arange(n, dtype="<u4")
    return positions


def similarity(path, n, view, seed=20261203):
    coords = np.memmap(path, mode="r", dtype="<f4", shape=(n,1024))
    dims = {"X":slice(0,512), "Y":slice(512,1024), "XY":slice(None)}[view]
    rng = np.random.default_rng(seed)
    sample = np.ascontiguousarray(coords[rng.choice(n, min(8192,n), replace=False), dims])
    sample -= sample.mean(axis=0)
    _, components = np.linalg.eigh(sample.T @ sample)
    components = np.ascontiguousarray(components[:, -24:])
    projected = np.empty((n,components.shape[1]), dtype=np.float32)
    for a in range(0,n,16384):
        projected[a:a+16384] = np.ascontiguousarray(coords[a:a+16384,dims]) @ components
    if not np.isfinite(projected).all():
        raise ValueError("non-finite PCA projection")
    order = np.arange(n,dtype="<u4")
    def split(a,b):
        length = b-a
        if length <= SLOTS:
            return
        left = ((length + SLOTS - 1)//SLOTS//2)*SLOTS
        ids = order[a:b]
        data = projected[ids]
        axis = np.argmax(np.ptp(data,axis=0))
        order[a:b] = ids[np.argpartition(data[:,axis],left-1)]
        split(a,a+left)
        split(a+left,b)
    split(0,n)
    return order


def pack(out, old_pq, old, order):
    idx = inverse(order)
    idx.tofile(out/"positions.u32")
    base = np.memmap(old_pq,mode="r",dtype="u1").reshape(-1,128)
    extent = (len(order)+31)//32*32
    mapped = np.memmap(out/"pq.pages",mode="w+",dtype="u1",shape=(extent,128))
    for first in range(0,len(order),16384):
        ids = order[first:first+16384]
        mapped[first:first+len(ids)] = base[old[ids]]
    for first in range(0,len(order),16384):
        stop = min(first+16384,len(order))
        if not np.array_equal(mapped[idx[first:stop]],base[old[first:stop]]):
            raise ValueError("PQ repacking changed a code")
    mapped.flush()


def updated_layouts(order, bfs, anchors):
    initial, added = len(order), len(anchors)
    if np.any(anchors >= initial):
        raise RuntimeError("at least one inserted point lacks an initial near-neighbor anchor")
    rank = inverse(order)
    cluster_ids = rank[anchors] // CLUSTER
    size = np.bincount(rank//CLUSTER)
    demand = np.bincount(cluster_ids,minlength=len(size))
    base = {}
    fallback = {}
    extents = {}
    occupied = SLOTS-SPARES
    for kind in ("cluster-infinite","cluster-finite","cluster-append"):
        counts = (size+occupied-1)//occupied
        if kind == "cluster-infinite":
            holes = counts*SLOTS-size
            counts += (np.maximum(0,demand-holes)+SLOTS-1)//SLOTS
        start = np.concatenate(([0],np.cumsum(counts)))
        bounds = start[rank//CLUSTER]
        relative = rank%CLUSTER
        slots = np.empty(initial+added,dtype="<u4")
        slots[:initial] = (bounds + relative//occupied)*SLOTS + relative%occupied
        used = np.zeros(int(start[-1]),dtype=np.uint8)
        np.add.at(used,slots[:initial]//SLOTS,1)
        capacities = [deque(range(int(a),int(b))) for a,b in zip(start[:-1],start[1:])]
        appended = int(start[-1])*SLOTS
        dropped = np.zeros(added,dtype=bool)
        for i, (target, cluster) in enumerate(zip(anchors,cluster_ids)):
            queue = capacities[cluster]
            near = slots[target]//SLOTS
            while queue and used[queue[0]] == SLOTS:
                queue.popleft()
            if kind != "cluster-append" and (used[near] < SLOTS or queue):
                page = near if used[near] < SLOTS else queue[0]
                slots[initial+i] = page*SLOTS + used[page]
                used[page] += 1
            else:
                slots[initial+i] = appended
                appended += 1
                dropped[i] = True
        if kind=="cluster-infinite" and dropped.any():
            raise RuntimeError("ideal reserved layout overflowed")
        if len(np.unique(slots)) != len(slots):
            raise RuntimeError("a PQ slot was assigned more than once")
        base[kind] = slots//SLOTS
        fallback[kind] = dropped
        extents[kind] = dict(initial_pages=int(start[-1]), end_pages=(appended+SLOTS-1)//SLOTS)
    if not np.array_equal(base["cluster-append"][:initial],base["cluster-finite"][:initial]):
        raise RuntimeError("reserved append and finite layouts must start from identical pages")
    base["BFS-append"] = np.concatenate((bfs,np.arange(initial,initial+added,dtype="<u4")))//SLOTS
    fallback["BFS-append"] = np.ones(added,dtype=bool)
    extents["BFS-append"] = dict(initial_pages=(initial+31)//32,end_pages=(initial+added+31)//32)
    return base, fallback, extents
