"""Summarize existing delete logs and scan the compact graph with no updater."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


FILES = ("coordinates", "pq", "topology")
GROUPS = ("G1-delete", "G3-final-delete")
TIERS = ("light", "medium", "heavy")
PAGE = 8192
RECORD = np.dtype([("degree", "<u4"), ("edge", [("id", "<u4"), ("alpha", "u1", 4)], 40)])
TOPO_PAGE = np.dtype([("row", RECORD, 25), ("padding", "V92")])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**21), b""):
            h.update(data)
    return h.hexdigest()


def log_stats(path, batches, tiers):
    file = path.resolve()
    rows = read(file)["updates"]
    if len(rows) != batches or [r["batch"] for r in rows] != list(range(1, batches + 1)):
        raise ValueError("unexpected batch sequence: " + str(file))
    nodes = sum(r["repair_nodes"] for r in rows)
    pages = {f: sum(r[f + "_read_pages"] for r in rows) for f in FILES}
    d = dict(source=str(file), sha256=digest(file), batches=batches, nodes=nodes,
             pages=pages, pages_per_node={f: v / nodes for f, v in pages.items()},
             repair_coord_pages=sum(r["repair_coordinate_pages"] for r in rows),
             repair_wall_s=sum(r["consolidate_repair_wall_ns"] for r in rows) / 1e9,
             device_reads=sum(r["device_reads"] for r in rows))
    if tiers:
        d["tiers"] = {}
        for i, label in enumerate(TIERS):
            count = sum(r["repair_tier_nodes"][i] for r in rows)
            records = [r["repair_tiers"][i] for r in rows]
            steps = [step for record in records for step in record["steps"]]
            source_pairs = sum(row["distance_pairs"][0] for row in records)
            actual = dict(zip(("topology", "coordinates", "pq"),
                              [sum(s["requests"][f] for s in steps) for f in range(3)]))
            d["tiers"][label] = dict(nodes=count, node_fraction=count / nodes,
                                    thread_s=sum(s["wall_ns"] for s in steps) / 1e9,
                                    cpu_s=sum(s["cpu_ns"] for s in steps) / 1e9,
                                    requests=actual, coord_pages_per_node=actual["coordinates"] / count,
                                    source_pairs_per_node=source_pairs / count)
        if sum(row["nodes"] for row in d["tiers"].values()) != nodes:
            raise ValueError("tier count does not cover all repairs")
    return d


def histogram_stats(h):
    count = int(h.sum())
    cdf = h.cumsum()
    # Nearest ranks keep the reported degrees and quantized widths integral.
    result = {name: int(np.searchsorted(cdf, (count * p + 99) // 100))
              for name, p in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))}
    result.update(samples=count, mean=float(np.dot(np.arange(len(h)), h) / count),
                  histogram={str(i): int(v) for i, v in enumerate(h) if v})
    return result


def structure(image):
    graph = image / "graph.pages"
    meta = (image / "index.meta").read_bytes()
    n, _, _, degree, ranges, density, entries = struct.unpack_from("<5IQI", meta)
    if (degree, ranges, density, len(meta)) != (40, 2, 25, PAGE):
        raise ValueError("unexpected topology format: " + str(image))
    size = (n + density - 1) // density
    if graph.stat().st_size != size * PAGE:
        raise ValueError("topology extent does not match metadata")
    identity_path = image / "identity.json"
    if identity_path.exists():
        identity = read(identity_path)
        proof = identity.get("files", identity.get("hashes", identity)).get(graph.name)
        if isinstance(proof, dict):
            proof = proof.get("sha256")
        if proof and digest(graph) != proof:
            raise ValueError("archived graph hash changed: " + str(graph))
    live = np.ones(n, dtype=bool)
    tombstones = image / "deleted.u32"
    if tombstones.exists():
        gone = np.fromfile(tombstones, dtype="<u4")
        if gone[0] != len(gone) - 1 or np.any(gone[1:] >= n):
            raise ValueError("invalid tombstones")
        live[gone[1:]] = False
    graph_pages = np.memmap(graph, dtype=TOPO_PAGE, mode="r", shape=(size,))
    out_degree = np.zeros(41, dtype=np.int64)
    range_width = np.zeros(101, dtype=np.int64)
    incoming = np.zeros(n, dtype=np.int64)
    for p in range(0, size, 8192):
        base = p * density
        rows = graph_pages["row"][p:p + 8192].reshape(-1)[:n - base]
        keep = live[base:base + len(rows)]
        d = rows["degree"]
        if np.any(d > degree) or np.any(d[~keep]):
            raise ValueError("invalid graph degree or deleted source row is nonempty")
        out_degree += np.bincount(d[keep], minlength=41)
        edges = rows["edge"][np.arange(40) < d[:, None]]
        targets = edges["id"]
        if np.any(targets >= n) or np.any(~live[targets]):
            raise ValueError("edge points to an invalid or deleted ID")
        np.add.at(incoming, targets, 1)
        lo1, hi1, lo2, hi2 = edges["alpha"].T
        if (np.any(lo1 > hi1) or np.any(hi1 > 100) or np.any(lo2 > hi2) or
                np.any(hi2 > 100) or np.any((hi2 != 0) & ((hi1 == 0) | (hi1 > lo2)))):
            raise ValueError("invalid stored interval")
        widths = (hi1 - lo1) + (hi2 - lo2)
        range_width += np.bincount(widths, minlength=101)
    if int(np.dot(np.arange(41), out_degree)) != incoming.sum() or incoming.sum() != range_width.sum():
        raise ValueError("edge count differs between the three summaries")
    return dict(source=str(image), extent=n, live=int(live.sum()), entries=entries,
                out_degree=histogram_stats(out_degree), in_degree=histogram_stats(np.bincount(incoming[live])),
                alpha_width_pct=histogram_stats(range_width))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("full", type=Path)
    p.add_argument("round11", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("stage", choices=("logs", "graphs"))
    args = p.parse_args()
    data = {}
    for size, base, count in (("10.64M", args.full, 5), ("2M", args.round11, 10)):
        if args.stage == "logs":
            data[size] = {group: log_stats(base / (group + "-results.json"), count, group == GROUPS[1])
                          for group in GROUPS}
        else:
            data[size] = {group: structure(base / ("final/" + group if size == "10.64M" else "final-" + group))
                          for group in GROUPS}
            if size == "10.64M":
                data[size]["initial"] = structure(base / "inputs/full")
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
