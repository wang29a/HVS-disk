"""Measure CA-PFR entry changes with the exact same live graph rows and searchers."""

import argparse
import json
import os
from pathlib import Path
import struct

import numpy as np

from prepare_smoke import digest
from run_matched_gate import SIDE, read_port_layout, write_port_layout
from run_native_backlinks import evaluate
from run_smoke import write


def run(args):
    out, d = args.output, args.output.parent
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", "10", "numactl", "--physcpubind=56-59", "--membind=2"]
    prior = json.loads((d / "result.json").read_text())
    paths = {arm: d / (arm + "-compact") for arm in ("original", "port")}
    graphs = {arm: read_port_layout(path) for arm, path in paths.items()}
    raw_input = json.loads((d / "fixture.json").read_text())
    if any(digest(d / f) != sha for f, sha in raw_input["hashes"].items()):
        raise RuntimeError("input identity differs from the previous gate")
    if (digest(d / "original-final.legacy") != prior["original_graph_sha256"] or
            digest(d / "port/graph.pages") != prior["port_graph_sha256"]):
        raise RuntimeError("delete graph identity differs from the previous gate")
    live = np.load(d / "live.npy")
    seed_info = {arm: [int(live[id]) for id in graph[0]] for arm, graph in graphs.items()}
    initial = (d / "initial/index.meta").read_bytes()
    n, = struct.unpack_from("<I", initial, 28)
    initial_ids = list(struct.unpack_from(f"<{n}I", initial, 32))
    dead = sorted(set(range(len(live) + 100)) - set(live))
    result = dict(seeds=seed_info, initial_seed_ids=initial_ids,
                  deleted_initial_seed_ids=sorted(set(dead) & set(initial_ids)), metrics={})
    for arm, other in (("port", "original"), ("original", "port")):
        name = arm + "-with-" + other + "-entries"
        write(out, "status", dict(state="EVALUATING_ENTRY_FACTOR", arm=name))
        path = out / name
        entries, rows = graphs[other][0], graphs[arm][1]
        write_port_layout(path, entries, rows)
        if digest(path / "graph.pages") != digest(paths[arm] / "graph.pages"):
            raise RuntimeError("entry-only intervention changed graph")
        for f in ("coordinates.pages", "pq.pages", *SIDE):
            if not (path / f).exists():
                os.link(paths[arm] / f, path / f)
        folder = out / ("eval-" + name)
        folder.mkdir(exist_ok=True)
        result["metrics"][name] = evaluate(folder, args, path, d / "live-query-compact-ids", env, bind,
                                            entries, rows, prior["depths"])
        write(out, "result", result)
    write(out, "status", dict(state="ENTRY_FACTOR_COMPLETE"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("output", "driver", "exact"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        write(args.output, "status", dict(state="STOPPED_ENTRY_FACTOR", reason=str(exc)))
        raise
