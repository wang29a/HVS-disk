"""Validate the independent backlink re-pruner against the frozen diagnosis."""

import argparse
import json
import os
from pathlib import Path
import struct

from prepare_smoke import ALPHAS, PAGE, digest
from run_matched_gate import (DEPTHS, SIDE, exact_layout, matched,
                              read_port_layout, write_port_layout)
from run_smoke import execute, write


def unpack_distance_layout(folder):
    meta = (folder / "index.meta").read_bytes()
    n, dx, dy, degree, ranges, per, entries = struct.unpack_from("<IIIIIQI", meta)
    width = 4 + 16 * degree
    if (dx, dy, degree, ranges, per) != (512, 512, 40, 2, PAGE // width):
        raise RuntimeError("unexpected distance-carrying layout")
    image = (folder / "graph.pages").read_bytes()
    if len(image) != ((n + per - 1) // per) * PAGE:
        raise RuntimeError("invalid file size for distance-carrying layout")
    rows = []
    for node in range(n):
        base = node // per * PAGE + node % per * width
        count, = struct.unpack_from("<I", image, base)
        rows.append(dict(struct.unpack_from("<I4s", image, base + 4 + i * 16) for i in range(count)))
    return struct.unpack_from(f"<{entries}I", meta, 32), rows


def evaluate(folder, args, graph, query, env, bind, entries, rows, depths=DEPTHS):
    manifest = exact_layout(folder / "exact", graph / "coordinates.pages", entries, rows)
    pq = folder / "pq.json"
    if not pq.exists():
        execute(folder / "pq.log", [*bind, args.driver, graph, 0, 0, 0, "-", "static", "-", "-",
                query, ",".join(map(str, depths)), pq, "-", 1, 0], env)
    data = json.loads(pq.read_text())["query"]
    metrics = {"pq": {str(a): matched([p for p in data if p["alpha"] == a]) for a in ALPHAS}, "exact": {}}
    for a in ALPHAS:
        jobs = folder / f"jobs-{a}.txt"
        jobs.write_text("".join(f"L{depth} DEG_on {depth} 10 0 {a}\n" for depth in depths))
        raw = folder / f"exact-{a}.json"
        if not raw.exists():
            execute(folder / f"exact-{a}.log", [*bind, args.exact, manifest, query / "x.bin",
                    query / "y.bin", query / f"alpha-{a}.bin", query / f"gt-{a}.bin", "-", raw,
                    "dram", 4, 0, "exact", jobs, "-", 1], env)
        data = json.loads(raw.read_text())
        metrics["exact"][str(a)] = matched([dict(p, expanded=p["graphs"][0]["expanded"]) for p in data])
    return metrics


def run(args):
    out, base = args.output, args.output.parent
    fixture, matched_dir, diagnosis = base / "small", base / "matched-small", base / "insertion-diagnosis"
    seal = json.loads((fixture / "identity.json").read_text())
    assert all(digest(fixture / stem) == expected for stem, expected in seal["files"].items())
    prior = json.loads((matched_dir / "matched-results.json").read_text())
    original = {m: groups["original"] for m, groups in prior["metrics"].items()}
    if digest(args.exact) != prior["exact_engine_sha256"]:
        raise RuntimeError("exact search engine differs from the previous experiment")
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", 10, "numactl", "--physcpubind=56-59", "--membind=2"]
    old_folder = out / "eval-original"
    old_folder.mkdir(exist_ok=True)
    old_graph = matched_dir / "original"
    old_entries, old_rows = read_port_layout(old_graph)
    rechecked = evaluate(old_folder, args, old_graph, fixture / "report", env, bind, old_entries, old_rows)
    if rechecked != original:
        raise RuntimeError("same-engine replay changed the original reference")
    ref_graph = diagnosis / "original-reverse/graph"
    ref_entries, ref_rows = read_port_layout(ref_graph)
    ref_metrics = json.loads((diagnosis / "insertion-diagnosis-results.json").read_text())["variants"]["original-reverse"]
    output = dict(arms={}, original=original, driver_sha256=digest(args.driver), exact_sha256=digest(args.exact))
    for label, field, distance in (("off", "compact", 0), ("on", "with-distances", 1)):
        write(out, "status", dict(state="NATIVE_INSERT_EVALUATING", arm=label))
        graph, stats = out / label, out / (label + ".json")
        if not stats.exists():
            execute(out / (label + ".log"), [*bind, args.driver, fixture / field, 10, distance, 0, "-", "insert",
                    fixture / "insert-x.bin", fixture / "insert-y.bin", fixture / "report",
                    100, stats, "-", 1, 1, graph], env)
        result = json.loads(stats.read_text())
        entries, rows = (read_port_layout(graph) if label == "off" else unpack_distance_layout(graph))
        same_members = sum(r.keys() != d.keys() for r, d in zip(rows, ref_rows))
        changed_rows = sum(list(r.items()) != list(d.items()) for r, d in zip(rows, ref_rows))
        if label == "on":
            canonical = out / "on-compact"
            write_port_layout(canonical, entries, rows)
        else:
            canonical = graph
        for name in ("coordinates.pages", "pq.pages", *SIDE):
            link = canonical / name
            source = fixture / field / name if name in SIDE else graph / name
            if not link.exists():
                os.link(source, link)
            if name not in SIDE:
                assert digest(link) == digest(ref_graph / name)
        folder = out / ("eval-" + label)
        folder.mkdir(exist_ok=True)
        metrics = evaluate(folder, args, canonical, fixture / "report", env, bind, entries, rows)
        changes = {engine: {a: (m["expanded"] / original[engine][a]["expanded"] - 1
                                if m["expanded"] is not None else None) for a, m in table.items()}
                   for engine, table in metrics.items()}
        output["arms"][label] = dict(
            metrics=metrics, changes=changes, io=result["update"], new_zero=result["new_zero_indegree"],
            matches_d_bytes=(digest(canonical / "graph.pages") == digest(ref_graph / "graph.pages") and
                             digest(canonical / "index.meta") == digest(ref_graph / "index.meta")),
            d_changed_rows=changed_rows, d_membership_changed_rows=same_members, d_entry_match=entries == ref_entries,
            d_exact_expansion_delta={a: m["expanded"] / ref_metrics["metrics"][a]["expanded"] - 1
                                     if m["expanded"] is not None else None for a, m in metrics["exact"].items()},
            recall_passes=all(d is not None and d <= .10 for c in changes.values() for d in c.values()))
        write(out, "results", output)
    passed = output["arms"]["off"]["matches_d_bytes"] and all(row["recall_passes"] and row["new_zero"] == 0
                                                               for row in output["arms"].values())
    write(out, "status", dict(state="NATIVE_INSERT_PASSED" if passed else "STOPPED_NATIVE_INSERT_GATE"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("output", "driver", "exact"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output, "status", dict(state="STOPPED_NATIVE_INSERT_ERROR", reason=str(error)))
        raise
