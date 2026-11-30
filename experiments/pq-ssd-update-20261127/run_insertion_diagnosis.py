"""Replay the isolated ACTIVE insertion diagnostics and score every final graph."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess

from prepare_smoke import ALPHAS, digest
from run_matched_gate import DEPTHS, exact_layout, matched, read_port_layout
from run_smoke import execute, write


VARIANTS = ("default", "same-candidates", "exact-search", "count-100", "count-200",
            "original-count", "no-guard", "original-reverse")


def trace_rows(path, original):
    rows = {}
    with path.open() as handle:
        for line in handle:
            parts = iter(line.split())
            node = int(next(parts))
            if original:
                depth, size = int(next(parts)), int(next(parts))
                assert depth == 200
                for _ in range(3 * size):
                    next(parts)
            row = {}
            for _ in range(int(next(parts))):
                vertex, ranges = int(next(parts)), int(next(parts))
                assert vertex not in row
                row[vertex] = sorted((float(next(parts)), float(next(parts))) for _ in range(ranges))
            assert next(parts, None) is None and node not in rows
            rows[node] = row
    assert list(rows) == list(range(5000, 6000))
    return rows


def same_input(out, migrated):
    original = trace_rows(out / "original-prune.txt", True)
    port = trace_rows(migrated, False)
    results = []
    for node, a in original.items():
        b = port[node]
        common = a.keys() & b.keys()
        exact_intervals = tolerant_intervals = 0
        disagrees = [0] * len(ALPHAS)
        for edge in common:
            x, y = a[edge], b[edge]
            exact_intervals += x == y
            tolerant_intervals += len(x) == len(y) and all(abs(l - p) <= 1e-5 and abs(r - q) <= 1e-5
                                                          for (l, r), (p, q) in zip(x, y))
            for i, alpha in enumerate(ALPHAS):
                disagrees[i] += (any(l <= alpha <= r for l, r in x) != any(l <= alpha <= r for l, r in y))
        results.append(dict(node=node, original_edges=len(a), port_edges=len(b), common_edges=len(common),
                            jaccard=len(common) / len(a.keys() | b.keys()), identical_edge_ids=a.keys() == b.keys(),
                            exact_intervals=exact_intervals, tolerant_intervals=tolerant_intervals,
                            **{"disagree_" + str(a): val for a, val in zip(ALPHAS, disagrees)}))
    with (out / "A-per-node.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    return dict(points=len(results), original_mean_degree=statistics.mean(r["original_edges"] for r in results),
                port_mean_degree=statistics.mean(r["port_edges"] for r in results),
                same_edge_sets=sum(r["identical_edge_ids"] for r in results),
                mean_jaccard=statistics.mean(r["jaccard"] for r in results),
                common_edges=sum(r["common_edges"] for r in results),
                exact_intervals=sum(r["exact_intervals"] for r in results),
                tolerant_intervals=sum(r["tolerant_intervals"] for r in results),
                discordant_common_edges_by_alpha={str(a): sum(r["disagree_" + str(a)] for r in results) for a in ALPHAS})


def edge_stats(original, graph):
    ref = original[5000:]
    trial = graph[5000:]
    assert len(ref) == len(trial) == 1000
    common = [len(a.keys() & b.keys()) for a, b in zip(ref, trial)]
    union = [len(a.keys() | b.keys()) for a, b in zip(ref, trial)]
    return dict(mean_new_degree=statistics.mean(len(row) for row in trial),
                new_edge_jaccard=sum(common) / sum(union),
                mean_row_jaccard=statistics.mean(a/b if b else 1 for a,b in zip(common,union)))


def run(args):
    d = args.output
    base = d.parent
    sealed = base / "matched-small"
    fixture = base / "small"
    fixture_identity = json.loads((fixture / "identity.json").read_text())
    assert all(digest(fixture / f) == h for f, h in fixture_identity["files"].items())
    trace = d / "original-prune.txt"
    trace_identity = json.loads((d / "original-trace-identity.json").read_text())
    assert digest(trace) == trace_identity["trace_sha256"]
    identity = json.loads((sealed / "graph-identities.json").read_text())
    for relative, raw_hash in identity["graphs"].items():
        assert digest(sealed / relative) == raw_hash
    matched_reference = json.loads((sealed / "matched-results.json").read_text())
    assert digest(args.exact) == matched_reference["exact_engine_sha256"]
    _, original = read_port_layout(sealed / "original")
    reference = matched_reference["metrics"]["exact"]["original"]
    query = fixture / "report"
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", 10, "numactl", "--physcpubind=56-59", "--membind=2"]
    results = dict(reference=dict(mean_new_degree=statistics.mean(len(row) for row in original[5000:]),
                                  metrics=reference), variants={}, failures={}, driver_sha256=digest(args.driver),
                   exact_sha256=digest(args.exact), original_trace=trace_identity)
    for mode in VARIANTS:
        folder = d / mode
        folder.mkdir(exist_ok=True)
        write(d, "status", dict(state="RUNNING_INSERT_DIAGNOSIS", variant=mode,
                                completed=list(results["variants"]), errors=results["failures"]))
        result, graph = folder / "insert.json", folder / "graph"
        common = [*bind, args.driver, fixture / "compact", 10, 0, 0, "-", "insert",
                  fixture / "insert-x.bin", fixture / "insert-y.bin", query, 100, result, "-", 1, 1, graph]
        try:
            if not result.exists():
                common += [mode, trace, fixture / "x.bin", fixture / "y.bin"]
                execute(folder / "insert.log", common, env)
            replay = json.loads(result.read_text())
            for name in ("coordinates.pages", "pq.pages"):
                if digest(graph / name) != identity["graphs"]["port/" + name]:
                    raise RuntimeError("variant changed coordinates or PQ codes")
            entries, rows = read_port_layout(graph)
            if mode in ("default", "count-100"):
                for name in ("graph.pages", "index.meta"):
                    if digest(graph / name) != identity["graphs"]["port/" + name]:
                        raise RuntimeError("instrumented default changed " + name)
            if mode == "same-candidates":
                same = same_input(d, folder / "insert.json.prune.txt")
                write(d, "A-same-input", same)
            metrics = {}
            if mode == "count-100" and "default" in results["variants"]:
                metrics = results["variants"]["default"]["metrics"]
            else:
                manifest = exact_layout(folder / "exact", graph / "coordinates.pages", entries, rows)
                for a in ALPHAS:
                    jobs = folder / "jobs.txt"
                    jobs.write_text("".join(f"L{depth} DEG_on {depth} 10 0 {a}\n" for depth in DEPTHS))
                    raw = folder / f"exact-{a}.json"
                    if not raw.exists():
                        execute(folder / f"exact-{a}.log", [*bind, args.exact, manifest, query / "x.bin",
                                query / "y.bin", query / f"alpha-{a}.bin", query / f"gt-{a}.bin", "-", raw,
                                "dram", 4, 0, "exact", jobs, "-", 1], env)
                    points = json.loads(raw.read_text())
                    metrics[str(a)] = matched([dict(p, expanded=p["graphs"][0]["expanded"]) for p in points])
            changes = {a: m["expanded"] / reference[a]["expanded"] - 1 if m["expanded"] is not None else None
                       for a,m in metrics.items()}
            results["variants"][mode] = dict(**edge_stats(original, rows), metrics=metrics, delta=changes,
                                             new_zero_indegree=replay["new_zero_indegree"], io=replay["update"],
                                             passes=all(v is not None and v <= .10 for v in changes.values()))
        except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
            results["failures"][mode] = str(error)
        write(d, "insertion-diagnosis-results", results)
    write(d, "status", dict(state="INSERT_DIAGNOSIS_FINISHED", variants=list(results["variants"]),
                            errors=results["failures"]))


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    for field in ("output", "driver", "exact"):
        parse.add_argument(field, type=Path)
    run(parse.parse_args())
