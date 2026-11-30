"""Compare the two exported ACTIVE graphs through identical search engines."""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import struct

from prepare_smoke import ALPHAS, PAGE, digest
from run_smoke import execute, write


DEPTHS = (10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 100, 128, 160, 200, 256)
METHODS = ("initial", "original", "port")
R = 40
WIDTH = 324
SIDE = ("centers.bin", "emb_pq_pivots.bin", "loc_pq_pivots.bin")


def intervals(pairs):
    merged = []
    for low, high in sorted(pairs):
        if not 0 <= low <= high <= 100:
            raise RuntimeError("invalid legacy alpha interval")
        if low == high == 0:
            continue
        if merged and merged[-1][1] >= low:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    while len(merged) > 2:
        i = min(range(len(merged) - 1), key=lambda j: merged[j + 1][0] - merged[j][1])
        merged[i:i + 2] = [(merged[i][0], merged[i + 1][1])]
    return bytes(v for pair in merged for v in pair).ljust(4, b"\0")


def read_legacy(path, expected_total, expected_live):
    graph = []
    with path.open("rb") as f:
        count, = struct.unpack("<I", f.read(4))
        entries = struct.unpack(f"<{count}I", f.read(4 * count))
        for node in range(expected_total):
            actual_id, degree = struct.unpack("<II", f.read(8))
            if actual_id != node or degree > R or (node >= expected_live and degree):
                raise RuntimeError(f"unexpected original record {node}/{actual_id}/{degree}")
            row = {}
            for _ in range(degree):
                target, slots = struct.unpack("<II", f.read(8))
                if target >= expected_live or target == node or target in row or slots > 4096:
                    raise RuntimeError(f"original edge audit failed at {node}->{target}")
                row[target] = intervals(struct.iter_unpack("<BB", f.read(2 * slots)))
            if node < expected_live:
                graph.append(row)
        if f.read(1):
            raise RuntimeError("trailing original graph records")
    if not entries or any(x >= expected_live for x in entries):
        raise RuntimeError("original entry outside the committed graph")
    return entries, graph


def meta(directory, n, per, ranges, entries):
    header = struct.pack(f"<IIIIIQI{len(entries)}I", n, 512, 512, R, ranges, per, len(entries), *entries)
    (directory / "index.meta").write_bytes(header.ljust(PAGE, b"\0"))


def write_port_layout(directory, entries, graph):
    directory.mkdir(exist_ok=True)
    per = PAGE // WIDTH
    meta(directory, len(graph), per, 2, entries)
    with (directory / "graph.pages").open("wb") as f:
        for start in range(0, len(graph), per):
            page = bytearray(PAGE)
            for i, row in enumerate(graph[start:start + per]):
                offset = i * WIDTH
                struct.pack_into("<I", page, offset, len(row))
                for j, (target, ranges) in enumerate(row.items()):
                    struct.pack_into("<I4s", page, offset + 4 + 8*j, target, ranges)
            f.write(page)


def read_port_layout(path):
    header = (path / "index.meta").read_bytes()
    n, dx, dy, degree, slots, per, count = struct.unpack_from("<IIIIIQI", header)
    entries = struct.unpack_from(f"<{count}I", header, 32)
    if (dx, dy, degree, slots, per) != (512, 512, R, 2, PAGE // WIDTH):
        raise RuntimeError("unexpected packed Merge-2 layout")
    image = (path / "graph.pages").read_bytes()
    if len(image) != ((n + per - 1) // per) * PAGE:
        raise RuntimeError("invalid page-aligned graph length")
    graph = []
    for node in range(n):
        offset = (node // per) * PAGE + (node % per) * WIDTH
        degree, = struct.unpack_from("<I", image, offset)
        if degree > R:
            raise RuntimeError("degree exceeds layout")
        row = {}
        for j in range(degree):
            target, ranges = struct.unpack_from("<I4s", image, offset + 4 + 8*j)
            if target >= n or target == node or target in row or intervals(struct.iter_unpack("<BB", ranges)) != ranges:
                raise RuntimeError(f"invalid packed row at {node}")
            row[target] = ranges
        graph.append(row)
    return entries, graph


def exact_layout(folder, coordinate, entries, graph):
    folder.mkdir(exist_ok=True)
    width = 4 + R * 4
    per = PAGE // width
    meta(folder, len(graph), per, 0, entries)
    topo = folder / "graph.pages"
    ranges = folder / "ranges.bin"
    with topo.open("wb") as dst, ranges.open("wb") as side:
        for start in range(0, len(graph), per):
            page = bytearray(PAGE)
            for i, row in enumerate(graph[start:start + per]):
                struct.pack_into(f"<I{len(row)}I", page, i * width, len(row), *row)
                side.write(b"".join(row.values()).ljust(R * 4, b"\0"))
            dst.write(page)
    manifest = folder / "manifest.txt"
    manifest.write_text(f"HVS_MULTI_V1 {len(graph)} 512 512 1\n{coordinate}\n{folder}/\n"
                        f"u {folder / 'index.meta'} {topo} {ranges} 2\n", encoding="ascii")
    return manifest


def difference(initial, original, port):
    def active(ranges):
        return {a for lo, hi in struct.iter_unpack("<BB", ranges) if lo or hi
                for a in range(lo, hi + 1)}

    def stats(ids):
        if not ids:
            return dict(rows=0)
        total_left = total_right = common = different = alpha_disagreements = 0
        overlaps = []
        point_diff = [0] * len(ALPHAS)
        for node in ids:
            left, right = original[node], port[node]
            both = left.keys() & right.keys()
            total_left += len(left)
            total_right += len(right)
            common += len(both)
            union = len(left.keys() | right.keys())
            overlaps.append(len(both) / union if union else 1.)
            for edge in both:
                a, b = left[edge], right[edge]
                if a == b:
                    continue
                different += 1
                active_left, active_right = active(a), active(b)
                alpha_disagreements += len(active_left ^ active_right)
                for i, alpha in enumerate(ALPHAS):
                    point_diff[i] += ((round(100 * alpha) in active_left) !=
                                      (round(100 * alpha) in active_right))
        return dict(rows=len(ids), original_edges=total_left, port_edges=total_right, common_edges=common,
                    mean_row_jaccard=statistics.mean(overlaps),
                    aggregate_jaccard=common / (total_left + total_right - common),
                    original_edge_retention=common / total_left,
                    interval_changed_edges=different, interval_changed_fraction=different / common if common else None,
                    mean_grid_disagreements=alpha_disagreements / common if common else None,
                    discordant_common_edges_by_alpha=dict(zip(map(str, ALPHAS), point_diff)))

    a = {i for i, row in enumerate(initial) if row != original[i]}
    b = {i for i, row in enumerate(initial) if row != port[i]}
    return dict(new=stats(list(range(len(initial), len(original)))), affected_old=stats(sorted(a | b)),
                affected_old_original=len(a), affected_old_port=len(b), affected_old_both=len(a & b))


def matched(rows):
    ordered = sorted(rows, key=lambda p: p["L"])
    at100, = [p["recall"] for p in ordered if p["L"] == 100]
    for point in ordered:
        if abs(point["recall"] - .95) < 1e-12:
            return dict(expanded=point["expanded"], bracket=[point["L"]] * 2, recall_L100=at100)
    for lo, hi in zip(ordered, ordered[1:]):
        if lo["recall"] < .95 < hi["recall"]:
            mix = (.95 - lo["recall"]) / (hi["recall"] - lo["recall"])
            return dict(expanded=lo["expanded"] + mix * (hi["expanded"] - lo["expanded"]),
                        bracket=[lo["L"], hi["L"]], recall_L100=at100)
    return dict(expanded=None, bracket=None, recall_L100=at100, min_recall=ordered[0]["recall"],
                max_recall=max(p["recall"] for p in ordered))


def fixed_grid(args, out, fixture, driver, env, bind):
    final = out / "port"
    replay = out / "port-replay.json"
    if not replay.exists():
        execute(out / "port-replay.log", [*bind, driver, fixture / "compact", 10, 0, 0, "-", "insert",
                fixture / "insert-x.bin", fixture / "insert-y.bin", fixture / "report", 100, replay, "-", 1, 1,
                final], env)
    for name in SIDE:
        shutil.copyfile(fixture / "compact" / name, final / name)
    rerun = json.loads(replay.read_text())
    initial = json.loads((fixture.parent / "active-insert.json").read_text())
    for name in ("topology", "coordinates", "pq"):
        for direction in ("read", "write"):
            key = name + "_" + direction + "_pages"
            if rerun["update"][key] != initial["update"][key]:
                raise RuntimeError(f"page-counter instrumentation changed {key}")
    if [p["recall"] for p in rerun["query"]] != [p["recall"] for p in initial["query"]]:
        raise RuntimeError("port export changed the archived L=100 recall")
    output = out / "original"
    fixture_id = json.loads((fixture / "identity.json").read_text())
    original_entries, original = read_legacy(out / "original-final.legacy", fixture_id["nodes"], fixture_id["final"])
    write_port_layout(output, original_entries, original)
    for name in (*SIDE, "coordinates.pages", "pq.pages"):
        dest = output / name
        if not dest.exists():
            dest.hardlink_to(final / name) if hasattr(dest, "hardlink_to") else os.link(final / name, dest)
    initial_entries, initial = read_port_layout(fixture / "compact")
    port_entries, port = read_port_layout(final)
    write(out, "edge-difference", difference(initial, original, port))
    queries = out / "initial-query"
    queries.mkdir(exist_ok=True)
    src = fixture / "report"
    for name, file in [(f"gt-{a}.bin", f"gt-before-{a}.bin") for a in ALPHAS] + [
            (name, name) for name in ("x.bin", "y.bin", *(f"alpha-{x}.bin" for x in ALPHAS))]:
        if not (queries / name).exists():
            os.link(src / file, queries / name)
    groups = {
        "initial": (fixture / "compact", queries, initial_entries, initial),
        "original": (output, src, original_entries, original),
        "port": (final, src, port_entries, port),
    }
    summary = {"exact": {}, "pq": {}}
    for name, (layout, query, entries, graph) in groups.items():
        write(out, "status", dict(state="MATCHED_SWEEP", graph=name))
        manifest = exact_layout(out / f"exact-{name}", layout / "coordinates.pages", entries, graph)
        pq = out / f"pq-{name}.json"
        if not pq.exists():
            execute(out / f"pq-{name}.log", [*bind, driver, layout, 0, 0, 0, "-", "static", "-", "-",
                    query, ",".join(map(str, DEPTHS)), pq, "-", 1, 0], env)
        points = json.loads(pq.read_text())["query"]
        summary["pq"][name] = {str(a): matched([p for p in points if p["alpha"] == a]) for a in ALPHAS}
        summary["exact"][name] = {}
        for a in ALPHAS:
            jobs = out / f"jobs-{a}.txt"
            jobs.write_text("".join(f"L{depth} DEG_on {depth} 10 0 {a}\n" for depth in DEPTHS), encoding="ascii")
            raw = out / f"exact-{name}-{a}.json"
            if not raw.exists():
                execute(out / f"exact-{name}-{a}.log", [*bind, args.exact, manifest, query / "x.bin",
                        query / "y.bin", query / f"alpha-{a}.bin", query / f"gt-{a}.bin", "-", raw, "dram", 4,
                        0, "exact", jobs, "-", 1], env)
            points = json.loads(raw.read_text())
            summary["exact"][name][str(a)] = matched([dict(p, expanded=p["graphs"][0]["expanded"]) for p in points])
    return summary


def run(args):
    out, fixture, driver = args.output, args.fixture, args.driver
    seal = json.loads((out / "original-identity.json").read_text())
    if digest(out / "original-final.legacy") != seal["graph_sha256"]:
        raise RuntimeError("original final export changed")
    write(out, "frozen-grid", dict(depths=DEPTHS, alphas=ALPHAS, target=.95, same_L=100))
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", 10, "numactl", "--physcpubind=56-59", "--membind=2"]
    summary = fixed_grid(args, out, fixture, driver, env, bind)
    changes = {}
    for engine, groups in summary.items():
        changes[engine] = {}
        for a in map(str, ALPHAS):
            reference, port = (groups[name][a]["expanded"] for name in ("original", "port"))
            changes[engine][a] = port / reference - 1 if reference is not None and port is not None else None
    passed = all(value is not None and value <= .10 for group in changes.values() for value in group.values())
    write(out, "matched-results", dict(metrics=summary, changes=changes, passed=passed, limit=.10,
                                      driver_sha256=digest(driver), exact_engine_sha256=digest(args.exact)))
    write(out, "status", dict(state="INSERT_MATCHED_GATE_PASSED" if passed else "STOPPED_MATCHED_RECALL_GATE",
                             changes=changes))
    if not passed:
        raise RuntimeError("same-engine matched-recall insertion gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for p in ("output", "fixture", "driver", "exact"):
        parser.add_argument(p, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        path = args.output / "status.json"
        if not path.exists() or not json.loads(path.read_text()).get("state", "").startswith("STOPPED_"):
            write(args.output, "status", dict(state="STOPPED_MATCHED_GATE", reason=str(error)))
        raise
