"""Replay the frozen replacement trace and evaluate the rebuilt reference in DRAM."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, pack_graph, write_matrix
from prepare_steady_quality import ARCHIVE, BASE, BATCH, ROUNDS
from run_smoke import execute, write

DENSE = ARCHIVE / "measurements/pq-update-round5-20261129"
FIXTURE = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/delete-gate-aligned")
BIND = ["numactl", "--physcpubind=56-63", "--membind=2"]
METHODS = ("G1", "G3-final")
DEPTH_CHECKPOINTS = {0, 10, 20, 25, 30, 40, 50}


def state(args, name, **detail):
    write(args.output, "status", dict(state=name, **detail))
    with (args.output / "PROGRESS.md").open("a", encoding="utf-8") as log:
        print("- {} {} {}".format(datetime.now().astimezone().isoformat(timespec="seconds"),
                                  name, json.dumps(detail, ensure_ascii=False)), file=log)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def stage_initial(args):
    image = args.work / "initial"
    image.mkdir()
    links = {
        "graph.pages": ARCHIVE / "delete-initial/off/graph.pages",
        "index.meta": ARCHIVE / "delete-initial/off/index.meta",
        "coordinates.pages": ARCHIVE / "shared/xy.pages",
        "pq.pages": DENSE / "delete-dense/pq.pages",
        "positions.u32": DENSE / "delete-dense/positions.u32",
        "centers.bin": ARCHIVE / "delete-centers.bin",
        "center.sum": DENSE / "seed-delete.sum",
    }
    for axis in ("emb", "loc"):
        name = axis + "_pq_pivots.bin"
        links[name] = ARCHIVE / "shared" / name
    expected = json.loads((DENSE / "delete-dense/identity.json").read_text())
    history = json.loads((ARCHIVE / "identity.json").read_text())
    center = json.loads((DENSE / "inputs.json").read_text())["seed-delete.sum"]
    if (digest(links["center.sum"]) != center["sha256"] or
            history["source"]["files"]["xy.pages"]["sha256"] != center["coordinates_sha256"]):
        raise RuntimeError("initial center identity mismatch")
    for name, key in (("graph.pages", "topology_sha256"), ("pq.pages", "reordered_pq_sha256"),
                      ("positions.u32", "mapping_sha256")):
        if digest(links[name]) != expected[key]:
            raise RuntimeError("initial BFS identity mismatch: " + name)
    for name in ("coordinates.pages", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
        original = "xy.pages" if name == "coordinates.pages" else name
        if digest(links[name]) != history["source"]["files"][original]["sha256"]:
            raise RuntimeError("initial file hash mismatch: " + name)
    for name, target in links.items():
        # The DRAM PageStore loads a private image and never opens the source for writing.
        (image / name).symlink_to(target)
    return image


def query_steps(root, step):
    q = root / "queries" / ("q-%02d" % step)
    yield "{} query {} 100 0.5".format(step, q)
    if step in DEPTH_CHECKPOINTS:
        for alpha in ALPHAS if step in {0, 25, 50} else (0.5,):
            yield "{} query95 {} {}".format(step, q, alpha)


def build_plan(args, method):
    text = ["0 audit {} -".format(BASE), *query_steps(args.ram, 0)]
    for step in range(1, ROUNDS+1):
        x, y = [args.ram / ("%s-%02d.bin" % (axis, step)) for axis in ("x", "y")]
        text += ["{} insert {} {}".format(step, x, y),
                 "{} delete {} -".format(step, args.ram / ("delete-%02d.bin" % step))]
        if step % 5 == 0:
            if method != "G1":
                text += ["{} refresh 3 -".format(step), "{} repack - -".format(step)]
            text += ["{} audit {} -".format(step, BASE), *query_steps(args.ram, step)]
    return text


def run_driver(args, method, image, plan, capacity, *, export=None, pilot=False):
    options = ["--dram", "--steady-quality", "--uniform-update-simd", "--l-ins", 100,
               "--max-points", capacity, "--pq-page-kib", 4,
               "--merge-threads", 8, "--insert-threads", 8, "--query-threads", 8,
               "--report-delete-indegree", "--insert-batch-writes",
               "--repair-parallel-plan", "--repair-batch-writes"]
    if (image / "positions.u32").exists():
        options += ["--pq-order", image / "positions.u32"]
    if (image / "center.sum").exists():
        options += ["--center-state", image / "center.sum"]
    if (image / "tags.u64").exists():
        options += ["--tags-in", image / "tags.u64"]
    active = method.startswith("G3")
    if active:
        options += ["--deferred-backlinks", 1, "--repair-expand-deleted-only",
                    "--repair-batch-reads", "--repair-entry-reuse"]
    if method == "G3-lite":
        options.append("--repair-skip-incoming")
    if export:
        options += ["--steady-pq-export", export]
    label = ("pilot-" if pilot else "") + method
    path = args.output / (label + ".plan")
    path.write_text("\n".join(plan) + "\n", encoding="ascii")
    raw = args.output / (label + ".jsonl")
    execute(args.output / (label + ".log"), BIND + [
        args.driver, "--ssd-replay", image, 10 if active else 0, 0, 0, "-",
        path, "-", raw, 0, *options], os.environ)
    return rows(raw)


def layout_pq(image, codes, tags=None):
    target = image / "pq.pages"
    with target.open("wb") as stream:
        for i in range(0, len(codes), 16384):
            np.ascontiguousarray(codes[i:i+16384]).tofile(stream)
        stream.write(bytes((-len(codes)) % 32 * 128))
    if tags is not None:
        np.asarray(tags, dtype="<u8").tofile(image / "tags.u64")


def pilot(args):
    state(args, "PREFLIGHT")
    work = args.work / "pilot"
    shutil.copytree(FIXTURE / "initial", work)
    n = struct.unpack("<I", (work / "index.meta").read_bytes()[:4])[0]
    # Convert the initial 8 KiB PQ fixture to a dense mapping over 4 KiB pages.
    codes = np.fromfile(work / "pq.pages", dtype="u1").reshape(-1,128)[:n]
    layout_pq(work, codes)
    np.arange(n, dtype="<u4").tofile(work / "positions.u32")
    for axis in ("x", "y"):
        v = matrix(args.ram / ("%s-01.bin" % axis), "<f4")[:120]
        write_matrix(work / (axis + ".bin"), v)
    victims = np.concatenate((matrix(FIXTURE / "delete.bin", "<u4").ravel()[:90],
                              np.arange(n, n+30, dtype="<u4")))
    ids = work / "delete.bin"
    write_matrix(ids, victims.reshape(-1,1))
    probe = FIXTURE / "live-query-original-ids"
    steps = ["0 audit {} -".format(n),
             *["0 query95 {} {}".format(probe, alpha) for alpha in ALPHAS],
             "1 insert {} {}".format(work / "x.bin", work / "y.bin"),
             "1 delete {} -".format(ids),
             "1 audit {} -".format(n)]
    for method in METHODS:
        end = list(steps)
        if method == "G3-final":
            end += ["1 refresh 3 -", "1 query {} 100 0.5".format(probe),
                    "1 repack - -", "1 query {} 100 0.5".format(probe),
                    "1 audit {} -".format(n)]
        end += ["1 query95 {} {}".format(probe, alpha) for alpha in ALPHAS]
        result = run_driver(args, method, work, end, n+120, pilot=True)
        for step in (0, 1):
            for alpha in ALPHAS:
                sweep = [r for r in result if r["phase"] == "query" and r["batch"] == step and
                         r["alpha"] == alpha and "minimum_legal_depth" in r]
                if not sweep or sweep[0]["L"] != sweep[0]["minimum_legal_depth"]:
                    raise RuntimeError("pilot did not measure the legal minimum L")
                if any(r["L"] < sweep[0]["L"] for r in sweep):
                    raise RuntimeError("pilot attempted a search below the legal minimum L")
        if method == "G3-final":
            queries = [r for r in result if r["phase"] == "query" and "minimum_legal_depth" not in r]
            if (len(queries) != 2 or queries[0]["result_hash"] != queries[1]["result_hash"] or
                not all(r["incoming_checked"] for r in result if r["phase"] == "quality_audit")):
                raise RuntimeError("DRAM repack or incoming-table preflight failed")
    state(args, "PREFLIGHT_PASSED")


def rebuild(args, image, snapshot):
    state(args, "REBUILDING")
    builder = ARCHIVE / "archived-B1/build-B"
    identity = json.loads((ARCHIVE / "identity.json").read_text())
    if digest(builder) != identity["full_graph"]["signature"]["binary"]:
        raise RuntimeError("frozen B constructor identity changed")
    root = args.work / "rebuild"
    root.mkdir()
    for axis in ("x", "y"):
        (root / (axis + ".bin")).symlink_to(args.ram / "rebuild" / (axis + ".bin"))
    raw = root / "float"
    raw.mkdir()
    env = dict(os.environ, HVS_SOURCE_ONLY="1", HVS_FULL_ONLY="1", OPENBLAS_NUM_THREADS="1")
    execute(args.output / "rebuild-construct.log", BIND + [
        builder, "dual", root / "x.bin", root / "y.bin", BASE, 512, 512, 8, raw], env)
    stats = json.loads((raw / "reverse-insert-stats.json").read_text())
    if stats["reverse_always_prune"] != 1 or stats["B_reprunes"] != stats["reverse_targets"]:
        raise RuntimeError("rebuild did not use the frozen B policy")
    reference = root / "image"
    reference.mkdir()
    pack_graph(raw / "float-graph.bin", raw / "full.meta", reference, Path(os.devnull), None, None)
    coords = tuple(matrix(root / (axis + ".bin"), "<f4") for axis in ("x", "y"))
    with (reference / "coordinates.pages").open("wb") as stream:
        for i in range(0, BASE, 8192):
            np.concatenate([axis[i:i+8192] for axis in coords], axis=1).tofile(stream)
    center = np.concatenate([np.mean(axis, axis=0, dtype="f8") for axis in coords]).astype("<f4")
    write_matrix(reference / "centers.bin", center.reshape(1,-1))
    for axis in ("emb", "loc"):
        name = axis + "_pq_pivots.bin"
        (reference / name).symlink_to(image / name)
    live = matrix(args.ram / "final-live-tags.bin", "<u4").ravel()
    tags = np.fromfile(snapshot / "tags.u64", dtype="<u8")
    pos = np.fromfile(snapshot / "positions.u32", dtype="<u4")
    n = BASE + ROUNDS*BATCH
    if len(tags) != n or len(pos) != n or len(np.unique(tags)) != n or max(tags) >= n:
        raise RuntimeError("G3 final PQ tag mapping is not a bijection")
    base = np.memmap(snapshot / "pq.pages", mode="r", dtype="u1").reshape(-1,128)
    if max(pos) >= len(base) or len(np.unique(pos)) != n:
        raise RuntimeError("G3 final PQ position mapping is not a bijection")
    position_of_tag = np.empty(len(tags), dtype="<u4")
    position_of_tag[tags] = pos
    layout_pq(reference, base[position_of_tag[live]], tags=live)
    np.arange(BASE, dtype="<u4").tofile(reference / "positions.u32")
    # The rebuilt graph uses its own BFS PQ layout, with the same code bytes per tag.
    state(args, "REBUILD_QUERY")
    result = run_driver(args, "Rebuilt", reference, [
        "50 repack - -", "50 audit {} -".format(BASE), *query_steps(args.ram, 50)], BASE)
    write(args.output, "rebuild-identity", dict(
        constructor=digest(builder), edges=digest(reference / "graph.pages"), live_tags=digest(reference / "tags.u64"),
        reverse_insert_stats=stats, reused_initial_codebook=True))
    return result


def matched(points):
    points = sorted({r["L"]: r for r in points}.values(), key=lambda r: r["L"])
    minimum = points[0]["minimum_legal_depth"]
    if points[0]["L"] != minimum:
        raise RuntimeError("depth sweep is missing the measured legal minimum")
    prev = None
    for row in points:
        if row["recall"] >= .95:
            p = row["pq_read_pages"] / row["queries"]
            if prev is None or row["recall"] == .95:
                return dict(l95=row["L"], l_upper=row["L"], pq_pages=p, recall_max=row["recall"],
                            minimum_legal_depth=minimum, recall_at_minimum=points[0]["recall"],
                            method_95="minimum_reached" if prev is None else "measured")
            low = prev["pq_read_pages"] / prev["queries"]
            frac = (.95 - prev["recall"]) / (row["recall"] - prev["recall"])
            return dict(l95=prev["L"] + frac*(row["L"]-prev["L"]), l_upper=row["L"],
                        pq_pages=low + frac*(p-low), recall_max=row["recall"],
                        minimum_legal_depth=minimum, recall_at_minimum=points[0]["recall"],
                        method_95="interpolated")
        prev = row
    return dict(l95=None, l_upper=None, pq_pages=None, recall_max=max(r["recall"] for r in points),
                minimum_legal_depth=minimum, recall_at_minimum=points[0]["recall"], method_95="unreached")


def csv_write(path, records):
    with path.open("w", newline="", encoding="utf-8") as output:
        w = csv.DictWriter(output, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def report(args, datasets):
    structures, matches, timings = [], [], []
    for method, data in datasets.items():
        for step in ([50] if method == "Rebuilt" else range(0, ROUNDS+1, 5)):
            a, = [r for r in data if r["phase"] == "quality_audit" and r["batch"] == step]
            nominal, = [r for r in data if r["phase"] == "query" and r["batch"] == step and
                        r["alpha"] == 0.5 and r["L"] == 100 and "minimum_legal_depth" not in r]
            zeros = sum(r["new_zero_indegree"] for r in data if r["phase"] == "zero_delta" and
                        r["op"] == "delete" and step-5 < r["batch"] <= step)
            structures.append(dict(method=method, round=step, recall_L100=nominal["recall"],
                 unreachable=a["unreachable_live"], zero_live=a["zero_indegree_live"], new_zero_delete_5rounds=zeros,
                 stale_edges=a["stale_edges"], mean_out_degree=a["edges"]/a["live"], incoming_checked=a["incoming_checked"]))
            if step not in DEPTH_CHECKPOINTS:
                continue
            for alpha in ALPHAS if step in {0,25,50} else (0.5,):
                search = [r for r in data if r["phase"] == "query" and r["batch"] == step and
                          r["alpha"] == alpha and "minimum_legal_depth" in r]
                matches.append(dict(method=method, round=step, alpha=alpha, **matched(search)))
        for row in data:
            phase = row["phase"]
            if phase in {"insert", "delete", "refresh", "repack"}:
                timings.append(dict(method=method, round=row["batch"], phase=phase,
                                    seconds=row.get("seconds", row.get("backlink_refresh_ns",0)/1e9)))
    csv_write(args.output / "quality.csv", structures)
    csv_write(args.output / "matched95.csv", matches)
    csv_write(args.output / "dram-time-reference.csv", timings)
    subprocess.run(["Rscript", str(Path(__file__).with_name("plot_steady_quality.R")), str(args.output)], check=True)
    final = {r["alpha"]: r for r in matches if r["method"] == "Rebuilt"}
    trajectory = json.loads((args.output / "trajectory.json").read_text())
    fraction = 1 - trajectory["initial_points_still_live"]/BASE
    lines = ["# 持续更新下的图质量 · Laion 200 万", "",
             "冻结轨迹共 50 轮，累计插入和删除各 100 万。初始点实际被替换 **{:.2%}**。".format(fraction),
             "每轮先插入后删除，G3-final 每 5 轮合并后刷新并重排。使用既有 500 条报告查询、固定码本，真值随存活集重算。", "",
             "95% 指标在包围目标的实测 L 间内插。上端 L 是实测达到门槛的取值。DRAM PQ 页为执行器逻辑页读取。", "",
             "| 图 | 轮 | α | L95 | 上端 L | PQ 页/查询 | 末轮 L 比重建 | 末轮 PQ 页比重建 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in matches:
        if row["round"] not in {0,25,50}:
            continue
        ref = final[row["alpha"]]
        def delta(field):
            return "{:+.2%}".format(row[field]/ref[field]-1) if (
                row["round"] == 50 and row["method"] != "Rebuilt" and row[field] is not None and ref[field]) else "—"
        depth = "{:.2f}".format(row["l95"]) if row["l95"] is not None else "未达到（{:.2%}）".format(row["recall_max"])
        if row["method_95"] == "minimum_reached":
            depth += "（最小深度即已达到，实测 {:.2%}）".format(row["recall_at_minimum"])
        pages = "{:.2f}".format(row["pq_pages"]) if row["pq_pages"] is not None else "—"
        lines.append("| {method} | {round} | {alpha} | {depth} | {upper} | {pages} | {dl} | {dp} |".format(
            depth=depth, upper=row["l_upper"] or "—", pages=pages, dl=delta("l95"), dp=delta("pq_pages"),
            method=row["method"], round=row["round"], alpha=row["alpha"]))
    lines += ["", "## 不可达趋势", ""]
    for method in METHODS:
        seq = [r["unreachable"] for r in structures if r["method"] == method]
        rebuilt, = [r["unreachable"] for r in structures if r["method"] == "Rebuilt"]
        lines.append("{} 从 {} 到 {}，各检查点范围 {}–{}，末轮重建图为 {}。".format(
            method, seq[0], seq[-1], min(seq), max(seq), rebuilt))
    lines += ["", "插入阶段均通过新增零入度门槛。删除阶段新增零入度按每五轮累计，另保留每轮原始值。",
              "G3-lite 和重训码本属于可选项，本批未测。", "",
              "图见 quality-curves.pdf / quality-curves.png，原始数据见 quality.csv、matched95.csv 及各组 JSONL。"]
    (args.output / "STEADY-QUALITY-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    verify = json.loads((args.output / "input-identity.json").read_text())["truth_and_inserts"]
    trace = json.loads((args.output / "trajectory.json").read_text())
    for file, want in dict(verify, **trace["sha256"]).items():
        if digest(args.ram / file) != want:
            raise RuntimeError("frozen round input changed: " + file)
    args.work.mkdir(exist_ok=False)
    image = stage_initial(args)
    pilot(args)
    proof = dict(driver=digest(args.driver), initial_graph=digest(image/"graph.pages"),
                 trajectory=digest(args.output/"trajectory.json"),
                 inputs=digest(args.output/"input-identity.json"))
    write(args.output, "manifest", proof)
    datasets = {}
    snapshot = args.work / "g3-final-pq"
    for method in METHODS:
        state(args, "RUNNING", method=method, rounds=ROUNDS)
        data = run_driver(args, method, image, build_plan(args, method), BASE + BATCH * ROUNDS,
                          export=snapshot if method == "G3-final" else None)
        progress = [r for r in data if r["phase"] == "quality_audit"]
        if len(progress) != 11 or progress[-1]["allocated"] != BASE+BATCH*ROUNDS:
            raise RuntimeError("incomplete quality trajectory: " + method)
        datasets[method] = data
        state(args, "METHOD_COMPLETE", method=method)
    datasets["Rebuilt"] = rebuild(args, image, snapshot)
    report(args, datasets)
    state(args, "COMPLETE", report=str(args.output / "STEADY-QUALITY-REPORT.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("output", "ram", "driver"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--work", type=Path, required=True)
    opts = parser.parse_args()
    try:
        run(opts)
    except Exception as error:
        candidates = [p for p in opts.output.glob("*.jsonl") if p.stat().st_size]
        last = []
        if candidates:
            raw = max(candidates, key=lambda p:p.stat().st_mtime)
            last = [dict(file=raw.name, phase=r["phase"], batch=r.get("batch"),
                         new_zero_indegree=r.get("new_zero_indegree")) for r in rows(raw)[-3:]]
        state(opts, "STOPPED", error=str(error), last_rows=last)
        raise
