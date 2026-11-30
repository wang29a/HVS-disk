"""Run the baseline, fixed PQ cache checks and the 100K DRAM gate in order."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from prepare_smoke import digest, matrix, pack_graph, query_set, write_matrix, write_pages
from run_matched_gate import SIDE, read_port_layout
from run_native_backlinks import evaluate
from run_smoke import execute, write


LARGE_DEPTHS = (16, 24, 32, 48, 64, 96, 100, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)

def progress(root, stage, note):
    with (root / "PROGRESS.md").open("a", encoding="utf-8") as stream:
        stream.write("\n## {} PT · {}\n\n{}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), stage, note))


def followup(args):
    out = args.output
    base = out.parent
    small = base / "small"
    deletion = args.deletion_gate or base / "delete-gate"
    deletion_state = json.loads((deletion / "status.json").read_text())["state"]
    if deletion_state != "CA_PFR_DELETE_PASSED":
        write(out, "status", dict(state="WAITING_FOR_CA_PFR_GATE", deletion_state=deletion_state))
        return
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", "10", "numactl", "--physcpubind=56-59", "--membind=2"]
    run = [*bind, args.driver]

    def insert(name, fixture, query, angle, x, y, hot="-", budget=0):
        folder = out / name
        report = out / (name + ".json")
        if not report.exists():
            execute(out / (name + ".log"), [*run, fixture, angle, 0, budget, hot, "insert", x, y, query,
                     100, report, "-", 1, 1, folder], env)
        result = json.loads(report.read_text())
        assert result["new_zero_indegree"] == 0
        return folder, result

    write(out, "status", dict(state="BASELINE_STRUCTURAL_VALIDATION"))
    _, baseline_insert = insert("baseline-insert", small / "compact", small / "report", 0,
                                small / "insert-x.bin", small / "insert-y.bin")
    # Each selected new edge proposes one reverse re-prune. This count catches
    # accidental fallback to the previous append-if-not-full rule.
    assert baseline_insert["update"]["backlink_prune_calls"] > baseline_insert["points"]
    if not (out / "baseline-delete.json").exists():
        execute(out / "baseline-delete.log", [*run, deletion / "initial", 0, 0, 0, "-", "delete",
                deletion / "delete.bin", "-", deletion / "live-query-original-ids", 100, out / "baseline-delete.json",
                "-", 1, 1, out / "baseline-delete"], env)
        baseline_delete = json.loads((out / "baseline-delete.json").read_text())
        progress(base, "DEG/NRBR 基线结构验证",
                 "插入 {} 点并执行 {} 次反向重剪；删除 {} 点。新增零入度分别为 {}、{}。".format(
                     baseline_insert["points"], baseline_insert["update"]["backlink_prune_calls"],
                     baseline_delete["points"], baseline_insert["new_zero_indegree"], baseline_delete["new_zero_indegree"]))
    write(out, "status", dict(state="PQ_CACHE_VALIDATION"))
    order = out / "tune-hot-ids.u32"
    if not order.exists():
        execute(out / "cache-rank.log", [*run, small / "compact", 10, 0, 0, "-", "static", "-", "-",
                small / "tune", 100, out / "cache-rank.json", order, 1, 0], env)
    if sorted(np.fromfile(order, dtype="<u4").tolist()) != list(range(5000)):
        raise RuntimeError("ranking contains duplicate, missing or non-initial IDs")
    layouts, modes = {}, {}
    for budget in (0, 5, 20):
        key = str(budget)
        layouts[key], modes[key] = insert("cache-" + key, small / "compact", small / "report", 10,
                                        small / "insert-x.bin", small / "insert-y.bin", order, budget)
    keys = ("index.meta", "graph.pages", "coordinates.pages", "pq.pages")
    prior = base / "native-backlinks-dot/off"
    if any(digest(layouts["0"] / k) != digest(prior / k) for k in keys):
        raise RuntimeError("cache validation binary changed the insertion control")
    for budget in (5, 20):
        key = str(budget)
        correct = int(5000 * 128 * budget / 100) // 132 * 132
        if modes[key]["update"]["pq_cache_bytes"] != correct:
            raise RuntimeError("cache budget accounting mismatch")
        if any(digest(layouts[key] / k) != digest(layouts["0"] / k) for k in keys):
            raise RuntimeError("cache changed update output")
        for arm,row in zip(modes["0"]["query"], modes[key]["query"]):
            if any(arm[k] != row[k] for k in ("alpha", "L", "recall", "expanded", "result_hash")):
                raise RuntimeError("cache changed reported query results")
    counts = {k: sum(row["pq_read_pages"] for row in modes[k]["query"]) for k in modes}
    write(out, "cache-results", dict(modes=modes, order_sha256=digest(order), query_pq_read_pages=counts))
    progress(base, "PQ 缓存验证",
             "三档输出图、向量和 PQ 逐字节一致，逐查询 top-10、距离和展开数的哈希一致。0%、5%、20% 实际缓存分别为 {} B；更新 PQ 读页分别为 {}。".format(
                 " / ".join(str(modes[k]["update"]["pq_cache_bytes"]) for k in ("0","5","20")),
                 " / ".join(str(modes[k]["update"]["pq_read_pages"]) for k in ("0","5","20"))))

    write(out, "status", dict(state="PREPARING_100K"))
    if shutil.disk_usage(out).free < 5 * 2**30:
        raise RuntimeError("not enough PMEM for the 100K output and temporary workspace")
    g2 = args.g2
    initial, full, query = (out / dirname for dirname in ("g2-initial", "g2-full", "g2-report"))
    initial.mkdir()
    full.mkdir()
    x, y = (matrix(g2 / f"base-{s}.bin", "<f4") for s in ("img", "text"))
    assert x.shape == y.shape == (100000, 512)
    for label, root, x_part, y_part in (("initial", initial, x[:90000], y[:90000]), ("full", full, x, y)):
        source = g2 / label
        pack_graph(source / "float-graph.bin", source / "full.meta", root, out/f"g2-{label}.legacy",
                   x_part, y_part, False)
        write_pages(root / "coordinates.pages", np.concatenate((x_part, y_part), axis=1))
        for name in SIDE:
            os.link(small / "compact" / name, root / name)
    c = [matrix(g2 / "exact" / (space + "_pq_compressed.bin"), "u1") for space in ("emb", "loc")]
    assert all(a.shape == (90000,64) for a in c)
    write_pages(initial / "pq.pages", np.concatenate(c, axis=1))
    for axis, vectors in (("x", x), ("y", y)):
        write_matrix(out / f"g2-insert-{axis}.bin", vectors[90000:])
    query_input = out / "g2-query-input"
    query_input.mkdir()
    for axis, space in (("x","img"), ("y","text")):
        os.link(small / "report" / (axis + ".bin"), query_input / f"query_{space}_emb.fvecs")
    query_set(query, query_input, np.arange(500), x, y, 90000, 100000)
    for axis in ("x","y"):
        assert digest(query / f"{axis}.bin") == digest(small / "report" / f"{axis}.bin")
    write(out, "g2-identity", dict(vectors_sha256={s:digest(g2 / f"base-{s}.bin") for s in ("img","text")},
                                  source_graphs_sha256={s:digest(g2 / s / "float-graph.bin") for s in ("initial","full")},
                                  query_ids_sha256=json.loads((small / "identity.json").read_text())["report_ids_sha256"],
                                  depths=LARGE_DEPTHS))
    write(out, "status", dict(state="INSERTING_100K", inserts=10000))
    updated, insert_result = insert("g2-updated", initial, query, 10, out / "g2-insert-x.bin", out / "g2-insert-y.bin")
    assert insert_result["final_allocated"] == 100000
    assert digest(updated/"coordinates.pages") == digest(full/"coordinates.pages")
    os.link(updated / "pq.pages", full / "pq.pages")
    for name in SIDE:
        os.link(small / "compact" / name, updated / name)
    results = {}
    for label, graph in (("full", full), ("updated", updated)):
        write(out, "status", dict(state="QUERY_100K", graph=label))
        fol = out / ("eval-g2-" + label)
        fol.mkdir()
        ent, rows = read_port_layout(graph)
        results[label] = evaluate(fol, args, graph, query, env, bind, ent, rows, LARGE_DEPTHS)
    changes = {engine: {alpha: row["expanded"] / results["full"][engine][alpha]["expanded"] - 1
                        if row["expanded"] is not None and results["full"][engine][alpha]["expanded"] is not None
                        else None for alpha,row in rows.items()} for engine, rows in results["updated"].items()}
    passed = all(v is not None and v <= .15 for v in changes["exact"].values())
    write(out, "g2-results", dict(metrics=results, changes=changes, gate_passed=passed, gate_engine="exact",
                                 insertion=insert_result))
    write(out, "status", dict(state="ALL_DRAM_GATES_COMPLETE" if passed else "STOPPED_100K_QUALITY"))
    progress(base, "10 万点 DRAM 门槛",
             "更新与结构审计完成。精确导航的五档相对增幅为 {}。门槛{}。".format(
                 " / ".join("{:+.2%}".format(value) if value is not None else "未夹住"
                            for value in changes["exact"].values()),
                 "通过" if passed else "未通过"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for stem in ("output","driver","exact","g2"):
        parser.add_argument(stem, type=Path)
    parser.add_argument("--deletion-gate", type=Path)
    args = parser.parse_args()
    try:
        followup(args)
    except Exception as error:
        write(args.output, "status", dict(state="STOPPED_FOLLOWUP_ERROR", reason=str(error)))
        raise
