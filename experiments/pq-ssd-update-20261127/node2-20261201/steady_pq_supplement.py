"""Collect steady-state PQ counts and compare two layouts of the same replayed G1 graph."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

import prepare_full_steady as prep
import run_steady_quality as steady
from prepare_smoke import ALPHAS, digest, matrix
from run_smoke import write

EXTRA_ROUNDS = (30, 35, 40, 45)
CPUSET = "0,2,4,6,8,10,12,14"


def read_finished_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def at_target(rows):
    rows = sorted({r["L"]: r for r in rows}.values(), key=lambda r: r["L"])
    summary = steady.matched(rows)
    previous = None
    codes = None
    for point in rows:
        if point["recall"] >= .95:
            high = point["distance_pairs"]/point["queries"]
            if previous is None or point["recall"] == .95:
                codes = high
            else:
                low = previous["distance_pairs"]/previous["queries"]
                w = (.95-previous["recall"])/(point["recall"]-previous["recall"])
                codes = low + w*(high-low)
            break
        previous = point
    return dict(L95=summary["l95"], pq_codes=codes, pq_pages=summary["pq_pages"],
                method_95=summary["method_95"], recall_max=summary["recall_max"])


def sweep_rows(events):
    result = defaultdict(list)
    for row in events:
        if row["phase"] == "query" and "minimum_legal_depth" in row:
            result[row["batch"], row["alpha"]].append(row)
    return result


def values(label, events, completed_checkpoints=None):
    rows = sweep_rows(events)
    for (step, alpha), sweep in sorted(rows.items()):
        if completed_checkpoints is not None and step not in completed_checkpoints:
            continue
        if not any(p["recall"] >= .95 or p["L"] == 4096 for p in sweep):
            # Another query measurement may arrive at the same checkpoint.
            continue
        yield dict(method=label, round=step, alpha=alpha, **at_target(sweep))


def csv_atomic(path, rows):
    if not rows:
        return
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def collect(primary, out):
    data = []
    for method in ("G1", "G3-final", "Rebuilt"):
        log = primary / f"{method}.jsonl"
        if log.is_file():
            data.extend(values(method, read_finished_lines(log)))
    csv_atomic(out / "primary-matched95-pq-codes.csv", data)
    return data


def extra_truth(campaign, out):
    if (out / "extra-truth-identity.json").is_file():
        for name, sha in prep.load(out / "extra-truth-identity.json").items():
            prep.verify(out / name, sha)
        return
    root = campaign / "inputs"
    trace = prep.load(root / "trajectory.json")
    identity = prep.load(root / "input-identity.json")
    shared = Path.home() / "node3-pmem-backup-20261201/data/pmem2/wz-laion-full-20261119/shared"
    coord = prep.verify(shared / "xy.pages", identity["canonical_coordinates"])
    source, death = [
        matrix(prep.verify(root / filename, trace["sha256"][filename]), dtype).ravel()
        for filename, dtype in (("tag-to-ln-row.bin", "<u4"), ("death-round.bin", "<u2"))
    ]
    coords = np.memmap(coord, mode="r", dtype="<f4", shape=(prep.UNIVERSE, 1024))
    steps = (0, *EXTRA_ROUNDS)
    live = {step: np.flatnonzero(death[:prep.BASE+step*prep.BATCH] > step).astype("<u4")
            for step in steps}
    if any(len(tags) != prep.BASE for tags in live.values()):
        raise RuntimeError("frozen checkpoint live set changed")
    prep.WEIGH_ALL = set(steps)
    prep.exact_truth(out, shared, coords, source, live)
    for step in EXTRA_ROUNDS:
        name = "queries/q-{:02d}/gt-0.5.bin".format(step)
        if digest(out / name) != identity["truth_and_inserts"][name]:
            raise RuntimeError(f"extra exact truth differs at the existing α=0.5 checkpoint {step}")
    write(out, "extra-truth-identity", {str(p.relative_to(out)): digest(p)
          for p in sorted((out / "queries").glob("*/*.bin"))})


def plan(primary, campaign, out, method, end, extra_rounds=EXTRA_ROUNDS):
    commands = []
    for line in (primary / f"{method}.plan").read_text().splitlines():
        parts = line.split()
        step, action = int(parts[0]), parts[1]
        if step > end:
            break
        if step in extra_rounds and action == "query95":
            continue
        if step in extra_rounds and action == "query":
            commands.append(f"{step} query {out}/queries/q-{step:02d} 100 0.5")
            continue
        commands.append(line)
        if step in extra_rounds and action == "audit":
            commands.extend(f"{step} query95 {out}/queries/q-{step:02d} {alpha}" for alpha in ALPHAS)
    if method == "G1":
        commands.append("50 repack - -")
        commands.extend(f"50 query95 {campaign}/inputs/queries/q-50 {alpha}" for alpha in ALPHAS)
    return commands


def check_replay(events, method, end):
    audit_steps = [r["batch"] for r in events if r["phase"] == "quality_audit"]
    if audit_steps != list(range(0, end+1, 5)):
        raise RuntimeError(f"incomplete structural checks: {method}")
    for op in ("insert", "delete"):
        deltas = [r for r in events if r["phase"] == "zero_delta" and r["op"] == op]
        if [r["batch"] for r in deltas] != list(range(1, end+1)):
            raise RuntimeError(f"incomplete operations: {method}/{op}")
        if op == "insert" and any(r["new_zero_indegree"] for r in deltas):
            raise RuntimeError(f"new zero in-degree after insertion: {method}")
    for event in events:
        if event["phase"] == "quality_audit" and (
                event["live"] != prep.BASE or event["allocated"] != prep.BASE + event["batch"]*prep.BATCH or
                event["incoming_checked"] != (method == "G3-final")):
            raise RuntimeError(f"invalid structural report: {method}")
    expected = [50] if method == "G1" else list(range(5, end+1, 5))
    if [r["batch"] for r in events if r["phase"] == "repack"] != expected:
        raise RuntimeError(f"unexpected PQ repack schedule: {method}")


def split_pair(events):
    repacks = [i for i, row in enumerate(events) if row["phase"] == "repack"]
    if len(repacks) != 1:
        raise RuntimeError("expected exactly one paired G1 PQ repack")
    index = repacks[0]
    return events[:index], events[index+1:]


def check_pair(before, after, checkpoint):
    keys = ("recall", "expanded", "result_hash", "distance_pairs", "queries", "minimum_legal_depth")
    def evidence(events):
        return {(r["alpha"], r["L"]): tuple(r.get(key) for key in keys) for r in events
                if r["phase"] == "query" and r["batch"] == checkpoint and "minimum_legal_depth" in r}
    common = evidence(before)
    if {alpha for alpha,L in common} != set(ALPHAS) or common != evidence(after):
        raise RuntimeError("BFS repack changed a measured G1 search result or work count")
    return len(common)


def make_report(out, primary_rows, extra_rows, pair_checks, g1_final_only):
    by_key = {(r["method"], r["round"], r["alpha"]): r for r in primary_rows + extra_rows}
    lines = ["# 千万稳态更新 PQ 计算与布局补测", "",
             f"G1 独立重放末图的 BFS 重排前后，逐点核验了 {pair_checks} 个 α/L 测点。",
             "两次查询的召回、结果指纹、展开数和 PQ 码数一致。",
             ("G1 使用与主运行相同的冻结轨迹和并行配置独立重放。G3-final 和重建图沿用主运行结果。"
              if g1_final_only else
              "G1、G3-final 的补测分别使用与主运行相同的冻结轨迹和并行配置，补测重放独立标注。"), "",
             "| α | 图 / 布局 | 95% 召回 L | PQ 码/查询 | PQ 页/查询 | BFS 前后读页变化 |",
             "|---:|---|---:|---:|---:|---:|"]
    for alpha in ALPHAS:
        original = by_key["G1-repeat", 50, alpha]
        for name, alias in (("G1", "G1 主运行"), ("G1-repeat", "G1 重放，重排前"),
                            ("G1-BFS", "G1 重放，BFS 后"), ("G3-final", "G3-final 主运行"),
                            ("Rebuilt", "重建图")):
            row = by_key[name, 50, alpha]
            if row["L95"] is None:
                lines.append(f"| {alpha} | {alias} | 未达到 | — | — | — |")
                continue
            delta = (f"{row['pq_pages']/original['pq_pages']-1:+.2%}"
                     if name == "G1-BFS" and original["pq_pages"] else "—")
            lines.append(f"| {alpha} | {alias} | {row['L95']:.2f} | {row['pq_codes']:.2f} | "
                         f"{row['pq_pages']:.2f} | {delta} |")
    lines += ["", "主运行现有检查点见 primary-matched95-pq-codes.csv，各补测轮次见 replay-matched95-pq-codes.csv。",
              "第 10、20 轮主运行只有 α=0.5 的扫参日志，历史图状态未保存。", ""]
    (out / "PQ-STEADY-SUPPLEMENT.md").write_text("\n".join(lines), encoding="utf-8")


def replay(campaign, primary, out, g1_final_only):
    original = prep.load(primary / "manifest.json")
    driver = campaign / "diagnostic-driver"
    if digest(driver) != original["executable"]:
        raise RuntimeError("primary driver checksum changed")
    inputs = campaign / "inputs"
    identity_path = inputs / "input-identity.json"
    trace_path = inputs / "trajectory.json"
    if digest(identity_path) != original["input_identity"] or digest(trace_path) != original["trajectory"]:
        raise RuntimeError("frozen replay input identity changed")
    identity, trace = prep.load(identity_path), prep.load(trace_path)
    for name, sha in {**identity["truth_and_inserts"], **trace["sha256"]}.items():
        prep.verify(inputs / name, sha)
    for name, key in (("graph.pages", "initial_graph"), ("coordinates.pages", "initial_coordinates")):
        prep.verify(inputs / "initial" / name, identity[key])
    a = SimpleNamespace(output=out, driver=driver)
    steady.BIND[:] = ["numactl", f"--physcpubind={CPUSET}", "--membind=0"]
    extra_rounds = () if g1_final_only else EXTRA_ROUNDS
    methods = (("G1", 50),) if g1_final_only else (("G1", 50), ("G3-final", 45))
    write(out, "replay-identity", dict(driver_sha256=original["executable"],
          trajectory_sha256=original["trajectory"], inputs_sha256=original["input_identity"],
          cpu_binding=CPUSET, numa_memory_node=0, extra_rounds=extra_rounds,
          main_plan_sha256={method:digest(primary / f"{method}.plan") for method,end in methods}))
    if extra_rounds:
        steady.state(a, "EXTRA_EXACT_TRUTH")
        extra_truth(campaign, out)
    data = {}
    for method, end in methods:
        if (out / f"{method}-complete.json").is_file():
            raw = out / f"{method}.jsonl"
            if digest(raw) != prep.load(out / f"{method}-complete.json")["sha256"]:
                raise RuntimeError("completed supplemental replay log changed")
            rows = read_finished_lines(raw)
        else:
            steady.state(a, "REPLAYING", method=method, end=end)
            rows = steady.run_driver(a, method, inputs / "initial",
                                     plan(primary,campaign,out,method,end,extra_rounds),
                                     prep.BASE + prep.BATCH*prep.ROUNDS)
        check_replay(rows, method, end)
        write(out, f"{method}-complete", dict(sha256=digest(out / f"{method}.jsonl")))
        data[method] = rows
        if method == "G1":
            before, after = split_pair(rows)
            count = check_pair(before, after, 50)
            write(out, "pair-validation", dict(alpha_L_measurements=count,
                  same=["recall", "result_hash", "expanded", "distance_pairs", "queries"]))
    extra = [*values("G1-repeat", before), *values("G1-BFS", after)]
    if extra_rounds:
        extra.extend(values("G3-final-repeat", data["G3-final"], extra_rounds))
    csv_atomic(out / "replay-matched95-pq-codes.csv", extra)
    make_report(out, collect(primary, out), extra, count, g1_final_only)
    steady.state(a, "COMPLETE", paired_measurements=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--g1-final-only", action="store_true",
                        help="Replay G1 using the primary checkpoints, with one final PQ repack")
    args = parser.parse_args()
    primary = args.campaign / "results"
    out = args.campaign / "analysis/steady-pq-supplement"
    out.mkdir(exist_ok=True)
    if args.collect:
        collect(primary, out)
    else:
        try:
            if prep.load(primary / "status.json")["state"] != "COMPLETE":
                raise RuntimeError("main campaign has not successfully completed")
            replay(args.campaign, primary, out, args.g1_final_only)
        except Exception as error:
            steady.state(SimpleNamespace(output=out), "STOPPED", error=str(error))
            raise
