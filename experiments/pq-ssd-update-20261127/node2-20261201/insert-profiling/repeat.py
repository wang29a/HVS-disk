"""Repeat the LAION 2M insertion sweep with paired permutations within each batch."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

import sweep
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_smoke import write
from run_steady_quality import state

WIDTHS = (50, 60, 100)
SEEDS = (20261203, 20261204, 20261205)
METHODS = sweep.METHODS


def schedule():
    cells = [(method, width) for width in (100, 50, 60) for method in METHODS]
    return [(seed, method, width)
            for block, seed in enumerate(SEEDS)
            for method, width in cells[2*block:] + cells[:2*block]]


def verify_frozen(spec, frozen):
    for kind, actual in (
        ("files", spec["files"]),
        ("inserts", {p.name: p for xy in spec["inputs"] for p in xy}),
        ("truth", {p.name: p for p in spec["truth"].glob("*.bin")}),
    ):
        if set(actual) != set(frozen[kind]):
            raise RuntimeError(f"frozen 2M {kind} manifest differs")
        for key, path in actual.items():
            sweep.check(path, frozen[kind][key])


def seeded_spec(spec, root, seed):
    root.mkdir()
    rng = np.random.Generator(np.random.PCG64(seed))
    size = spec["batch"]
    initial = spec["initial"]
    new_to_old = np.arange(initial + size*len(spec["inputs"]), dtype="<u4")
    pending = []
    permutations = []
    for step, xy in enumerate(spec["inputs"]):
        order = rng.permutation(size).astype("<u4")
        permutations.append(order)
        first = initial + step*size
        new_to_old[first:first + size] = first + order
        inverse_order = np.argsort(order)
        pair = []
        for path in xy:
            original = matrix(path, "<u4")
            if len(original) != size:
                raise RuntimeError(f"batch has the wrong point count: {path}")
            target = root / path.name
            # Treat float vectors as raw 32-bit words so the permutation preserves bytes.
            write_matrix(target, original[order])
            if not np.array_equal(matrix(target, "<u4")[inverse_order], original):
                raise RuntimeError(f"shuffled vectors do not recover the original batch: {path}")
            pair.append(target)
        pending.append(pair)
    permutation = root/"batch-permutations.u32"
    np.stack(permutations).tofile(permutation)
    mapping = root/"shuffled-tag-to-original.u32"
    new_to_old.tofile(mapping)

    # The unchanged driver tags each vector by its input row. Retarget the
    # ground-truth IDs to those tags for scoring, leaving query bytes, ranks
    # and the true neighbors unchanged.
    old_to_new = np.argsort(new_to_old).astype("<u4")
    truth = root/"truth"
    truth.mkdir()
    for axis in ("x", "y"):
        (truth/f"{axis}.bin").symlink_to((spec["truth"]/f"{axis}.bin").resolve())
    for alpha in ALPHAS:
        name = f"gt-{alpha}.bin"
        gt = matrix(spec["truth"]/name, "<u4")
        if gt.shape[1] != 10 or np.max(gt) >= len(old_to_new):
            raise RuntimeError(f"invalid frozen truth IDs: {name}")
        write_matrix(truth/name, old_to_new[gt])
        if not np.array_equal(new_to_old[matrix(truth/name, "<u4")], gt):
            raise RuntimeError(f"shuffled truth does not recover original IDs: {name}")
    identity = {str(path.relative_to(root)): digest(path)
                for path in sorted(root.rglob("*")) if path.is_file()}
    write(root, "identity", dict(seed=seed, rng="numpy.PCG64", files=identity))
    return {**spec, "inputs":pending, "truth":truth}


def csv_rows(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def name(seed, method, width):
    return f"2M-{method}-L{width}-seed{seed}"


def current_results(out):
    runs = []
    for seed, method, width in schedule():
        path = out/(name(seed,method,width)+".json")
        if path.is_file():
            run = sweep.load(path)
            if (run["method"], run["l_ins"], run["points"]) != (method,width,200000):
                raise RuntimeError(f"wrong completed run identity: {path}")
            runs.append({**run, "seed":seed})
    return runs


def pages_by_seed(runs, alpha):
    return {r["seed"]: r["metrics"][str(alpha)]["pq_pages"] for r in runs
            if r["metrics"][str(alpha)]["pq_pages"] is not None}


def ranges(values):
    return min(values), max(values)


def report(out, runs):
    per_run = []
    groups = defaultdict(list)
    for r in runs:
        groups[r["method"],r["l_ins"]].append(r)
        for alpha in ALPHAS:
            per_run.append(dict(method=r["method"], l_ins=r["l_ins"], seed=r["seed"], points=r["points"],
                                throughput=r["throughput"], unreachable=r["unreachable"], alpha=alpha,
                                **r["metrics"][str(alpha)]))
    csv_rows(out/"runs.csv", per_run)
    lines = ["# Laion 200 万 · L_ins 三种子复测", "",
             f"已完成 {len(runs)}/{len(schedule())} 组。每组向同一 100 万初始图插入 10 批共 20 万点。"
             "三种子只改变批内顺序，同一随机种子在六个配置间配对。8 线程 O_DIRECT，刷新和重排计入吞吐。", "",
             "| 方法 | L_ins | 完成种子 | 平均插入吞吐（点/秒） | 吞吐范围 |",
             "|---|---:|---:|---:|---|"]
    for method in METHODS:
        for width in WIDTHS:
            rate = [r["throughput"] for r in groups[method,width]]
            span = f"{min(rate):.2f}–{max(rate):.2f}" if rate else "待完成"
            average = f"{mean(rate):.2f}" if len(rate) == len(SEEDS) else "待完成"
            lines.append(f"| {method} | {width} | {len(rate)}/3 | {average} | {span} |")
    lines += ["", "以下各格在 95% ID Recall@10 处统计每查询 PQ 逻辑读页。"
              "变化率以该方法同一 α 的 100 档三次均值为分母。区间为三次最小到最大。",
              "", "| 方法 | L_ins | α | PQ 页均值 | 最小–最大 | 相对 100 档 | 同种子差值范围（页） |",
              "|---|---:|---:|---:|---|---:|---|"]
    quality = []
    calls = []
    for method in METHODS:
        for width in WIDTHS:
            for alpha in ALPHAS:
                seen = pages_by_seed(groups[method,width],alpha)
                base = pages_by_seed(groups[method,100],alpha)
                if len(seen) != len(SEEDS) or len(base) != len(SEEDS):
                    pending = "待完成" if len(groups[method,width]) < 3 or len(groups[method,100]) < 3 else "部分种子未达 95%"
                    lines.append(f"| {method} | {width} | {alpha} | {pending} | — | — | — |")
                    continue
                lo, hi = ranges(seen.values())
                lo_base, hi_base = ranges(base.values())
                avg = mean(seen.values())
                change = avg/mean(base.values())-1
                paired = {seed:seen[seed]-base[seed] for seed in SEEDS}
                d_lo, d_hi = ranges(paired.values())
                clearly_higher = lo > hi_base and d_lo > 0
                quality.append(dict(method=method,l_ins=width,alpha=alpha,mean_pages=avg,min_pages=lo,max_pages=hi,
                                    relative_change=change,baseline_min_pages=lo_base,baseline_max_pages=hi_base,
                                    min_paired_delta=d_lo,max_paired_delta=d_hi,clearly_higher=clearly_higher))
                lines.append(f"| {method} | {width} | {alpha} | {avg:.2f} | {lo:.2f}–{hi:.2f} | "
                             f"{change:+.2%} | {d_lo:+.2f}–{d_hi:+.2f} |")
                if method == "G1" and alpha == .9 and width != 100:
                    if clearly_higher:
                        conclusion = "三次都比配对基准多读，且两组最小–最大范围分离。"
                    elif d_lo > 0:
                        conclusion = "三次都比配对基准多读，但整组范围有重叠，未明显超出观测波动。"
                    else:
                        conclusion = "配对结果未一致显示读页增加。"
                    calls.append(f"G1 α=0.9、L_ins={width} 的均值变化为 {change:+.2%}。{conclusion}")
    lines += ["", "## G1 在 α=0.9 的判断", ""]
    lines += calls or ["待三个种子测完后给出。"]
    lines += ["", "逐次的 L、PQ 码数和 PQ 页见 runs.csv。"]
    csv_rows(out/"quality.csv", quality)
    text = out/"L-INS-REPEAT-REPORT.md"
    tmp = text.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    tmp.replace(text)


def main(campaign, out, nvme):
    prior = campaign/"analysis/insert-depth-20261202"
    driver = prior/"sweep-build/driver"
    if sweep.load(prior/"sweep/status.json")["state"] != "SWEEP_COMPLETE":
        raise RuntimeError("original SSD sweep has not completed")
    if nvme.stat().st_dev != Path("/dev/nvme0n1").stat().st_rdev:
        raise RuntimeError("working files must be on the nvme0n1 filesystem")
    scope = SimpleNamespace(output=out)
    state(scope,"REPEAT_PREFLIGHT")
    original = sweep.load(prior/"sweep/preflight.json")
    for method in METHODS:
        for width in WIDTHS:
            gate = original[f"{method}-{width}"]
            if not gate["structural_gate"] or (width == 100 and not gate["parity_checked"]):
                raise RuntimeError("previous executable parity or structural gate not verified")
    baseline = sweep.small_spec(Path.home()/"node3-pmem-backup-20261201/data",prior/"sweep")
    frozen = sweep.load(prior/"sweep/frozen-sweep-inputs.json")["2M"]
    verify_frozen(baseline,frozen)
    stamp = dict(seeds=list(SEEDS), schedule=[list(case) for case in schedule()],
                 driver_sha256=digest(driver), frozen_inputs=frozen)
    run_manifest = out/"manifest.json"
    if run_manifest.is_file():
        if stamp != sweep.load(run_manifest):
            raise RuntimeError("repeat manifest changed")
    else:
        write(out,"manifest",stamp)
    runs = current_results(out)
    report(out,runs)
    for seed in SEEDS:
        block = [(m,w) for s,m,w in schedule() if s == seed and not (out/(name(s,m,w)+".json")).is_file()]
        if not block:
            continue
        state(scope,"FREEZING_SEED",seed=seed)
        root = out/f"seed-{seed}"
        if root.exists():
            identity = sweep.load(root/"identity.json")
            if identity["seed"] != seed:
                raise RuntimeError(f"wrong seed archive in {root}")
            for key, sha in identity["files"].items():
                sweep.check(root/key,sha)
            spec = {**baseline, "inputs":[[root/p.name for p in xy] for xy in baseline["inputs"]],
                    "truth":root/"truth"}
        else:
            spec = seeded_spec(baseline,root,seed)
        for method,width in block:
            label = name(seed,method,width)
            sweep.run_case(out,nvme,driver,"2M",spec,method,width,name=label)
            runs = current_results(out)
            report(out,runs)
    if len(runs) != len(schedule()):
        raise RuntimeError("missing repeats")
    state(scope,"REPEAT_COMPLETE",completed=len(runs),report="L-INS-REPEAT-REPORT.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("campaign","output","nvme"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    try:
        main(a.campaign,a.output,a.nvme)
    except Exception as error:
        state(SimpleNamespace(output=a.output),"STOPPED",error=str(error))
        raise
