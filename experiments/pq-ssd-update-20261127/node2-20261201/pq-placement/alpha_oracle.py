"""Count page requests for two alpha BFS orders and post-query PQ placement."""
import argparse
from collections import defaultdict
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from layout import inverse
from prepare_smoke import ALPHAS, digest
from run import check_count, interpolate, run_driver, signature, symlink_image, trace_samples, write_csv
from run_smoke import execute, write
from run_steady_quality import state
from steady_pq_supplement import at_target, sweep_rows
import sweep


def order_for_trace(n, samples, fallback):
    result = np.empty(n, dtype="<u4")
    assigned = np.zeros(n, dtype=bool)
    cursor = 0
    for ids in samples:
        fresh = ids[~assigned[ids]]
        _, first = np.unique(fresh, return_index=True)
        ids = fresh[np.sort(first)]
        result[cursor:cursor+len(ids)] = ids
        assigned[ids] = True
        cursor += len(ids)
    result[cursor:] = fallback[~assigned[fallback]]
    return inverse(result)//32, cursor


def report(out, rows, bands):
    result = [
        "# LAION 200 万 · α 专用 PQ 排布", "",
        "五个 α 各使用 500 条相同报告查询。保持全量 B 图、查询过滤、PQ 码和搜索结果一致，只模拟联合 PQ 码在 4 KiB 页上的映射。",
        "",
        "| α | L95 | 单 BFS 页/查询 | 低侧 BFS | 高侧 BFS | 两份取优降幅 | 事后首触排布 | 事后降幅 | 独立查询容量下限 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        result.append(f"| {r['alpha']:.1f} | {r['L95']:.2f} | {r['bfs']:.2f} | {r['low']:.2f} | {r['high']:.2f} | "
                      f"{r['best_saving']:.2%} ({r['best_side']}) | {r['oracle']:.2f} | {r['oracle_saving']:.2%} | "
                      f"{r['independent_capacity_bound']:.2f} |")
    result += [
        "",
        f"低侧 BFS 从入口可达 {bands['low']:,} 点，高侧 {bands['high']:,} 点。区间与对应半段有交集即允许 BFS 走该边，0.5 计入两侧。"
        "未从入口走到的节点按原始 ID 补种子，使用相同的边规则继续 BFS，保证每份覆盖完全相同的节点。",
        "",
        "事后排布以每个 α 第一个实际达到 95% 的 L 上的全部 500 条轨迹构造。按报告查询行号、再按查询内 PQ 码首次触及顺序连续填页，"
        "未访问节点按原 BFS 顺序补齐。同一份排布在 95% 两侧的实际 L 上计数，再内插。"
        "这个对照有事后访问信息。首触贪心的数值不构成所有共享排布的数学上界。"
        "末列为每条查询可独立理想打包时 ceil(不同码数/32) 的均值，从相同测点内插。",
        "",
        "两份取优是对报告集上两个布局的离线选择。每份都容纳完整 PQ，物化两份时 PQ 码文件大小从 256 MB 变为 512 MB，另需映射。"
        "逐测点原生 BFS 读页、查询 PQ 码数和查询指纹均核对一致。"
    ]
    (out/"ALPHA-PQ-REPORT.md").write_text("\n".join(result)+"\n",encoding="utf-8")


def main(campaign, out, tool):
    scope = SimpleNamespace(output=out)
    state(scope,"VERIFYING_INPUTS")
    prior = campaign/"analysis/pq-placement-20261203"
    if sweep.load(prior/"status.json")["state"] != "COMPLETE":
        raise RuntimeError("the single BFS reference has not completed")
    driver = prior/"build-final/driver"
    archive = Path.home()/"node3-pmem-backup-20261201/data"/sweep.FROZEN2
    dense = archive/"measurements/pq-update-round5-20261129"
    full = archive/"delete-initial/off"
    truth = archive/"ground-truth/delete-000000"
    paths = {
        "graph.pages":full/"graph.pages", "index.meta":full/"index.meta",
        "positions.u32":dense/"delete-dense/positions.u32", "pq.pages":dense/"delete-dense/pq.pages",
        "coordinates.pages":archive/"shared/xy.pages", "center.sum":dense/"seed-delete.sum",
        "centers.bin":archive/"delete-centers.bin",
        **{f"{m}_pq_pivots.bin":archive/"shared"/f"{m}_pq_pivots.bin" for m in ("emb","loc")},
    }
    expected = sweep.load(prior/"static-inputs.json")
    for name,path in paths.items():
        sweep.check(path,expected["coords"] if name=="coordinates.pages" else expected["index"][name])
    for name, sha in expected["truth"].items():
        sweep.check(truth/name,sha)
    write(out,"manifest",dict(driver_sha256=digest(driver),input=expected,code_bytes=128,pq_page_bytes=4096))
    baseline = np.fromfile(paths["positions.u32"],dtype="<u4")
    bfs_order = inverse(baseline)
    n = len(baseline)
    if n != 2_000_000:
        raise RuntimeError("unexpected dataset size")

    reference = {}
    upper = {}
    matched_depth = {}
    for (_,a), group in sorted(sweep_rows(sweep.rows(prior/"BFS/results.jsonl")).items()):
        points = sorted(group, key=lambda row:row["L"])
        goal = at_target(points)
        if goal["L95"] is None or any(r["queries"] != 500 for r in points):
            raise RuntimeError(f"reference does not provide matched recall for {a}")
        idx = next(i for i,r in enumerate(points) if r["recall"] >= .95)
        reference[a] = points[max(0,idx-1):idx+1]
        upper[a] = points[idx]["L"]
        matched_depth[a] = goal["L95"]

    with tempfile.TemporaryDirectory(prefix="hvs-alpha-pq-",dir="/dev/shm") as raw:
        work = Path(raw)
        image, traces = work/"BFS", work/"traces"
        symlink_image(image, paths)
        traces.mkdir()
        state(scope,"TRACING_REFERENCE")
        lines = [f"0 query {truth} {r['L']} {a}" for a in ALPHAS for r in reference[a]]
        # One query worker preserves native report-row order in the trace.
        events = run_driver(driver,out/"trace",image,lines,
            ["--dram","--steady-quality","--max-points",n,"--pq-page-kib",4,
             "--query-threads",1,"--report-delete-indegree","--l-ins",60,"--pq-order",image/"positions.u32",
             "--center-state",image/"center.sum"],traced=traces)
        if signature(events) != signature([r for a in ALPHAS for r in reference[a]]):
            raise RuntimeError("reference query fingerprints or PQ code counts changed")
        groups = defaultdict(list)
        for (batch,alpha,depth), ids in trace_samples(traces):
            if batch != 0 or not ids.size or np.max(ids) >= n:
                raise RuntimeError("invalid query trace")
            groups[(alpha,depth)].append(ids)
        if set(groups) != {(round(a*100),r["L"]) for a in ALPHAS for r in reference[a]} or any(
                len(samples)!=500 for samples in groups.values()):
            raise RuntimeError("unexpected query trace coverage")
        state(scope,"COMPUTING_LAYOUTS")
        maps = {"bfs":baseline//32}
        bands = {}
        for label, low, high in (("all",0,100),("low",0,50),("high",50,100)):
            target = work/(label+".u32")
            log = out/(label+"-bfs.log")
            execute(log,[tool,paths["index.meta"],paths["graph.pages"],low,high,target],{})
            order = np.fromfile(target,dtype="<u4")
            if len(order)!=n:
                raise RuntimeError("alpha BFS produced a partial map")
            bands[label] = int(log.read_text().splitlines()[-1])
            if label=="all":
                if not np.array_equal(order,bfs_order):
                    raise RuntimeError("unfiltered traversal differs from frozen BFS")
            else:
                maps[label] = inverse(order)//32
                maps[label].tofile(out/(label+"-pages.u32"))
        rows, raw_counts = [],[]
        for a in ALPHAS:
            key = round(a*100)
            oracle, touched = order_for_trace(n,groups[key,upper[a]],bfs_order)
            oracle.tofile(out/f"oracle-{a}-pages.u32")
            counts = defaultdict(dict)
            for point in reference[a]:
                L = point["L"]
                samples = groups[key,L]
                values = {name:sum(len(np.unique(mapping[ids])) for ids in samples)
                          for name,mapping in {**maps,"oracle":oracle}.items()}
                codes = sum(len(ids) for ids in samples)
                values["independent_capacity_bound"] = sum((len(np.unique(ids))+31)//32 for ids in samples)
                if (values["bfs"],codes)!=(point["pq_read_pages"],point["distance_pairs"]):
                    raise RuntimeError(f"raw count mismatch at {a}/{L}")
                for name, pages in values.items():
                    if not values["independent_capacity_bound"] <= pages <= codes:
                        raise RuntimeError(f"page count exceeds physical bounds for {a}/{L}/{name}")
                counts[L] = {m:p/len(samples) for m,p in values.items()}
                raw_counts.append(dict(alpha=a,L=L,recall=point["recall"],queries=len(samples),codes=codes,**values))
            matched = {m:interpolate(reference[a],lambda row:counts[row["L"]][m])
                       for m in counts[upper[a]]}
            side = min(("low","high"),key=matched.get)
            rows.append(dict(alpha=a,L95=matched_depth[a],oracle_training_L=upper[a],
                             oracle_touched_nodes=touched,**matched,best_side=side,best_pages=matched[side],
                             best_saving=1-matched[side]/matched["bfs"],oracle_saving=1-matched["oracle"]/matched["bfs"]))
        write_csv(out/"matched95.csv",rows)
        write_csv(out/"trace-counts.csv",raw_counts)
        write(out,"band-coverage",bands)
        report(out,rows,bands)
    state(scope,"COMPLETE",report="ALPHA-PQ-REPORT.md")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for field in ("campaign","out","tool"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    try:
        main(a.campaign,a.out,a.tool)
    except Exception as error:
        state(SimpleNamespace(output=a.out),"STOPPED",error=str(error))
        raise
