"""Compare five PQ orders and replay one frozen insertion trace in DRAM."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from layout import inverse, pack, similarity, updated_layouts
from prepare_smoke import ALPHAS, digest
from run_smoke import execute, write
from run_steady_quality import state
from run_laion2m_paper import policy
from run_laion2m_pq_optimization import bfs_order
from steady_pq_supplement import at_target, sweep_rows
import sweep


def checked(path, expected):
    return sweep.check(path, expected)


def symlink_image(image, paths, omit=()):
    image.mkdir()
    for name, path in paths.items():
        if name not in omit:
            (image/name).symlink_to(path.resolve())


def write_csv(path, items):
    items = list(items)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)
    tmp.replace(path)


def run_driver(driver, root, image, lines, options, *, traced=None, angle=0):
    root.mkdir(exist_ok=True)
    plan = root/"plan.txt"
    plan.write_text("\n".join(lines)+"\n")
    raw = root/"results.jsonl"
    args = [driver,"--ssd-replay",image,angle,0,0,"-",plan,"-",raw,0,*options]
    env = {k:v for k,v in os.environ.items() if k != "HVS_PQ_PLACEMENT_TRACE"}
    if traced is not None:
        env["HVS_PQ_PLACEMENT_TRACE"] = str(traced)
    execute(root/"run.log",args,env)
    return sweep.rows(raw)


def interpolate(points, metric):
    last = None
    for p in sorted(points,key=lambda r:r["L"]):
        if p["recall"] >= .95:
            hi = metric(p)
            if last is None or p["recall"] == .95:
                return hi
            weight = (.95-last["recall"])/(p["recall"]-last["recall"])
            lo = metric(last)
            return lo+(hi-lo)*weight
        last = p
    raise RuntimeError("95% recall was not reached")


def signature(events):
    return [(r["phase"],r["batch"],r.get("alpha"),r.get("L"),r.get("recall"),
             r.get("expanded"),r.get("distance_pairs"),r["result_hash"])
            for r in events if r["phase"] in ("query","probe")]


def preflight(campaign, out, work, driver):
    scope = SimpleNamespace(output=out)
    state(scope,"PREFLIGHT")
    origin = campaign/"gate/one-thread/G3-final/final-with-queries/node2-native"
    old, = (origin/"replay.log").read_text().splitlines()[:1]
    cmd = json.loads(old)
    cmd[1] = "--physcpubind=16"
    cmd[3] = str(driver)
    new = out/"small-graph.jsonl"
    cmd[12] = str(new)
    image = work/"small-image"
    cmd[cmd.index("--dram-export")+1] = str(image)
    traces = work/"small-traces"
    traces.mkdir()
    env = dict(os.environ,HVS_PQ_PLACEMENT_TRACE=str(traces))
    execute(out/"small.log",cmd,env)
    if (signature(sweep.rows(new)) != signature(sweep.rows(origin/"results.jsonl")) or
        {f.name:digest(f) for f in image.iterdir()} != {f.name:digest(f) for f in (origin/"image").iterdir()}):
        raise RuntimeError("trace changed small final graph or search results")
    observed = defaultdict(lambda:[0,0])
    expected = defaultdict(lambda:[0,0])
    for key, ids in trace_samples(traces):
        observed[key][0] += 1
        observed[key][1] += len(ids)
    for row in sweep.rows(new):
        if row["phase"] == "query":
            key = (row["batch"],round(row["alpha"]*100),row["L"])
            expected[key][0] += row["queries"]
            expected[key][1] += row["distance_pairs"]
    if observed != expected:
        raise RuntimeError("small captured PQ code counts differ from the driver")
    write(out,"preflight",dict(image_bytes_equal=True,query_fingerprints_equal=True,
                               small_trace_coverage=True))


def static(campaign, out, work, driver, graph_packer, archive):
    dense = archive/"measurements/pq-update-round5-20261129"
    stamp = sweep.load(dense/"inputs.json")
    expected = stamp["delete-dense"]
    full = archive/"delete-initial/off"
    n = 2_000_000
    paths = {
        "graph.pages": checked(full/"graph.pages",expected["topology_sha256"]),
        "index.meta": full/"index.meta",
        "pq.pages": checked(dense/"delete-dense/pq.pages",expected["reordered_pq_sha256"]),
        "positions.u32": checked(dense/"delete-dense/positions.u32",expected["mapping_sha256"]),
        "coordinates.pages": checked(archive/"shared/xy.pages",stamp["seed-delete.sum"]["coordinates_sha256"]),
        "center.sum": checked(dense/"seed-delete.sum",stamp["seed-delete.sum"]["sha256"]),
        "centers.bin": archive/"delete-centers.bin",
        **{f"{m}_pq_pivots.bin":archive/"shared"/f"{m}_pq_pivots.bin" for m in ("emb","loc")},
    }
    if int(np.fromfile(paths["index.meta"],dtype="<u4",count=1)[0]) != n:
        raise RuntimeError("static graph is not the 2M graph")
    old = np.fromfile(paths["positions.u32"],dtype="<u4")
    bfs = inverse(old)
    bfs.tofile(work/"bfs-order.u32")
    truth = archive/"ground-truth/delete-000000"
    write(out,"static-inputs",dict(index={name:digest(p) for name,p in paths.items() if name!="coordinates.pages"},
                                   coords=stamp["seed-delete.sum"]["coordinates_sha256"],
                                   truth={p.name:digest(p) for p in sorted(truth.glob("*.bin"))}))
    lines = [f"0 query95 {truth} {a}" for a in ALPHAS]
    lines += [f"0 probe {truth}/x.bin {truth}/y.bin"]*3
    metrics, reference = [],None
    for name in ("BFS","graph-greedy","similarity-X","similarity-Y","similarity-XY"):
        state(SimpleNamespace(output=out),"STATIC_LAYOUT",layout=name)
        image = work/name
        symlink_image(image,paths,("pq.pages","positions.u32"))
        start=time.perf_counter()
        if name == "BFS":
            order, _ = bfs_order(full)
            if not np.array_equal(order,bfs):
                raise RuntimeError("regenerated BFS differs from the frozen mapping")
        elif name == "graph-greedy":
            greedy = work/"greedy-order.u32"
            execute(out/"greedy.log",[graph_packer,paths["graph.pages"],work/"bfs-order.u32",n,greedy],os.environ)
            order = np.fromfile(greedy,dtype="<u4")
        else:
            order = similarity(paths["coordinates.pages"],n,name.rsplit("-",1)[1])
        order_seconds = time.perf_counter()-start
        start = time.perf_counter()
        pack(image,paths["pq.pages"],old,order)
        pack_seconds = time.perf_counter()-start
        events = run_driver(driver,out/name,image,lines,
                            ["--dram","--steady-quality","--max-points",n,"--pq-page-kib",4,
                             "--query-threads",8,"--report-delete-indegree","--l-ins",60,"--pq-order",image/"positions.u32",
                             "--center-state",image/"center.sum"])
        key = signature(events)
        if reference is None:
            reference = key
        if reference != key:
            raise RuntimeError(f"query or insertion-candidate identity varies with {name}")
        probes = [p for p in events if p["phase"]=="probe"]
        assert len(probes)==3 and len({p["pq_read_pages"] for p in probes})==1
        for (_,alpha), group in sorted(sweep_rows(events).items()):
            v = at_target(group)
            if v["L95"] is None:
                raise RuntimeError(f"{name}/{alpha} did not reach 95%")
            p = probes[0]
            metrics.append(dict(layout=name,alpha=alpha,L95=v["L95"],query_pq_pages=v["pq_pages"],
                                query_pq_codes=v["pq_codes"],query_codes_per_page=v["pq_codes"]/v["pq_pages"],
                                query_ms=interpolate(group,lambda r:r["mean_us"]/1000),
                                probe_pq_pages=p["pq_read_pages"]/p["points"],probe_pq_codes=p["distance_pairs"]/p["points"],
                                probe_codes_per_page=p["distance_pairs"]/p["pq_read_pages"],
                                probe_ms=median(q["seconds"]*1000/q["points"] for q in probes),
                                order_seconds=order_seconds,pack_seconds=pack_seconds))
        write_csv(out/"static.csv",metrics)
    return metrics


def trace_samples(directory):
    for path in sorted(directory.glob("queries-*.bin")):
        trace = np.memmap(path,mode="r",dtype="<u4")
        offset = 0
        while offset < len(trace):
            if len(trace)-offset < 4:
                raise RuntimeError("incomplete query record header")
            batch, alpha, L, size = map(int,trace[offset:offset+4])
            offset += 4
            if not size or offset+size > len(trace):
                raise RuntimeError("incomplete query PQ trace")
            yield (batch,alpha,L), trace[offset:offset+size]
            offset += size


def check_count(events, traces, bfs, layouts):
    seen = defaultdict(lambda:[0,0,0])
    values = defaultdict(lambda:defaultdict(int))
    records = {(r["batch"],round(r["alpha"]*100),r["L"]):r for r in events if r["phase"]=="query"}
    if not records:
        raise RuntimeError("no query records")
    required = set()
    for (batch,alpha),q in sweep_rows(events).items():
        ordered=sorted(q,key=lambda x:x["L"])
        for i,v in enumerate(ordered):
            if v["recall"] >= .95:
                for p in ordered[max(0,i-1):i+1]:
                    required.add((batch,round(alpha*100),p["L"]))
                break
        else:
            raise RuntimeError(f"checkpoint {batch}/{alpha} failed to reach 95% recall")
    for key,ids in trace_samples(traces):
        if key not in records:
            raise RuntimeError(f"no native log row for query trace {key}")
        n = len(np.unique(bfs[ids]))
        stat = seen[key]
        stat[0] += 1
        stat[1] += len(ids)
        stat[2] += n
        if key in required:
            for method, mapping in layouts.items():
                values[key][method] += n if method=="BFS-append" else len(np.unique(mapping[ids]))
    for key,row in records.items():
        actual = [row["queries"],row["distance_pairs"],row["pq_read_pages"]]
        if seen[key] != actual:
            raise RuntimeError(f"native PQ trace disagrees at {key}: {seen[key]} != {actual}")
    return values


def update(campaign, out, work, driver, archive):
    scope=SimpleNamespace(output=out)
    state(scope,"UPDATE_PREP")
    prior=campaign/"analysis/insert-depth-20261202/sweep"
    base=sweep.small_spec(Path.home()/"node3-pmem-backup-20261201/data",prior)
    image=work/"update-image"
    symlink_image(image,base["files"])
    coords=base["files"]["coordinates.pages"]
    mark=time.perf_counter()
    joint=similarity(coords,base["initial"],"XY")
    layout_seconds=time.perf_counter()-mark
    joint.tofile(out/"update-joint-order.u32")
    plan=[]
    for batch in range(len(base["inputs"])+1):
        if batch:
            x,y=base["inputs"][batch-1]
            plan.append(f"{batch} insert {x} {y}")
        plan.append(f"{batch} audit {base['initial']+batch*base['batch']} -")
        truth=archive/f"ground-truth/insert-{batch*base['batch']:06d}"
        if batch == 10:
            expected=sweep.load(prior/"frozen-sweep-inputs.json")["2M"]["truth"]
            for p in truth.glob("*.bin"):
                checked(p,expected[p.name])
        plan.extend(f"{batch} query95 {truth} {a}" for a in ALPHAS)
    traces=work/"query-traces"
    traces.mkdir()
    count=base["initial"]+len(base["inputs"])*base["batch"]
    options=policy("insert","G3","")
    options[options.index("--l-ins")+1]=60
    options.extend(["--dram","--steady-quality","--max-points",count,"--pq-page-kib",4,
                    "--pq-order",image/"positions.u32","--center-state",image/"center.sum"])
    state(scope,"UPDATE_REPLAY")
    events=run_driver(driver,out/"update",image,plan,options,traced=traces,angle=10)
    audits=[r for r in events if r["phase"]=="quality_audit"]
    zeros=[r for r in events if r["phase"]=="zero_delta" and r["op"]=="insert"]
    if ([r["batch"] for r in audits] != list(range(11)) or not all(r["incoming_checked"] for r in audits)
        or [r["batch"] for r in zeros] != list(range(1,11)) or any(r["new_zero_indegree"] for r in zeros)
        or any(r["phase"]=="repack" for r in events)):
        raise RuntimeError("update replay structural or maintenance audit failed")
    pair=np.concatenate([np.fromfile(f,dtype="<u4").reshape(-1,2) for f in sorted(traces.glob("insert-*.bin"))])
    pair=pair[np.argsort(pair[:,0])]
    if not np.array_equal(pair[:,0],np.arange(base["initial"],count,dtype="<u4")):
        raise RuntimeError("missing inserted ID or duplicate placement anchor")
    pair.tofile(out/"update-anchors.u32")
    old=np.fromfile(base["files"]["positions.u32"],dtype="<u4")
    mark=time.perf_counter()
    maps, fallback, extents=updated_layouts(joint,old,pair[:,1])
    simulation_seconds=time.perf_counter()-mark
    for name,mapping in maps.items():
        mapping.tofile(out/f"{name}-pages.u32")
    state(scope,"UPDATE_COUNTING")
    mark=time.perf_counter()
    requests=check_count(events,traces,maps["BFS-append"],layouts=maps)
    counting_seconds=time.perf_counter()-mark
    results=[]
    for (batch,alpha), rows in sorted(sweep_rows(events).items()):
        ref = at_target(rows)
        for method,pages in maps.items():
            avg=interpolate(rows,lambda r:requests[(batch,round(alpha*100),r["L"])][method]/r["queries"])
            begin=max(0,batch-1)*base["batch"]
            end=batch*base["batch"]
            results.append(dict(batch=batch,alpha=alpha,layout=method,L95=ref["L95"],pq_pages=avg,pq_codes=ref["pq_codes"],
                                codes_per_page=ref["pq_codes"]/avg,append_count=int(fallback[method][begin:end].sum()),
                                cumulative_appended=int(fallback[method][:end].sum()),
                                extent_pages=max(extents[method]["initial_pages"],1+int(pages[:base["initial"]+end].max()))))
    write_csv(out/"update.csv",results)
    write(out,"update-description",dict(layout_seconds=layout_seconds,simulation_seconds=simulation_seconds,
                                        counting_seconds=counting_seconds,extents=extents,
                                        baseline_reconciled_queries=sum(r["queries"] for r in events if r["phase"]=="query"),
                                        batches=len(zeros),new_zero_indegree=0))
    return results


def report(out, static_rows, update_rows=None):
    from statistics import mean

    layouts = list(dict.fromkeys(r["layout"] for r in static_rows))
    s = {(r["layout"],r["alpha"]):r for r in static_rows}
    lines=["# LAION 200 万 · PQ 排布 DRAM 对比","",
           "联合 PQ 每个点 128 B，4 KiB 页容纳 32 个码。静态五组在同一 200 万 B 图、同一码本和同一 500 条查询上测量。"
           "插入候选在同一组库外报告向量上做探针，L_ins=60/C_ins=100。五个权重的查询指纹、召回和 PQ 码计算量一致。","",
           "## 排布开销与插入候选","",
           "| 排布 | 生成顺序 s | 打包并核对 s | 候选 PQ 页/点 | 码/读页 | DRAM ms/点 |",
           "|---|---:|---:|---:|---:|---:|"]
    for name in layouts:
        r=s[name,ALPHAS[0]]
        lines.append(f"| {name} | {r['order_seconds']:.2f} | {r['pack_seconds']:.2f} | "
                     f"{r['probe_pq_pages']:.2f} | {r['probe_codes_per_page']:.3f} | {r['probe_ms']:.2f} |")
    lines+=["", "## 查询质量与读页","",
            "每格依次为 95% ID Recall@10 的每查询 PQ 逻辑读页、码/读页、DRAM ms/查询。",
            "", "| 排布 | α=0.1 | α=0.3 | α=0.5 | α=0.7 | α=0.9 |","|---|---|---|---|---|---|"]
    for name in layouts:
        cells=[]
        for a in ALPHAS:
            r=s[name,a]
            cells.append(f"{r['query_pq_pages']:.1f} / {r['query_codes_per_page']:.3f} / {r['query_ms']:.2f}")
        lines.append(f"| {name} | "+" | ".join(cells)+" |")
    lines+=["", "图分组从 BFS 的第一个未分配点开页，在当前页的出邻居中优先选择被页内更多点指向的候选。"
            "相似性使用固定样本 PCA（24 维）和按投影跨度最大的维度递归等分，最终写成每页 32 码。拼接组使用两个空间的原始向量。"
            "候选耗时取三次中位数，查询耗时由对应召回点内插。"]
    if update_rows:
        u={(r["layout"],r["batch"],r["alpha"]):r for r in update_rows}
        variants=("BFS-append","cluster-append","cluster-infinite","cluster-finite")
        lines+=["","## 十批插入后的退化","",
                "从同一张 100 万初始 B 图重放 G3-final 的冻结插入，十批共 20 万。图和 PQ 访问序列共用。"
                "保留第 5 和第 10 批的区间刷新，PQ 全程不重排。BFS 追加的模拟逐个深度与执行器的实际逻辑读页对齐。","",
                "相似簇源于双空间相似顺序，每簇约 1024 个旧点。分配新点时优先使用最近的已选初始邻居所在页，满页则使用该簇其他空槽。"
                "有限档每页留 3 槽，全部空槽耗尽时追加到末尾。充分预留档根据十批最终需求给簇增加容量。"
                "相似布局只追加使用同一有空槽的初始映射，用于比较有限容量档的纯放置收益。","",
                "表中为五个 α 的每查询 PQ 读页等权平均，全部五权重的逐批值见 update.csv。",
                "", "| 批次 | BFS 追加 | 相似布局只追加 | 充分预留 | 有限预留 | 有限档回退追加 |",
                "|---:|---:|---:|---:|---:|---:|"]
        for batch in range(11):
            cells=[mean(u[v,batch,a]["pq_pages"] for a in ALPHAS) for v in variants]
            appended=u["cluster-finite",batch,.5]["append_count"]
            lines.append(f"| {batch} | "+" | ".join(f"{x:.2f}" for x in cells)+f" | {appended:,} |")
        lines+=["","最后一批每个 α 的 PQ 页与起点相比的变化见下表。","",
                "| 布局 | α=0.1 | α=0.3 | α=0.5 | α=0.7 | α=0.9 |","|---|---:|---:|---:|---:|---:|"]
        for v in variants:
            cells=[f"{u[v,10,a]['pq_pages']/u[v,0,a]['pq_pages']-1:+.2%}" for a in ALPHAS]
            lines.append(f"| {v} | "+" | ".join(cells)+" |")
        info=sweep.load(out/"update-description.json")
        lines+=["", f"放置模型核验 {info['baseline_reconciled_queries']:,} 次查询，10 批结构检查通过，新增零入度为 0。"]
    else:
        lines+=["","已完成静态部分。十批更新模拟进行中。"]
    tmp=out/"REPORT.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(out/"PQ-PLACEMENT-REPORT.md")


def main(campaign,out,build):
    import shutil
    import tempfile

    archive=Path.home()/"node3-pmem-backup-20261201/data"/sweep.FROZEN2
    driver=build/"driver"
    work=Path(tempfile.mkdtemp(prefix="wz-pq-placement-",dir="/dev/shm"))
    write(out,"active-work",dict(path=str(work)))
    if not (out/"preflight.json").is_file():
        preflight(campaign,out,work,driver)
    table=out/"static.csv"
    rows=[]
    if table.is_file():
        with table.open(newline="",encoding="utf-8") as stream:
            rows=[{k:v if k=="layout" else float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    if len(rows) != 25:
        rows=static(campaign,out,work,driver,build/"greedy",archive)
    report(out,rows)
    updates=update(campaign,out,work,driver,archive)
    report(out,rows,updates)
    shutil.rmtree(work)
    state(SimpleNamespace(output=out),"COMPLETE",report="PQ-PLACEMENT-REPORT.md")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("campaign","out","build"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    try:
        main(a.campaign,a.out,a.build)
    except Exception as error:
        state(SimpleNamespace(output=a.out),"STOPPED",error=str(error))
        raise
