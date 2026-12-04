"""Run the Laion 2M final/lite deletion matrix and batch-size sensitivity."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from prepare_smoke import digest, matrix, write_matrix
from report_laion2m_paper import aggregate, batch_rows, csv_file, read, static_rows
from run_delete_pq_round9 import check, prefix_truth
from run_delete_pq_round10 import link_reference
from run_followup_gates import progress
from run_laion2m_paper import PREP, final_query, policy, run_case, validate_cohort
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import sample
from run_laion2m_pq_round6 import prepare_image
from run_laion2m_performance import log_rows
from run_smoke import execute, write


FORMAL = [
    ("G3-final-delete", "delete", "G3", "no-shortlist", 10),
    ("G3-lite-delete", "delete", "G3", "no-shortlist", 10),
]
REFS = [
    ("G1-delete", "delete", "G1", "", 10),
    ("G3-B-delete", "delete", "G3", "", 10),
]
METHODS = (("G1", "G1", ""), ("G3-B", "G3", ""), ("G3-final", "G3", "no-shortlist"))
SIZES = (10_000, 40_000, 100_000)
CASES = [r[0] for r in REFS+FORMAL]


def flags(name, group):
    if group=="G1":
        return []
    extras=["--repair-expand-deleted-only"]
    if name=="G3-lite-delete":
        extras.append("--repair-skip-incoming")
    return extras


def small(args):
    if (args.output/"small.json").exists():
        return
    original = read(args.round10,"small")
    want = original["delete-no-shortlist"]["graph_sha256"]
    source=args.experiment/"delete-gate-aligned"
    count=matrix(source/"delete.bin","<u4").size
    result={}
    for name,op,group,drop,_ in FORMAL:
        work=args.output/"small"/name
        image,layout=prepare_image(source/"initial",work)
        plan,raw=work/"delete.txt",work/"delete.jsonl"
        plan.write_text(f"1 delete {source/'delete.bin'} -\n",encoding="ascii")
        execute(work/"run.log",PREP+command(args,image,plan,raw,layout+policy(op,group,drop)+flags(name,group),
                                             10,device=PMEM),os.environ)
        u,a=log_rows(raw)
        check(u,a,"B",1,count)
        sha=digest(image/"graph.pages")
        if u["pq_read_pages"]:
            raise RuntimeError("the no-prefilter variant performed a PQ read during deletion")
        if name=="G3-final-delete":
            if sha!=want or not u["incoming_bytes"]:
                raise RuntimeError("final differs from the round 10 no-shortlist fixture")
        else:
            base=result[FORMAL[0][0]]["update"]
            if u["incoming_bytes"] or u["repair_tier_nodes"]!=base["repair_tier_nodes"]:
                raise RuntimeError("lite did not match the reference grading without the incoming table")
        result[name]=dict(graph_sha256=sha, update=u, audit=a)
    write(args.output,"small",result)


def verify(args):
    r2=read(args.r2,"manifest")
    r10=read(args.round10,"manifest")
    driver=digest(args.driver)
    if driver!=r10["driver"]:
        raise RuntimeError("round 10 executable changed")
    ids=[]
    for b in range(1,11):
        f=sample(args.frozen,"delete",b,0)
        if digest(f)!=r2["samples"][f.name]:
            raise RuntimeError(f"frozen deletion trajectory changed: {f}")
        ids.append(matrix(f,"<u4").ravel())
        case=f"delete-{b*20000:06d}"
        if validate_cohort(args.inputs/"ground-truth"/case,b==10)!=r2["truth"][case]:
            raise RuntimeError(f"frozen report cohort changed: {case}")
    if validate_cohort(args.inputs/"tune-truth/delete-200000", True)!=r2["truth"]["tune-delete-200000"]:
        raise RuntimeError("frozen tuning cohort changed")
    args.coordinates_hash=digest(args.inputs/"shared/xy.pages")
    if args.coordinates_hash!=r2["deletion_coordinates"]:
        raise RuntimeError("frozen deletion coordinates changed")
    refs={}
    for label,root,case in (("G1-delete",args.r2,"G1-delete"),("G3-B-delete",args.round10,"G3-delete")):
        result=root/(case+"-results.json")
        refs[label]=digest(result)
        if label=="G1-delete" and refs[label]!=r10["reference"][case]:
            raise RuntimeError("r2 G1 result differs from the round 10 reference")
        link_reference(args.output,label+"-results.json",result)
        source=root/("final-"+case)
        if not source.is_dir():
            raise RuntimeError(f"frozen comparison image missing: {source}")
        link_reference(args.output,"final-"+label,source)
    for name in ("G1","G2","G3"):
        result=args.r2/(name+"-insert-results.json")
        if digest(result)!=r10["reference"][name+"-insert"]:
            raise RuntimeError("r2 insertion reference changed")
        link_reference(args.output,result.name,result)
    prefix_stamp=args.output/"prefix-identity.json"
    if not prefix_stamp.exists():
        prefix_truth(args,SIZES[0])
    prefix=args.output/"delete-prefix.bin"
    small_q=args.output/"delete-010000"
    proof=read(args.output,"prefix-identity")
    if digest(prefix)!=proof["prefix"] or any(digest(small_q/f)!=h for f,h in proof["cohort"].items()):
        raise RuntimeError("10,000-ID prefix truth changed")
    all_ids=np.concatenate(ids[:5])
    workloads={}
    for n in SIZES:
        f=args.output/f"delete-sample-{n:06d}.bin"
        if not f.exists():
            write_matrix(f,all_ids[:n].reshape(-1,1))
        if not np.array_equal(matrix(f,"<u4").ravel(),all_ids[:n]):
            raise RuntimeError("batch-size test IDs differ from the r2 prefix")
        q=small_q if n==SIZES[0] else args.inputs/"ground-truth"/f"delete-{n:06d}"
        workloads[n]=(f,q)
    signature=dict(driver=driver, r2=digest(args.r2/"manifest.json"), r10=digest(args.round10/"manifest.json"),
                   references=refs, code=digest(Path(__file__)),
                   sizes={n:digest(paths[0]) for n,paths in workloads.items()}, prefix=proof)
    saved=args.output/"manifest.json"
    if saved.exists() and read(args.output,"manifest")!=json.loads(json.dumps(signature)):
        raise RuntimeError("round 11 frozen identity changed")
    write(args.output,"manifest",signature)
    return workloads


def size_trials(args,workloads):
    for n,workload in workloads.items():
        for label,group,drop in METHODS:
            name=f"{label}-size-{n}"
            recipe=(name,"delete",group,drop,1)
            run_case(args,recipe,flags(name,group),delete_workload=workload)


def sensitivity(root):
    for n in SIZES:
        for label,_,_ in METHODS:
            case=read(root,f"{label}-size-{n}-results")
            u,=case["updates"]
            q,=case["queries"]
            a,=case["audits"]
            row=dict(size_pct=100*n/2_000_000,points=n,method=label,
                     throughput=aggregate(case), zero=a["new_zero_indegree"], unreachable=a["unreachable_live"],
                     recall=q["recall"])
            for i,tier in enumerate(("overall",) if label=="G1" else ("light","medium","heavy")):
                count=u["repair_tier_nodes"][i]
                steps=u["repair_tiers"][i]["steps"]
                yield dict(row,tier=tier,repair_nodes=count,
                           coord_pages=sum(s["requests"][1] for s in steps)/count if count else None,
                           pq_pages=sum(s["requests"][2] for s in steps)/count if count else None)


def diagnostics(r10):
    rows=[]
    for name in ("G3-delete","delete-all-expand","delete-no-incoming","delete-no-shortlist","delete-entry-reread"):
        q=read(r10,name+"-results")["queries"][1]
        accepted,=r10.glob("check-"+name+"-a*-02-accepted.json")
        when=time.strftime("%H:%M:%S",time.localtime(accepted.stat().st_mtime))
        rows.append((name,when,q["mean_us"]/1e3,q["device_reads"],q["pq_read_pages"],
                     q["topology_read_pages"],q["coordinates_read_pages"]))
    return rows


def report(root,r10):
    data={name:read(root,name+"-results") for name in CASES}
    csv_file(root/"batches.csv",list(batch_rows(REFS+FORMAL,data)))
    pairs=read(root,"delete-main-query-results")
    queries=list(static_rows(pairs,"delete-main"))
    csv_file(root/"final-query.csv",queries)
    sizes=list(sensitivity(root))
    csv_file(root/"batch-size.csv",sizes)
    diag=diagnostics(r10)
    lines=["# Laion 200 万 · 精简版 G3 删除确认","",
           "NVMe3 O_DIRECT，8 个 NUMA3 物理核，4 KiB BFS PQ，零全局 PQ 缓存。每组更新一轮。"
           "G1 和 G3-B 的十批更新沿用归档，四张删除末图在本轮重新配对测量。","",
           "## 正式十批结果","",
           "| 组 | 点/秒 | 累计新增零入度 | 末批不可达 | 末批固定 L 召回 | 峰值 RSS（MiB） | 入邻居表（MiB） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,d in data.items():
        zero=sum(a["new_zero_indegree"] for a in d["audits"])
        rss=max(u["peak_rss_kib_process"] for u in d["updates"])/1024
        incoming=max(u["incoming_bytes"] for u in d["updates"])/2**20
        lines.append(f"| {name} | {aggregate(d):.2f} | {zero:,} | {d['audits'][-1]['unreachable_live']:,} | "
                     f"{d['queries'][-1]['recall']:.2%} | {rss:.1f} | {incoming:.1f} |")
    lines+=["","## 末图 SSD 配对","",
            "同批上盘，静置 10 分钟，权重倒序，三轮交替。报告集用于核对 L 括点，"
            "正式延迟和 PQ 页取 SSD 实测 95% ID Recall@10 三轮中位数。","",
            "| 图 | α | 平均延迟（ms） | 三轮范围（ms） | PQ 页/查询 | 可内插轮数 |",
            "|---|---:|---:|---|---:|---:|"]
    for r in queries:
        metrics=(f"{r['mean_ms']:.3f}",f"{r['min_ms']:.3f}–{r['max_ms']:.3f}",f"{r['pq_pages']:.2f}") \
            if r["paired_rounds"]==3 else ("—","—","—")
        lines.append(f"| {r['case']} | {r['alpha']} | "+" | ".join(metrics)+f" | {r['paired_rounds']}/3 |")
    for name,series in pairs.items():
        for alpha in series[0]:
            missing=[a[alpha] for a in series if "error" in a[alpha]]
            if missing:
                limit=", ".join(f"L={r['max_L']} 召回 {r['max_recall']:.2%}" for r in missing)
                lines.append(f"\n{name} α={alpha} 未能内插的轮次为 {limit}。")
    lines+=["","## 删除批大小敏感性","",
            "每格从同一 200 万初始图起跑，固定查询为 α=0.5、L=100。表中每档依次为坐标页 / PQ 页每修复节点。"
            "G1 用全体修复节点的口径。","",
            "| 删除比例 | 组 | 点/秒 | 轻度或 G1 全体 | 中度 | 重度 | 新增零入度 | 不可达 | 召回 |",
            "|---:|---|---:|---|---|---|---:|---:|---:|"]
    for n in SIZES:
        by_method={name:[r for r in sizes if r["points"]==n and r["method"]==name] for name,_,_ in METHODS}
        for name,series in by_method.items():
            r=series[0]
            cells=[f"{s['coord_pages']:.2f} / {s['pq_pages']:.2f}" if s["repair_nodes"] else "—" for s in series]
            cells+=["—"]*(3-len(cells))
            lines.append(f"| {r['size_pct']:g}% | {name} | {r['throughput']:.2f} | "+" | ".join(cells)+
                         f" | {r['zero']:,} | {r['unreachable']:,} | {r['recall']:.2%} |")
        b=by_method["G3-B"][0]["throughput"]
        f=by_method["G3-final"][0]["throughput"]
        lines.append(f"| | 有预筛 B 相对无预筛 final | {b/f-1:+.1%} | — | — | — | — | — | — |")
    lines+=["","## 第十轮固定 L 延迟核对","",
            "各组在批后分别查询一次，主组在 17:20 PT，消融在 18:58–19:13 PT，"
            "未同批配对，也未统一批后的设备状态。入口重读与主组的程序页数和设备读次数完全相同，"
            "仍快 8.1%。现有计数无法把时间、设备状态和各组差异分离。本轮固定 L 仅报告召回。","",
            "| 组 | 测量结束（PT） | 固定 L 延迟（ms） | 设备读次数 | PQ 页 | 拓扑页 | 坐标页 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for name,when,ms,device,pq,topo,coords in diag:
        lines.append(f"| {name} | {when} | {ms:.3f} | {device:,} | {pq:,} | {topo:,} | {coords:,} |")
    (root/"LAION2M-DELETE-FINAL-LITE-REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    args.frozen=args.inputs/"measurements/pq-update-round5-20261129"
    if not (args.output/"PROGRESS.md").exists():
        progress(args.output,"第十一轮执行清单","输入与小图检查 → final/lite 十批 → 四图三轮配对 → 九个单批对照 → 报告。")
    status(args,"VERIFYING_INPUTS")
    workloads=verify(args)
    status(args,"VERIFYING_SMALL")
    small(args)
    if args.mode=="preflight":
        status(args,"PREFLIGHT_PASSED")
        return
    for recipe in FORMAL:
        run_case(args,recipe,flags(recipe[0],recipe[2]))
    final_query(args,"delete",CASES,"delete-main",ensure_report_bracket=True)
    size_trials(args,workloads)
    status(args,"REPORTING")
    report(args.output,args.round10)
    progress(args.output,"第十一轮完成","两组正式删除、三轮四图配对及批大小对照已归档。")
    status(args,"COMPLETE",report=str(args.output/"LAION2M-DELETE-FINAL-LITE-REPORT.md"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","formal","report"))
    for field in ("output","r2","round10","inputs","experiment","lock","stage","driver"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    try:
        if args.mode=="report":
            report(args.output,args.round10)
        else:
            run(args)
    except Exception as e:
        status(args,"STOPPED",error=str(e))
        raise
