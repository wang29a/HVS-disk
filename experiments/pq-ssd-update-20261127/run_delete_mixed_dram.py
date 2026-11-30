"""Quality gates and trace-driven I/O estimates for dual-space deletion repair."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import PREP, state_flags
from run_laion2m_pq_round6 import compare, exact_metrics, prepare_image
from run_matched_gate import read_port_layout
from run_smoke import execute, write

METHODS=(("deg",0),("active",10))
MODES=(("a",()),("b",("--repair-pq",)),("c",("--repair-mixed","adc")),("d",("--repair-mixed","pairs")))
RATES=(("0.5",10000),("1",20000),("2",40000),("5",100000))
LIMITED=("--delete-prefilter",40,"--expanded-only-prefilter")


def r8(args):
    return args.inputs/"measurements/pq-update-round8-20261129"


def estimate(args,root,image,plan,method,angle,base=()):
    raw=root/(method+"-estimate.jsonl")
    flags=list(base)+["--dram","--report-delete-indegree","--merge-threads",8,"--repair-mixed","adc","--repair-plan-only"]
    if angle:
        flags+=LIMITED
    execute(root/(method+"-estimate.log"),PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
    x,=log_rows(raw)
    if (x["phase"]!="repair_estimate" or x["repair_coordinate_pages"]>x["repair_nodes"]
            or x["repair_pq_pages"]>x["repair_pq_codes"] or x["merge_threads"]!=8):
        raise RuntimeError("invalid repair I/O estimate")
    return x


def quality(args):
    root=args.output/"quality"
    marker=root/"quality.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    root.mkdir(exist_ok=True)
    fixture=r8(args)/"quality-fixture"
    live=np.load(fixture/"live.npy")
    remap={int(v):idx for idx,v in enumerate(live)}
    archive=args.experiment/"followup-aligned"
    query=archive/"g2-report"
    results={}
    for method,angle in METHODS:
        by_mode={}
        for mode,opts in MODES:
            status(args,"QUALITY_100K",case=method+"-"+mode)
            work=root/(method+"-"+mode)
            image,flags=prepare_image(archive/"g2-full",work)
            raw=work/"update.jsonl"
            plan=work/"plan.txt"
            plan.write_text("1 delete {} -\n".format(fixture/"delete.bin"),encoding="ascii")
            final=work/"updated"
            flags+=list(opts)+["--merge-threads",8,"--report-delete-indegree","--repair-distance-stats",
                              "--dram-export",final]
            if angle:
                flags+=LIMITED
            execute(work/"update.log",PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
            rs=log_rows(raw)
            row=next(r for r in rs if r["phase"]=="delete")
            audit=next(r for r in rs if r["phase"]=="audit")
            if row["points"]!=1000 or not row["repair_source_pairs"] or not row["repair_candidate_pairs"]:
                raise RuntimeError("deletion quality fixture or distance counters did not run")
            if mode in ("a","b"):
                old=r8(args)/("gate-{}-{}".format(method,"exact" if mode=="a" else "pq"))/"image"
                for filename in ("graph.pages","index.meta"):
                    if digest(old/filename)!=digest(final/filename):
                        raise RuntimeError("did not reproduce round 8 {} {} {}".format(method,mode,filename))
            elif mode=="c":
                diag=estimate(args,work,image,plan,method,angle,base=flags[:flags.index("--repair-mixed")])
                watched=("repair_nodes","repair_multi_affected","repair_deleted_edges","repair_pq_pages",
                         "repair_pq_codes","repair_coordinate_pages")
                if any(diag[k]!=row[k] for k in watched) or row["pq_read_pages"]!=row["repair_pq_pages"]:
                    raise RuntimeError("plan-only estimate differs from the executed ADC repair")
            entries,graph=read_port_layout(final)
            if any(i not in remap for i in entries) or any(graph[i] for i in range(len(graph)) if i not in remap):
                raise RuntimeError("deleted entry or topology row was retained")
            score=exact_metrics(args,work,fixture/"coordinates.pages",
                                ([remap[e] for e in entries],[{remap[v]:r for v,r in graph[i].items()} for i in live]),
                                query,truth=fixture)
            by_mode[mode]=dict(metrics=score,update=row,audit=audit)
        for m,a in by_mode.items():
            a.update(compare(by_mode["a"]["metrics"],a["metrics"],.05))
        results[method]=by_mode
    write(root,"quality",results)
    progress(args.experiment,"删除方案探究 · 10 万点质量完成",str(marker))
    return results


def simulation(args):
    root=args.output/"estimate"
    marker=root/"estimate.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    root.mkdir(exist_ok=True)
    image=args.inputs/"measurements/delete-locality-20261129/fixture"
    recorded=json.loads((image.parent/"trace-identity.json").read_text())["inputs"]
    for f in (image/"graph.pages",image/"positions.u32"):
        if digest(f)!=recorded[f.name]:
            raise RuntimeError("PMEM layout does not match the deletion locality fixture")
    ordered=args.inputs/"delete-order.bin"
    frozen=json.loads((args.inputs/"identity.json").read_text())["delete_trace_sha256"]
    if digest(ordered)!=frozen:
        raise RuntimeError("frozen deletion order changed")
    deletion=matrix(ordered,"<u4")
    result={}
    for percent,n in RATES:
        work=root/percent
        work.mkdir(exist_ok=True)
        traj=work/"delete.bin"
        write_matrix(traj,deletion[:n])
        if n==20000 and digest(traj)!=recorded["delete-01-0.bin"]:
            raise RuntimeError("the 1% prefix differs from the eighth-round first batch")
        if len(np.unique(deletion[:n]))!=n:
            raise RuntimeError("nested delete IDs are invalid")
        plan=work/"plan.txt"
        plan.write_text("1 delete {} -\n".format(traj),encoding="ascii")
        rs={}
        for method,angle in METHODS:
            status(args,"ESTIMATING_2M",case=method,percent=percent)
            row=estimate(args,work,image,plan,method,angle,base=state_flags(image))
            if row["points"]!=n or not row["repair_nodes"]:
                raise RuntimeError("deletion rate does not match planned work")
            rs[method]=row
        for key in ("repair_nodes","repair_multi_affected","repair_deleted_edges"):
            if rs["active"][key]!=rs["deg"][key]:
                raise RuntimeError("two algorithms disagree on the affected-source topology")
        result[percent]=rs
        write(root,"progress",result)
    write(root,"estimate",result)
    progress(args.experiment,"删除方案探究 · 200 万读页估算完成",str(marker))
    return result


def report(args,quality_results,estimates):
    lines=["# 删除方案探究 · 源点精确候选 PQ 与攒批合并","",
           "全部实验在 DRAM 完成。200 万点只生成读页需求和拓扑影响计数。"
           "FreshDiskANN 式对应第八轮 DEG 邻居绕接。ACTIVE 使用只对扩展候选预筛的 K=40。","",
           "## 10 万点删除 1% 的质量","",
           "a 为全精确，b 为全 PQ，c 为源点精确与候选码的 ADC，d 为源点到候选精确。c、d 的候选间距均用 PQ。"
           "ACTIVE 的 Pareto 分层沿用各自源点距离。a、b、d 的 K=40 预筛沿用 PQ–PQ，c 预筛用源点 ADC。"
           "a、b 的末图和入口已逐字节复核第八轮。","",
           "| 方法 | 修复 | 五个 α 的 95% 召回展开数 | 对 a 的逐 α 变化 | 5% 门槛 | 新增零入度 |",
           "|---|---|---|---|---|---:|"]
    for m,_ in METHODS:
        for mode,_ in MODES:
            r=quality_results[m][mode]
            expansion=" / ".join("{:.2f}".format(a["expanded"]) if a["expanded"] is not None else "未夹住"
                                 for a in r["metrics"].values())
            changes=" / ".join("{:+.2%}".format(a) if a is not None else "未夹住" for a in r["changes"].values())
            lines.append("| {} | {} | {} | {} | {} | {} |".format(
                m,mode,expansion,changes,"通过" if r["passes"] else "未通过",r["audit"]["new_zero_indegree"]))
    lines.extend(["","双空间各自距离的一对合计为一次。源点侧包括已有边的 Pareto 分层和最终候选打分。"
                  "扩展预筛单列，可加到源点侧计数。","",
                  "| 方法 | 修复 | 修复节点 | 源点距离总计 / 次每节点 | 候选间总计 / 次每节点 | 预筛总计 / 次每节点 |",
                  "|---|---|---:|---|---|---|"])
    for m,_ in METHODS:
        for mode,_ in MODES:
            row=quality_results[m][mode]["update"]
            n=row["repair_nodes"]
            values=["{:,} / {:.2f}".format(row[k],row[k]/n) for k in
                    ("repair_source_pairs","repair_candidate_pairs","repair_shortlist_pairs")]
            lines.append("| {} | {} | {:,} | {} | {} | {} |".format(m,mode,n,*values))
    lines.extend(["","## 200 万点读页估算与攒批","",
                  "每个规模从同一初始图删除固定顺序的相应前缀，再合并一次。重叠占比以待修复存活节点为分母。"
                  "每次修复内去重到 4 KiB BFS PQ 页，组间重复访问再次计数。源点使用 8 KiB 坐标页。"
                  "估算覆盖实际中度、重度分层访问、预筛实查和最终候选码，不含入口维护和写回。"
                  "在 10 万点上，仅读页估算与真实执行 c 的各项读页计数一致。","",
                  "| 删除比例 | 方法 | 删除点 | 待修复节点 | 修复 / 删除点 | 多删点波及数 / 比例 | PQ 页 / 修复 | 码 / PQ 页 | PQ 页总数 | 源点坐标页 | 总读页 / 删除点 |",
                  "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"])
    for rate,_ in RATES:
        for method,_ in METHODS:
            rr=estimates[rate][method]
            n,d=rr["repair_nodes"],rr["points"]
            pq,co=rr["repair_pq_pages"],rr["repair_coordinate_pages"]
            multi=rr["repair_multi_affected"]
            lines.append("| {}% | {} | {:,} | {:,} | {:.2f} | {:,} / {:.2%} | {:.2f} | {:.2f} | {:,} | {:,} | {:.2f} |".format(
                rate,method,d,n,n/d,multi,multi/n,pq/n,rr["repair_pq_codes"]/pq,pq,co,(pq+co)/d))
    old=json.loads((r8(args)/"delete-comparison.json").read_text())
    lines.extend(["","第八轮首批原始坐标读与本轮 c 的模拟修复读对照。不同页大小以字节作补充比较。","",
                  "| 方法 | 第八轮坐标页 | 第八轮坐标 GiB | c 的 PQ GiB | c 的坐标 GiB | c 总字节变化 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for method,_ in METHODS:
        raw=old["r8-"+method+"-point"]["updates"][0]
        before=raw["repair_coordinate_pages"]*8192
        now=estimates["1"][method]
        pq=now["repair_pq_pages"]*4096
        co=now["repair_coordinate_pages"]*8192
        lines.append("| {} | {:,} | {:.3f} | {:.3f} | {:.3f} | {:+.2%} |".format(
            method,before//8192,before/2**30,pq/2**30,co/2**30,(pq+co)/before-1))
    dest=args.output/"DELETE-MIXED-DRAM-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"删除方案探究完成",str(dest))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("formal",))
    for k in ("output","inputs","experiment","driver"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    try:
        finding=quality(a)
        counts=simulation(a)
        report(a,finding,counts)
    except Exception as e:
        status(a,"STOPPED",phase=a.phase,error=str(e))
        progress(a.experiment,"删除方案探究停止",str(e))
        raise


if __name__=="__main__":
    main()
