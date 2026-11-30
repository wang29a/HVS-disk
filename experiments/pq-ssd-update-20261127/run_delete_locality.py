"""Trace DRAM deletion repair and replay ID/BFS coordinate layouts."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

from prepare_smoke import digest
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import PREP, sample, staged_input, state_flags
from run_smoke import execute, write

METHODS=(("deg",0),("active",10))
BUDGETS=(512,1024,2048)


def trace(args):
    root=args.output
    marker=root/"trace-identity.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    image=root/"fixture"
    staged_input(args,image,"delete",args.frozen/"delete-dense",args.frozen)
    trajectory=sample(args.frozen,"delete",1,0)
    plan=root/"trace.txt"
    plan.write_text("1 delete {} -\n".format(trajectory),encoding="ascii")
    archive=args.inputs/"measurements/pq-update-round8-20261129/candidate-reuse.json"
    expected=json.loads(archive.read_text())
    result={}
    for method,angle in METHODS:
        status(args,"TRACING_DRAM",case=method)
        raw=root/(method+".jsonl")
        path=root/(method+".trace")
        flags=state_flags(image)+["--dram","--report-delete-indegree","--merge-threads",8,"--repair-usage",
                                  "--repair-coordinate-trace",path]
        if angle:
            flags+=["--delete-prefilter",40,"--expanded-only-prefilter"]
        execute(root/(method+".log"),PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
        r=next(row for row in log_rows(raw) if row["phase"]=="delete")
        for key in ("repair_nodes","repair_candidate_uses","repair_unique_vectors"):
            if r[key]!=expected[method][key]:
                raise RuntimeError("trace and previous DRAM count differ: "+key)
        result[method]={"sha256":digest(path),"bytes":path.stat().st_size,
                        "sources":r["repair_nodes"],"candidate_uses":r["repair_candidate_uses"],
                        "unique_candidates":r["repair_unique_vectors"]}
    result["inputs"]={str(f.name):digest(f) for f in (image/"graph.pages",image/"positions.u32",trajectory)}
    result["executor"]=digest(args.driver)
    write(root,"trace-identity",result)
    return result


def simulate(args,identity):
    root=args.output
    status(args,"SIMULATING_LAYOUTS")
    table=root/"groups.tsv"
    executable=args.simulator
    for method,_ in METHODS:
        path=root/(method+".trace")
        if digest(path)!=identity[method]["sha256"]:
            raise RuntimeError("trace hash mismatch: "+method)
    trajectory=sample(args.frozen,"delete",1,0)
    if any(digest(path)!=identity["inputs"][path.name]
           for path in (root/"fixture/graph.pages",root/"fixture/positions.u32",trajectory)):
        raise RuntimeError("initial graph, rank or delete sequence changed")
    execute(root/"simulation.log",PREP+[executable,root/"fixture/graph.pages",root/"fixture/positions.u32",
                                    trajectory,root/"deg.trace",root/"active.trace",table],os.environ)
    return table


def load_groups(table):
    string_columns={"method","grouping"}
    def load(path):
        with path.open() as src:
            return [{k:v if k in string_columns else int(v) for k,v in r.items()}
                    for r in csv.DictReader(src,delimiter="\t")]
    rows=load(table)
    unique={tuple(r[k] for k in ("method","grouping","budget_mib")):r
            for r in load(Path(str(table)+".unique"))}
    return rows,unique


def report(args,table,identity):
    out=args.output
    rows,unique=load_groups(table)
    buckets={}
    for r in rows:
        buckets.setdefault((r["method"],r["grouping"],r["budget_mib"]),[]).append(r)
    if len(buckets)!=9 or set(buckets)!=set(unique):
        raise RuntimeError("simulation is missing a budget or method")
    stats={}
    for (method,mode,budget),groups in buckets.items():
        total=lambda k:sum(r[k] for r in groups)
        if total("repairs")!=identity[method]["sources"]:
            raise RuntimeError("grouping omitted a repair node")
        if any(r["needed_vectors"]*4096>budget*2**20 or r["used_vectors"]>r["needed_vectors"] for r in groups):
            raise RuntimeError("group budget or used-coordinate coverage differs")
        prefix=(method,mode,budget)
        result=dict(method=method,grouping=mode,budget_mib=budget,groups=len(groups),
                    needed_vectors=total("needed_vectors"),used_vectors=total("used_vectors"),
                    inside=total("inside_vectors")/total("needed_vectors"),
                    used_inside=total("used_inside_vectors")/total("used_vectors"),
                    used_fraction=total("used_vectors")/total("needed_vectors"))
        for layout in ("id","bfs"):
            pages,segments=total(layout+"_pages"),total(layout+"_runs")
            distinct=unique[prefix][layout+"_pages"]
            used=total(layout+"_used_pages")
            if not 0<distinct<=pages or not 0<used<=pages or not 0<segments<=pages:
                raise RuntimeError("impossible page or extent count")
            result[layout]=dict(pages=pages,bytes=pages*8192,unique_pages=distinct,unique_bytes=distinct*8192,
                                runs=segments,mean_length_pages=pages/segments,used_pages=used,used_fraction=used/pages)
        stats[prefix]=result
    extra=["inside_fraction","outside_fraction","used_inside_fraction","used_outside_fraction",
           "actual_vector_fraction","id_mean_run_kib","bfs_mean_run_kib"]
    with (out/"DELETE-LOCALITY-GROUPS.tsv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])+extra,delimiter="\t")
        writer.writeheader()
        for r in rows:
            inside=r["inside_vectors"]/r["needed_vectors"]
            used_inside=r["used_inside_vectors"]/r["used_vectors"]
            writer.writerow(dict(r,inside_fraction=inside,outside_fraction=1-inside,used_inside_fraction=used_inside,
                 used_outside_fraction=1-used_inside,actual_vector_fraction=r["used_vectors"]/r["needed_vectors"],
                 id_mean_run_kib=r["id_pages"]*8/r["id_runs"],bfs_mean_run_kib=r["bfs_pages"]*8/r["bfs_runs"]))
    write(out,"summary",list(stats.values()))
    lines=["# Laion 200 万删除坐标读盘局部性模拟","",
           "同一冻结的 200 万初始图和第八轮首批 20,000 个删除 ID。每种方法在 DRAM 重放一次。"
           "FreshDiskANN 式为第八轮 DEG 邻居绕接，ACTIVE 使用只筛扩展候选的 K=40。",
           "坐标不搬动，BFS 与 ID 模型只改变同一份向量访问轨迹到 8 KiB 页的映射。"
           "每向量 4 KiB，两向量一页。每组按 BFS 顺序添加待修复点，按向量并集的字节数封组。"
           "两种坐标布局使用同一组边界。",
           "组内连续区间为本组第一个至最后一个修复源点的 BFS 序号。"
           "下表区间占比以各组向量并集加权。总读页先在组内去重再求和，"
           "整批去重 GiB 只计算每个物理页一次。连续段跨组不合并。","",
           "## 实际访问向量","",
           "| 方法 | 预算 MiB | 组数 | 区间内 / 外 | 布局 | 总读页 | 总读 GiB | 整批去重 GiB | 连续段数 | 平均段 KiB |",
           "|---|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    for method,_ in METHODS:
        for budget in BUDGETS:
            r=stats[method,"actual",budget]
            for layout in ("id","bfs"):
                a=r[layout]
                lines.append("| {} | {} | {} | {:.2%} / {:.2%} | {} | {:,} | {:.3f} | {:.3f} | {:,} | {:.2f} |".format(
                    method,budget,r["groups"],r["inside"],1-r["inside"],layout,a["pages"],
                    a["bytes"]/2**30,a["unique_bytes"]/2**30,a["runs"],8*a["mean_length_pages"]))
    lines.extend(["","## ACTIVE 最大范围预读","",
                  "先用所有可能的候选向量组包，然后计算同一组内最终实际用到的向量和页。"
                  "覆盖范围包含原边的 Pareto 分层及可能的扩展候选。所有实际访问都由范围覆盖。","",
                  "| 预算 MiB | 组数 | 规划向量区间内 / 外 | 实际向量 / 规划向量 | 布局 | 规划 / 实际总页 | 规划 / 实际整批去重 GiB | 按页实际利用率 | 规划段数 | 平均段 KiB |",
                  "|---:|---:|---|---:|---|---|---|---:|---:|---:|"])
    for budget in BUDGETS:
        r=stats["active","envelope",budget]
        for layout in ("id","bfs"):
            a=r[layout]
            actual_unique=unique["active","envelope",budget][layout+"_used_pages"]
            lines.append("| {} | {} | {:.2%} / {:.2%} | {:.2%} | {} | {:,} / {:,} | {:.3f} / {:.3f} | {:.2%} | {:,} | {:.2f} |".format(
                budget,r["groups"],r["inside"],1-r["inside"],r["used_fraction"],layout,
                a["pages"],a["used_pages"],a["unique_bytes"]/2**30,actual_unique*8192/2**30,
                a["used_fraction"],a["runs"],a["mean_length_pages"]*8))
    archive=args.inputs/"measurements/pq-update-round8-20261129/delete-comparison.json"
    prior=json.loads(archive.read_text())
    lines.extend(["","## 第八轮 ID 顺序 SSD 实测参照","",
                  "同图同删除首批，仅列修复阶段坐标读。第八轮按物理页预算组包，"
                  "使用真实设备请求，本轮按向量有效载荷预算模拟无限长连续段。"
                  "第八轮最小档是 256 MiB。","",
                  "| 方法 | 第八轮配置 | 坐标读页 | 坐标 GiB | 平均程序请求 KiB |",
                  "|---|---|---:|---:|---:|"])
    for method,_ in METHODS:
        for arm in ("point","block-256","block-1024","block-2048"):
            r=prior["r8-"+method+"-"+arm]["updates"][0]
            pages=r["repair_coordinate_pages"]
            requests=r["coordinate_requests"]-(r["coordinates_read_pages"]-pages)
            lines.append("| {} | {} | {:,} | {:.3f} | {:.2f} |".format(
                method,arm,pages,pages*8192/2**30,pages*8/requests))
    lines.extend(["","每组的区间内外比例、两种布局的页和连续段计数见 DELETE-LOCALITY-GROUPS.tsv。"])
    dest=out/"DELETE-LOCALITY-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"删除读盘局部性模拟完成",str(dest))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("trace","formal"))
    for key in ("output","inputs","experiment","frozen","driver","simulator"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    try:
        identity=trace(a)
        if a.phase=="trace":
            status(a,"TRACE_COMPLETE",identity=identity)
        else:
            table=simulate(a,identity)
            report(a,table,identity)
    except Exception as e:
        status(a,"STOPPED",phase=a.phase,error=str(e))
        progress(a.experiment,"删除读盘局部性模拟停止",str(e))
        raise


if __name__=="__main__":
    main()
