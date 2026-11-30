"""Measure deletion candidate reuse and block-based repair on Laion."""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, sqdist, write_matrix, write_pages
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import PREP, run_workload, sample, staged_input, state_flags, vectors
from run_laion2m_pq_round6 import compare, exact_metrics, prepare_image
from run_matched_gate import read_port_layout
from run_smoke import execute, write

METHODS=(("deg",0),("active",10))
LIMITED=["--delete-prefilter",40,"--expanded-only-prefilter"]


def reuse(args):
    out=args.output
    marker=out/"candidate-reuse.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    root=out/"reuse"
    root.mkdir()
    image=root/"index"
    status(args,"DRAM_CANDIDATE_REUSE",case="preparing")
    staged_input(args,image,"delete",args.frozen/"delete-dense",args.frozen)
    plan=root/"plan.txt"
    plan.write_text("1 delete {} -\n".format(sample(args.frozen,"delete",1,0)))
    results={}
    try:
        for method,angle in METHODS:
            status(args,"DRAM_CANDIDATE_REUSE",case=method)
            raw=root/(method+".jsonl")
            flags=state_flags(image)+["--dram","--repair-usage","--report-delete-indegree","--merge-threads",8]
            if angle:
                flags+=LIMITED
            execute(root/(method+".log"),PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
            row=next(r for r in log_rows(raw) if r["phase"]=="delete")
            if row["points"]!=20000 or row["merge_threads"]!=8 or not row["repair_unique_vectors"]:
                raise RuntimeError("repair candidate instrumentation did not exercise the requested batch")
            row["uses_per_vector"]=row["repair_candidate_uses"]/row["repair_unique_vectors"]
            results[method]=row
        write(out,"candidate-reuse",results)
        progress(args.experiment,"第八轮 · 200 万 DRAM 复用统计完成",str(marker))
        return results
    finally:
        shutil.rmtree(image)


def small(args):
    out=args.output/"small"
    marker=out/"validation.json"
    if marker.is_file():
        return
    status(args,"VALIDATING_10K",case="block-vs-pointwise")
    out.mkdir()
    initial=args.experiment/"delete-gate-aligned/initial"
    deleted=matrix(args.experiment/"delete-gate-aligned/delete.bin","<u4")
    files=[out/("delete-{}.bin".format(i+1)) for i in range(2)]
    for f,part in zip(files,np.split(deleted,2)):
        write_matrix(f,part)
    plan=out/"delete.txt"
    plan.write_text("".join("{} delete {} -\n".format(i+1,f) for i,f in enumerate(files)))
    results={}
    for method,angle in METHODS:
        cases={}
        for case in ("point","block","pq"):
            work=out/(method+"-"+case)
            image,layout=prepare_image(initial,work)
            raw=work/"raw.jsonl"
            center=work/"after.sum"
            dead=work/"deleted.u32"
            flags=layout+["--merge-threads",8,"--report-delete-indegree","--center-out",center,"--deleted-out",dead]
            if angle:
                flags+=LIMITED
            if case=="block":
                flags+=["--repair-block-mib",16]
            elif case=="pq":
                flags+=["--repair-pq"]
            execute(work/"update.log",PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
            data=log_rows(raw)
            updates=[r for r in data if r["phase"]=="delete"]
            if len(updates)!=2 or any(r["merge_threads"]!=8 for r in updates):
                raise RuntimeError("10K deletion omitted a batch or changed the number of threads")
            cases[case]=dict(files={f.name:digest(f) for f in (image/"graph.pages",Path(str(raw)+".meta"),center,dead)},
                             coordinate_pages=[r["repair_coordinate_pages"] for r in updates],
                             coordinate_requests=[r["coordinate_requests"] for r in updates],
                             blocks=[r["repair_blocks"] for r in updates],
                             pq_load_ns=[r["repair_pq_load_ns"] for r in updates])
        if (cases["point"]["files"]!=cases["block"]["files"] or max(cases["block"]["blocks"])<2 or
                any(cases["pq"]["coordinate_pages"]) or not all(cases["pq"]["pq_load_ns"])):
            raise RuntimeError("10K block equality or PQ no-coordinate check failed: "+method)
        results[method]=cases
    write(out,"validation",results)
    progress(args.experiment,"第八轮 · 10K 正确性",str(marker))


def prepare_gate(args):
    out=args.output/"quality-fixture"
    marker=out/"identity.json"
    if marker.is_file():
        return out
    out.mkdir()
    archive=args.experiment/"followup-aligned"
    xy=vectors(archive/"g2-full")
    if xy.shape!=(100000,1024):
        raise RuntimeError("unexpected 100K deletion fixture")
    dead=np.sort(np.random.RandomState(20261129).choice(len(xy),1000,replace=False)).astype("<u4")
    live=np.setdiff1d(np.arange(len(xy),dtype="<u4"),dead)
    write_matrix(out/"delete.bin",dead.reshape(-1,1))
    np.save(out/"live.npy",live)
    compact=xy[live]
    write_pages(out/"coordinates.pages",compact)
    query=archive/"g2-report"
    x,y=[matrix(query/(a+".bin"),"<f4") for a in ("x","y")]
    truth={a:[] for a in ALPHAS}
    for i in range(0,len(x),25):
        dx,dy=sqdist(x[i:i+25],compact[:,:512]),sqdist(y[i:i+25],compact[:,512:])
        for a in ALPHAS:
            truth[a].append(np.argsort(a*dx+(1-a)*dy,axis=1,kind="stable")[:,:10])
    for a in ALPHAS:
        write_matrix(out/("gt-{}.bin".format(a)),np.concatenate(truth[a]).astype("<u4"))
    write(out,"identity",dict(deletions=len(dead),trace=digest(out/"delete.bin"),
         gt={str(a):digest(out/("gt-{}.bin".format(a))) for a in ALPHAS}))
    return out


def quality(args):
    marker=args.output/"pq-quality.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    status(args,"QUALITY_100K",case="deletion-pq")
    archive=args.experiment/"followup-aligned"
    fixture=prepare_gate(args)
    live=np.load(fixture/"live.npy")
    remap={int(v):idx for idx,v in enumerate(live)}
    result={}
    for method,angle in METHODS:
        results={}
        for case in ("exact","pq"):
            work=args.output/("gate-"+method+"-"+case)
            image,flags=prepare_image(archive/"g2-full",work)
            plan,raw=work/"plan.txt",work/"update.jsonl"
            plan.write_text("1 delete {} -\n".format(fixture/"delete.bin"))
            flags+=["--report-delete-indegree","--merge-threads",8]
            if angle:
                flags+=LIMITED
            if case=="pq":
                flags+=["--repair-pq"]
            execute(work/"update.log",PREP+command(args,image,plan,raw,flags,angle,device=PMEM),os.environ)
            shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
            audit=next(r for r in log_rows(raw) if r["phase"]=="audit")
            update=next(r for r in log_rows(raw) if r["phase"]=="delete")
            if case=="pq" and (update["repair_coordinate_pages"] or not update["repair_pq_load_ns"]):
                raise RuntimeError("100K PQ repair is not resident or submitted coordinate I/O")
            entries,graph=read_port_layout(image)
            if any(i not in remap for i in entries) or any(graph[i] for i in range(len(graph)) if i not in remap):
                raise RuntimeError("100K deletion retained a removed entry or row")
            compacted=([remap[e] for e in entries],[{remap[v]:r for v,r in graph[i].items()} for i in live])
            results[case]=dict(metrics=exact_metrics(args,work,fixture/"coordinates.pages",compacted,
                                                archive/"g2-report",truth=fixture),audit=audit)
        result[method]=dict(cases=results,**compare(results["exact"]["metrics"],results["pq"]["metrics"],.05))
    write(args.output,"pq-quality",result)
    progress(args.experiment,"第八轮 · PQ 删除质量门槛",str(marker))
    return result


def formal(args,gates):
    result={}
    for method,angle in METHODS:
        cases=[("point",[])]
        cases.extend(("block-{}".format(b),["--repair-block-mib",b]) for b in (256,1024,2048))
        if gates[method]["passes"]:
            cases.append(("pq",["--repair-pq"]))
        for case,opts in cases:
            label="r8-"+method+"-"+case
            if angle:
                opts=opts+["--expanded-only-prefilter"]
            run_workload(args,"delete",method,False,batches=2,label=label,prefilter=40 if angle else 0,
                         frozen=args.frozen,extra_flags=opts,keep_final=False)
            data=json.loads((args.output/(label+"-results.json")).read_text())
            if case.startswith("block-") and any(not r["repair_blocks"] or not r["coordinate_requests"]
                    or r["repair_block_peak_bytes"]>int(case.split("-")[-1])*2**20 for r in data["updates"]):
                raise RuntimeError("full-scale block budget or I/O was not exercised")
            if case=="pq" and any(r["repair_coordinate_pages"] for r in data["updates"]):
                raise RuntimeError("full-scale PQ repair submitted coordinate I/O")
            result[label]=data
    write(args.output,"delete-comparison",result)
    return result


def report(args,reuse_data,gates,cases):
    lines=["# 第八轮第 1 项 · Laion 删除按块批量修复","",
           "200 万图，1% × 2 批，8 线程，4 KiB BFS PQ，O_DIRECT。ACTIVE 使用有限预筛 K=40。",
           "坐标预算 256 MiB、1 GiB、2 GiB。块读取按物理坐标页合并，单次请求最多 2 MiB。",
           "拓扑规划覆盖 CA-PFR 可能需要的坐标。精确 Pareto 层和裁剪按原方法在组内计算。",
           "修复坐标读与入口和中心维护分开计算。平均大小取程序实际提交的坐标请求。","",
           "## 200 万 DRAM 候选复用","",
           "| 方法 | 修复节点 | 不同候选向量 | 候选使用次数 | 每向量平均次数 |",
           "|---|---:|---:|---:|---:|"]
    for method,r in reuse_data.items():
        lines.append("| {} | {:,} | {:,} | {:,} | {:.2f} |".format(
            method,r["repair_nodes"],r["repair_unique_vectors"],r["repair_candidate_uses"],r["uses_per_vector"]))
    lines.extend(["","计数以一次修复中访问某个非源点的精确向量为一次。包含 CA-PFR 用于确定 Pareto 层的距离。","",
                  "## 质量和正确性","",
                  "1 万点按块与逐点两批后的拓扑、入口元数据、中心和删除状态逐字节一致。",
                  "10 万点 PQ 质量按五个 α 的 95% 召回展开数变化检查。","",
                  "| 方法 | 逐 α 变化 | 通过 |","|---|---|---|"])
    for method,g in gates.items():
        change=" / ".join("{:+.2%}".format(r) if r is not None else "未夹住" for r in g["changes"].values())
        lines.append("| {} | {} | {} |".format(method,change,"是" if g["passes"] else "否"))
    lines.extend(["","## NVMe3 实测","",
                  "| 配置 | 批 | 点/秒 | 坐标总页 | 坐标 GiB | 修复坐标页 | 平均坐标请求 KiB | 块数 | 预读 s | 峰值块 MiB | 进程峰值 RSS MiB | 新增零入度 | Recall@10 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label,data in cases.items():
        for r,a,q in zip(data["updates"],data["audits"],data["queries"]):
            req=r["coordinate_requests"]
            pages=r["coordinates_read_pages"]
            lines.append("| {} | {} | {:.2f} | {:,} | {:.3f} | {:,} | {:.2f} | {} | {:.3f} | {:.1f} | {:.1f} | {} | {:.2%} |".format(
                label,r["batch"],r["points_per_s"],pages,pages*8192/2**30,r["repair_coordinate_pages"],
                pages*8/req if req else 0,r["repair_blocks"],r["repair_block_read_ns"]/1e9,
                r["repair_block_peak_bytes"]/2**20,r["peak_rss_kib_process"]/1024,a["new_zero_indegree"],q["recall"]))
    dest=args.output/"PQ-UPDATE-ROUND8-ITEM1-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"ITEM1_COMPLETE",report=str(dest))
    progress(args.experiment,"第八轮 · 第 1 项完成",str(dest))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("reuse","formal"))
    for key in ("output","inputs","experiment","stage","lock","driver","frozen"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        statistics=reuse(args)
        if args.phase=="reuse":
            status(args,"REUSE_COMPLETE",report=str(args.output/"candidate-reuse.json"))
        else:
            small(args)
            gates=quality(args)
            report(args,statistics,gates,formal(args,gates))
    except Exception as e:
        status(args,"STOPPED",phase=args.phase,error=str(e))
        progress(args.experiment,"第八轮停止 · "+args.phase,str(e))
        raise


if __name__=="__main__":
    main()
