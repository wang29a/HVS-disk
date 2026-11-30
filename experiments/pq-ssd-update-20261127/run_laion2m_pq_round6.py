"""Run the sixth Laion external-PQ update optimization experiments."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import struct

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, sqdist, write_matrix, write_pages
from run_delete_gate import read_deleted_original
from run_followup_gates import LARGE_DEPTHS, progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round3 import protected_layout
from run_laion2m_pq_round5 import PREP, SLOTS, run_workload, seed_center, vectors
from run_matched_gate import exact_layout, matched, read_port_layout
from run_smoke import execute, original_matrix, write

DELETIONS = (("a-active-k40","active",40), ("a-active-k60","active",60),
             ("a-active-k100","active",100), ("a-active-full","active",0),
             ("a-deg-full","deg",0))
INSERTS = (("b-baseline",()),("b-cache8",("--update-cache-mib",8)),
           ("b-sort2",("--cluster-insert","--update-cache-mib",2)),
           ("b-sort8",("--cluster-insert","--update-cache-mib",8)))
REFRESH = (("c-no-refresh",1),("c-batch-refresh",2),("c-pq-refresh",3))


def raw(args,label):
    return json.loads((args.output/(label+"-results.json")).read_text())


def quality_a(args):
    for label,method,k in DELETIONS:
        run_workload(args,"delete",method,False,batches=2,label=label,prefilter=k,frozen=args.frozen,keep_final=False)
    base=raw(args,"a-deg-full")
    available=[]
    report=[]
    for label,method,k in DELETIONS:
        data=raw(args,label)
        rows=[]
        for u,a,q,ba,bq in zip(data["updates"],data["audits"],data["queries"],base["audits"],base["queries"]):
            rows.append(dict(batch=u["batch"],seconds=u["seconds"],points_per_s=u["points_per_s"],
                             new_zero=a["new_zero_indegree"],unreachable_live=a["unreachable_live"],recall=q["recall"],
                             mean_ms=q["mean_us"]/1000,read_pages={f:u[f+"_read_pages"]
                                                                  for f in ("topology","coordinates","pq")},
                             zero_pass=a["new_zero_indegree"]<=2*ba["new_zero_indegree"],
                             recall_pass=q["recall"]+.003+1e-12>=bq["recall"]))
        passed=all(r["zero_pass"] and r["recall_pass"] for r in rows)
        elapsed=sum(r["seconds"] for r in rows)
        if method=="active" and passed:
            available.append((elapsed,k))
        report.append(dict(label=label,prefilter=k,passes=passed,rows=rows,combined_points_per_s=40000/elapsed))
    chosen=min(available)[1] if available else None
    original_needed=not all(r["zero_pass"] for r in next(r for r in report if r["label"]=="a-active-full")["rows"])
    result=dict(cases=report,selected_prefilter=chosen,native_vs_port_needed=original_needed,
                native_trigger="ACTIVE full exceeds 2x the DEG count in either batch",
                selection="highest aggregate throughput among ACTIVE arms passing both thresholds in both batches")
    write(args.output,"a-results",result)
    progress(args.experiment,"第六轮 · A1 删除对照完成",str(args.output/"a-results.json"))
    return result


def gate_tools(args):
    return args.experiment/"pq-update-round2-20261128/exact-navigation"


def native_delete(args):
    out=args.output/"a-native-100k"
    marker=out/"result.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    status(args,"QUALITY_100K",case="original-vs-port-delete")
    out.mkdir()
    source=args.experiment/"followup-aligned"
    initial=source/"g2-full"
    query=source/"g2-report"
    xy=vectors(initial)
    n=len(xy)
    dead=np.sort(np.random.RandomState(20261129).choice(n,n//100,replace=False)).astype("<u4")
    live=np.setdiff1d(np.arange(n,dtype="<u4"),dead)
    deleted=out/"delete.bin"
    trace=out/"delete.ids"
    write_matrix(deleted,dead.reshape(-1,1))
    trace.write_bytes(struct.pack("<I",len(dead))+dead.tobytes())
    coords=out/"coordinates.pages"
    compact=xy[live]
    write_pages(coords,compact)
    qx,qy=[matrix(query/(a+".bin"),"<f4") for a in ("x","y")]
    truths={a:[] for a in ALPHAS}
    for i in range(0,len(qx),25):
        d1,d2=sqdist(qx[i:i+25],compact[:,:512]),sqdist(qy[i:i+25],compact[:,512:])
        for a in ALPHAS:
            truths[a].append(np.argsort(a*d1+(1-a)*d2,axis=1,kind="stable")[:,:10])
    for a in ALPHAS:
        write_matrix(out/("gt-{}.bin".format(a)),np.concatenate(truths[a]).astype("<u4"))
    before=original_matrix(query/"gt-0.1.bin",out/"before.ivecs","<u4")
    after_bin=out/"after.bin"
    write_matrix(after_bin,live[np.concatenate(truths[.1])].astype("<u4"))
    after=original_matrix(after_bin,out/"after.ivecs","<u4")
    inputs=[]
    for axis,data in (("x",xy[:,:512]),("y",xy[:,512:])):
        path=out/(axis+".bin")
        write_matrix(path,data)
        inputs.append(original_matrix(path,out/(axis+".fvecs"),"<f4"))
    qpaths=[original_matrix(query/(name+".bin"),out/("query-"+name+".fvecs"),"<f4") for name in ("alpha-0.1","x","y")]
    original=Path("/mnt/nvme3/linsy/EPDG/DEG")
    native=out/"native-driver"
    archive=args.experiment/"matched-small/active-insert-export.cpp"
    lib=original/"build/src/libSTKQ.a"
    makeflags=original/"build/test/CMakeFiles/insert.dir/flags.make"
    flags=[v for line in makeflags.read_text().splitlines() if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS ="))
           for v in shlex.split(line.split("=",1)[1])]
    execute(out/"compile-native.log",PREP+["g++-11",*flags,"-rdynamic",archive,lib,"-ltbb","-o",native],os.environ)
    start=source/"g2-full.legacy"
    initial_graph=read_port_layout(initial)
    native_input=read_deleted_original(start,n)
    if native_input!=initial_graph:
        raise RuntimeError("native and port initial graph or intervals differ")
    native_final=out/"native-final.legacy"
    execute(out/"native.log",PREP+[native,start,*inputs,trace,before,after,200,40,1,1,8,100,10,10,*qpaths],
            dict(os.environ,HVS_ACTIVE_EXPORT_GRAPH=str(native_final),OMP_NUM_THREADS="1"))
    plan=out/"delete.txt"
    plan.write_text("1 delete {} -\n".format(deleted))
    image,port_flags=prepare_image(initial,out/"port")
    port=out/"port-final"
    execute(out/"port.log",PREP+command(args,image,plan,out/"port.jsonl",port_flags+
            ["--report-delete-indegree","--dram-export",port],device=PMEM),os.environ)
    graphs={"original":read_deleted_original(native_final,n),"port":read_port_layout(port)}
    remap={int(v):i for i,v in enumerate(live)}
    prior=np.bincount([v for r in initial_graph[1] for v in r],minlength=n)
    rows={}
    for key,(entries,graph) in graphs.items():
        if any(int(i) not in remap for i in entries) or any(graph[i] for i in dead):
            raise RuntimeError("deletion graph retained a removed entry or row")
        current=np.bincount([v for i in live for v in graph[i]],minlength=n)
        new_zero=int(((prior[live]>0)&(current[live]==0)).sum())
        compacted=([remap[e] for e in entries],[{remap[v]:intervals for v,intervals in graph[i].items()} for i in live])
        target=out/("evaluate-"+key)
        target.mkdir()
        rows[key]=dict(new_zero=new_zero,metrics=exact_metrics(args,target,coords,compacted,query,truth=out))
    result=dict(cases=rows,native_library_sha256=digest(lib),native_driver_sha256=digest(native),
                initial_graph_sha256=digest(start),trace_sha256=digest(trace),
                ratio=compare(rows["original"]["metrics"],rows["port"]["metrics"],.10)["changes"])
    write(out,"result",result)
    return result


def exact_metrics(args,out,coords,graph,query,truth=None):
    entries,rows=graph
    nav=gate_tools(args)
    manifest=exact_layout(out/"exact",coords,entries,rows)
    result={}
    truth=truth or query
    depths=[L for L in LARGE_DEPTHS if L>=len(entries)]
    for alpha in ALPHAS:
        jobs,score=[out/("exact-{}{}".format(alpha,suffix)) for suffix in (".jobs",".json")]
        for scan in (depths[:13],depths):
            jobs.write_text("".join("L{} DEG_on {} 10 0 {}\n".format(L,L,alpha) for L in scan))
            execute(out/("exact-{}.log".format(alpha)),PREP+[nav,manifest,query/"x.bin",query/"y.bin",
                    query/("alpha-{}.bin".format(alpha)),truth/("gt-{}.bin".format(alpha)),"-",
                    score,"dram",4,0,"exact",jobs,"-",1],os.environ)
            result[str(alpha)]=matched([dict(r,expanded=r["graphs"][0]["expanded"]) for r in json.loads(score.read_text())])
            if result[str(alpha)]["expanded"] is not None:
                break
    return result


def compare(base, trial, limit):
    ratio={}
    for a,ref in base.items():
        lhs,rhs=ref["expanded"],trial[a]["expanded"]
        ratio[a]=rhs/lhs-1 if lhs and rhs is not None else None
    return dict(changes=ratio,passes=all(x is not None and x<=limit for x in ratio.values()))


def prepare_image(source,work):
    work.mkdir(parents=True)
    image=work/"image"
    shutil.copytree(source,image)
    layout=work/"bfs"
    protected_layout(image,image/"pq.pages",layout,page_slots=SLOTS)
    shutil.copyfile(layout/"pq.pages",image/"pq.pages")
    seed=work/"seed.sum"
    seed_center(image,seed)
    return image,["--pq-page-kib",4,"--center-state",seed,"--pq-order",layout/"positions.u32","--l-ins",100]


def insert_gate_arm(args,work,source,x,y,cfg,threads):
    image,flags=prepare_image(source,work)
    plan=work/"plan.txt"
    plan.write_text("1 insert {} {}\n".format(x,y))
    final=work/"updated"
    raw=work/"update.jsonl"
    tags=work/"tags.u64"
    execute(work/"update.log",PREP+command(args,image,plan,raw,flags+list(cfg)+["--insert-threads",threads,
            "--report-entry-set","--tags-out",tags,"--dram-export",final],device=PMEM),os.environ)
    logs=log_rows(raw)
    ins,audit=[next(r for r in logs if r["phase"]==phase) for phase in ("insert","audit")]
    if audit["new_zero_indegree"] or ins["insert_threads"]!=threads:
        raise RuntimeError("insertion gate structure or thread count failed")
    n=ins["points"]+len(vectors(source))
    tags=np.fromfile(tags,dtype="<u8")
    if len(tags)!=n or not np.array_equal(np.sort(tags), np.arange(n,dtype="<u8")):
        raise RuntimeError("update changed external IDs")
    return final,tags,ins


def tagged_graph(image,tags):
    entries, rows=read_port_layout(image)
    ids=tags.tolist()
    canonical=[None]*len(rows)
    for i,row in enumerate(rows):
        canonical[ids[i]]={ids[j]:r for j,r in row.items()}
    return [ids[i] for i in entries],canonical


def b_smoke(args):
    out=args.output/"b-smoke"
    initial=args.experiment/"delete-gate-aligned/initial"
    out.mkdir()
    x,y=[out/(axis+".bin") for axis in ("x","y")]
    for path,axis in ((x,"x"),(y,"y")):
        write_matrix(path,matrix(args.inputs/("insert-"+axis+".bin"),"<f4")[:1000])
    combinations={"base":(),"cache":("--update-cache-mib",8),"sort":("--cluster-insert",),
                  "sort-cache":("--cluster-insert","--update-cache-mib",2)}
    graphs, evidence={},{}
    for label,cfg in combinations.items():
        image,tags,stats=insert_gate_arm(args,out/label,initial,x,y,cfg,1)
        graphs[label]=tagged_graph(image,tags)
        evidence[label]=dict(physical_id_tags=digest(out/label/"tags.u64"),
                             graph_sha256=digest(image/"graph.pages"),hits=stats["update_cache_hits"])
    if (graphs["base"]!=graphs["cache"] or graphs["sort"]!=graphs["sort-cache"] or
        graphs["base"]==graphs["sort"] or evidence["sort"]["physical_id_tags"]==evidence["base"]["physical_id_tags"] or
        not (evidence["cache"]["hits"] and evidence["sort-cache"]["hits"])):
        raise RuntimeError("10K cache/order validation did not pass")
    write(out,"validation",evidence)


def refresh_smoke(args):
    out=args.output/"c-smoke"
    if (out/"validation.json").is_file():
        return
    out.mkdir()
    initial=args.experiment/"delete-gate-aligned/initial"
    sample=args.output/"b-smoke"
    graphs,evidence={},{}
    for label,mode in REFRESH:
        image,tags,r=insert_gate_arm(args,out/label,initial,sample/"x.bin",sample/"y.bin",("--deferred-backlinks",mode),1)
        graphs[label]=tagged_graph(image,tags)
        evidence[label]=dict(refreshed=r["backlink_refresh_rows"],prefiltered=r["backlink_refresh_prefilter_rows"])
    n=len(vectors(initial))
    full_range=sum(v>=n and ranges==b"\x00\x64\x00\x00"
                   for row in graphs["c-no-refresh"][1][:n] for v,ranges in row.items())
    if (not full_range or not evidence["c-batch-refresh"]["refreshed"] or
        graphs["c-batch-refresh"]!=graphs["c-pq-refresh"] or evidence["c-pq-refresh"]["prefiltered"]):
        raise RuntimeError("deferred range or K=40 refresh validation failed")
    write(out,"validation",dict(cases=evidence,full_range_backlinks=full_range,refreshed_graphs_equal=True))


def quality_insert(args,label,flags):
    out=args.output/("gate-"+label)
    marker=out/"metrics.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    status(args,"QUALITY_100K",case=label)
    source=args.experiment/"followup-aligned"
    image,tags,stats=insert_gate_arm(args,out,source/"g2-initial",source/"g2-insert-x.bin",source/"g2-insert-y.bin",flags,8)
    ordered=vectors(image)[np.argsort(tags)]
    correct=vectors(source/"g2-full")
    if ordered.shape!=correct.shape or not np.array_equal(ordered,correct):
        raise RuntimeError("100K insertion changed per-tag coordinates")
    metrics=exact_metrics(args,out,source/"g2-full/coordinates.pages",tagged_graph(image,tags),source/"g2-report")
    write(out,"metrics",dict(metrics=metrics,refresh_prefilter_rows=stats["backlink_refresh_prefilter_rows"]))
    return json.loads(marker.read_text())


def outcomes(args,labels):
    out={}
    for label in labels:
        data=raw(args,label)
        seconds=sum(r["seconds"] for r in data["updates"])
        out[label]=dict(points_per_s=sum(r["points"] for r in data["updates"])/seconds,
                        updates=data["updates"],queries=data["queries"],audits=data["audits"])
    return out


def measure_b(args):
    status(args,"VALIDATING",case="10k-lru-and-order")
    if not (args.output/"b-smoke/validation.json").is_file():
        b_smoke(args)
    baseline=quality_insert(args,"always",())["metrics"]
    sorted_quality=quality_insert(args,"sorted",("--cluster-insert","--update-cache-mib",8))
    gate=compare(baseline,sorted_quality["metrics"],.05)
    labels=[]
    for label,flags in INSERTS:
        if "--cluster-insert" in flags and not gate["passes"]:
            continue
        run_workload(args,"insert","active",False,batches=3,label=label,frozen=args.frozen,extra_flags=flags,keep_final=False)
        labels.append(label)
    data=outcomes(args,labels)
    chosen=max((k for k in data if k.startswith("b-sort") and data[k]["points_per_s"]>data["b-baseline"]["points_per_s"]),
               key=lambda k:data[k]["points_per_s"],default=None)
    result=dict(gate=gate,baseline_100k=baseline,sorted_100k=sorted_quality["metrics"],cases=data,chosen_sorted=chosen)
    write(args.output,"b-results",result)
    progress(args.experiment,"第六轮 · B 插入排序与私有缓存完成",str(args.output/"b-results.json"))
    return result


def measure_c(args,b):
    refresh_smoke(args)
    baseline=b["baseline_100k"]
    controls={}
    accepted=[]
    for label,mode in REFRESH:
        result=quality_insert(args,label,("--deferred-backlinks",mode))
        controls[label]=dict(result,**compare(baseline,result["metrics"],.10))
        if controls[label]["passes"]:
            accepted.append(label)
    for label,mode in REFRESH:
        if label in accepted:
            run_workload(args,"insert","active",False,batches=3,label=label,frozen=args.frozen,
                         extra_flags=("--deferred-backlinks",mode),keep_final=False)
    data=outcomes(args,accepted)
    base=b["cases"]["b-baseline"]["points_per_s"]
    best=max((k for k,v in data.items() if v["points_per_s"]>base),key=lambda k:data[k]["points_per_s"],default=None)
    combo=None
    if best and b["chosen_sorted"]:
        combo="bc-combined"
        flags=dict(INSERTS)[b["chosen_sorted"]]+("--deferred-backlinks",dict(REFRESH)[best])
        result=quality_insert(args,combo,flags)
        controls[combo]=dict(result,**compare(baseline,result["metrics"],.10))
        if controls[combo]["passes"]:
            run_workload(args,"insert","active",False,batches=3,label=combo,frozen=args.frozen,
                         extra_flags=flags,keep_final=False)
            data.update(outcomes(args,[combo]))
    result=dict(gates=controls,cases=data,chosen=best,combo=combo)
    write(args.output,"c-results",result)
    progress(args.experiment,"第六轮 · C 区间延迟更新完成",str(args.output/"c-results.json"))
    return result


def report(args,a,b,c,native):
    lines=["# Laion 外存 PQ 更新第六轮","",
           "Laion 200 万。8 线程、4 KiB BFS PQ、L_ins=100、零全局 PQ 缓存、O_DIRECT。"
           "增量入口中心与线程缓冲沿用第五轮。各组从同一张初始图出发，无留空。",
           "","## A · 删除质量","",
           "| 配置 | 批 | 点/秒 | 新增零入度 | 不可达存活点 | Recall@10 | 查询 ms | 拓扑 / 坐标 / PQ 读页 |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for test in a["cases"]:
        for r in test["rows"]:
            pages=" / ".join("{:,}".format(r["read_pages"][k]) for k in ("topology","coordinates","pq"))
            lines.append("| {} | {} | {:.2f} | {} | {} | {:.2%} | {:.3f} | {} |".format(
                test["label"],r["batch"],r["points_per_s"],r["new_zero"],r["unreachable_live"],
                r["recall"],r["mean_ms"],pages))
    selected=a["selected_prefilter"]
    if selected is None:
        chosen="没有 ACTIVE 档位同时满足两项门槛，K 保持待定。"
    else:
        chosen="选用 {}。该配置在两批都满足结构和召回门槛，在合格 ACTIVE 档位中总耗时最短。".format(
            "无预筛" if selected==0 else "K={}".format(selected))
    lines.extend(["",chosen,"两批均按 α=0.5、L=100，使用当前点集 GT。"
                  "A2 在无预筛 ACTIVE 任一批新增零入度超过 DEG 同批两倍时触发。"])
    if native:
        lines.extend(["","100K 同图同点删除、统一精确导航。","",
                      "| 方法 | 新增零入度 | 五个 α 的 95% 召回展开数 |",
                      "|---|---:|---|"])
        for label,row in native["cases"].items():
            expanded=" / ".join(format(v["expanded"],".2f") if v["expanded"] is not None else "未夹住"
                                for v in row["metrics"].values())
            lines.append("| {} | {} | {} |".format(label,row["new_zero"],expanded))
        orig,port=[native["cases"][x]["new_zero"] for x in ("original","port")]
        if orig and orig==port:
            lines.append("\n原版和移植版都产生了新增零入度，数量一致。")
        elif orig:
            lines.append("\n原版也产生新增零入度；移植版与原版的差额为 {:+d}。".format(port-orig))
        elif port:
            lines.append("\n这条 100K 轨迹的新增零入度仅出现在移植版。")
        else:
            lines.append("\n这条 100K 轨迹没有复现新增零入度。")
    elif not a["native_vs_port_needed"]:
        lines.extend(["","A2 的触发条件未达到。"])
    lines.extend(["","## B · 插入排序与私有缓存","",
                  "k-means 使用固定种子 20261129，拼接原始向量，执行 8 次迭代。连续簇分配给更新线程，"
                  "外部 tag 按原输入索引保留。私有缓存的命中率按进入页存储层的拓扑和 PQ 缓存查找计。","",
                  "| 配置 | 批 | 点/秒 | PQ / 拓扑 / 坐标读页/点 | 私有 LRU 命中率 | k-means / 排序 s | 峰值 RSS MiB |",
                  "|---|---:|---:|---|---:|---|---:|"])
    base=b["cases"]["b-baseline"]["points_per_s"]
    for label,data in b["cases"].items():
        for r in data["updates"]:
            hits=r["update_cache_hits"]
            attempts=hits+r["update_cache_misses"]
            rate="{:.2%}".format(hits/attempts) if attempts else "—"
            pages=" / ".join("{:.2f}".format(r[f+"_read_pages"]/r["points"]) for f in ("pq","topology","coordinates"))
            lines.append("| {} | {} | {:.2f} | {} | {} | {:.3f} / {:.3f} | {:.1f} |".format(
                label,r["batch"],r["points_per_s"],pages,rate,r["kmeans_ns"]/1e9,r["sort_ns"]/1e9,
                r["peak_rss_kib_process"]/1024))
    lines.extend(["","100K 质量门槛结果。","",
                  "| 配置 | 五个 α 的 95% 召回展开数相对增幅 | 通过 |",
                  "|---|---|---|"])
    gates={"B-sort":b["gate"],**c["gates"]}
    for label,g in gates.items():
        change=" / ".join("{:+.2%}".format(x) if x is not None else "未夹住" for x in g["changes"].values())
        lines.append("| {} | {} | {} |".format(label,change,"是" if g["passes"] else "否"))
    lines.extend(["","三批合计吞吐相对本轮总是重剪基线。",""])
    for label,data in b["cases"].items():
        lines.append("{} 为 {:.2f} 点/秒（{:+.2%}）。".format(label,data["points_per_s"],data["points_per_s"]/base-1))
    lines.extend(["","## C · 区间延迟刷新","",
                  "K=40 预筛的输入是现存的邻居表，度数上限也是 40。"
                  "每批实际预筛行数单独记录。反向维护为线程累计时间，刷新为墙钟，吞吐含刷新。","",
                  "| 配置 | 批 | 点/秒 | 反向维护 s | 刷新 s | 刷新行 / 预筛行 | 坐标读页/点 | Recall@10 | 查询 ms |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---:|"])
    for label,data in {"always":b["cases"]["b-baseline"],**c["cases"]}.items():
        for r,q in zip(data["updates"],data["queries"]):
            lines.append("| {} | {} | {:.2f} | {:.3f} | {:.3f} | {} / {} | {:.2f} | {:.2%} | {:.3f} |".format(
                label,r["batch"],r["points_per_s"],r.get("phase_ns",[0]*5)[4]/1e9,r["backlink_refresh_ns"]/1e9,
                r["backlink_refresh_rows"],r["backlink_refresh_prefilter_rows"],r["coordinates_read_pages"]/r["points"],
                q["recall"],q["mean_us"]/1000))
    old=raw_from(args.frozen,"insert-active")
    reference=60000/sum(r["seconds"] for r in old["updates"][:3])
    lines.extend(["","第五轮同三批、总是重剪的归档吞吐为 {:.2f} 点/秒。本轮复测为 {:.2f} 点/秒。".format(reference,base),""])
    for label,data in c["cases"].items():
        lines.append("{} 为 {:.2f} 点/秒（{:+.2%}）。".format(label,data["points_per_s"],data["points_per_s"]/base-1))
    if not c["combo"]:
        lines.extend(["","组合条件未达到。"])
    dest=args.output/"PQ-UPDATE-ROUND6-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"第六轮完成",str(dest))


def raw_from(folder,label):
    return json.loads((folder/(label+"-results.json")).read_text())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("a","post","verify"))
    for name in ("output","inputs","experiment","stage","lock","driver","frozen"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.phase=="a":
            quality_a(args)
            status(args,"A1_COMPLETE",result=str(args.output/"a-results.json"))
        elif args.phase=="verify":
            if not (args.output/"b-smoke/validation.json").is_file():
                b_smoke(args)
            refresh_smoke(args)
        else:
            a=json.loads((args.output/"a-results.json").read_text())
            native=native_delete(args) if a["native_vs_port_needed"] else None
            b=measure_b(args)
            c=measure_c(args,b)
            report(args,a,b,c,native)
    except Exception as error:
        if args.phase!="verify":
            status(args,"STOPPED",phase=args.phase,error=str(error))
        progress(args.experiment,"第六轮停止 · "+args.phase,str(error))
        raise
