"""Measure deletion stages, adaptive sparse PQ placement, and 4 KiB PQ pages."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import struct
import sys
import time

import numpy as np

from nvme_capacity import capacity
from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest
from run_followup_gates import progress
from run_laion2m_performance import log_rows, records
from run_laion2m_pq_optimization import MIB, POINTS, input_plans
from run_laion2m_pq_round2 import (
    GRID, PMEM, bind, bracket, command, configure_bfs, cpu_category, previous_bfs,
    profile_summary, query_jobs, query_rows, stage_bytes, stage_graph, status,
)
from run_laion2m_pq_round3 import (
    DECAY, MAX_INSERT_POINTS, protected_layout, query_flags, settle_update, validate_maps,
)
from run_smoke import execute, write


DELETE_PROFILES = (("active",8,30),("deg",8,600),("active",8,600),("deg",8,30),("active",4,30))


def previous(args):
    return args.inputs/"measurements/pq-update-round3-20261128"


@contextmanager
def staging(args, name, size):
    root = args.stage/("pq-round4-"+name)
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if root.exists():
            raise RuntimeError("staging image already exists: "+str(root))
        with capacity(args.stage,size,args.output,name):
            try:
                yield root
            finally:
                if root.exists():
                    shutil.rmtree(root)


def settle(args, image, name, seconds):
    if seconds == 30:
        settle_update(args,image,name)
    else:
        status(args,"SETTLING",case=name,seconds=seconds)
        time.sleep(seconds)


def configure(args,image,op,kib=8,sparse=False):
    layout = (previous(args)/"spare-layout" if sparse else
              previous_bfs(args) if op=="insert" else previous(args)/"delete-bfs")
    return configure_bfs(layout,image)+["--pq-page-kib",kib]+(["--pq-sparse"] if sparse else [])


def profile_name(method,threads,wait):
    return "delete-{}-t{}-s{}".format(method,threads,wait)


def measure(args,name,op,threads=8,kib=8,method="active",seconds=30,profile=False):
    out=args.output
    raw=out/(name+".jsonl")
    if Path(str(raw)+".meta").is_file():
        return records(raw,op,POINTS,1)[0][0]
    n=N//2 if op=="insert" else N
    with staging(args,name,stage_bytes(args,n+(POINTS if op=="insert" else 0))) as image:
        stage_graph(args,image,op)
        flags=configure(args,image,op,kib)
        if op=="insert":
            flags+=["--insert-threads",threads,"--l-ins",100]
        else:
            flags+=["--report-delete-indegree","--merge-threads",threads]
            if method=="active":
                flags+=["--delete-prefilter",40]
        prefix=bind("72-{}".format(71+threads),3)
        if profile:
            flags.append("--detail-profile")
            prefix+=["perf","record","--clockid","mono","-e","cycles:u","-F",97,
                     "--call-graph","dwarf,8192","-o",out/(name+".perf.data"),"--"]
        settle(args,image,name,seconds)
        status(args,"MEASURING",case=name)
        execute(out/(name+".log"),prefix+command(args,image,out/(op+".txt"),raw,flags,10 if method=="active" else 0),os.environ)
    r=records(raw,op,POINTS,1)[0][0]
    key="insert_threads" if op=="insert" else "merge_threads"
    if r[key]!=threads or r["pq_page_bytes"]!=kib*1024 or r["pq_write_bytes"]!=r["pq_write_pages"]*kib*1024:
        raise RuntimeError("trial geometry or team size differs from request")
    progress(args.experiment,"第四轮 · "+name,"{:.2f} 点/秒，结构审计通过。".format(r["points_per_s"]))
    return r


def smoke(args):
    out=args.output/"smoke"
    out.mkdir()
    former=previous(args)/"smoke"
    initial=args.experiment/"delete-gate-aligned/initial"
    reference=None
    for kib in (8,4):
        image=out/("insert-"+str(kib))
        shutil.copytree(initial,image)
        flags=configure_bfs(former/"bfs",image)+["--l-ins",100,"--pq-page-kib",kib]
        raw=out/("insert-{}.jsonl".format(kib))
        execute(out/("insert-{}.log".format(kib)),bind("52-55",2)+
                command(args,image,former/"insert.txt",raw,flags,device=PMEM),os.environ)
        r=records(raw,"insert",1000,1)[0][0]
        if r["pq_write_bytes"]!=r["pq_write_pages"]*kib*1024 or r["pq_page_bytes"]!=kib*1024:
            raise RuntimeError("small PQ page write bytes mismatch")
        result=(digest(image/"graph.pages"),digest(Path(str(raw)+".meta")),
                (image/"pq.pages").open("rb").read(11000*128))
        if reference is None:
            reference=result
        elif reference!=result:
            raise RuntimeError("4 KiB changed 1-thread insertion bytes")
    delete_ref=None
    query_ref=None
    for kib in (8,4):
        image=out/("delete-"+str(kib))
        shutil.copytree(initial,image)
        flags=configure_bfs(former/"bfs",image)+["--pq-page-kib",kib]
        qplan=out/"query.txt"
        query_jobs(qplan,args.experiment/"small/report",{str(a):(100,) for a in ALPHAS})
        raw=out/("query-{}.jsonl".format(kib))
        execute(out/("query-{}.log".format(kib)),bind("52-59",2)+
                command(args,image,qplan,raw,flags+["--query-threads",8],device=PMEM),os.environ)
        query=[r["result_hash"] for r in log_rows(raw)]
        if query_ref is None:
            query_ref=query
        elif query_ref!=query:
            raise RuntimeError("4 KiB changed static search output")
        raw=out/("delete-{}.jsonl".format(kib))
        execute(out/("delete-{}.log".format(kib)),bind("52-59",2)+
                command(args,image,former/"delete.txt",raw,
                        flags+["--delete-prefilter",40,"--report-delete-indegree","--merge-threads",8],device=PMEM),os.environ)
        records(raw,"delete",100,1)
        result=(digest(image/"graph.pages"),digest(Path(str(raw)+".meta")))
        if delete_ref is None:
            delete_ref=result
        elif delete_ref!=result:
            raise RuntimeError("4 KiB changed parallel ACTIVE prefiltered deletion")
    write(args.output,"smoke",dict(passed=True,executor_sha256=digest(args.driver)))


def layout_evidence(args):
    out=args.output
    compact,sparse=previous_bfs(args),previous(args)/"spare-layout"
    a,b=[np.fromfile(x/"positions.u32",dtype="<u4") for x in (compact,sparse)]
    if not np.array_equal(np.argsort(a),np.argsort(b)):
        raise RuntimeError("third-round BFS orders differ")
    code1,code2=[np.memmap(x/"pq.pages",mode="r",dtype="u1").reshape(-1,128) for x in (compact,sparse)]
    if not all(np.array_equal(code1[a[i:i+16384]],code2[b[i:i+16384]]) for i in range(0,len(a),16384)):
        raise RuntimeError("third-round PQ code identity differs")
    path=args.inputs/"measurements/updates/tune-insert"
    # Stage to PMEM, not NVMe3. The frozen initial graph stays unmodified.
    q=out/"probe"
    q.mkdir()
    plan=q/"probe.txt"
    plan.write_text("1 probe {} {}\n".format(out/"insert-x.bin",out/"insert-y.bin"),encoding="ascii")
    result={}
    for arm,is_sparse in (("append",False),("spare",True)):
        image=q/arm
        image.mkdir()
        for f in path.iterdir():
            if f.name=="pq.pages":
                shutil.copyfile(f,image/f.name)
            else:
                os.link(f,image/f.name)
        flags=configure(args,image,"insert",sparse=is_sparse)+["--dram","--l-ins",100]
        raw=q/(arm+".jsonl")
        execute(q/(arm+".log"),["nice","-n",10]+bind("56-59",2)+
                command(args,image,plan,raw,flags,device=PMEM),os.environ)
        probe=json.loads(raw.open().readline())
        previous_row=json.loads((previous(args)/("decay-"+arm+"-all.jsonl")).open().readline())
        result[arm]=dict(hash=probe["result_hash"],unmodified_pq_pages=probe["pq_read_pages"]/probe["points"],
                         first_batch={k:previous_row[k]/previous_row["points"] for k in
                                      ("pq_read_pages","pq_overlay_reads","pq_private_hits")})
    if result["append"]["hash"]!=result["spare"]["hash"]:
        raise RuntimeError("unmodified initial candidate search differs by layout")
    write(out,"layout-evidence",dict(same_order=True,same_codes=True,results=result))


def sparse_repack(args,image,batch):
    temp=image/"replacement"
    started=time.monotonic()
    status(args,"REPACKING",case="hybrid",batch=batch)
    execute(args.output/("repack-{:02d}.log".format(batch)),["nice","-n",10]+bind("64-67",2)+
            [sys.executable,__file__,"repack-sparse",image,image/"pq.pages",temp,image/"positions.u32"],os.environ)
    identity=json.loads((temp/"identity.json").read_text())
    for file in ("pq.pages","positions.u32"):
        os.replace(str(temp/file),str(image/file))
    validate_maps(image)
    duration=time.monotonic()-started
    shutil.rmtree(temp)
    result=dict(batch=batch,seconds=duration,identity=identity)
    write(args.output,"repack-{:02d}".format(batch),result)
    return result


def hybrid(args):
    out=args.output
    final=out/"final-hybrid"
    if (out/"hybrid-results.json").is_file():
        return
    updates,repacked=[],[]
    with staging(args,"hybrid",stage_bytes(args,N//2+200000)+512*MIB) as image:
        stage_graph(args,image,"insert")
        _,source_map=configure_bfs(previous(args)/"spare-layout",image)
        pos,tags=image/"positions.u32",image/"tags.u64"
        shutil.copyfile(source_map,pos)
        settle(args,image,"hybrid",30)
        rows=(previous(args)/"decay-all.txt").read_text().splitlines()
        if len(rows)!=10:
            raise RuntimeError("missing frozen 10-batch vector plan")
        while len(updates)<10:
            start=len(updates)
            tag="hybrid-part-{:02d}".format(start+1)
            plan,raw=[out/(tag+suffix) for suffix in (".txt",".jsonl")]
            plan.write_text("\n".join(rows[start:])+"\n",encoding="ascii")
            flags=["--insert-threads",8,"--l-ins",100,"--max-points",MAX_INSERT_POINTS,
                   "--pq-sparse","--pq-order",pos,"--pq-map-out",pos,"--tags-out",tags,
                   "--stop-on-pq-append-percent",20]
            if start:
                flags+=["--tags-in",tags]
            status(args,"MEASURING",case="hybrid",first_batch=start+1)
            execute(out/(tag+".log"),bind("72-79",3)+command(args,image,plan,raw,flags),os.environ)
            data=log_rows(raw)
            ins=[r for r in data if r["phase"]=="insert"]
            audits=[r for r in data if r["phase"]=="audit"]
            expected=list(range(start+1,start+1+len(ins)))
            if (not ins or any([r["batch"] for r in x]!=expected for x in (ins,audits))
                    or any(r["points"]!=20000 or r["insert_threads"]!=8 for r in ins)
                    or any(r["new_zero_indegree"] for r in audits)):
                raise RuntimeError("hybrid workload or structural audit differs")
            points=[r for r in data if r["phase"]=="repack_trigger"]
            triggers=[r["batch"] for r in ins if r["pq_append_inserts"]>4000]
            if [r["batch"] for r in points]!=triggers or triggers not in ([],expected[-1:]):
                raise RuntimeError("hybrid cutoff did not match the frozen trigger")
            shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
            validate_maps(image)
            updates.extend(ins)
            if triggers:
                repacked.append(sparse_repack(args,image,triggers[0]))
        pending=out/"final-hybrid.partial"
        shutil.copytree(image,pending)
        for f in image.iterdir():
            if digest(f)!=digest(pending/f.name):
                raise RuntimeError("copy of hybrid final snapshot differs")
        pending.rename(final)
    write(out,"hybrid-results",dict(updates=updates,repacks=repacked,pq_bytes=(final/"pq.pages").stat().st_size))


def interpolate(points, kib):
    bounds=bracket(points)
    if bounds is None:
        return dict(bracket=None,recalls=[r["recall"] for r in points])
    left,right,t=bounds
    pages=(1-t)*left["pq_read_pages"]/left["queries"]+t*right["pq_read_pages"]/right["queries"]
    return dict(bracket=[left["L"],right["L"]],mean_us=(1-t)*left["mean_us"]+t*right["mean_us"],
                pages=pages,pq_kib=pages*kib)


def page_query(args):
    out=args.output
    target=out/"pq-size-query.json"
    if target.is_file():
        return
    depths=args.inputs/"measurements/pq-update-round2-20261128/query-depths.json"
    grid=json.loads(depths.read_text())
    plan=out/"pq-size-query.txt"
    query_jobs(plan,args.inputs/"ground-truth/insert-000000",grid)
    results={}
    reference=None
    with staging(args,"pq-size-pair",2*stage_bytes(args,N//2)) as root:
        root.mkdir()
        choices={}
        for kib in (8,4):
            image=root/str(kib)
            stage_graph(args,image,"insert")
            choices[kib]=(image,configure(args,image,"insert",kib)+["--query-threads",8])
        settle(args,root,"pq-size-pair",600)
        for rep,order in enumerate(((8,4),(4,8),(8,4)),1):
            for kib in order:
                label="query-pq{}-r{}".format(kib,rep)
                image,flags=choices[kib]
                raw=out/(label+".jsonl")
                status(args,"MEASURING_QUERY",case=label)
                execute(out/(label+".log"),bind("72-79",3)+command(args,image,plan,raw,flags,seconds=10),os.environ)
                rows=query_rows(raw,grid)
                hashes={key:r["result_hash"] for key,r in rows.items()}
                if reference is None:
                    reference=hashes
                if reference!=hashes or any(r["pq_page_bytes"]!=kib*1024 for r in rows.values()):
                    raise RuntimeError("PQ page size changed static output or geometry")
                results[label]={a:interpolate([rows[a,L] for L in grid[a]],kib) for a in grid}
                write(out,"pq-size-query-progress",results)
    write(out,"pq-size-query",results)


def hybrid_query(args):
    out=args.output
    if (out/"hybrid-query.json").is_file():
        return
    snapshots={k:previous(args)/("final-"+k) for k in DECAY}
    snapshots["hybrid"]=out/"final-hybrid"
    minimum=max(struct.unpack_from("<I",(p/"index.meta").read_bytes(),28)[0] for p in snapshots.values())
    grid=[L for L in GRID if L>=minimum]
    image=snapshots["hybrid"]
    plan=out/"hybrid-tune.txt"
    query_jobs_single(plan,args.inputs/"tune-truth/insert-200000",grid)
    flags=query_flags(image,"spare")
    raw=out/"hybrid-tune.jsonl"
    execute(out/"hybrid-tune.log",["nice","-n",10]+bind("56-63",2)+
            command(args,image,plan,raw,["--dram",*flags],device=PMEM),os.environ)
    rows=query_rows(raw,{"0.5":grid})
    bounds=bracket([rows["0.5",L] for L in grid])
    if bounds is None:
        raise RuntimeError("hybrid tuning cannot bracket 95% recall")
    low,high=grid.index(bounds[0]["L"]),grid.index(bounds[1]["L"])
    chosen=set(grid[max(0,low-2):high+3])
    chosen.update(L for L in json.loads((previous(args)/"decay-query-grid.json").read_text())["depths"] if L>=minimum)
    chosen=sorted(chosen)
    plan=out/"hybrid-report.txt"
    query_jobs_single(plan,args.inputs/"ground-truth/insert-200000",chosen)
    results={}
    bytes_=sum(f.stat().st_size for source in snapshots.values() for f in source.iterdir())+64*MIB
    with staging(args,"hybrid-query",bytes_) as root:
        root.mkdir()
        for arm,source in snapshots.items():
            image=root/arm
            shutil.copytree(source,image)
            for f in source.iterdir():
                if digest(f)!=digest(image/f.name):
                    raise RuntimeError("copied query snapshot differs")
        settle(args,root,"hybrid-query",600)
        for arm in snapshots:
            label="query-hybrid-pair-"+arm
            image=root/arm
            raw=out/(label+".jsonl")
            status(args,"MEASURING_QUERY",case=label)
            flags=query_flags(image,"spare" if arm in ("hybrid","spare") else arm)
            execute(out/(label+".log"),bind("72-79",3)+command(args,image,plan,raw,flags,seconds=10),os.environ)
            rows=query_rows(raw,{"0.5":chosen})
            results[arm]=interpolate([rows["0.5",L] for L in chosen],8)
    write(out,"hybrid-query",results)


def query_jobs_single(plan,cohort,depths):
    plan.write_text("".join("0 query {} {} 0.5\n".format(cohort,L) for L in depths),encoding="ascii")


def classify_delete(stack):
    stack_text=" ".join(stack)
    region=next((key for token,key in (("refresh_repair_entries","入口更新"),
                    ("rebuild_entries","入口重建"),("modify_topology","写回"),
                    ("DualUpdate::consolidate","规划或修复")) if token in stack_text),"其他")
    return region+" / "+cpu_category(stack)


def row(args,label,op):
    return records(args.output/(label+".jsonl"),op,POINTS,1)[0][0]


def deletion_report(args):
    out=args.output
    lines=["## 删除阶段与静置配对","",
           "同一 200 万 BFS 图、相同 2,000 个删除 ID。ACTIVE 预筛 K=40，DEG 使用完整候选。"
           "各方法 8 线程的 30 秒和 600 秒条件各测一轮。文件准备和静置均在更新计时之外。", "",
           "| 方法 | 线程 | 静置 s | 点/秒 | 总 s | 规划 s | 修复墙钟 s | 写回 s | 入口 s | 其他串行 s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    measurements={}
    for method,t,s in DELETE_PROFILES:
        label=profile_name(method,t,s)
        r=row(args,label,"delete")
        measurements[method,t,s]=r
        plan,repair,writeback,entry=[r["consolidate_"+k+"_ns"]/1e9 for k in ("plan","repair_wall","write","entry")]
        residual=r["seconds"]-sum((plan,repair,writeback,entry))
        lines.append("| {} | {} | {} | {:.2f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
             method,t,s,r["points_per_s"],r["seconds"],plan,repair,writeback,entry,residual))
        write(out,label+"-cpu",profile_summary(args,label,r,classifier=classify_delete))
    lines.extend(["",
           "| 配置 | 均值扫描 s | 均值扫描坐标页 | 扫描 I/O 等待 s | 入口评分 s | Pareto 入口筛选 s | 标记删除 s |",
           "|---|---:|---:|---:|---:|---:|---:|"])
    for (method,t,s),r in measurements.items():
        lines.append("| {} | {:.3f} | {:,} | {:.3f} | {:.3f} | {:.3f} | {:.4f} |".format(
            profile_name(method,t,s),r["entry_mean_ns"]/1e9,r["entry_mean_pages"],
            r["entry_mean_io_ns"]/1e9,r["entry_score_ns"]/1e9,r["entry_frontier_ns"]/1e9,r["mark_ns"]/1e9))
    lines.extend(["","修复分项是各线程累计耗时，可能重叠。各档修复已扣除该档的 PQ 预筛时间。I/O 与锁计数是修复阶段内累计值。","",
           "| 配置 | PQ 预筛 s | 轻 / 中 / 重修复 s | DEG 重剪 s | 线程 CPU s | 拓扑 / 坐标 / PQ I/O 等待 s | 页锁获取 s |",
           "|---|---:|---|---:|---:|---|---:|"])
    for (method,t,s),r in measurements.items():
        tier=" / ".join("{:.2f}".format((a-b)/1e9) for a,b in zip(r["repair_ns"],r["repair_prefilter_ns"]))
        waits=" / ".join("{:.2f}".format(x/1e9) for x in r["repair_read_io_ns"])
        lines.append("| {} | {:.2f} | {} | {} | {:.2f} | {} | {:.3f} |".format(
            profile_name(method,t,s),r["prefilter_ns"]/1e9,tier if method=="active" else "—",
            "—" if method=="active" else "{:.2f}".format(r["consolidate_prune_ns"]/1e9),
            r["repair_cpu_ns"]/1e9,waits,r["repair_lock_ns"]/1e9))
    lines.extend(["","| 配置 | 用户态周期归属前四项 | 未解析周期 |","|---|---|---:|"])
    for method,t,s in DELETE_PROFILES:
        label=profile_name(method,t,s)
        values=json.loads((out/(label+"-cpu.json")).read_text())["weighted_cycles"]
        total=sum(values.values())
        ordered=sorted(values,key=values.get,reverse=True)[:4]
        top="；".join("{} {:.1%}".format(k,values[k]/total) for k in ordered)
        unknown=sum(v for k,v in values.items() if k.endswith("未解析符号"))
        lines.append("| {} | {} | {:.1%} |".format(label,top,unknown/total))
    lines.append("")
    for method in ("active","deg"):
        fast,long=(measurements[method,8,s] for s in (30,600))
        lines.append("{} 的 30 秒相对 600 秒吞吐变化为 {:+.2%}；两条件各一轮。".format(
            method,fast["points_per_s"]/long["points_per_s"]-1))
    a,b=(measurements["active",t,30] for t in (4,8))
    lines.extend(["","同为 30 秒静置时，ACTIVE 从 4 到 8 线程的修复墙钟减少 {:.2f} 秒，"
                  "总耗时减少 {:.2f} 秒。8 线程的入口更新单独占 {:.1%}，其中均值扫描 {:.2f} 秒。".format(
                      (a["consolidate_repair_wall_ns"]-b["consolidate_repair_wall_ns"])/1e9,
                      a["seconds"]-b["seconds"],b["consolidate_entry_ns"]/1e9/b["seconds"],b["entry_mean_ns"]/1e9)])
    return lines


def report(args):
    out=args.output
    lines=["# Laion 更新优化第四轮",""]+deletion_report(args)
    lines.extend(["","## 预留空位读页核实","",
           "初始 BFS 逻辑顺序和按 ID 恢复的 PQ 字节完全相同。两份文件的物理页边界因留空而变化。","",
           "| 布局 | 只读候选搜索 PQ 页/点 | 第 1 批 SSD PQ 页/点 | 第 1 批批内覆盖命中/点 | 私有页命中/点 |",
           "|---|---:|---:|---:|---:|"])
    evidence=json.loads((out/"layout-evidence.json").read_text())["results"]
    for name,v in evidence.items():
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(name,v["unmodified_pq_pages"],
            v["first_batch"]["pq_read_pages"],v["first_batch"]["pq_overlay_reads"],v["first_batch"]["pq_private_hits"]))
    lines.extend(["","只读候选搜索的候选 ID 和距离指纹一致。首批留空把大量原先未被修改的 PQ 页变为批次覆盖层内已有的页。","",
           "## 预留空位与触发重排","",
           "| 批 | 吞吐点/秒 | PQ 读页/点 | 回退追加比例 | 批后重排 s |",
           "|---:|---:|---:|---:|---:|"])
    hybrid_data=json.loads((out/"hybrid-results.json").read_text())
    resets={x["batch"]:x["seconds"] for x in hybrid_data["repacks"]}
    for r in hybrid_data["updates"]:
        lines.append("| {} | {:.2f} | {:.2f} | {:.2%} | {:.2f} |".format(r["batch"],r["points_per_s"],
            r["pq_read_pages"]/20000,r["pq_append_inserts"]/20000,resets.get(r["batch"],0)))
    lines.extend(["","每批严格大于 20% 时触发，批边界暂停写入并重新预留。四个末图同批上盘静置 600 秒。","",
           "| 布局 | 计入重排后点/秒 | 重排次数 | 重排 s | 末图延迟 ms | PQ 页/查询 |",
           "|---|---:|---:|---:|---:|---:|"])
    outcomes=json.loads((out/"hybrid-query.json").read_text())
    for name in (*DECAY,"hybrid"):
        if name=="hybrid":
            elapsed=sum(r["seconds"] for r in hybrid_data["updates"])
            repacks=list(resets.values())
        else:
            elapsed=sum(r["seconds"] for r in json.loads((previous(args)/("decay-"+name+"-done.json")).read_text())["batches"])
            repacks=[json.loads(p.read_text())["seconds"] for p in previous(args).glob("repack-after-*.json")] if name=="periodic" else []
        q=outcomes[name]
        v="{:.3f} | {:.2f}".format(q["mean_us"]/1000,q["pages"]) if q["bracket"] else "未夹住 | 未夹住"
        lines.append("| {} | {:.2f} | {} | {:.2f} | {} |".format(name,200000/(elapsed+sum(repacks)),len(repacks),sum(repacks),v))
    lines.extend(["","## 4 KiB 与 8 KiB PQ","",
           "拓扑和坐标页保持 8 KiB。插入各三轮，删除各一轮。静态查询同批上盘、五个 α 倒序、配对交替三轮。","",
           "| 操作 | PQ KiB | 点/秒中位数（范围） | PQ 页/点 | PQ KiB/点 |",
           "|---|---:|---:|---:|---:|"])
    for op in ("insert","delete"):
        for kib in (8,4):
            samples=[row(args,"insert-pq{}-r{}".format(kib,i),op) for i in (1,2,3)] if op=="insert" else [row(args,"delete-pq{}".format(kib),op)]
            speed=[r["points_per_s"] for r in samples]
            pg=statistics.median(r["pq_read_pages"]/POINTS for r in samples)
            lines.append("| {} | {} | {:.2f}（{:.2f}–{:.2f}） | {:.2f} | {:.2f} |".format(
                         op,kib,statistics.median(speed),min(speed),max(speed),pg,pg*kib))
    results=json.loads((out/"pq-size-query.json").read_text())
    lines.extend(["","| α | 8 / 4 KiB 延迟 ms | 8 / 4 KiB PQ 页/查询 | 8 / 4 KiB PQ KiB/查询 |",
           "|---:|---:|---:|---:|"])
    for a in map(str,ALPHAS):
        series=[[results["query-pq{}-r{}".format(k,i)][a] for i in (1,2,3)] for k in (8,4)]
        if any(r["bracket"] is None for s in series for r in s):
            lines.append("| {} | 未夹住 | 未夹住 | 未夹住 |".format(a))
            continue
        vals=[[statistics.median(r[key] for r in s)/div for s in series]
              for key,div in (("mean_us",1000),("pages",1),("pq_kib",1))]
        lines.append("| {} | {} |".format(a," | ".join("{:.2f} / {:.2f}".format(*v) for v in vals)))
    dest=out/"PQ-UPDATE-ROUND4-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"第四轮更新优化完成","删除拆解、布局触发重排与 PQ 页大小对照完成，报告见 "+str(dest)+"。")


def formal(args):
    input_plans(args,args.output)
    if not (args.output/"layout-evidence.json").is_file():
        layout_evidence(args)
    for method,t,s in DELETE_PROFILES:
        measure(args,profile_name(method,t,s),"delete",t,method=method,seconds=s,profile=True)
    lines=deletion_report(args)
    (args.output/"DELETE-BREAKDOWN.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    hybrid(args)
    hybrid_query(args)
    for rep,order in enumerate(((8,4),(4,8),(8,4)),1):
        for kib in order:
            measure(args,"insert-pq{}-r{}".format(kib,rep),"insert",kib=kib)
    for kib in (8,4):
        measure(args,"delete-pq{}".format(kib),"delete",kib=kib)
    page_query(args)
    report(args)


if __name__=="__main__":
    if len(sys.argv)==6 and sys.argv[1]=="repack-sparse":
        image,original,target,old_map=map(Path,sys.argv[2:])
        protected_layout(image,original,target,sparse=True,old_map=old_map)
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("phase",choices=("smoke","formal"))
        for name in ("output","inputs","experiment","stage","lock","driver"):
            parser.add_argument(name,type=Path)
        args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=True)
        try:
            {"smoke":smoke,"formal":formal}[args.phase](args)
        except Exception as error:
            status(args,"STOPPED",phase=args.phase,error=str(error))
            progress(args.experiment,"第四轮停止 · "+args.phase,str(error))
            raise
