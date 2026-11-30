"""Laion deferred-backlink aging and expanded-only CA-PFR prefilter."""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import struct

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, pack_graph, write_matrix, write_pages
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import GRID, PMEM, bracket, command, query_rows, status
from run_laion2m_pq_round3 import protected_layout
from run_laion2m_pq_round4 import interpolate, settle, staging
from run_laion2m_pq_round5 import (CPU, PREP, SLOTS, make_query_plan, metadata, run_workload, seed_center,
                                 state_flags, validate_maps_for_checkpoint, vectors)
from run_laion2m_pq_round6 import exact_metrics, prepare_image, tagged_graph
from run_smoke import execute, write

METHODS = ("active","deg")
ANGLE = {"active":10, "deg":0}
THRESHOLD = 10
STALE_FILE = "stale.u64"


def deferred_flags(image,refresh=False):
    stale=image/STALE_FILE
    flags=["--deferred-backlinks",1,"--stale-out",stale]
    if stale.is_file():
        flags+=["--stale-in",stale]
    if refresh:
        flags+=["--refresh-every",5,"--refresh-min-stale",THRESHOLD]
    return flags


def valid_stale(image,expected):
    path=image/STALE_FILE
    n,_,_,_=metadata(image)
    with path.open("rb") as handle:
        count,=struct.unpack("<I",handle.read(4))
        masks=np.fromfile(handle,dtype="<u8")
    lut=np.unpackbits(np.arange(256,dtype="u1")[:,None],axis=1).sum(axis=1)
    actual=int(lut[masks.view("u1")].sum())
    if count!=n or len(masks)!=n or np.any(masks>>40) or actual!=expected:
        raise RuntimeError("stale-edge checkpoint failed independent popcount")
    return masks


def persist(raw,image):
    shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
    validate_maps_for_checkpoint(image)
    row=next(r for r in reversed(log_rows(raw)) if r["phase"]=="audit")
    if "stale_edges" in row:
        return valid_stale(image,row["stale_edges"])


def smoke(args):
    out=args.output/"smoke"
    marker=out/"validation.json"
    if marker.is_file():
        return
    status(args,"VALIDATING",case="10k-stale-checkpoint-and-prefilter")
    out.mkdir()
    sample=[out/(axis+".bin") for axis in ("x","y")]
    for a,path in zip(("x","y"),sample):
        write_matrix(path,matrix(args.inputs/("insert-"+a+".bin"),"<f4")[:1000])
    initial=args.experiment/"delete-gate-aligned/initial"
    result={}
    for method in METHODS:
        cases={}
        for name in ("full","resume","refresh"):
            work=out/(method+"-"+name)
            image,flags=prepare_image(initial,work)
            shutil.copyfile(flags[flags.index("--pq-order")+1],image/"positions.u32")
            shutil.copyfile(flags[flags.index("--center-state")+1],image/"center.sum")
            chunks=((1,2),) if name!="resume" else ((1,),(2,))
            audited=[]
            for batches in chunks:
                number=batches[0]
                raw=work/("trial-{}.jsonl".format(number))
                plan=work/("plan-{}.txt".format(number))
                parts=[]
                for b in batches:
                    paths=[]
                    for a,path in zip(("x","y"),sample):
                        dst=work/("batch-{}-{}.bin".format(b,a))
                        write_matrix(dst,matrix(path,"<f4")[(b-1)*500:b*500])
                        paths.append(dst)
                    parts.append("{} insert {} {}\n".format(b,*paths))
                plan.write_text("".join(parts))
                opt=state_flags(image,updating=True)+deferred_flags(image)+["--l-ins",100]
                if name=="refresh":
                    opt+=["--refresh-every",2,"--refresh-min-stale",THRESHOLD]
                execute(work/("trial-{}.log".format(number)),PREP+command(args,image,plan,raw,opt,ANGLE[method],device=PMEM),os.environ)
                persist(raw,image)
                audited.extend(log_rows(raw))
                if name=="resume" and number==1:
                    tmp=image/"repacked"
                    protected_layout(image,image/"pq.pages",tmp,old_map=image/"positions.u32",page_slots=SLOTS)
                    for file in ("pq.pages","positions.u32"):
                        os.replace(tmp/file,image/file)
                    shutil.rmtree(tmp)
            cases[name]=dict(graph=digest(image/"graph.pages"),mask=digest(image/STALE_FILE),
                             remaining=[r["stale_edges"] for r in audited if r["phase"]=="audit"],
                             refreshed=[r["backlink_refresh_rows"] for r in audited if r["phase"]=="insert"])
        if (cases["full"]!=cases["resume"] or not cases["full"]["remaining"][-1] or
            not cases["refresh"]["refreshed"][-1] or cases["refresh"]["remaining"][-1]>=cases["full"]["remaining"][-1]):
            raise RuntimeError("10K delayed edge checkpoint/periodic ACAR check failed: "+method)
        result[method]=cases
    deletion={}
    for label,k in (("full",0),("limited-disabled",100000),("limited-k40",40)):
        work=out/label
        image,flags=prepare_image(initial,work)
        plan,raw=work/"plan.txt",work/"update.jsonl"
        plan.write_text("1 delete {} -\n".format(args.experiment/"delete-gate-aligned/delete.bin"))
        if k:
            flags+=["--expanded-only-prefilter","--delete-prefilter",k]
        execute(work/"update.log",PREP+command(args,image,plan,raw,flags+["--report-delete-indegree"],device=PMEM),os.environ)
        r=next(r for r in log_rows(raw) if r["phase"]=="delete")
        deletion[label]=dict(graph=digest(image/"graph.pages"),removed=r["prefilter_removed"],
                             protected=r["prefilter_protected"])
    if (deletion["full"]!=deletion["limited-disabled"] or not deletion["limited-k40"]["removed"]
        or not deletion["limited-k40"]["protected"]):
        raise RuntimeError("10K expanded-only filtering check failed")
    result["deletion"]=deletion
    write(out,"validation",result)
    progress(args.experiment,"第七轮 · 1 万点验证通过",str(marker))


def prepare_80k(args, announce=True):
    out=args.output/"quality-fixture"
    ready=out/"identity.json"
    if ready.is_file():
        return out
    if announce:
        status(args,"BUILDING_80K",case="quality-fixture")
    out.mkdir()
    frozen=args.experiment/"followup-aligned"
    builder=args.inputs/"archived-B1/build-B"
    expected=json.loads((args.inputs/"identity.json").read_text())["full_graph"]["signature"]["binary"]
    if digest(builder)!=expected:
        raise RuntimeError("archived B builder failed identity")
    xy=vectors(frozen/"g2-full")
    if xy.shape!=(100000,1024):
        raise RuntimeError("unexpected 100K coordinate dimensions")
    base=[out/("base-"+a+".bin") for a in ("x","y")]
    for f,axis in zip(base,(0,512)):
        write_matrix(f,xy[:80000,axis:axis+512])
    raw=out/"source"
    raw.mkdir()
    cmd=PREP+[builder,"dual",*base,80000,512,512,8,raw]
    execute(out/"build.log",cmd,dict(os.environ,HVS_SOURCE_ONLY="1",HVS_FULL_ONLY="1",OMP_NUM_THREADS="8"))
    proof=json.loads((raw/"reverse-insert-stats.json").read_text())
    if proof["reverse_always_prune"]!=1 or proof["B_reprunes"]!=proof["reverse_targets"]:
        raise RuntimeError("80K builder did not use B policy")
    initial=out/"initial"
    initial.mkdir()
    pack_graph(raw/"float-graph.bin",raw/"full.meta",initial,out/"initial.legacy",None,None)
    write_pages(initial/"coordinates.pages",xy[:80000])
    previous=frozen/"g2-initial"
    codes=np.memmap(previous/"pq.pages",mode="r",dtype="u1").reshape(-1,128)
    write_pages(initial/"pq.pages",codes[:80000])
    for f in ("emb_pq_pivots.bin","loc_pq_pivots.bin"):
        shutil.copyfile(previous/f,initial/f)
    write_matrix(initial/"centers.bin",xy[:80000].mean(axis=0,dtype=np.float64).astype("<f4")[None,:])
    plan=out/"insert.txt"
    rows=[]
    for batch in range(1,11):
        first=80000+2000*(batch-1)
        names=[out/("batch-{}-{}.bin".format(batch,a)) for a in ("x","y")]
        for file,axis in zip(names,(0,512)):
            write_matrix(file,xy[first:first+2000,axis:axis+512])
        rows.append("{} insert {} {}\n".format(batch,*names))
    plan.write_text("".join(rows))
    write(out,"identity",dict(builder=expected,initial=80000,inserts=20000,batch_points=2000,
                             graph=digest(initial/"graph.pages"),pq=digest(initial/"pq.pages"),
                             coordinates=digest(initial/"coordinates.pages"),
                             report_gt={str(a):digest(frozen/"g2-report"/("gt-{}.bin".format(a))) for a in ALPHAS}))
    return out


def quality_arm(args,method,variant):
    label="{}-{}".format(method,variant)
    out=args.output/("quality-"+label)
    marker=out/"metrics.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    status(args,"QUALITY_100K",case=label)
    fixture=prepare_80k(args)
    image,base=prepare_image(fixture/"initial",out)
    shutil.copyfile(base[base.index("--pq-order")+1],image/"positions.u32")
    shutil.copyfile(base[base.index("--center-state")+1],image/"center.sum")
    lines=(fixture/"insert.txt").read_text().splitlines(keepends=True)
    audits=[]
    for first in (0,5):
        plan=out/("part-{}.txt".format(first))
        plan.write_text("".join(lines[first:first+5]))
        raw=out/("update-{}.jsonl".format(first))
        flags=state_flags(image,updating=True)+["--l-ins",100,"--insert-threads",8,"--max-points",100000]
        if variant!="always":
            flags+=deferred_flags(image,variant=="periodic")
        execute(out/("update-{}.log".format(first)),PREP+command(args,image,plan,raw,flags,ANGLE[method],device=PMEM),os.environ)
        persist(raw,image)
        audits.extend(r for r in log_rows(raw) if r["phase"]=="audit")
        # All three arms undergo the same segment/repack boundaries. PQ codes
        # remain byte-identical, and exact navigation evaluates external tags.
        tmp=image/"repacked"
        protected_layout(image,image/"pq.pages",tmp,old_map=image/"positions.u32",page_slots=SLOTS)
        for f in ("pq.pages","positions.u32"):
            os.replace(tmp/f,image/f)
        shutil.rmtree(tmp)
    frozen=args.experiment/"followup-aligned"
    tags=np.fromfile(image/"tags.u64",dtype="<u8")
    xy=vectors(image)[np.argsort(tags)]
    if not np.array_equal(xy,vectors(frozen/"g2-full")) or len(audits)!=10 or any(a["new_zero_indegree"] for a in audits):
        raise RuntimeError("100K update did not preserve the trajectory or structure")
    score=exact_metrics(args,out,frozen/"g2-full/coordinates.pages",tagged_graph(image,tags),frozen/"g2-report")
    write(out,"metrics",score)
    return score


def name(method,variant):
    return "r7-insert-"+method+"-"+variant


def inserts(args,variant):
    quality={}
    for method in METHODS:
        arm=name(method,variant)
        run_workload(args,"insert",method,False,label=arm,frozen=args.frozen,
                     extra_flags=lambda image:deferred_flags(image,variant=="periodic"))
        result=json.loads((args.output/(arm+"-results.json")).read_text())
        audits=result["audits"]
        final=args.output/("final-"+arm)
        valid_stale(final,audits[-1]["stale_edges"])
        if not all(0<=r["stale_edges"]<=r["total_edges"] for r in audits):
            raise RuntimeError("out-of-range stale-edge ratio")
        initial=quality_arm(args,method,"always")
        actual=quality_arm(args,method,variant)
        changes={}
        for alpha,reference in initial.items():
            lhs,rhs=reference["expanded"],actual[alpha]["expanded"]
            changes[alpha]=rhs/lhs-1 if lhs and rhs is not None else None
        quality[method]=dict(changes=changes,baseline=initial,updated=actual,
                             passes=all(p is not None and p<=.10 for p in changes.values()))
    write(args.output,"insertion-"+variant+"-100k",quality)
    return quality


def score_pair(points):
    stats=interpolate(points,4)
    if not stats["bracket"]:
        return stats
    lo,hi,f=bracket(points)
    stats["recall"]=.95
    stats["mean_us"]=lo["mean_us"]*(1-f)+hi["mean_us"]*f
    return stats


def query_compare(args,variant):
    out=args.output
    saved=out/("ssd-"+variant+".json")
    if saved.is_file():
        return json.loads(saved.read_text())
    arms={}
    for method in METHODS:
        arms[method+"-always"]=args.frozen/("final-insert-"+method)
        arms[method+"-"+variant]=out/("final-"+name(method,variant))
    limit=max(metadata(x)[3] for x in arms.values())
    grid={str(a):tuple(L for L in GRID if L>=limit) for a in ALPHAS}
    pick={a:set() for a in grid}
    tune=args.inputs/"tune-truth/insert-200000"
    formal=args.inputs/"ground-truth/insert-200000"
    plan=out/("tune-"+variant+".txt")
    make_query_plan(plan,tune,grid)
    for label,img in arms.items():
        status(args,"TUNING_FINAL",case=label,variant=variant)
        raw=out/("tune-{}-{}.jsonl".format(variant,label))
        execute(out/("tune-{}-{}.log".format(variant,label)),PREP+command(args,img,plan,raw,
                state_flags(img)+["--dram","--query-threads",8],device=PMEM),os.environ)
        rows=query_rows(raw,grid)
        for a,depths in grid.items():
            ends=bracket([rows[a,L] for L in depths])
            if not ends:
                raise RuntimeError("tuning cohort does not bracket 95% for "+label+" "+a)
            lo,hi,t=ends
            left,right=depths.index(lo["L"]),depths.index(hi["L"])
            pick[a].update(depths[max(0,left-2):right+3])
    chosen={a:sorted(L) for a,L in pick.items()}
    write(out,"ssd-"+variant+"-grid",chosen)
    plan=out/("ssd-"+variant+".txt")
    make_query_plan(plan,formal,chosen)
    total=sum(f.stat().st_size for img in arms.values() for f in img.iterdir())+64*2**20
    observations={label:[] for label in arms}
    with staging(args,"round7-query-"+variant,total) as parent:
        parent.mkdir()
        for label,src in arms.items():
            dst=parent/label
            shutil.copytree(src,dst)
            if any(digest(f)!=digest(src/f.name) for f in dst.iterdir()):
                raise RuntimeError("paired final image hash mismatch")
        settle(args,parent,"round7-query-"+variant,600)
        for repeat in range(1,4):
            order=list(arms)
            if repeat%2==0:
                order.reverse()
            for label in order:
                status(args,"MEASURING_FINAL_QUERY",case=label,repeat=repeat,variant=variant)
                img=parent/label
                case="ssd-{}-{}-r{}".format(variant,label,repeat)
                raw=out/(case+".jsonl")
                execute(out/(case+".log"),CPU+command(args,img,plan,raw,state_flags(img)+["--query-threads",8],
                        seconds=10),os.environ)
                rows=query_rows(raw,chosen)
                observations[label].append({a:score_pair([rows[a,L] for L in Ls]) for a,Ls in chosen.items()})
    comparison={}
    for method in METHODS:
        old,new=observations[method+"-always"],observations[method+"-"+variant]
        rows={}
        for a in chosen:
            paired=[(x[a],y[a]) for x,y in zip(old,new)]
            if any(not x["bracket"] or not y["bracket"] for x,y in paired):
                rows[a]=dict(delta=None,error="95% recall not bracketed")
                continue
            ratio=[y["mean_us"]/x["mean_us"]-1 for x,y in paired]
            rows[a]=dict(delta=statistics.median(ratio),delta_range=[min(ratio),max(ratio)],
                         baseline_ms=statistics.median(x["mean_us"] for x,y in paired)/1000,
                         changed_ms=statistics.median(y["mean_us"] for x,y in paired)/1000,
                         baseline_pq_pages=statistics.median(x["pages"] for x,y in paired),
                         changed_pq_pages=statistics.median(y["pages"] for x,y in paired))
        comparison[method]=rows
    result=dict(comparison=comparison,observations=observations)
    write(out,"ssd-"+variant,result)
    return result


def deletions(args):
    old=args.inputs/"measurements/pq-update-round6-20261129"
    samples={}
    for label in ("a-active-full","a-active-k40","a-deg-full"):
        samples[label]=json.loads((old/(label+"-results.json")).read_text())
    for k in (40,60):
        label="r7-delete-expanded-k{}".format(k)
        run_workload(args,"delete","active",False,batches=2,label=label,prefilter=k,frozen=args.frozen,
                     extra_flags=("--expanded-only-prefilter",),keep_final=False)
        samples[label]=json.loads((args.output/(label+"-results.json")).read_text())
    write(args.output,"deletion-comparison",samples)
    return samples


def run(args):
    smoke(args)
    q=inserts(args,"deferred")
    s=query_compare(args,"deferred")
    reasons=[]
    for method in METHODS:
        if not q[method]["passes"]:
            reasons.append(method+" 100K expansion gate failed")
        for a,r in s["comparison"][method].items():
            if r["delta"] is None or r["delta"]>.05:
                reasons.append(method+" alpha="+a+" "+("95% not bracketed" if r["delta"] is None else ">{:.0%} SSD threshold".format(.05)))
    write(args.output,"refresh-decision",dict(needed=bool(reasons),reasons=reasons))
    phases={"deferred":(q,s)}
    if reasons:
        phases["periodic"]=(inserts(args,"periodic"),query_compare(args,"periodic"))
    d=deletions(args)
    report(args,phases,reasons,d)


def report(args,phases,reasons,deletion):
    lines=["# Laion 外存 PQ 更新第七轮","",
           "8 线程，4 KiB BFS PQ，L_ins=100，O_DIRECT。增量入口中心，零全局缓存，沿用线程缓冲。",
           "稠密排布每 5 批重排。末图和第五轮原始末图同批上盘，静置 10 分钟，五个 α 倒序，三轮配对。",
           "过时边按具体边位记录。入度保护保留了旧区间的边继续计入，重排后恢复计数。",
           "","## 条件刷新判定","", "；".join(reasons) if reasons else "未达到条件刷新触发门槛。"]
    for variant,(quality,ssd) in phases.items():
        lines.extend(["","## "+variant,"",
                      "| 方法 | 批 | 点/秒 | 反向维护累计 s | 刷新墙钟 s / 节点数 | 拓扑 / 坐标 / PQ 读页/点 | 新增零入度 | Recall@10 | 查询 ms | 过时边 / 总边 |",
                      "|---|---:|---:|---:|---|---|---:|---:|---:|---|"])
        for method in METHODS:
            raw=json.loads((args.output/(name(method,variant)+"-results.json")).read_text())
            for u,a,q in zip(raw["updates"],raw["audits"],raw["queries"]):
                reads=" / ".join("{:.2f}".format(u[f+"_read_pages"]/u["points"]) for f in ("topology","coordinates","pq"))
                lines.append("| {} | {} | {:.2f} | {:.2f} | {:.2f} / {} | {} | {} | {:.2%} | {:.3f} | {}/{} ({:.2%}) |".format(
                    method,u["batch"],u["points_per_s"],u["phase_ns"][4]/1e9,u["backlink_refresh_ns"]/1e9,
                    u["backlink_refresh_rows"],reads,a["new_zero_indegree"],q["recall"],q["mean_us"]/1000,
                    a["stale_edges"],a["total_edges"],a["stale_edges"]/a["total_edges"]))
        lines.extend(["","| 方法 | α | 100K 展开数变化 | 95% 平均延迟，旧 / 新 ms | 95% PQ 页/查询，旧 / 新 | 三轮配对延迟变化中位数 [范围] |",
                      "|---|---:|---:|---|---|---|"])
        for method,rr in ssd["comparison"].items():
            for a,r in rr.items():
                gain=quality[method]["changes"][a]
                inside="{:+.2%}".format(gain) if gain is not None else "未夹住"
                if r["delta"] is None:
                    values="未夹住 | — | —"
                else:
                    values="{:.3f} / {:.3f} | {:.2f} / {:.2f} | {:+.2%} [{:+.2%}, {:+.2%}]".format(
                      r["baseline_ms"],r["changed_ms"],r["baseline_pq_pages"],r["changed_pq_pages"],r["delta"],*r["delta_range"])
                lines.append("| {} | {} | {} | {} |".format(method,a,inside,values))
    lines.extend(["","## 有限预筛","",
                  "原有存活出邻居和入邻居全部进入最终 CA-PFR 剪枝。K 只限制扩展候选数。",
                  "前三组使用第六轮同一初始图、同一删除轨迹的归档结果。","",
                  "| 配置 | 批 | 点/秒 | 新增零入度 | 不可达存活点 | Recall@10 | 查询 ms | PQ 排序保留的旧候选总数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for label,data in deletion.items():
        for u,a,q in zip(data["updates"],data["audits"],data["queries"]):
            lines.append("| {} | {} | {:.2f} | {} | {} | {:.2%} | {:.3f} | {} |".format(
                label,u["batch"],u["points_per_s"],a["new_zero_indegree"],a["unreachable_live"],q["recall"],
                q["mean_us"]/1000,u.get("prefilter_protected","—")))
    path=args.output/"PQ-UPDATE-ROUND7-REPORT.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(path))
    progress(args.experiment,"第七轮完成",str(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("smoke","formal","fixture"))
    for key in ("output","inputs","experiment","stage","lock","driver","frozen"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.phase=="fixture":
            prepare_80k(args,announce=False)
        else:
            (smoke if args.phase=="smoke" else run)(args)
    except Exception as error:
        if args.phase!="fixture":
            status(args,"STOPPED",phase=args.phase,error=str(error))
        progress(args.experiment,"第七轮停止 · "+args.phase,str(error))
        raise
