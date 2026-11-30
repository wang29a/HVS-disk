"""Validate live entry centers and measure the final Laion update configurations."""

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import GRID, PMEM, bind, bracket, command, query_rows, stage_bytes, stage_graph, status
from run_laion2m_pq_round3 import MAX_INSERT_POINTS, protected_layout, settle_update, validate_maps
from run_laion2m_pq_round4 import interpolate, settle, staging
from run_smoke import execute, write

KIB = 4
SLOTS = KIB * 1024 // 128
BATCH = N // 100
BATCHES = 10
FIXED_L = 100
TASKS = (("insert","active",False), ("insert","deg",False),
         ("delete","active",False), ("delete","deg",False), ("insert","active",True))
CPU = bind("72-79",3)
PREP = ["nice","-n",10]+bind("56-63",2)


def metadata(image):
    raw=(image/"index.meta").read_bytes()
    n,dx,dy,degree,slots,per,entries=struct.unpack_from("<5IQI",raw)
    if (degree,slots,per)!=(40,2,25) or not 0<entries<=n:
        raise RuntimeError("invalid Merge-2 image")
    return n,dx,dy,entries


def vectors(image):
    n,dx,dy,_=metadata(image)
    width=dx+dy
    records_per_page=8192//(4*width)
    raw=np.memmap(image/"coordinates.pages",dtype="u1",mode="r")
    blocks=(n+records_per_page-1)//records_per_page
    if raw.nbytes!=blocks*8192:
        raise RuntimeError("coordinate extent differs from metadata")
    rows=np.ndarray((blocks,records_per_page,width),dtype="<f4",buffer=raw,
                    strides=(8192,width*4,4)).reshape(-1,width)[:n]
    return rows


def seed_center(image, target):
    rows=vectors(image)
    sums=np.zeros(rows.shape[1],dtype="<f8")
    for start in range(0,len(rows),16384):
        sums+=rows[start:start+16384].sum(axis=0,dtype=np.float64)
    if not np.isfinite(sums).all():
        raise RuntimeError("nonfinite seed center")
    with target.open("wb") as out:
        out.write(struct.pack("<3I",rows.shape[1],len(rows),0))
        sums.tofile(out)


def center(path):
    raw=path.read_bytes()
    dim,n,active=struct.unpack_from("<3I",raw)
    values=np.frombuffer(raw,dtype="<f8",offset=12)
    if not n or dim!=len(values) or active not in (0,1) or not np.isfinite(values).all():
        raise RuntimeError("invalid live center sidecar")
    return n, values


def gt_small(target, xy, tags, queries):
    target.mkdir()
    qx,qy=queries
    write_matrix(target/"x.bin",qx)
    write_matrix(target/"y.bin",qy)
    d=qx.shape[1]
    def distances(q, rows):
        a,b=q.astype(np.float64),rows.astype(np.float64)
        norms=(a*a).sum(axis=1)[:,None]+(b*b).sum(axis=1)
        return np.sqrt(np.maximum(0,norms-2*(a@b.T)))
    x,y=distances(qx,xy[:,:d]),distances(qy,xy[:,d:])
    for alpha in ALPHAS:
        order=np.argsort(float(alpha)*x+(1-float(alpha))*y,axis=1,kind="stable")[:,:10]
        write_matrix(target/("gt-"+str(alpha)+".bin"),tags[order].astype("<u4"))


def query_line(batch, cohort, depth, alpha):
    return "{} query {} {} {}\n".format(batch,cohort,depth,alpha)


def small(args):
    out=args.output/"small"
    marker=out/"validation.json"
    if marker.is_file():
        return
    out.mkdir(exist_ok=False)
    status(args,"VALIDATING",case="center-scan-vs-delta")
    initial=args.experiment/"delete-gate-aligned/initial"
    original=vectors(initial)
    inserts=[matrix(args.inputs/("insert-"+axis+".bin"),"<f4")[:200] for axis in ("x","y")]
    base_queries=[matrix(args.experiment/("small/report/"+axis+".bin"),"<f4")[:100] for axis in ("x","y")]
    deleted=matrix(args.experiment/"delete-gate-aligned/delete.bin","<u4").ravel()
    if len(original)!=10000 or len(deleted)!=100 or len(set(deleted.tolist()))!=100 or max(deleted)>=len(original):
        raise RuntimeError("unexpected small center validation fixture")
    seed=out/"seed.sum"
    seed_center(initial,seed)
    layout=out/"bfs"
    protected_layout(initial,initial/"pq.pages",layout,page_slots=SLOTS)
    plan=[]
    tags=np.arange(len(original)+200,dtype="<u4")
    full=np.concatenate((original,np.concatenate(inserts,axis=1)))
    final_tags=tags
    for batch in range(1,5):
        cut=(batch%2 or 2)*100
        if batch<=2:
            vs=[out/("{}-{}.bin".format(batch,axis)) for axis in ("x","y")]
            for data,path in zip(inserts,vs):
                write_matrix(path,data[cut-100:cut])
            plan.append("{} insert {} {}\n".format(batch,*vs))
            final_tags=tags[:len(original)+cut]
        else:
            cut//=2
            d=out/("delete-{}.bin".format(batch))
            write_matrix(d,deleted[cut-50:cut,None])
            plan.append("{} delete {} -\n".format(batch,d))
            final_tags=np.delete(tags,deleted[:cut])
        cohort=out/("gt-{}".format(batch))
        gt_small(cohort,full[final_tags],final_tags,base_queries)
        plan.extend(query_line(batch,cohort,L,a) for a in ALPHAS for L in (64,100,160,256))
    input_plan=out/"replay.txt"
    input_plan.write_text("".join(plan))
    result={}
    common=["--dram","--pq-page-kib",KIB,"--l-ins",100,"--insert-threads",1,"--merge-threads",1,
            "--report-delete-indegree","--report-entry-set","--pq-order",layout/"positions.u32"]
    for method,angle in (("active",10),("deg",0)):
        flags=common+(["--delete-prefilter",40] if angle else [])
        trials={}
        for case in ("legacy","scan","delta"):
            label=method+"-"+case
            image=out/label
            shutil.copytree(initial,image)
            shutil.copyfile(layout/"pq.pages",image/"pq.pages")
            raw=out/(label+".jsonl")
            opt=flags+["--center-state",seed,"--center-out",out/(label+".sum")] if case!="legacy" else flags[:]
            if case=="scan":
                opt+=["--scan-live-center"]
            execute(out/(label+".log"),PREP+command(args,image,input_plan,raw,opt,angle,device=PMEM),os.environ)
            trials[case]=log_rows(raw)
        def audits(trial):
            return {r["batch"]:r for r in trial if r["phase"]=="audit"}
        def queries(trial):
            return {(r["batch"],r["alpha"],r["L"]):r for r in trial if r["phase"]=="query"}
        scan,delta,old=[audits(trials[t]) for t in ("scan","delta","legacy")]
        sq,dq,lq=[queries(trials[t]) for t in ("scan","delta","legacy")]
        if set(scan)!=set(delta) or set(delta)!=set(old) or set(sq)!=set(dq) or set(dq)!=set(lq):
            raise RuntimeError("missing scan/delta/legacy validation checkpoints")
        expected=full[final_tags].sum(axis=0,dtype=np.float64)
        n,sums=center(out/(method+"-delta.sum"))
        if n!=len(final_tags) or not np.allclose(sums,expected,atol=1e-9,rtol=1e-12):
            raise RuntimeError("incremental center differs from independent live coordinate sum")
        update=[r for r in trials["delta"] if r["phase"] in ("insert","delete")]
        if any(r["entry_mean_pages"] for r in update):
            raise RuntimeError("incremental center issued a coordinate scan")
        table=[]
        for batch in delta:
            a,b,c=[set(x[batch]["entry_ids"]) for x in (scan,delta,old)]
            table.append(dict(batch=batch,scan_ids=scan[batch]["entry_ids"],delta_ids=delta[batch]["entry_ids"],
                 legacy_ids=old[batch]["entry_ids"],missing_from_delta=sorted(a-b),new_in_delta=sorted(b-a),
                 legacy_removed=sorted(c-b),legacy_added=sorted(b-c),
                 delta_minus_scan_recall_pp=max(abs(dq[k]["recall"]-sq[k]["recall"])*100 for k in dq if k[0]==batch),
                 delta_minus_legacy_recall_pp_by_alpha={str(alpha):100*(dq[batch,float(alpha),100]["recall"]-
                   lq[batch,float(alpha),100]["recall"]) for alpha in ALPHAS},
                 query_fingerprints_equal=all(dq[k]["result_hash"]==sq[k]["result_hash"] for k in dq if k[0]==batch)))
        result[method]=dict(checkpoints=table,live_count=n,max_sum_error=float(np.max(np.abs(sums-expected))))
    write(out,"validation",result)
    progress(args.experiment,"第五轮 · 1 万点中心核对",str(marker))


def checkpoint_smoke(args):
    out=args.output/"checkpoint-smoke"
    if (out/"validation.json").is_file():
        return
    small_dir=args.output/"small"
    initial=args.experiment/"delete-gate-aligned/initial"
    out.mkdir(exist_ok=False)
    image=out/"index"
    shutil.copytree(initial,image)
    for name in ("pq.pages","positions.u32"):
        shutil.copyfile(small_dir/"bfs"/name,image/name)
    shutil.copyfile(small_dir/"seed.sum",image/"center.sum")
    lines=(small_dir/"replay.txt").read_text().splitlines(keepends=True)
    short=[s for s in lines if " query " not in s or s.endswith("100 0.5\n")]
    all_rows=[]
    for i in (1,2,3):
        # Force a fallback boundary on the dense initial geometry loaded as
        # sparse, then reopen again after a deletion and verify its tombstones.
        selected=[s for s in short if (int(s.split()[0])==1 if i==1 else
                  int(s.split()[0]) in (2,3) if i==2 else int(s.split()[0])==4)]
        plan=out/("part-{}.txt".format(i))
        plan.write_text("".join(selected))
        raw=out/("part-{}.jsonl".format(i))
        flags=state_flags(image,True,updating=True)+["--l-ins",100,"--delete-prefilter",40,
               "--report-delete-indegree","--report-entry-set","--max-points",11000]
        if i==1:
            flags+=["--stop-on-pq-append-percent",1,"--stop-after-checkpoint-query"]
        execute(out/("part-{}.log".format(i)),PREP+command(args,image,plan,raw,flags,device=PMEM),os.environ)
        block=log_rows(raw)
        all_rows.extend(block)
        shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
        validate_maps_for_checkpoint(image)
        if i in (1,2):
            tmp=image/"replacement"
            protected_layout(image,image/"pq.pages",tmp,sparse=True,old_map=image/"positions.u32",page_slots=SLOTS)
            for name in ("pq.pages","positions.u32"):
                os.replace(tmp/name,image/name)
            shutil.rmtree(tmp)
            validate_maps_for_checkpoint(image)
    expected=log_rows(small_dir/"active-delta.jsonl")
    for phase,key in (("audit","entry_ids"),("query","result_hash")):
        kept=lambda r: r["phase"]==phase and (phase!="query" or (r["alpha"],r["L"])==(.5,100))
        if [r[key] for r in all_rows if kept(r)]!=[r[key] for r in expected if kept(r)]:
            raise RuntimeError("4 KiB PQ repack and checkpoint changed "+key)
    trigger=[r["batch"] for r in all_rows if r["phase"]=="repack_trigger"]
    dead=np.fromfile(image/"deleted.u32",dtype="<u4")
    if trigger!=[1] or dead[0]!=100:
        raise RuntimeError("checkpoint test did not exercise the fallback trigger and tombstones")
    write(out,"validation",dict(queries_and_entries_equal=True,trigger_batches=trigger,deleted=int(dead[0])))


def staged_input(args, image, op, initial_layout, frozen=None):
    stage_graph(args,image,op)
    frozen=frozen or args.output
    seed=frozen/("seed-"+op+".sum")
    manifest=json.loads((frozen/"inputs.json").read_text())[seed.name]
    if digest(image/"coordinates.pages")!=manifest["coordinates_sha256"] or digest(seed)!=manifest["sha256"]:
        raise RuntimeError("center seed and staged coordinates do not match their frozen identities")
    info=json.loads((initial_layout/"identity.json").read_text())
    if digest(image/"graph.pages")!=info["topology_sha256"] or digest(image/"pq.pages")!=info["original_pq_sha256"]:
        raise RuntimeError("initial BFS layout does not match staged graph")
    for file,key in (("pq.pages","reordered_pq_sha256"),("positions.u32","mapping_sha256")):
        shutil.copyfile(initial_layout/file,image/file)
        if digest(image/file)!=info[key]:
            raise RuntimeError("BFS layout copy failed identity check")
    shutil.copyfile(seed,image/"center.sum")
    validate_maps_for_checkpoint(image)


def validate_maps_for_checkpoint(image):
    n,_,_,_=metadata(image)
    pos=np.fromfile(image/"positions.u32",dtype="<u4")
    extent=(image/"pq.pages").stat().st_size
    if len(pos)!=n or extent%(KIB*1024) or len(np.unique(pos))!=n or np.any(pos>=extent//128):
        raise RuntimeError("invalid 4 KiB PQ mapping")
    if (image/"tags.u64").is_file() or (image/"deleted.u32").is_file():
        validate_maps(image)
        dead=np.fromfile(image/"deleted.u32",dtype="<u4")
        if not len(dead) or dead[0]!=len(dead)-1 or np.any(dead[1:]>=n) or np.any(np.diff(dead[1:].astype("i8"))<=0):
            raise RuntimeError("invalid persisted deletion set")
    else:
        dead=np.zeros(1,dtype="<u4")
    if center(image/"center.sum")[0]!=n-int(dead[0]):
        raise RuntimeError("persisted live center count and tombstones differ")


def preparation(args):
    out=args.output
    prep=out/"inputs.json"
    if prep.is_file():
        return
    status(args,"PREPARING",case="frozen-inputs-and-initial-centers")
    hashes={}
    for op in ("insert","delete"):
        source=out/("initial-"+op+"-pmem")
        stage_graph(args,source,op)
        try:
            seed=out/("seed-"+op+".sum")
            seed_center(source,seed)
            hashes[seed.name]={"sha256":digest(seed),"coordinates_sha256":digest(source/"coordinates.pages")}
            for spare in ((False,True) if op=="insert" else (False,)):
                name=op+("-spare" if spare else "-dense")
                target=out/name
                protected_layout(source,source/"pq.pages",target,sparse=spare,page_slots=SLOTS)
                hashes[name]=json.loads((target/"identity.json").read_text())
        finally:
            shutil.rmtree(source)
    traj={"insert":[matrix(args.inputs/("insert-"+a+".bin"),"<f4")[:BATCH*BATCHES] for a in ("x","y")],
          "delete":[matrix(args.inputs/"delete-order.bin","<u4")[:BATCH*BATCHES]]}
    for op,mats in traj.items():
        if any(len(m)!=BATCH*BATCHES for m in mats):
            raise RuntimeError("frozen update trajectory is short")
        for i in range(BATCHES):
            for j,m in enumerate(mats):
                path=sample(out,op,i+1,j)
                write_matrix(path,m[i*BATCH:(i+1)*BATCH])
                hashes[path.name]=digest(path)
    write(out,"inputs",hashes)


def sample(out,op,batch,axis):
    return out/("{}-{:02d}-{}.bin".format(op,batch,axis))


def state_flags(image, sparse=False, updating=False):
    flags=["--pq-page-kib",KIB,"--pq-order",image/"positions.u32","--center-state",image/"center.sum"]
    if (image/"tags.u64").is_file():
        flags.extend(("--tags-in",image/"tags.u64","--deleted-in",image/"deleted.u32"))
    if sparse:
        flags.append("--pq-sparse")
    if updating:
        flags+=["--center-out",image/"center.sum","--pq-map-out",image/"positions.u32",
                "--tags-out",image/"tags.u64","--deleted-out",image/"deleted.u32"]
    return flags


def repack(args,image,sparse,label,batch):
    tmp=image/"replacement"
    status(args,"REPACKING",case=label,batch=batch)
    started=time.monotonic()
    execute(args.output/("{}-repack-{:02d}.log".format(label,batch)),PREP+
           [sys.executable,__file__,"repack",str(image),str(tmp),str(int(sparse))],os.environ)
    identity=json.loads((tmp/"identity.json").read_text())
    for file in ("pq.pages","positions.u32"):
        os.replace(tmp/file,image/file)
    shutil.rmtree(tmp)
    validate_maps_for_checkpoint(image)
    record=dict(batch=batch,seconds=time.monotonic()-started,identity=identity)
    write(args.output,"{}-repack-{:02d}".format(label,batch),record)
    return record


def label_of(op,method,spare):
    return op+"-"+method+("-spare" if spare else "")


def run_workload(args,op,method,spare,*,batches=BATCHES,label=None,prefilter=40,frozen=None,extra_flags=(),
                 keep_final=True):
    out=args.output
    frozen=frozen or out
    label=label or label_of(op,method,spare)
    final=out/("final-"+label)
    marker=out/(label+"-results.json")
    if marker.is_file() and (final.is_dir() or not keep_final):
        return
    insert=op=="insert"
    angle=10 if method=="active" else 0
    n=N//2+BATCH*batches if insert else N
    repacks,updates,audits,queries=[],[],[],[]
    with staging(args,"round5-"+label,stage_bytes(args,n)+512*1024**2) as image:
        layout=frozen/(op+("-spare" if spare else "-dense"))
        staged_input(args,image,op,layout,frozen)
        settle_update(args,image,label)
        while len(updates)<batches:
            low=len(updates)+1
            high=min(low+4,batches)
            seq=range(low,high+1)
            case="{}-{:02d}".format(label,low)
            plan,raw=[out/(case+suffix) for suffix in (".txt",".jsonl")]
            plan.write_text("".join("{} {} {} {}\n".format(i,op,sample(frozen,op,i,0),
                      sample(frozen,op,i,1) if insert else "-")+
                      query_line(i,args.inputs/"ground-truth"/("{}-{:06d}".format(op,i*BATCH)),FIXED_L,"0.5")
                      for i in seq))
            flags=state_flags(image,spare,updating=True)
            flags+=["--l-ins",100,"--query-threads",8,"--insert-threads",8,"--merge-threads",8,
                     "--report-delete-indegree","--detail-profile","--report-entry-set",
                     "--max-points",MAX_INSERT_POINTS if insert else N]
            if not insert and angle and prefilter:
                flags+=["--delete-prefilter",prefilter]
            flags.extend(extra_flags(image) if callable(extra_flags) else extra_flags)
            if spare:
                flags+=["--stop-on-pq-append-percent",20,"--stop-after-checkpoint-query"]
            status(args,"MEASURING",case=label,first_batch=low,last_batch=high,completed=low-1,log=str(raw))
            execute(out/(case+".log"),CPU+command(args,image,plan,raw,flags,angle),os.environ)
            rs=log_rows(raw)
            block=[[r for r in rs if r["phase"]==phase] for phase in (op,"audit","query")]
            up,audit,query=block
            expected=list(range(low,low+len(up)))
            triggers=[r["batch"] for r in rs if r["phase"]=="repack_trigger"]
            team="insert_threads" if insert else "merge_threads"
            if (not up or [r["batch"] for r in up if r["pq_append_inserts"]>BATCH*.2]!=triggers or
                any([r["batch"] for r in group]!=expected for group in block) or
                any(r["points"]!=BATCH or r[team]!=8 or r["entry_mean_pages"] for r in up) or
                (insert and any(r["new_zero_indegree"] for r in audit)) or
                (not triggers and expected[-1]!=high)):
                raise RuntimeError("update or checkpoint did not pass validation: "+case)
            shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
            validate_maps_for_checkpoint(image)
            if not insert:
                dead=np.fromfile(image/"deleted.u32",dtype="<u4")[1:]
                expected_dead=np.concatenate([matrix(sample(frozen,op,i,0),"<u4").ravel()
                                             for i in range(1,expected[-1]+1)])
                if not np.array_equal(dead,np.sort(expected_dead)):
                    raise RuntimeError("deletion checkpoint differs from fixed trajectory")
            updates.extend(up)
            audits.extend(audit)
            queries.extend(query)
            batch=expected[-1]
            # The schedule is relative to the last repack; when the threshold
            # never fires, this yields a repack after batches 5 and 10.
            if triggers or batch-(repacks[-1]["batch"] if repacks else 0)>=5:
                repacks.append(repack(args,image,spare,label,batch))
            write(out,label+"-progress",dict(updates=updates,audits=audits,queries=queries,repacks=repacks))
        if keep_final:
            pending=out/("pending-"+label)
            shutil.copytree(image,pending)
            for f in image.iterdir():
                if digest(f)!=digest(pending/f.name):
                    raise RuntimeError("final update snapshot copy failed verification")
            pending.rename(final)
    write(out,label+"-results",dict(updates=updates,audits=audits,queries=queries,repacks=repacks))
    progress(args.experiment,label,"{} 批更新与检查点查询完成。".format(batches))


def make_query_plan(path,cohort,grid):
    path.write_text("".join(query_line(BATCHES,cohort,L,a) for a in reversed(list(grid)) for L in grid[a]))


def final_query(args,op):
    out=args.output
    marker=out/("final-"+op+"-query.json")
    if marker.is_file():
        return
    cases=[(label_of(*case),case[2]) for case in TASKS if case[0]==op]
    source={label:out/("final-"+label) for label,_ in cases}
    grid={str(a):tuple(L for L in GRID if L>=max(metadata(image)[3] for image in source.values())) for a in ALPHAS}
    tune=args.inputs/"tune-truth"/(op+"-200000")
    formal=args.inputs/"ground-truth"/(op+"-200000")
    plan=out/(op+"-final-tune.txt")
    make_query_plan(plan,tune,grid)
    selected={a:set() for a in grid}
    for label,spare in cases:
        status(args,"TUNING_FINAL",case=label)
        raw=out/(label+"-tune.jsonl")
        flags=["--dram","--query-threads",8]+state_flags(source[label],spare)
        execute(out/(label+"-tune.log"),PREP+command(args,source[label],plan,raw,flags,device=PMEM),os.environ)
        rs=query_rows(raw,grid)
        for a,depths in grid.items():
            bounds=bracket([rs[a,L] for L in depths])
            if bounds is None:
                raise RuntimeError("cannot bracket 95% recall on tune set: {} {}".format(label,a))
            first,last=[depths.index(row["L"]) for row in bounds[:2]]
            selected[a].update(depths[max(0,first-2):last+3])
    selected={a:sorted(values) for a,values in selected.items()}
    write(out,op+"-final-grid",selected)
    plan=out/(op+"-final-query.txt")
    make_query_plan(plan,formal,selected)
    size=sum(f.stat().st_size for image in source.values() for f in image.iterdir())+64*1024**2
    result={}
    with staging(args,"round5-"+op+"-final-pair",size) as parent:
        parent.mkdir()
        for label,_ in cases:
            image=parent/label
            shutil.copytree(source[label],image)
            for f in image.iterdir():
                if digest(f)!=digest(source[label]/f.name):
                    raise RuntimeError("paired SSD query image differs from PMEM")
        settle(args,parent,op+"-final-pair",600)
        for label,spare in cases:
            status(args,"MEASURING_FINAL_QUERY",case=label)
            image=parent/label
            raw=out/(label+"-final-query.jsonl")
            flags=["--query-threads",8]+state_flags(image,spare)
            execute(out/(label+"-final-query.log"),CPU+command(args,image,plan,raw,flags,seconds=10),os.environ)
            rs=query_rows(raw,selected)
            result[label]={a:interpolate([rs[a,L] for L in depths],KIB) for a,depths in selected.items()}
    write(out,"final-"+op+"-query",result)


def ns(r,key):
    return r[key]/1e9


def report(args):
    out=args.output
    lines=["# Laion 更新优化第五轮定稿对照","",
           "Laion 200 万。8 线程，4 KiB BFS PQ，L_ins=100，零全局 PQ 缓存，O_DIRECT。"
           "ACTIVE 删除用 K=40 预筛，DEG 不预筛。固定 α=0.5、L=100 的批后测量使用当前点集 GT；"
           "末图在 NVMe3 同批上盘、静置 10 分钟、五个 α 倒序，一轮实测内插。","",
           "增量中心的初始化在 PMEM 上计算。插入批内使用同一个中心为入口评分，批末更新入口评分。"
           "删除在合并提交时减去本次删除向量，保留 DEG 在入口被删时的重新选入口规则。"
           "回退追加只适用于留空组；距上次重排满 5 批或该批回退率超过 20% 就在批边界重排。"
           "更新吞吐不含审计、查询、准备和重排。端到端更新吞吐另计入重排。","",
           "## 1 万点入口集合验证","",
           "| 方法 | 批 | 增量相对扫描增 / 减 | 相对旧口径增 / 减 | 增量与扫描最大召回差（百分点） |",
           "|---|---:|---|---|---:|"]
    validation=json.loads((out/"small/validation.json").read_text())
    for method,result in validation.items():
        for r in result["checkpoints"]:
            lines.append("| {} | {} | {} / {} | {} / {} | {:.3f} |".format(
                method,r["batch"],r["new_in_delta"],r["missing_from_delta"],r["legacy_added"],
                r["legacy_removed"],r["delta_minus_scan_recall_pp"]))
    lines.extend(["","入口 ID、与旧口径的逐 α 召回差和比对指纹见 `small/validation.json`。"])
    for task in TASKS:
        label=label_of(*task)
        r=json.loads((out/(label+"-results.json")).read_text())
        rs=r["updates"]
        durations={p["batch"]:p["seconds"] for p in r["repacks"]}
        total=sum(row["seconds"] for row in rs)
        lines.extend(["","## "+label,"", "{} 点，更新 {:.2f} 点/秒，计入重排 {:.2f} 点/秒；"
                      "重排 {} 次，合计 {:.2f} 秒。".format(
                       BATCH*BATCHES,BATCH*BATCHES/total,BATCH*BATCHES/(total+sum(durations.values())),
                       len(durations),sum(durations.values())),"",
                      "| 批 | 点/秒 | 拓扑 R/W 页 | 坐标 R/W 页 | PQ R/W 页 | 新增零入度 | Recall@10 | 查询 ms | 重排 s | 叠层总/PQ MiB | RSS 高水位 MiB |",
                      "|---:|---:|---|---|---|---:|---:|---:|---:|---|---:|"])
        for up,a,q in zip(rs,r["audits"],r["queries"]):
            io=["{:,}/{:,}".format(up[f+"_read_pages"],up[f+"_write_pages"]) for f in ("topology","coordinates","pq")]
            lines.append("| {} | {:.2f} | {} | {} | {} | {} | {:.2%} | {:.3f} | {:.2f} | {:.1f}/{:.1f} | {:.1f} |".format(
                up["batch"],up["points_per_s"],*io,a["new_zero_indegree"],q["recall"],q["mean_us"]/1000,
                durations.get(up["batch"],0),up["overlay_peak_bytes"]/2**20,up["overlay_peak_pq_bytes"]/2**20,
                up["peak_rss_kib_process"]/1024))
        lines.append("")
        if task[0]=="insert":
            lines.extend(["插入阶段为各线程累计时间，flush 和批末中心更新为墙钟。","",
              "| 批 | 候选搜索 s | 新点剪枝 s | 反向维护 s | 写回 s | 批末入口 s | 回退率 |",
              "|---:|---:|---:|---:|---:|---:|---:|"])
            for row in rs:
                ph=row["phase_ns"]
                lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.2%} |".format(
                   row["batch"],ph[1]/1e9,ph[2]/1e9,ph[4]/1e9,ns(row,"insert_flush_ns"),
                   ns(row,"insert_center_ns"),row["pq_append_inserts"]/row["points"]))
        else:
            lines.extend(["","| 批 | 标记 s | 规划 s | 修复墙钟 s | 写回 s | 入口 s | 中心增量/PQ 预筛 s | 累计轻/中/重修复 s |",
                          "|---:|---:|---:|---:|---:|---:|---|---|"])
            for row in rs:
                lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f}/{:.3f} | {} |".format(
                   row["batch"],*(ns(row,k) for k in ("mark_ns","consolidate_plan_ns","consolidate_repair_wall_ns",
                   "consolidate_write_ns","consolidate_entry_ns","center_delta_ns","prefilter_ns")),
                   "/".join("{:.2f}".format((a-b)/1e9) for a,b in zip(row["repair_ns"],row["repair_prefilter_ns"]))))
    lines.extend(["","## 末图 95% ID Recall@10","",
                  "| 配置 | α | 平均延迟 ms | PQ 页/查询 |","|---|---:|---:|---:|"])
    for op in ("insert","delete"):
        results=json.loads((out/("final-"+op+"-query.json")).read_text())
        for label,metrics in results.items():
            for a,r in metrics.items():
                val="{:.3f} | {:.2f}".format(r["mean_us"]/1000,r["pages"]) if r["bracket"] else "实测未夹住 | —"
                lines.append("| {} | {} | {} |".format(label,a,val))
    dest=out/"PQ-UPDATE-ROUND5-REPORT.md"
    dest.write_text("\n".join(lines)+"\n", encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"第五轮完成",str(dest))


def main(args):
    small(args)
    checkpoint_smoke(args)
    if args.phase=="smoke":
        return
    preparation(args)
    for task in TASKS:
        run_workload(args,*task)
    for op in ("insert","delete"):
        final_query(args,op)
    report(args)


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="repack":
        image,tmp=map(Path,sys.argv[2:4])
        protected_layout(image,image/"pq.pages",tmp,sparse=bool(int(sys.argv[4])),
                         old_map=image/"positions.u32",page_slots=SLOTS)
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("phase",choices=("smoke","formal"))
        for name in ("output","inputs","experiment","stage","lock","driver"):
            parser.add_argument(name,type=Path)
        args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=True)
        try:
            main(args)
        except Exception as error:
            status(args,"STOPPED",phase=args.phase,error=str(error))
            progress(args.experiment,"第五轮停止 · "+args.phase,str(error))
            raise
