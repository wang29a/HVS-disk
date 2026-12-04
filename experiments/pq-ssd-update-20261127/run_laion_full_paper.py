"""Run the frozen full-Laion PQ-on-SSD manuscript experiment."""

import argparse
from datetime import datetime
import json
import mmap
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

import numpy as np

from prepare_laion_full_paper import FULL, INITIAL, ROUNDS
from prepare_smoke import ALPHAS, digest, matrix, sqdist, write_matrix, write_pages
from report_laion2m_paper import aggregate, batch_rows, csv_file, static_rows
from run_laion2m_paper import CPU, direct_copy, measured, output_options, policy, publish_snapshot, repack
from run_laion2m_pq_round2 import GRID, bracket, command, query_jobs, query_rows
from run_laion2m_pq_round5 import metadata, state_flags
from run_laion2m_updates import copy_prefix
from run_smoke import execute, write

GIB = 2**30
MOUNT = Path("/mnt/nvme3")
RESERVE = MOUNT/"wz/.space-reserve/hvs-experiments-20261113.reserve"
SSD_COORDS = MOUNT/"wz/hvs-laion-full-20261119/shared/xy.pages"
SMALL = Path("/mnt/pmem0/wz-pq-ssd-update-20261127/delete-gate-aligned")
ARCHIVE2M = Path("/mnt/pmem3/wz-pq-ssd-update-20261127/measurements")
GROUPS = ("G1","G3-final")


def state(args, label, **values):
    write(args.output,"status",dict(state=label,**values))
    with (args.output/"PROGRESS.md").open("a",encoding="utf-8") as f:
        print("- {} {} {}".format(datetime.now().astimezone().isoformat(timespec="seconds"),label,
                                  json.dumps(values,ensure_ascii=False)),file=f,flush=True)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def disk_guard(args, extra=0):
    avail=shutil.disk_usage(MOUNT).free
    if avail < 25*GIB+extra:
        raise RuntimeError("NVMe3 below the 25 GiB floor or the next write would cross it: {} bytes free, {} bytes needed".format(avail,extra))
    if RESERVE.stat().st_blocks*512!=20*GIB:
        raise RuntimeError("20 GiB reserve identity changed")
    paths=(p for p in args.stage.rglob("*") if p.is_file() and not p.is_symlink())
    linked=SSD_COORDS.stat()
    seen={(linked.st_dev,linked.st_ino)}
    used=0
    for p in paths:
        s=p.stat()
        k=s.st_dev,s.st_ino
        if k not in seen:
            used+=s.st_blocks*512
            seen.add(k)
    if used+extra>150*GIB:
        raise RuntimeError("campaign would exceed the 150 GiB allocation cap")
    return avail


def copy_checked(src,dst):
    shutil.copyfile(src,dst)
    expected=digest(src)
    if digest(dst)!=expected:
        raise RuntimeError("staging or archive copy failed identity check: "+str(dst))
    return expected


def stage_image(args,name,template,coordinates,n,read_only):
    target=args.stage/name
    disk_guard(args,sum(p.stat().st_size for p in template.iterdir() if p.is_file()) +
                     (0 if read_only else (n+1)//2*8192))
    target.mkdir()
    for p in template.iterdir():
        if p.is_file() and p.name not in ("identity.json","pack.log","coordinates.pages"):
            copy_checked(p,target/p.name)
    to=target/"coordinates.pages"
    if read_only:
        os.link(str(coordinates),str(to))
        if not os.path.samefile(str(coordinates),str(to)):
            raise RuntimeError("coordinate hard link mismatch")
    else:
        copy_prefix(coordinates,to,(n+1)//2*8192)
    return target


def storage_flags(image,op):
    states=state_flags(image)
    if op=="delete":
        states+=["--read-only-coordinates"]
    if (image/"stale.u64").is_file():
        states+=["--stale-in",image/"stale.u64","--deferred-backlinks",1]
    return states


def batch_update(args,image,plan,stem,op,flags,angle,side,pilot):
    if pilot:
        raw=args.output/(stem+".jsonl")
        execute(args.output/(stem+".log"),CPU+command(args,image,plan,raw,flags,angle),os.environ)
        return raw
    with tempfile.TemporaryDirectory(prefix="checkpoint-preimage-",dir=str(args.output)) as tmp:
        graph=Path(tmp)/"before.pages"
        direct_copy(image/"graph.pages",graph,direct_src=True)
        tails={}
        if op=="insert":
            for filename,length in (("coordinates.pages",8192),("pq.pages",4096)):
                path=image/filename
                with path.open("rb") as stream:
                    n=stream.seek(-length,os.SEEK_END)+length
                    tails[path]=(n,stream.read(length))
        while True:
            try:
                return measured(args,image,plan,stem,flags,angle)
            except InterruptedError as exc:
                for p,(n,last) in tails.items():
                    with p.open("r+b") as stream:
                        stream.truncate(n)
                        stream.seek(n-len(last))
                        stream.write(last)
                shutil.copyfile(graph,image/"graph.pages")
                for f in side.iterdir():
                    f.unlink()
                state(args,"RETRY_SMT",batch=stem,reason=str(exc))


def check_trace(image,op,count,removed):
    tags=np.fromfile(image/"tags.u64",dtype="<u8")
    dead=np.fromfile(image/"deleted.u32",dtype="<u4")
    if len(tags)!=count or (op=="insert" and not np.array_equal(np.sort(tags),np.arange(count,dtype="<u8"))):
        raise RuntimeError("checkpoint tag domain differs from frozen input")
    if len(dead)!=len(removed)+1 or not np.array_equal(dead[1:],np.sort(removed)):
        raise RuntimeError("checkpoint deletion set differs from frozen input")


def archive(args,image,name):
    folder=args.output/"final"/name
    folder.mkdir(parents=True)
    proofs={}
    for p in sorted(image.iterdir()):
        if p.name=="coordinates.pages":
            continue
        proofs[p.name]=copy_checked(p,folder/p.name)
    write(folder,"identity",dict(files=proofs,coordinates_sha256=digest(image/"coordinates.pages")))
    return folder


def run_arm(args,op,group,template,coordinates,n,trajectory,truth,pilot=False):
    name=("pilot-" if pilot else "")+group+"-"+op
    img=stage_image(args,name,template,coordinates,n,op=="delete")
    pgroup="G3" if group in ("G3-final","G3-lite") else group
    g3=pgroup=="G3"
    deferred=op=="insert" and (g3 or group=="G4")
    opts=policy(op,pgroup,"no-shortlist" if g3 and op=="delete" else "")
    if g3 and op=="delete":
        opts+=["--repair-expand-deleted-only"]
        if group=="G3-lite":
            opts+=["--repair-skip-incoming"]
    if op=="delete":
        opts+=["--read-only-coordinates"]
    max_batch=len(trajectory)
    if pilot and deferred:
        opts+=["--refresh-every",max_batch]
    opts+=["--max-points",n+sum(matrix(x,"<f4").shape[0] for x,_ in trajectory) if op=="insert" else n]
    angle=0 if group in ("G1","G4") else 10
    result=dict(updates=[],audits=[],queries=[],repacks=[])
    gone=np.empty(0,dtype="<u4")
    for i,(x,y) in enumerate(trajectory,1):
        take=matrix(x,"<f4" if op=="insert" else "<u4").shape[0]
        extra=take*(4096+324+128)+8192*3 if op=="insert" else 0
        available=disk_guard(args,extra)
        state(args,"UPDATE",case=name,batch=i,total_batches=max_batch,nvme3_available=available)
        stem=name+"-{:02d}".format(i)
        side=args.stage/(stem+"-sides")
        side.mkdir()
        plan=args.output/(stem+".plan")
        plan.write_text("{} {} {} {}\n".format(i,op,x,y),encoding="ascii")
        raw=batch_update(args,img,plan,stem,op,opts+output_options(img,side,deferred),angle,side,pilot)
        update,audit=read_rows(raw)
        if (update["phase"]!=op or audit["phase"]!="audit" or update["points"]!=take or
            update["pq_page_bytes"]!=4096 or not update["uniform_update_simd"] or
            update["insert_threads" if op=="insert" else "merge_threads"]!=8):
            raise RuntimeError("update settings differ from the protocol")
        if op=="insert" and audit["new_zero_indegree"]:
            raise RuntimeError("new zero in-degree during insertion")
        if op=="delete" and (update["coordinates_write_pages"] or not os.path.samefile(str(img/"coordinates.pages"),str(coordinates))):
            raise RuntimeError("deletion changed the shared coordinate image")
        publish_snapshot(raw,img,side)
        side.rmdir()
        if op=="delete":
            gone=np.concatenate((gone,matrix(x,"<u4").ravel()))
        else:
            n+=take
        check_trace(img,op,n,gone)
        maintenance=None
        if deferred and i==max_batch:
            if not update["backlink_refresh_rows"]:
                raise RuntimeError("scheduled interval refresh did not run")
            disk_guard(args,(img/"pq.pages").stat().st_size)
            maintenance=repack(args,img,name,i)
            result["repacks"].append(maintenance)
        query_plan=args.output/(stem+"-query.plan")
        query_plan.write_text("{} query {} 100 0.5\n".format(i,truth[i-1]),encoding="ascii")
        if pilot:
            qraw=args.output/(stem+"-query.jsonl")
            execute(args.output/(stem+"-query.log"),CPU+command(args,img,query_plan,qraw,
                    storage_flags(img,op)+["--query-threads",8],0),os.environ)
        else:
            qraw=measured(args,img,query_plan,"check-"+stem,storage_flags(img,op)+["--query-threads",8],0)
        q,=read_rows(qraw)
        if q["phase"]!="query" or q["L"]!=100 or q["alpha"]!=.5:
            raise RuntimeError("checkpoint fixed-L measurement changed")
        update["inclusive_seconds"]=update["seconds"]+(maintenance["seconds"] if maintenance else 0)
        result["updates"].append(update)
        result["audits"].append(audit)
        result["queries"].append(q)
        write(args.output,name+"-progress",result)
    out=archive(args,img,name)
    result["archive"]=str(out)
    write(args.output,name+"-results",result)
    return img,result


def rewrite_coordinate_image(path):
    """Reissue identical aligned coordinate data for the common staging window."""
    length=path.stat().st_size
    size=2**20
    if length%8192:
        raise RuntimeError("unaligned private coordinate image")
    fd=os.open(str(path),os.O_RDWR | os.O_DIRECT)
    try:
        with mmap.mmap(-1,size) as buf:
            for off in range(0,length,size):
                view=memoryview(buf)[:min(size,length-off)]
                try:
                    os.lseek(fd,off,os.SEEK_SET)
                    if os.readv(fd,[view])!=len(view):
                        raise RuntimeError("incomplete direct coordinate read")
                    os.lseek(fd,off,os.SEEK_SET)
                    if os.write(fd,view)!=len(view):
                        raise RuntimeError("incomplete direct coordinate rewrite")
                finally:
                    view.release()
        os.fsync(fd)
    finally:
        os.close(fd)


def query_sweep(args, op, image, stem, cohort, grids, seconds=None):
    plan=args.output/(stem+".plan")
    query_jobs(plan,cohort,grids)
    opts=storage_flags(image,op)+["--query-threads",8]
    if seconds is None:
        raw=args.output/(stem+".jsonl")
        execute(args.output/(stem+".log"),CPU+command(args,image,plan,raw,opts+["--dram"],0),os.environ)
    elif seconds==0:
        raw=args.output/(stem+".jsonl")
        execute(args.output/(stem+".log"),CPU+command(args,image,plan,raw,opts,0),os.environ)
    else:
        raw=measured(args,image,plan,"static-"+stem,opts,0,seconds)
    return query_rows(raw,grids)


def choose_grids(args, op, image, name, tune, report):
    n, _, _, entries=metadata(image)
    minimum=max(10,entries)
    depths=sorted({minimum,*[d for d in GRID if minimum<d<=512]})
    keys=[str(a) for a in ALPHAS]
    grid={a:depths for a in keys}
    tune_rows=query_sweep(args,op,image,name+"-tune",tune,grid)
    report_rows=query_sweep(args,op,image,name+"-brackets",report,grid)
    additional=0
    while any(bracket([report_rows[a,L] for L in depths]) is None for a in keys):
        pending=[]
        for a in keys:
            if bracket([report_rows[a,L] for L in depths]) is None:
                if report_rows[a,minimum]["recall"]>.95:
                    raise RuntimeError("95% already exceeded at minimum legal L for "+name+" alpha "+a)
                if depths[-1]>=n:
                    raise RuntimeError("full search depth did not reach 95% for "+name+" alpha "+a)
                pending.append(a)
        depth=min(n,2*depths[-1])
        additional+=1
        # Keep a complete five-weight sweep in the same engine entry point.
        more={a:[depth] for a in keys}
        report_rows.update(query_sweep(args,op,image,name+"-brackets-x%d"%additional,report,more))
        depths=depths+[depth]
    bounds={}
    for a in keys:
        r=bracket([report_rows[a,L] for L in depths])
        t=bracket([tune_rows[a,L] for L in grid[a]])
        points={r[0]["L"],r[1]["L"]}
        if t:
            points.update((t[0]["L"],t[1]["L"]))
        bounds[a]=sorted(points)
    return bounds


def pair(args,op,images,tune,report,pilot=False):
    label=("pilot-" if pilot else "")+op+"-main"
    grids={}
    for name,img in images.items():
        state(args,"TUNING_FINAL",case=name)
        grids[name]=choose_grids(args,op,img,name,tune,report)
    write(args.output,label+"-grid",grids)
    state(args,"STAGING_SAME_WINDOW",comparison=label)
    for name,img in images.items():
        saved=args.output/"final"/name
        identity=json.loads((saved/"identity.json").read_text())
        for file,expected in identity["files"].items():
            source=saved/file
            if digest(source)!=expected:
                raise RuntimeError("final pairing archive identity changed: "+str(source))
            disk_guard(args,source.stat().st_size)
            dst=img/("restage-"+file)
            if file in ("graph.pages","pq.pages"):
                direct_copy(source,dst,direct_dst=True)
            else:
                copy_checked(source,dst)
            if digest(dst)!=expected:
                raise RuntimeError("paired staging changed "+file)
            os.replace(str(dst),str(img/file))
        coord=img/"coordinates.pages"
        if op=="insert":
            rewrite_coordinate_image(coord)
        if digest(coord)!=identity["coordinates_sha256"]:
            raise RuntimeError("final pairing coordinate identity changed for "+name)
    if not pilot:
        state(args,"SETTLING",comparison=label,seconds=600)
        time.sleep(600)
    names=list(images)
    results={n:[] for n in names}
    for r in range(3):
        order=names[r%len(names):]+names[:r%len(names)]
        for name in order:
            disk_guard(args)
            state(args,"PAIRED_QUERY",case=name,repeat=r+1)
            img=images[name]
            grid=grids[name]
            tag=name+"-paired-r%d"%(r+1)
            rows=query_sweep(args,op,img,tag,report,grid,0 if pilot else 10)
            result={}
            max_depth=metadata(img)[0]
            for a in grid:
                depths=grid[a]
                bounds=bracket([rows[a,L] for L in depths])
                attempt=0
                while bounds is None:
                    low,high=depths[0],depths[-1]
                    lower=max(max(10,metadata(img)[3]),low//2) if rows[a,low]["recall"]>.95 else low
                    upper=min(max_depth,high*2) if rows[a,high]["recall"]<.95 else high
                    extension=sorted({lower,upper}.difference(depths))
                    if not extension:
                        raise RuntimeError("cannot bracket 95% on "+name+" at alpha "+a)
                    # Repeat the complete expanded grid for this arm so the accepted round has one timing window.
                    grid[a]=depths=sorted(set(depths+extension))
                    attempt+=1
                    rows=query_sweep(args,op,img,tag+"-expanded-%s-%d"%(a,attempt),report,grid,0 if pilot else 10)
                    bounds=bracket([rows[a,L] for L in grid[a]])
                lo,hi,w=bounds
                result[a]=dict(mean_us=lo["mean_us"]*(1-w)+hi["mean_us"]*w,
                    pq_pages=lo["pq_read_pages"]/lo["queries"]*(1-w)+hi["pq_read_pages"]/hi["queries"]*w,
                    lower=lo["L"],upper=hi["L"],lo_recall=lo["recall"],hi_recall=hi["recall"])
            results[name].append(result)
            write(args.output,label+"-query-progress",results)
    write(args.output,label+"-query-results",results)
    return results


def pilot(args):
    from run_laion2m_pq_round3 import protected_layout
    state(args,"SMALL_PREPARATION")
    pre=args.output/"pilot-inputs"
    pre.mkdir()
    template=pre/"initial"
    template.mkdir()
    fixture=SMALL/"initial"
    coord=fixture/"coordinates.pages"
    for name in ("graph.pages","index.meta","emb_pq_pivots.bin","loc_pq_pivots.bin"):
        copy_checked(fixture/name,template/name)
    n=metadata(template)[0]
    if n!=10000:
        raise RuntimeError("small preflight requires the 10,000-point archive")
    bfs=pre/"bfs"
    protected_layout(template,fixture/"pq.pages",bfs,page_slots=32)
    for name in ("pq.pages","positions.u32"):
        copy_checked(bfs/name,template/name)
    xy=np.memmap(coord,mode="r",dtype="<f4",shape=(n,1024))
    center=np.sum(xy,axis=0,dtype="f8")
    write_matrix(template/"centers.bin",(center/n).astype("<f4").reshape(1,-1))
    with (template/"center.sum").open("wb") as f:
        import struct
        f.write(struct.pack("<III",1024,n,0))
        center.astype("<f8").tofile(f)
    copied=args.stage/"pilot-delete-xy.pages"
    copy_checked(coord,copied)
    before=digest(copied)
    full=np.memmap(args.coords,mode="r",dtype="<f4",shape=(FULL,1024))
    added=full[-1000:]
    q=SMALL/"live-query-original-ids"
    for op in ("delete","insert"):
        if op=="delete":
            trajectory=[(SMALL/"delete.bin","-")]
            query=q
        else:
            query=pre/"insert-truth"
            query.mkdir()
            paths=[]
            for field,col in (("x",0),("y",512)):
                p=pre/("insert-"+field+".bin")
                write_matrix(p,added[:,col:col+512])
                paths.append(p)
                copy_checked(q/(field+".bin"),query/(field+".bin"))
            trajectory=[tuple(paths)]
            vectors=np.concatenate((xy,added))
            ids=np.arange(len(vectors))
            qx,qy=(matrix(query/(axis+".bin"),"<f4") for axis in ("x","y"))
            for a in ALPHAS:
                gt=[]
                for i in range(0,len(qx),16):
                    d=a*sqdist(qx[i:i+16],vectors[:,:512])+(1-a)*sqdist(qy[i:i+16],vectors[:,512:])
                    gt.extend(np.lexsort((np.broadcast_to(ids,d.shape),d),axis=1)[:,:10])
                write_matrix(query/("gt-%s.bin"%a),np.asarray(gt,dtype="<u4"))
        images={}
        for g in GROUPS:
            image,_=run_arm(args,op,g,template,copied if op=="delete" else coord,n,trajectory,[query],True)
            images[image.name]=image
        # Fixture cohort is used only to exercise the matching code.
        pair(args,op,images,query,query,True)
        for image in images.values():
            shutil.rmtree(image)
    if digest(copied)!=before:
        raise RuntimeError("shared coordinate bytes changed in the small replay")
    copied.unlink()
    state(args,"SMALL_PASSED")


def result_report(args, data, paired):
    cases=[(name,name.rsplit("-",1)[1],name.rsplit("-",1)[0],"",ROUNDS) for name in data]
    csv_file(args.output/"batches.csv",list(batch_rows(cases,data)))
    spectra=[v for op,r in paired.items() for v in static_rows(r,op+"-main")]
    csv_file(args.output/"final-query.csv",spectra)
    subprocess.run(["Rscript",str(Path(__file__).with_name("plot_laion_full_paper.R")),str(args.output)],check=True)
    ref={}
    for g,op in (("G1","insert"),("G3-final","insert"),("G1","delete"),("G3-final","delete")):
        d=ARCHIVE2M/("laion2m-paper-20261130-r2" if op=="insert" else "delete-pq-round11-20261130")
        case=("G3" if (g,op)==("G3-final","insert") else g)+"-"+op
        ref[g+"-"+op]=aggregate(json.loads((d/(case+"-results.json")).read_text()))
    fio=json.loads((args.output/"fio/nvme3-fio-result.json").read_text())
    deviation=fio["read_iops"]/329831-1
    lines=["# Laion 1064 万 · 外存 PQ 正式更新","",
           "全量和初始 B 图为 R=40、L=200。NVMe3 O_DIRECT，NUMA3 绑定八个物理核，4 KiB BFS PQ。",
           "插入五批各 10 万。删除每批为当轮存活数量的 1% 向下取整。两组沿用相同轨迹。",
           "NVMe3 历史同档 fio 为 329,831 IOPS，复测 {:.0f} IOPS（{:+.2%}）。".format(fio["read_iops"],deviation),"",
           "| 方法 | 操作 | 1064 万点/秒 | 200 万点/秒 | 1064 万 G3-final / G1 | 200 万 G3-final / G1 |",
           "|---|---|---:|---:|---:|---:|"]
    if abs(deviation)>.05:
        lines[3]+=" 复测偏差超过 5%，本轮以该实测值描述当时设备状态，保留历史值作对照。"
    for name,r in data.items():
        g,op=name.rsplit("-",1)
        v=aggregate(r)
        big=("{:.2f}x".format(v/aggregate(data["G1-"+op])) if g=="G3-final" else "—")
        old=("{:.2f}x".format(ref[name]/ref["G1-"+op]) if g=="G3-final" else "—")
        lines.append("| {} | {} | {:.2f} | {:.2f} | {} | {} |".format(g,op,v,ref[name],big,old))
    lines+=["","## 结构、召回与内存","",
            "| 方法 | 插入/删除累计新增零入度 | 末批不可达存活点 | α=0.5 L=100 召回 | 峰值 RSS（MiB） | 入邻居表峰值（MiB） |",
            "|---|---:|---:|---:|---:|---:|"]
    for name,r in data.items():
        lines.append("| {} | {:,} | {:,} | {:.2%} | {:.1f} | {:.1f} |".format(name,
           sum(a["new_zero_indegree"] for a in r["audits"]),r["audits"][-1]["unreachable_live"],
           r["queries"][-1]["recall"],max(u["peak_rss_kib_process"] for u in r["updates"])/1024,
           max(u["incoming_bytes"] for u in r["updates"])/2**20))
    lines+=["","## 三轮配对查询","",
             "| 方法 | α | 95% 延迟（ms） | 三轮范围（ms） | PQ 读页/查询 |",
             "|---|---:|---:|---|---:|"]
    for r in spectra:
        if r["paired_rounds"]!=3:
            raise RuntimeError("incomplete formal paired result")
        lines.append("| {case} | {alpha} | {mean_ms:.3f} | {min_ms:.3f}–{max_ms:.3f} | {pq_pages:.2f} |".format(**r))
    lines+=["","逐批数据见 batches.csv，吞吐、召回与结构曲线见 update-curves.pdf。",
            "选做 G2、G4、G3-lite 本批未执行。",""]
    result=args.output/"LAION-FULL-PQ-UPDATE-REPORT.md"
    result.write_text("\n".join(lines),encoding="utf-8")
    return result


def verified_input(args):
    inp=args.output/"inputs"
    trace=json.loads((inp/"trajectory.json").read_text())
    identity=json.loads((inp/"truth-identity.json").read_text())
    for name,sha in {**trace["sha256"],**identity["files"]}.items():
        if digest(inp/name)!=sha:
            raise RuntimeError("frozen trajectory or query changed: "+name)
    for name in ("full","initial"):
        layout=inp/name
        g=json.loads((layout/"identity.json").read_text())
        for file,sha in g["hashes"].items():
            if digest(layout/file)!=sha:
                raise RuntimeError("frozen initial graph changed: "+str(layout/file))
    return inp,trace


def campaign(args):
    if not args.stage.is_dir():
        args.stage.mkdir()
    backing=subprocess.check_output(["findmnt","-n","-o","SOURCE","--target",str(args.stage)],
               universal_newlines=True).strip()
    if backing!="/dev/nvme3n1":
        raise RuntimeError("the formal working directory is not on NVMe3")
    disk_guard(args)
    fio=json.loads((args.output/"fio/nvme3-fio-result.json").read_text())
    if not fio["accepted"] or fio["write_bytes"]:
        raise RuntimeError("invalid initial SSD random-read reference")
    if not (args.output/"small-passed.json").is_file():
        pilot(args)
        write(args.output,"small-passed",dict(driver=digest(args.driver)))
    elif json.loads((args.output/"small-passed.json").read_text())["driver"]!=digest(args.driver):
        raise RuntimeError("binary changed since the small gate")
    if args.mode=="pilot":
        return
    wait_since=None
    while True:
        p=args.output/"prep-status.json"
        phase=json.loads(p.read_text())["state"] if p.is_file() else "WAITING"
        if phase=="READY":
            break
        if phase=="STOPPED":
            raise RuntimeError("large input preparation stopped: "+p.read_text())
        if phase!=wait_since:
            state(args,"WAITING_INPUTS",prepared_phase=phase)
            wait_since=phase
        alive=subprocess.run(["tmux","has-session","-t","hvs-laion-full-pq-prep"],stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL).returncode==0
        if not alive and not (p.is_file() and json.loads(p.read_text())["state"]=="READY"):
            raise RuntimeError("frozen input preparation is no longer running")
        time.sleep(15)
    inp,trace=verified_input(args)
    sha=json.loads((args.output/"STAGE1-MANIFEST.json").read_text())["artifacts"]["shared/xy.pages"]["sha256"]
    if digest(args.coords)!=sha:
        raise RuntimeError("NVMe3 coordinate image deviates from Stage 1")
    data={}
    paired={}
    for op,n,l in (("delete",FULL,"full"),("insert",INITIAL,"initial")):
        coords=args.coords
        if op=="delete":
            # G1 and G3-final use this same hard-linked coordinate inode under O_RDONLY.
            if not os.path.samefile(str(coords),str(SSD_COORDS)):
                raise RuntimeError("unexpected coordinate source")
            trajectory=[(inp/("delete-%02d.bin"%b),"-") for b in range(1,ROUNDS+1)]
        else:
            trajectory=[(inp/("insert-%02d-x.bin"%b),inp/("insert-%02d-y.bin"%b)) for b in range(1,ROUNDS+1)]
        truth=[inp/("%s-report-%02d"%(op,b)) for b in range(1,ROUNDS+1)]
        images={}
        for method in GROUPS:
            image,r=run_arm(args,op,method,inp/l,coords,n,trajectory,truth)
            images[image.name]=image
            data[image.name]=r
        paired[op]=pair(args,op,images,inp/(op+"-tune-05"),truth[-1])
        if op=="delete" and digest(coords)!=sha:
            raise RuntimeError("shared coordinates changed across deletion cases")
        for image in images.values():
            if image.parent!=args.stage or image.name not in {g+"-"+op for g in GROUPS}:
                raise RuntimeError("refusing to clean an unexpected stage path")
            shutil.rmtree(image)
        state(args,"PHASE_COMPLETE",operation=op)
    report=result_report(args,data,paired)
    state(args,"COMPLETE",report=str(report))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("pilot","formal"))
    for key in ("output","stage","driver","coords"):
        p.add_argument(key,type=Path)
    opts=p.parse_args()
    try:
        campaign(opts)
    except Exception as error:
        state(opts,"STOPPED",reason=str(error))
        raise
