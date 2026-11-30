"""Run the third round of Laion2M update experiments on node3."""

import argparse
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
from prepare_smoke import digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_performance import records
from run_laion2m_pq_optimization import MIB, PAGE, POINTS, bfs_order, input_plans, reorder_pq
from run_laion2m_pq_round2 import (
    GRID, PMEM, bind, bracket, command, configure_bfs, previous_bfs,
    profile_summary, query_rows, stage_bytes, stage_graph, status,
)
from run_smoke import execute, write


INSERTS = (("active", 10, False), ("deg", 0, False), ("active-full", 10, True))
DELETES = (("active", 10, 40), ("deg", 0, 0))
DECAY = ("append", "spare", "periodic")
MAX_INSERT_POINTS = 1500000
UPDATE_SETTLE_SECONDS = 30
QUERY_SETTLE_SECONDS = 600


def settle_update(args, image, case):
    # Drain buffered copies before starting the shortened wait. Both this
    # flush and the wait are outside the update/device-counter interval.
    for path in image.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    write(args.output, case + "-settle", dict(seconds=UPDATE_SETTLE_SECONDS, staged_files_fsynced=True))
    status(args,"SETTLING",case=case,seconds=UPDATE_SETTLE_SECONDS)
    time.sleep(UPDATE_SETTLE_SECONDS)


def protected_layout(layout, original, target, sparse=False, old_map=None, page_slots=64):
    """Repack valid PQ records in BFS order, preserving every code byte."""
    target.mkdir()
    perm, reachable = bfs_order(layout)
    n = len(perm)
    base = np.memmap(original, mode="r", dtype="u1").reshape(-1, 128)
    if old_map is None:
        old = np.arange(n, dtype="<u4")
    else:
        old = np.fromfile(old_map, dtype="<u4")
    if len(old) != n or np.any(old >= len(base)) or len(np.unique(old)) != n:
        raise RuntimeError("source PQ positions do not identify distinct valid codes")
    order = np.arange(n, dtype="<u4")
    if sparse:
        # Every five pages reserve 10% of their slots in aggregate.
        end = np.array([58,115,173,230,288] if page_slots == 64 else [29,58,87,116,144], dtype="<u4")
        within = order % end[-1]
        part = np.searchsorted(end, within, side="right")
        offset = within - np.concatenate(([0], end[:-1]))[part]
        dest_slot = (order//end[-1]*5 + part)*page_slots + offset
    else:
        dest_slot = order
    extent = (int(dest_slot[-1])//page_slots+1)*page_slots
    positions = np.empty(n, dtype="<u4")
    positions[perm] = dest_slot
    pq = target/"pq.pages"
    mapped = np.memmap(pq, mode="w+", dtype="u1", shape=(extent,128))
    for first in range(0,n,16384):
        top = min(first+16384,n)
        mapped[dest_slot[first:top]] = base[old[perm[first:top]]]
    for first in range(0,n,16384):
        top = min(first+16384,n)
        if not np.array_equal(mapped[positions[first:top]],base[old[first:top]]):
            raise RuntimeError("PQ bytes changed after repacking")
    mapped.flush()
    del mapped
    positions.tofile(target/"positions.u32")
    write(target,"identity",dict(n=n,entry_reachable=reachable,sparse=sparse,physical_slots=extent,
         topology_sha256=digest(layout/"graph.pages"),original_pq_sha256=digest(original),
         reordered_pq_sha256=digest(pq),mapping_sha256=digest(target/"positions.u32")))


def smoke(args):
    out = args.output/"smoke"
    out.mkdir()
    source = args.experiment/"delete-gate-aligned"
    initial = source/"initial"
    mapping = out/"bfs"
    reorder_pq(initial, initial/"pq.pages", mapping)
    sparse = out/"sparse"
    protected_layout(initial, initial/"pq.pages", sparse, sparse=True)
    bind2 = ["nice","-n",10] + bind("52-59",2)
    insert_plan = out/"insert.txt"
    vectors = [out/(axis+".bin") for axis in ("x","y")]
    for axis,path in zip(("x","y"),vectors):
        write_matrix(path,matrix(args.inputs/("insert-"+axis+".bin"),"<f4")[:1000])
    insert_plan.write_text("1 insert {} {}\n".format(*vectors),encoding="ascii")
    old_hash, messages = digest(args.old), {}
    for method,angle in (("active",10),("deg",0)):
        cases = [("old",args.old,False,False), ("new",args.driver,False,False)]
        if angle:
            cases.extend([("full",args.driver,False,True),("holes",args.driver,True,False)])
        for label,driver,holes,full in cases:
            tag = method+"-"+label
            image = out/tag
            shutil.copytree(initial,image)
            flags = configure_bfs(sparse if holes else mapping,image) + ["--l-ins",100]
            if holes:
                flags.extend(("--pq-sparse","--pq-map-out",out/"holes-map.u32","--tags-out",out/"holes-tags.u64"))
            if full:
                flags.extend(("--pq-cache",100))
            raw = out/(tag+".jsonl")
            cmd = command(args,image,insert_plan,raw,flags,angle,device=PMEM)
            cmd[0] = driver
            execute(out/(tag+".log"),bind2+cmd,os.environ)
            updates,_ = records(raw,"insert",1000,1)
            if full and updates[0]["pq_read_pages"]:
                raise RuntimeError("direct resident PQ path submitted an SSD PQ read")
            if holes and not 0 < updates[0]["pq_hole_inserts"] <= 1000:
                raise RuntimeError("sparse insertion never used a nominal hole")
            expected = [digest(out/(method+"-old")/"graph.pages"),
                        digest(out/(method+"-old.jsonl.meta")),
                        digest(out/(method+"-old")/"coordinates.pages")]
            got = [digest(image/"graph.pages"),digest(Path(str(raw)+".meta")),digest(image/"coordinates.pages")]
            if got != expected:
                raise RuntimeError("single-thread insertion bytes differ: "+tag)
            if holes:
                positions = np.fromfile(out/"holes-map.u32",dtype="<u4")
                expected_positions = np.fromfile(mapping/"positions.u32",dtype="<u4")
                expected_positions = np.concatenate((expected_positions,np.arange(10000,11000,dtype="<u4")))
                old_codes = np.memmap(out/"active-old/pq.pages",mode="r",dtype="u1").reshape(-1,128)
                got_codes = np.memmap(image/"pq.pages",mode="r",dtype="u1").reshape(-1,128)
                if not np.array_equal(got_codes[positions],old_codes[expected_positions]):
                    raise RuntimeError("initial or sparse appended codes differ by ID")
            elif digest(image/"pq.pages") != digest(out/(method+"-old")/"pq.pages"):
                raise RuntimeError("single-thread insertion PQ bytes differ: "+tag)
        messages[method+"-insert"] = "graph, coordinates, entry metadata, and PQ code equality"
    delete_plan = out/"delete.txt"
    delete_plan.write_text("1 delete {} -\n".format(source/"delete.bin"),encoding="ascii")
    for method,angle,k in DELETES:
        expected = None
        for threads in (1,4,8):
            label = "delete-{}-t{}".format(method,threads)
            image = out/label
            shutil.copytree(initial,image)
            flags = configure_bfs(mapping,image) + ["--report-delete-indegree","--merge-threads",threads]
            if k:
                flags += ["--delete-prefilter",k]
            raw = out/(label+".jsonl")
            execute(out/(label+".log"),bind2+command(args,image,delete_plan,raw,flags,angle,device=PMEM),os.environ)
            rows,audits = records(raw,"delete",100,1)
            if rows[0]["merge_threads"] != threads:
                raise RuntimeError("small delete did not use the requested repair team")
            result = (digest(image/"graph.pages"),digest(Path(str(raw)+".meta")),audits[0])
            if expected is None:
                expected = result
            if result != expected:
                raise RuntimeError("parallel delete final graph differs: "+label)
        messages[method+"-delete"] = "1/4/8 workers, byte-identical topology and metadata"
    # Verify an offline repack of a live sparse append image and its reopen.
    image = out/"active-holes"
    shutil.copyfile(out/"active-holes.jsonl.meta",image/"index.meta")
    packed = out/"smoke-repacked"
    protected_layout(image,image/"pq.pages",packed,old_map=out/"holes-map.u32")
    plan = out/"query.txt"
    plan.write_text("0 query {} 100 0.5\n".format(args.experiment/"small/report"),encoding="ascii")
    hashes = []
    for label,pqmap in (("sparse",out/"holes-map.u32"),("packed",packed/"positions.u32")):
        flags = ["--dram","--tags-in",out/"holes-tags.u64","--pq-order",pqmap]
        if label=="sparse":
            flags.append("--pq-sparse")
        else:
            shutil.copyfile(packed/"pq.pages",image/"pq.pages")
        raw = out/("query-"+label+".jsonl")
        execute(out/("query-"+label+".log"),bind2+command(args,image,plan,raw,flags,device=PMEM),os.environ)
        hashes.append(json.loads(raw.open().readline())["result_hash"])
    if len(set(hashes)) != 1:
        raise RuntimeError("periodic PQ repack changes search output")
    image = out/"resume"
    shutil.copytree(initial,image)
    _,initial_map = configure_bfs(mapping,image)
    positions = image/"positions.u32"
    tags = image/"tags.u64"
    shutil.copyfile(initial_map,positions)
    for b in (0,1):
        files = [out/("resume-{}-{}.bin".format(axis,b)) for axis in ("x","y")]
        for path,source_vector in zip(files,vectors):
            write_matrix(path,matrix(source_vector,"<f4")[b*500:(b+1)*500])
        plan = out/("resume-{}.txt".format(b))
        plan.write_text("1 insert {} {}\n".format(*files),encoding="ascii")
        flags = ["--l-ins",100,"--pq-order",positions,"--pq-map-out",positions,
                 "--tags-out",tags,"--max-points",15000]
        if b:
            flags += ["--tags-in",tags]
        raw = out/("resume-{}.jsonl".format(b))
        execute(out/("resume-{}.log".format(b)),bind2+command(args,image,plan,raw,flags,device=PMEM),os.environ)
        records(raw,"insert",500,1)
        shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
        validate_maps(image)
        if not b:
            new = out/"resume-repack"
            protected_layout(image,image/"pq.pages",new,old_map=positions)
            shutil.copyfile(new/"pq.pages",image/"pq.pages")
            shutil.copyfile(new/"positions.u32",positions)
    for left,right in ((image/"graph.pages",out/"active-old/graph.pages"),
                       (image/"index.meta",out/"active-old.jsonl.meta"),
                       (image/"coordinates.pages",out/"active-old/coordinates.pages")):
        if digest(left) != digest(right):
            raise RuntimeError("halfway repack and resume changed byte-identical serial insertion: "+str(left))
    messages["repack-resume"] = "single-thread 500+500 restart with halfway repack matches uninterrupted insertion"
    write(args.output,"smoke",dict(passed=True,n=10000,old_sha256=old_hash,new_sha256=digest(args.driver),checks=messages))


def prepare(args):
    out = args.output
    input_plans(args,out)
    previous = args.inputs/"measurements/pq-read-opt-20261128/input-identity.json"
    if json.loads(previous.read_text())["samples"] != json.loads((out/"input-identity.json").read_text())["samples"]:
        raise RuntimeError("round-three sample differs from the earlier 2,000-point units")
    for op,label in (("insert","spare-layout"),("delete","delete-bfs")):
        initial = args.inputs/"measurements/updates"/("tune-"+op)
        packed = args.inputs/(op+"-initial")/"off"
        if digest(initial/"graph.pages") != digest(packed/"graph.pages"):
            raise RuntimeError("BFS source differs from frozen topology for "+op)
        target=out/label
        if not (target/"identity.json").is_file():
            if op=="insert":
                protected_layout(initial,initial/"pq.pages",target,sparse=True)
            else:
                reorder_pq(initial,initial/"pq.pages",target)
    vectors = [matrix(args.inputs/("insert-"+axis+".bin"),"<f4") for axis in ("x","y")]
    groups = (out/"decay-all.txt",out/"decay-first.txt",out/"decay-last.txt")
    lines = []
    for i in range(10):
        batch = [out/"decay-{}-{:02d}.bin".format(axis,i+1) for axis in ("x","y")]
        for path,m in zip(batch,vectors):
            write_matrix(path,m[i*20000:(i+1)*20000])
        lines.append("{} insert {} {}\n".format(i+1,*batch))
    for path, selection in zip(groups,(lines,lines[:5],lines[5:])):
        path.write_text("".join(selection),encoding="ascii")
    write(out,"decay-identity",{f.name:digest(f) for f in sorted(out.glob("decay-?-*.bin"))})


def timed_batch(args,name,op,angle,threads,full=False,prefilter=0,profile=False,legacy=False):
    out = args.output
    raw = out/(name+".jsonl")
    if Path(str(raw)+".meta").is_file():
        return records(raw,op,POINTS,1)[0][0]
    image = args.stage/("pq-round3-"+name)
    n = N//2 if op=="insert" else N
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if image.exists():
            raise RuntimeError("unexpected stage directory: "+str(image))
        with capacity(args.stage,stage_bytes(args,n+(POINTS if op=="insert" else 0)),out,image.name):
            try:
                stage_graph(args,image,op)
                flags = configure_bfs(previous_bfs(args) if op=="insert" else out/"delete-bfs",image)
                if op=="insert":
                    flags += ["--l-ins",100,"--insert-threads",threads]
                else:
                    flags += ["--report-delete-indegree","--merge-threads",threads]
                    if prefilter:
                        flags += ["--delete-prefilter",prefilter]
                if full:
                    flags += ["--pq-cache",100]
                prefix = bind("72-{}".format(71+max(threads,4)),3)
                if profile:
                    flags.append("--detail-profile")
                    prefix += ["perf","record","--clockid","mono","-e","cycles:u","-F",97,
                               "--call-graph","dwarf,8192","-o",out/(name+".perf.data"),"--"]
                cmd = command(args,image,out/(op+".txt"),raw,flags,angle)
                if legacy:
                    cmd[0] = args.old
                settle_update(args,image,name)
                status(args,"MEASURING",case=name)
                execute(out/(name+".log"),prefix+cmd,os.environ)
            finally:
                if image.exists():
                    shutil.rmtree(image)
    row = records(raw,op,POINTS,1)[0][0]
    if row["insert_threads" if op=="insert" else "merge_threads"] != threads:
        raise RuntimeError("worker count mismatch: "+name)
    if full and row["pq_read_pages"]:
        raise RuntimeError("fully resident PQ issued media reads")
    progress(args.experiment,"第三轮 · "+name,"{:.2f} 点/秒，结构审计通过。".format(row["points_per_s"]))
    return row


def validate_maps(image):
    n, = struct.unpack_from("<I",(image/"index.meta").read_bytes())
    tags = np.fromfile(image/"tags.u64",dtype="<u8")
    mapped = np.fromfile(image/"positions.u32",dtype="<u4")
    if not np.array_equal(np.sort(tags), np.arange(n,dtype="<u8")):
        raise RuntimeError("updated tags do not match the ground-truth ID set")
    if len(mapped) != n or len(np.unique(mapped)) != n or np.any(mapped >= (image/"pq.pages").stat().st_size//128):
        raise RuntimeError("updated PQ positions are not distinct or exceed the file")


def repack_at_boundary(args,image,batch):
    out = args.output
    scratch = image/"replacement"
    status(args,"REPACKING",case="decay-periodic",batch=batch)
    start = time.monotonic()
    previous = (image/"pq.pages").stat().st_size
    execute(out/("repack-after-{:02d}.log".format(batch)),["nice","-n",10]+bind("64-67",2)+
            [sys.executable,__file__,"repack",image,image/"pq.pages",scratch,image/"positions.u32"],os.environ)
    identity = json.loads((scratch/"identity.json").read_text())
    # The update process has completed its batch. No reader can observe one
    # file from the old generation and the other file from the new generation.
    os.replace(str(scratch/"pq.pages"),str(image/"pq.pages"))
    os.replace(str(scratch/"positions.u32"),str(image/"positions.u32"))
    validate_maps(image)
    elapsed = time.monotonic()-start
    write(out,"repack-after-{:02d}".format(batch),dict(batch=batch,seconds=elapsed,
          old_pq_bytes=previous,new_pq_bytes=(image/"pq.pages").stat().st_size,layout=identity))
    shutil.rmtree(scratch)
    progress(args.experiment,"第三轮 · 周期重排第 {} 批".format(batch),
             "后台进程重排及切换 {:.2f} 秒，单独记账。".format(elapsed))


def decay_run(args,method):
    out = args.output
    final = out/("final-"+method)
    marker = out/("decay-"+method+"-done.json")
    if final.is_dir() and marker.is_file():
        return
    n = N//2
    image = args.stage/("pq-round3-decay-"+method)
    stages = (("first",1,5),("last",6,10)) if method=="periodic" else (("all",1,10),)
    reserve = stage_bytes(args,n+200000) + 512*MIB  # simultaneous packed PQ generation and in-page holes
    output = []
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if image.exists() or final.exists():
            raise RuntimeError("existing unsealed decay image for "+method)
        with capacity(args.stage,reserve,out,image.name):
            try:
                stage_graph(args,image,"insert")
                layout = out/"spare-layout" if method=="spare" else previous_bfs(args)
                _,mapping = configure_bfs(layout,image)
                shutil.copyfile(mapping,image/"positions.u32")
                settle_update(args,image,"decay-"+method)
                for plan_id,first,last in stages:
                    status(args,"MEASURING",case="decay-"+method,first=first,last=last)
                    label = "decay-{}-{}".format(method,plan_id)
                    raw = out/(label+".jsonl")
                    flags = ["--l-ins",100,"--insert-threads",8,"--max-points",MAX_INSERT_POINTS,
                             "--pq-order",image/"positions.u32","--pq-map-out",image/"positions.u32",
                             "--tags-out",image/"tags.u64"]
                    if method=="spare":
                        flags.append("--pq-sparse")
                    if first>1:
                        flags.extend(("--tags-in",image/"tags.u64"))
                    execute(out/(label+".log"),bind("72-79",3)+command(args,image,
                            out/("decay-"+plan_id+".txt"),raw,flags),os.environ)
                    rows = [json.loads(line) for line in raw.read_text().splitlines()]
                    updates = [r for r in rows if r["phase"]=="insert"]
                    audits = [r for r in rows if r["phase"]=="audit"]
                    expected = list(range(first,last+1))
                    if (any([r["batch"] for r in group] != expected for group in (updates,audits))
                            or any(r["points"] != 20000 or r["insert_threads"] != 8 for r in updates)
                            or any(r["new_zero_indegree"] for r in audits)):
                        raise RuntimeError("decay workload or structure mismatch: "+label)
                    output.extend(updates)
                    shutil.copyfile(Path(str(raw)+".meta"),image/"index.meta")
                    validate_maps(image)
                    if method=="periodic":
                        repack_at_boundary(args,image,last)
                pending = out/("final-"+method+".partial")
                shutil.copytree(image,pending)
                for file in image.iterdir():
                    if digest(file) != digest(pending/file.name):
                        raise RuntimeError("decay snapshot copy differs: "+str(file))
                pending.rename(final)
            finally:
                if image.exists():
                    shutil.rmtree(image)
    write(out,"decay-"+method+"-done",dict(method=method,batches=output,
          pq_bytes=(final/"pq.pages").stat().st_size,map_sha256=digest(final/"positions.u32"),
          tags_sha256=digest(final/"tags.u64")))


def query_flags(image,method):
    flags = ["--query-threads",8,"--pq-order",image/"positions.u32","--tags-in",image/"tags.u64"]
    if method=="spare":
        flags.append("--pq-sparse")
    return flags


def decay_query(args):
    out = args.output
    if (out/"decay-query.json").is_file():
        return
    snapshots = {method:out/("final-"+method) for method in DECAY}
    cohort = args.inputs/"tune-truth/insert-200000"
    count = max(struct.unpack_from("<I",(folder/"index.meta").read_bytes(),28)[0] for folder in snapshots.values())
    grid = [L for L in GRID if L >= count]
    chosen = set()
    for method,image in snapshots.items():
        plan,raw = [out/("decay-query-tune-"+method+suffix) for suffix in (".txt",".jsonl")]
        plan.write_text("".join("0 query {} {} 0.5\n".format(cohort,L) for L in grid),encoding="ascii")
        status(args,"TUNING_DECAY_QUERY",case=method)
        execute(out/("decay-query-tune-"+method+".log"),["nice","-n",10]+bind("56-63",2)+
                command(args,image,plan,raw,["--dram",*query_flags(image,method)],device=PMEM),os.environ)
        points = query_rows(raw,{"0.5":grid})
        hit = bracket([points["0.5",L] for L in grid])
        if hit is None:
            raise RuntimeError("updated DRAM query does not bracket 95% recall: "+method)
        low,high = grid.index(hit[0]["L"]),grid.index(hit[1]["L"])
        chosen.update(grid[max(0,low-2):high+3])
    depth = sorted(chosen)
    write(out,"decay-query-grid",dict(alpha=.5,depths=depth,tuning=str(cohort)))
    cohort = args.inputs/"ground-truth/insert-200000"
    plan = out/"decay-query-report.txt"
    plan.write_text("".join("0 query {} {} 0.5\n".format(cohort,L) for L in depth),encoding="ascii")
    root = args.stage/"pq-round3-final-query"
    results = {}
    required = sum(f.stat().st_size for folder in snapshots.values() for f in folder.iterdir())+64*MIB
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with capacity(args.stage,required,out,root.name):
            try:
                root.mkdir()
                for method in DECAY:
                    image = root/method
                    shutil.copytree(snapshots[method],image)
                    for path in snapshots[method].iterdir():
                        if digest(path) != digest(image/path.name):
                            raise RuntimeError("staged final query bytes differ: "+str(path))
                status(args,"SETTLING",case="decay-final-query",seconds=QUERY_SETTLE_SECONDS)
                time.sleep(QUERY_SETTLE_SECONDS)
                for method in DECAY:
                    status(args,"MEASURING_FINAL_QUERY",case=method)
                    image = root/method
                    raw = out/("decay-query-"+method+".jsonl")
                    execute(out/("decay-query-"+method+".log"),bind("72-79",3)+
                            command(args,image,plan,raw,query_flags(image,method),seconds=10),os.environ)
                    rows = query_rows(raw,{"0.5":depth})
                    points = [rows["0.5",L] for L in depth]
                    bounds = bracket(points)
                    if bounds is None:
                        results[method] = dict(bracket=None,recall=[r["recall"] for r in points])
                    else:
                        lo,hi,t = bounds
                        results[method] = dict(bracket=[lo["L"],hi["L"]],
                              mean_us=(1-t)*lo["mean_us"]+t*hi["mean_us"],
                              pq_pages=(1-t)*lo["pq_read_pages"]/lo["queries"]+t*hi["pq_read_pages"]/hi["queries"])
            finally:
                if root.is_dir():
                    shutil.rmtree(root)
    write(out,"decay-query",results)


def formal(args):
    prepare(args)
    for rep, configurations in enumerate((INSERTS,INSERTS[::-1],INSERTS[1:]+INSERTS[:1]),1):
        for name,angle,full in configurations:
            timed_batch(args,"insert-{}-r{}".format(name,rep),"insert",angle,8,full=full)
    for name,angle,full,legacy in (("new-active",10,False,False),("new-deg",0,False,False),
                                  ("new-full",10,True,False),("old-active",10,False,True),
                                  ("old-full",10,True,True)):
        timed_batch(args,"profile-"+name,"insert",angle,8,full=full,profile=True,legacy=legacy)
    for method,angle,k in DELETES:
        for threads in (1,4,8):
            timed_batch(args,"delete-{}-t{}".format(method,threads),"delete",angle,threads,prefilter=k)
    for method in DECAY:
        decay_run(args,method)
    decay_query(args)
    make_report(args)


def make_report(args):
    out = args.output
    lines = ["# Laion 更新优化第三轮","",
             "全部正式组使用 NVMe3 O_DIRECT。ACTIVE 与 DEG 插入共用 100 万点初始图、BFS PQ、L_ins=100、前 2,000 个样本、8 线程。"
             "ACTIVE 删除用 K=40，DEG 保留全候选。删除共用 200 万点 BFS 图和前 2,000 个删除 ID。", "",
             "## 插入吞吐", "",
             "| 配置 | 点/秒中位数（范围） | PQ 读页/点中位数 | 峰值 RSS 中位数 MiB |",
             "|---|---:|---:|---:|"]
    for name,_,_ in INSERTS:
        rows = [records(out/("insert-{}-r{}.jsonl".format(name,r)),"insert",POINTS,1)[0][0] for r in (1,2,3)]
        speeds = [r["points_per_s"] for r in rows]
        lines.append("| {} | {:.2f}（{:.2f}–{:.2f}） | {:.2f} | {:.1f} |".format(
            name,statistics.median(speeds),min(speeds),max(speeds),
            statistics.median(r["pq_read_pages"]/POINTS for r in rows),
            statistics.median(r["peak_rss_kib_process"]/1024 for r in rows)))
    lines += ["","## CPU 剖析","",
              "使用更新区间内的用户态周期加权。常驻 PQ 直接引用原始页上的码，并按原来的分块累加顺序查表。", "",
              "| 配置 | 点/秒 | 分配与释放周期 | 复制与清零周期 | 候选搜索累计 ms/点 | 退出与释放累计 ms/点 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ("new-active","new-deg","new-full","old-active","old-full"):
        label="profile-"+name
        row=records(out/(label+".jsonl"),"insert",POINTS,1)[0][0]
        cpu=profile_summary(args,label,row)
        write(out,label+"-cpu",cpu)
        weighted=cpu["weighted_cycles"]
        lines.append("| {} | {:.2f} | {:.1%} | {:.1%} | {:.3f} | {:.3f} |".format(
            name,row["points_per_s"],weighted.get("分配与释放",0)/sum(weighted.values()),
            weighted.get("内存复制与清零",0)/sum(weighted.values()),
            row["phase_ns"][1]/1e6/POINTS,row["phase_ns"][6]/1e6/POINTS))
    lines += ["","## 删除线程扩展","",
              "按页分组并行规划，所有写回仍按物理页顺序串行，保留版本校验和入度记账。"
              "1 万点上，两个方法各自的 1/4/8 线程末图及入口元数据逐字节一致。","",
              "| 方法 | 线程 | 点/秒 | PQ 读页/点 | 坐标读页/点 | 修复墙钟 s | 写回 s | 上盘静置 s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method,_,_ in DELETES:
        for threads in (1,4,8):
            label="delete-{}-t{}".format(method,threads)
            r=records(out/(label+".jsonl"),"delete",POINTS,1)[0][0]
            setup=out/(label+"-settle.json")
            settle=json.loads(setup.read_text())["seconds"] if setup.is_file() else 600
            lines.append("| {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.3f} | {:.3f} | {} |".format(
                method,threads,r["points_per_s"],r["pq_read_pages"]/POINTS,r["coordinates_read_pages"]/POINTS,
                r["consolidate_repair_wall_ns"]/1e9,r["consolidate_write_ns"]/1e9,settle))
    lines += ["","## PQ 布局衰减","",
              "每批 2 万点、共 10 批。更新组上盘后同步文件并静置 30 秒。"
              "预留版每五个完整 64 槽页面预留 32 个槽位，按 6/7/6/7/6 排列。"
              "定期版由独立进程在第 5、10 批的边界重排，从全部当前节点重新做 BFS。重排期间更新暂停，重排单独计时。","",
              "| 方式 | 批次 | 点/秒 | PQ 读页/点 | 复用预留槽 | 回退追加 |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in DECAY:
        rows=json.loads((out/("decay-"+method+"-done.json")).read_text())
        for r in rows["batches"]:
            lines.append("| {} | {} | {:.2f} | {:.2f} | {} | {} |".format(method,r["batch"],
                r["points_per_s"],r["pq_read_pages"]/r["points"],r["pq_hole_inserts"],r["pq_append_inserts"]))
    for b in (5,10):
        r=json.loads((out/("repack-after-{:02d}.json".format(b))).read_text())
        lines.extend(["","第 {} 批后重排与切换 {:.2f} 秒，PQ 文件 {:.2f} MiB。".format(
            b,r["seconds"],r["new_pq_bytes"]/MIB)])
    lines += ["","## 末图静态查询","",
              "三张末图同批上盘、静置 10 分钟后各测一轮。α=0.5，8 查询线程，按 95% ID Recall@10 内插。"
              "召回按输入原始 tag 对齐；运行时节点 ID 依线程调度分配。","",
              "| 布局 | 延迟 ms | PQ 读页/查询 | 夹点 L |","|---|---:|---:|---|"]
    query=json.loads((out/"decay-query.json").read_text())
    for method,r in query.items():
        if r["bracket"] is None:
            lines.append("| {} | 未夹住 | 未夹住 | 无 |".format(method))
        else:
            lines.append("| {} | {:.3f} | {:.2f} | {} |".format(method,r["mean_us"]/1000,r["pq_pages"],r["bracket"]))
    dest=out/"PQ-UPDATE-ROUND3-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"第三轮更新优化完成","插入复用、合并并行及布局衰减测量全部结束，报告见 "+str(dest)+"。")


if __name__=="__main__":
    if len(sys.argv)==6 and sys.argv[1]=="repack":
        image,original,target,old_map=map(Path,sys.argv[2:])
        protected_layout(image,original,target,old_map=old_map)
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("phase",choices=("smoke","formal"))
        for k in ("output","inputs","experiment","stage","lock","driver","old"):
            parser.add_argument(k,type=Path)
        args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=True)
        try:
            {"smoke":smoke,"formal":formal}[args.phase](args)
        except Exception as error:
            status(args,"STOPPED",phase=args.phase,error=str(error))
            progress(args.experiment,"第三轮停止 · "+args.phase,str(error))
            raise
