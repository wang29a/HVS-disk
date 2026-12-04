"""Build and run the DataComp B-index pilot and large-data preparation on node2."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import time
from types import SimpleNamespace

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_smoke import execute, write
from run_steady_quality import state
from run_laion2m_paper import direct_copy, output_options, policy, publish_snapshot
from run_laion2m_pq_round3 import protected_layout
from steady_pq_supplement import at_target, sweep_rows
from truth import truth, trajectories

PILOT = 100_000
SEED = 20261203
RESERVE_GIB = 30
GIB = 1 << 30
LN_NODE2_BASE = 10_142_155
LN_RSS_BYTES = 61_816_512 * 1024


def load(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def archived_tools(results):
    manifest=load(results/"manifest.json")
    paths=[]
    for key,step,filename in (("builder","construct","build-B"),
                              ("packer","pack","pack-full-merge2")):
        with (results/f"rebuild-{step}.log").open() as stream:
            command=json.loads(stream.readline())
        matches=[Path(arg) for arg in command if Path(str(arg)).name==filename]
        if len(matches)!=1 or digest(matches[0])!=manifest[key]:
            raise RuntimeError(f"LN archived {key} identity could not be verified")
        paths.append(matches[0])
    return paths


def preflight(root,campaign,driver):
    out=root/"coordinate-gate"
    out.mkdir()
    origin=campaign/"gate/one-thread/G3-final/final-with-queries/node2-native"
    actual=json.loads((origin/"replay.log").read_text().splitlines()[0])
    actual=actual[3:]  # Keep the exclusive NUMA0 binding imposed by the queue.
    actual[0]=driver
    actual[9]=out/"results.jsonl"
    actual[actual.index("--dram-export")+1]=out/"image"
    actual.extend(["--coord-page-kib",4])
    execute(out/"replay.log",actual,os.environ)
    signature=lambda path:[(r["batch"],r["alpha"],r["L"],r["result_hash"],r["recall"])
                            for r in rows(path) if r["phase"]=="query"]
    if signature(origin/"results.jsonl")!=signature(out/"results.jsonl"):
        raise RuntimeError("4 KiB coordinate path changed small-fixture query results")
    old={p.name:digest(p) for p in (origin/"image").iterdir()}
    new={p.name:digest(p) for p in (out/"image").iterdir()}
    if old!=new:
        raise RuntimeError("4 KiB coordinate path changed small-fixture final bytes")
    write(out,"parity",dict(graph_bytes_equal=True,query_fingerprints_equal=True,
                            tests=len(signature(out/"results.jsonl")),coord_page_bytes=4096))


def describe_data(root):
    data=load(root/"data-audit.json")
    split=load(root/"split-identity.json")
    d=data["duplicates"]
    return [
        "DataComp small 使用固定 revision " + data["source_revision"] + " 的官方 ViT-B/32 图文特征。"
        "源数据各 512 维 float16，无损转换为 float32。不下载图像，不重新编码。",
        "",
        f"共 {data['total_rows']:,} 条，缺失 {data['missing_rows']:,} 条，非有限 {data['nonfinite_rows']:,} 条，"
        f"零向量 {data['zero_vector_rows']:,} 条。双空间都相同的组有 {d['groups']:,} 组，涉及 {d['rows']:,} 行，"
        f"最大组 {d['largest']:,} 行。保留各组的最早源行，共移除 {d['removed']:,} 行，剩 {data['unique_pairs']:,} 对。",
        "",
        f"随机种子 {split['seed']}。初始图 9,500,000、插入流 500,000、调参和报告各 1,000，"
        f"剩余 {split['unused']:,} 对。重复成员映射与划分文件均保存 SHA-256。",
        "",
        "DataComp 在 CommonPool 构造时对图像与文本做 NSFW 过滤，发布时移除逐样本 NSFW 分数。"
        "本地全部 Parquet schema 均已检查，NSFW 字段为 " + str(data["nsfw_fields"]) + "。"
        "[官方补充材料 Appendix H / Table 8]"
        "(https://papers.neurips.cc/paper_files/paper/2023/file/56332d41d55ad7ad8024aac625881be7-Supplemental-Datasets_and_Benchmarks.pdf#page=10)",
    ]


def prepare_tracks(root):
    frozen=root/"frozen"
    pilot=root/"pilot"
    pilot.mkdir(exist_ok=True)
    for typ,count in (("initial",PILOT),("insert",PILOT//50)):
        out=pilot/typ
        out.mkdir(exist_ok=True)
        for axis in ("x","y"):
            write_matrix(out/f"{axis}.bin",matrix(frozen/typ/f"{axis}.bin","<f4")[:count])
    for batch in (1,2):
        for axis in ("x","y"):
            size=PILOT//100
            data=matrix(pilot/"insert"/f"{axis}.bin","<f4")
            write_matrix(pilot/f"insert-{batch:02d}-{axis}.bin",data[(batch-1)*size:batch*size])
    full=root/"full"
    full.mkdir(exist_ok=True)
    return pilot,full


def train(root,trainer):
    out=root/"pq-train"
    out.mkdir()
    for axis, name in (("x","emb"),("y","loc")):
        points=root/"frozen/initial"/f"{axis}.bin"
        sample=out/f"{axis}-sample.bin"
        pivots=out/f"{name}_pq_pivots.bin"
        codes=out/f"{axis}-codes.bin"
        execute(out/f"{axis}-sample.log",[trainer,"sample",points,sample],os.environ)
        execute(out/f"{axis}-train.log",[trainer,"train",sample,points,64,pivots,codes],os.environ)
        if matrix(codes,"u1").shape!=(9_500_000,64):
            raise RuntimeError("PQ codes have unexpected dimensions")
    write(out,"identity",dict(centroids=256,bytes_per_space=64,iterations=15,
                             sha256={p.name:digest(p) for p in out.glob("*.bin")}))
    return out


def image(index_root,input_dir,pq,builder,packer,threads=8):
    coords=[matrix(input_dir/f"{axis}.bin","<f4") for axis in ("x","y")]
    n=len(coords[0])
    raw=index_root/"float"
    raw.mkdir()
    env=dict(os.environ,HVS_SOURCE_ONLY="1",HVS_FULL_ONLY="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    start=time.monotonic()
    execute(index_root/"construct.log",["/usr/bin/time","-v","-o",index_root/"construct.time",builder,"dual",
                                       input_dir/"x.bin",input_dir/"y.bin",n,512,512,threads,raw],env)
    elapsed=time.monotonic()-start
    reverse=load(raw/"reverse-insert-stats.json")
    if reverse["reverse_always_prune"]!=1 or not reverse["B_reprunes"]==reverse["reverse_targets"]>0:
        raise RuntimeError("B constructor policy mismatch")
    out=index_root/"image"
    out.mkdir()
    execute(index_root/"pack.log",[packer,raw/"float-graph.bin",raw/"full.meta",out/"graph.pages",out/"index.meta"],env)
    if struct.unpack_from("<5I",(out/"index.meta").read_bytes())!=(n,512,512,40,2):
        raise RuntimeError("unexpected Merge-2 geometry")
    codes=[matrix(pq/f"{a}-codes.bin","u1") for a in ("x","y")]
    joint=index_root/"joint-id-order.pages"
    sums=np.zeros(1024,dtype="<f8")
    with (out/"coordinates.pages").open("wb") as stream,joint.open("wb") as compressed:
        for lo in range(0,n,16384):
            hi=min(lo+16384,n)
            batch=np.concatenate([axis[lo:hi] for axis in coords],axis=1)
            sums+=batch.sum(axis=0,dtype="f8")
            batch.tofile(stream)
            np.concatenate([axis[lo:hi] for axis in codes],axis=1).tofile(compressed)
        compressed.write(bytes((-n)%32*128))
    if (out/"coordinates.pages").stat().st_size!=n*4096:
        raise RuntimeError("coordinate image is not one 4 KiB page per point")
    write_matrix(out/"centers.bin",(sums/n).astype("<f4").reshape(1,-1))
    with (out/"center.sum").open("wb") as f:
        f.write(struct.pack("<3I",1024,n,0))
        sums.tofile(f)
    for key in ("emb_pq_pivots.bin","loc_pq_pivots.bin"):
        (out/key).symlink_to((pq/key).resolve())
    bfs=index_root/"bfs"
    protected_layout(out,joint,bfs,page_slots=32)
    for key in ("pq.pages","positions.u32"):
        os.replace(bfs/key,out/key)
    rss=next(int(l.split(":")[-1]) for l in (index_root/"construct.time").read_text().splitlines() if "Maximum resident set size" in l)
    write(index_root,"build-identity",dict(points=n,seconds=elapsed,peak_rss_kib=rss,
                                          R=40,L=200,threads=threads,builder_sha256=digest(builder),
                                          packer_sha256=digest(packer),coord_page_bytes=4096,pq_page_bytes=4096,
                                          reverse_policy=reverse,files={p.name:digest(p) for p in out.iterdir()}))
    return out


def command(log,driver,image,plan,raw,flags,angle):
    execute(log,[driver,"--ssd-replay",image,angle,0,0,"-",plan,"-",raw,0,*flags],os.environ)
    return rows(raw)


def evaluate(case,img,batch,n,checkpoint,driver,flags,angle):
    raw=case/f"quality-{batch:02d}.jsonl"
    plan=case/f"quality-{batch:02d}.plan"
    plan.write_text(f"{batch} audit {n} -\n"+"".join(f"{batch} query95 {checkpoint} {a}\n" for a in ALPHAS))
    args=list(flags)+["--dram","--steady-quality","--pq-order",img/"positions.u32",
                     "--center-state",img/"center.sum"]
    for opt,name in (("--tags-in","tags.u64"),("--deleted-in","deleted.u32"),("--stale-in","stale.u64")):
        if (img/name).is_file():
            args.extend([opt,img/name])
    e=command(case/f"quality-{batch:02d}.log",driver,img,plan,raw,args,angle)
    audit,=[r for r in e if r["phase"]=="quality_audit"]
    if audit["live"]!=n or not audit["edges"] or (angle and not audit["incoming_checked"]):
        raise RuntimeError("checkpoint audit disagrees with the expected graph or live set")
    m={str(a):at_target(sweep_rows(e)[batch,a]) for a in ALPHAS}
    return dict(width=audit["interval_width_sum"]/(100*audit["edges"]),unreachable=audit["unreachable_live"],
                zero_indegree=audit["zero_indegree_live"],metrics=m,edges=audit["edges"],stale_edges=audit["stale_edges"])


def trial(pilot,source,driver,method,op,batches=2,deg_intervals=False):
    name=f"{method}-{op}"+("-DEG-intervals" if deg_intervals else "")
    out=pilot/"runs"/name
    out.mkdir(parents=True)
    img=out/"image"
    img.mkdir()
    for p in source.iterdir():
        if p.name in ("graph.pages","pq.pages","coordinates.pages"):
            if p.name=="coordinates.pages" and op=="delete":
                (img/p.name).symlink_to(p.resolve())
            else:
                direct_copy(p,img/p.name,direct_dst=True)
        else:
            shutil.copyfile(p,img/p.name)
    group="G1" if method=="G1" else "G3"
    angle=0 if method=="G1" else 10
    opts=policy(op,group,"no-shortlist" if group=="G3" and op=="delete" else "")
    if group=="G3" and op=="delete":
        opts.append("--repair-expand-deleted-only")
        if deg_intervals:
            opts += ["--delete-interval","deg"]
    opts += ["--coord-page-kib",4,"--pq-page-kib",4,"--max-points",PILOT+PILOT//50]
    if op=="delete":
        opts += ["--read-only-coordinates"]
    result=[]
    if not (pilot/"initial-quality.json").is_file():
        view=evaluate(out,img,0,PILOT,pilot/"truth/report-initial-00",driver,opts,angle)
        write(pilot,"initial-quality",view)
    remaining=PILOT
    deleted=[]
    for batch in range(1,batches+1):
        raw=out/f"update-{batch:02d}.jsonl"
        plan=out/f"update-{batch:02d}.plan"
        side=out/"next-state"
        side.mkdir()
        if op=="insert":
            x,y=[pilot/f"insert-{batch:02d}-{a}.bin" for a in ("x","y")]
            plan.write_text(f"{batch} insert {x} {y}\n")
            count=PILOT//100
            remaining+=count
        else:
            victims=pilot/f"delete-{batch:02d}.bin"
            plan.write_text(f"{batch} delete {victims} -\n")
            count=len(matrix(victims,"<u4"))
            deleted.extend(matrix(victims,"<u4")[:,0])
            remaining-=count
        update,audit=command(out/f"update-{batch:02d}.log",driver,img,plan,raw,
                             opts+output_options(img,side,group=="G3" and op=="insert"),angle)
        if audit["phase"]!="audit" or update["phase"]!=op or update["points"]!=count:
            raise RuntimeError("pilot update structure or count differs")
        if op=="insert" and (audit["new_zero_indegree"] or update["coordinates_write_bytes"]!=4096*count):
            raise RuntimeError("new zero in-degree or coordinate page write differs from 4 KiB")
        publish_snapshot(raw,img,side)
        side.rmdir()
        tags=np.fromfile(img/"tags.u64",dtype="<u8")
        tombstones=np.fromfile(img/"deleted.u32",dtype="<u4")
        allocated=remaining+len(deleted)
        if not np.array_equal(np.sort(tags),np.arange(allocated,dtype="<u8")):
            raise RuntimeError("persisted tags do not match the frozen ID domain")
        if not np.array_equal(tombstones,np.asarray([len(deleted),*sorted(deleted)],dtype="<u4")):
            raise RuntimeError("persisted tombstones do not match the frozen deletion trajectory")
        view=evaluate(out,img,batch,remaining,pilot/f"truth/report-{op}-{batch:02d}",driver,opts,angle)
        result.append(dict(batch=batch,points=count,seconds=update["seconds"],points_per_second=update["points_per_s"],
                           new_zero_indegree=audit["new_zero_indegree"],coord_read_pages=update["coordinates_read_pages"],
                           **view))
        write(out,"results",result)
    return result


def node_available():
    value={}
    for line in Path("/sys/devices/system/node/node0/meminfo").read_text().splitlines():
        fields=line.split()
        value[fields[2].rstrip(":")]=int(fields[3])*1024
    if "FilePages" in value:
        cache=value["FilePages"]-value.get("Shmem",0)
    else:
        cache=value["Active(file)"]+value["Inactive(file)"]
    cache-=value.get("Dirty",0)+value.get("Writeback",0)
    return value["MemFree"]+max(cache,0)+value["SReclaimable"]


def budget(root):
    peak=LN_RSS_BYTES*9_500_000/LN_NODE2_BASE
    available=node_available()
    required=int((peak/GIB*1.15+RESERVE_GIB)*GIB)
    result=dict(LN_points=LN_NODE2_BASE,LN_rss_bytes=LN_RSS_BYTES,LN_wall_seconds=13888,
                expected_peak_gib=peak/GIB,expected_wall_hours=13888/3600*9_500_000/LN_NODE2_BASE,
                admission_gib=required/GIB,available_gib=available/GIB,reserved_gib=RESERVE_GIB,
                can_start=available>=required,free_disk_gib=shutil.disk_usage(root).free/GIB)
    write(root,"build-budget",result)
    return result


def make_report(root, pilot_stats, final=False):
    lines=["# DataComp small 1000 万向量准备和试跑","",*describe_data(root),""]
    if (root/"build-budget.json").is_file():
        b=load(root/"build-budget.json")
        lines += [f"9.5M 初始图按 node2 LN 10.14M 实测外推，预计峰值 {b['expected_peak_gib']:.1f} GiB、"
                  f"耗时 {b['expected_wall_hours']:.1f} 小时。开工门槛 {b['admission_gib']:.1f} GiB，"
                  f"最近检查可用 {b['available_gib']:.1f} GiB。", ""]
    for folder in ("pilot","full"):
        if (root/folder/"build-identity.json").is_file():
            p=load(root/folder/"build-identity.json")
            lines += [f"{folder} 的 {p['points']:,} 点初始 B 图建图用了 {p['seconds']:.1f} 秒，"
                      f"峰值 RSS {p['peak_rss_kib']/2**20:.2f} GiB。", ""]
    if pilot_stats:
        lines += ["## 10 万初始点试跑","",
                  "node2 NUMA0 八线程，4 KiB 坐标和 PQ，L_ins=100。插入和删除分别从同一初始图开始。"
                  "各批只计更新，查询在 DRAM 下计逻辑页。所有点使用同一初始训练的 PQ 码本。","",
                  "| 方法 | 批次 | 点数 | 插入或删除点/秒 | 区间平均覆盖 | 不可达存活点 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name,data in pilot_stats.items():
            for r in data:
                lines.append(f"| {name} | {r['batch']} | {r['points']:,} | {r['points_per_second']:.2f} | "
                             f"{r['width']:.2%} | {r['unreachable']:,} |")
        lines += ["", "每格为 95% ID Recall@10 处的 L / PQ 码数 / PQ 页。","",
                   "| 方法 | 批次 | α=0.1 | α=0.3 | α=0.5 | α=0.7 | α=0.9 |",
                   "|---|---:|---|---|---|---|---|"]
        for name,data in pilot_stats.items():
            for r in data:
                cells=[f"{v['L95']:.2f} / {v['pq_codes']:.1f} / {v['pq_pages']:.1f}"
                       if v["L95"] is not None else "未达到" for v in r["metrics"].values()]
                lines.append(f"| {name} | {r['batch']} | "+" | ".join(cells)+" |")
        lines += ["","区间按每条存活边的 Merge-2 并集宽度除以 α 全域 100 计算。"
                  "同一 ACTIVE 删除规划的 DEG 精确区间与 ACAR 10° 对照只跑首批。"
                  "LN 千万首批同口径 G1 为 48.95%，ACTIVE/ACAR 10° 为 50.59%，ACTIVE/DEG 为 49.04%。"
                  "LN 千万正式更新在另一台设备与更大规模上运行，吞吐只作背景。"]
    if final:
        lines += ["", "完整 9.5M 初始布局、500k 插入流、删除轨迹及两套查询的五权重 GT 均已完成。"]
    (root/"DATACOMP-REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(root,campaign,build):
    scope=SimpleNamespace(output=root)
    builder,packer=archived_tools(campaign/"results")
    state(scope,"TESTING_4K_COORDINATE_PATH")
    preflight(root,campaign,build/"driver")
    state(scope,"DERIVING_PILOT")
    pilot,full=prepare_tracks(root)
    frozen=root/"frozen"
    queries={key:frozen/key for key in ("tune","report")}
    pilot_death=trajectories(pilot,PILOT,2000,2,SEED+1)
    full_death=trajectories(full,9_500_000,500_000,5,SEED+1)
    budget(root)
    make_report(root,{})
    state(scope,"TRAINING_DATA_PQ")
    pq=train(root,build/"train-pq")
    state(scope,"BUILDING_PILOT")
    img=image(pilot,pilot/"initial",pq,builder,packer)
    truth(pilot,pilot/"initial",pilot/"insert",queries,pilot_death,2,scope)
    stats={}
    for method,op in (("G1","insert"),("G3-final","insert"),("G1","delete"),("G3-final","delete")):
        state(scope,"PILOT_UPDATE",method=method,operation=op)
        stats[f"{method}-{op}"]=trial(pilot,img,build/"driver",method,op)
        make_report(root,stats)
    stats["G3-final-delete-DEG-intervals"]=trial(pilot,img,build/"driver","G3-final","delete",batches=1,deg_intervals=True)
    make_report(root,stats)
    write(pilot,"all-results",stats)
    b=budget(root)
    made=False
    if b["can_start"]:
        state(scope,"BUILDING_FULL_B")
        image(full,frozen/"initial",pq,builder,packer)
        made=True
        make_report(root,stats)
    truth(full,frozen/"initial",frozen/"insert",queries,full_death,5,scope)
    if not made:
        b=budget(root)
        if not b["can_start"]:
            state(scope,"BLOCKED_FULL_BUILD_MEMORY",required_gib=b["admission_gib"],available_gib=b["available_gib"])
            make_report(root,stats)
            return
        state(scope,"BUILDING_FULL_B")
        image(full,frozen/"initial",pq,builder,packer)
    make_report(root,stats,final=True)
    state(scope,"COMPLETE",report="DATACOMP-REPORT.md")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","campaign","build"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    try:
        main(a.root,a.campaign,a.build)
    except Exception as error:
        state(SimpleNamespace(output=a.root),"STOPPED",error=str(error))
        raise
