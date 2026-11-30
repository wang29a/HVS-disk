"""Replay the frozen full-scale update matrix on NVMe3 with a single active index."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from prepare_laion2m import N, GIB
from prepare_smoke import ALPHAS, digest, matrix, write_matrix, write_pages
from run_followup_gates import progress
from run_smoke import execute, write


ARMS = (("deg",0,0,"off"),("active",10,0,"off"),("active-with-distances",10,1,"on"))
DEVICE = Path("/sys/block/nvme3n1/stat")
TUNE_DEPTHS = (48,64,100,128,192,256,384,512,768)


def copy_prefix(source, dest, bytes_n):
    with source.open("rb") as src, dest.open("wb") as dst:
        while bytes_n:
            block = src.read(min(bytes_n, 8 << 20))
            if not block:
                raise RuntimeError("short input prefix")
            dst.write(block)
            bytes_n -= len(block)


def stage(folder, packed, shared, n, center, live=None):
    folder.mkdir()
    for name in ("index.meta","graph.pages"):
        shutil.copyfile(packed / name, folder / name)
        if digest(folder / name) != digest(packed / name):
            raise RuntimeError("staged topology hash mismatch")
    if live is None:
        copy_prefix(shared / "xy.pages", folder / "coordinates.pages", math.ceil(n / 2) * 8192)
    else:
        coords = np.memmap(shared / "xy.pages",mode="r",dtype="<f4",shape=(N,1024))
        try:
            with (folder/"coordinates.pages").open("wb") as dst:
                for first in range(0,len(live),4096):
                    chunk = np.ascontiguousarray(coords[live[first:first+4096]])
                    if len(chunk) % 2:
                        chunk = np.concatenate((chunk,np.zeros((1,1024),dtype="<f4")))
                    chunk.tofile(dst)
        finally:
            del coords
    part = slice(0,n) if live is None else live
    codes = [matrix(shared / f"{space}_pq_compressed.bin","u1")[part] for space in ("emb","loc")]
    write_pages(folder/"pq.pages",np.concatenate(codes,axis=1))
    for file in ("emb_pq_pivots.bin","loc_pq_pivots.bin"):
        shutil.copyfile(shared/file,folder/file)
    shutil.copyfile(center,folder/"centers.bin")


def admin_check(root, projection):
    device = subprocess.check_output(["findmnt","-n","-o","SOURCE","--target",str(root)],encoding="ascii").strip()
    if device != "/dev/nvme3n1":
        raise RuntimeError("formal staging is not on NVMe3: " + device)
    available = shutil.disk_usage(root).free
    if available < projection + 5*GIB:
        raise RuntimeError("NVMe3 staging needs {} bytes plus 5 GiB free; only {} bytes available".format(
            projection,available))


def make_inputs(source, out, batch_size, operation, depth):
    x = matrix(source/"insert-x.bin","<f4")
    y = matrix(source/"insert-y.bin","<f4")
    deletes = matrix(source/"delete-order.bin","<u4")
    plan = out/"plan.txt"
    with plan.open("w") as stream:
        for i, start in enumerate(range(0,N//10,batch_size),1):
            end = start + batch_size
            a = out/f"{operation}-{i:03d}-x.bin"
            b = out/f"{operation}-{i:03d}-y.bin"
            if operation == "insert":
                write_matrix(a,x[start:end])
                write_matrix(b,y[start:end])
            else:
                write_matrix(a,deletes[start:end])
                b = "-"
            stream.write(f"{i} {operation} {a} {b}\n")
            if batch_size != 2000 or i in (10,50,100):
                q = source/"ground-truth"/f"{operation}-{end:06d}"
                for alpha in (ALPHAS[::-1] if end == N//10 else (.5,)):
                    stream.write(f"{i} query {q} {depth[str(alpha)]} {alpha}\n")
    return plan


def calibrate(args, env):
    work, source = args.output,args.inputs
    results = {}
    for operation,n in (("insert",N//2),("delete",N)):
        report = work / ("tune-" + operation + ".json")
        rank = work / ("rank-" + operation + ".u32")
        if not report.exists():
            folder = work / ("tune-" + operation)
            stage(folder,source/(operation+"-initial")/"off",args.shared,n,
                  source/(operation+"-centers.bin"))
            query = source/"tune-truth"/(operation+"-000000")
            bind = ["nice","-n",10,"numactl","--physcpubind=56-59","--membind=2"]
            execute(work/(operation+"-tune.log"),[*bind,args.driver,folder,0,0,0,"-","static","-","-",query,
                    ",".join(map(str,TUNE_DEPTHS)),report,rank,1,0],env)
            # Retain the two sealed initial snapshots on PMEM for the static
            # paired query benchmark after the update matrix.
        raw = json.loads(report.read_text())["query"]
        results[operation] = {}
        for alpha in ALPHAS:
            eligible = [row["L"] for row in raw if row["alpha"] == alpha and row["recall"] >= .95]
            results[operation][str(alpha)] = min(eligible) if eligible else TUNE_DEPTHS[-1]
        if rank.stat().st_size != n*4:
            raise RuntimeError("invalid frozen tuning rank size")
    write(work,"fixed-query-L",results)
    return results


def rebuild_reference(args, operation, depth, env, command):
    source, work = args.inputs, args.output
    q = source/"ground-truth"/(operation+"-200000")
    live = None
    n = N//2 + N//10
    if operation == "delete":
        live = matrix(source/"delete-final-live.bin","<u4").ravel()
        n = len(live)
        query = work/"delete-rebuild-gt"
        query.mkdir()
        for axis in ("x","y"):
            os.link(q/(axis+".bin"),query/(axis+".bin"))
        for a in ALPHAS:
            truth = matrix(q/f"gt-{a}.bin","<u4")
            tokens = np.searchsorted(live,truth)
            if not np.array_equal(live[tokens],truth):
                raise RuntimeError("deletion rebuild ground-truth mapping differs")
            write_matrix(query/f"gt-{a}.bin",tokens.astype("<u4"))
        q = query
    image = args.stage/(operation+"-rebuilt")
    packed = source/(operation+"-full")/"off"
    admin_check(args.stage,int(n*4900))
    stage(image,packed,args.shared,n,source/(operation+"-centers.bin"),live)
    plan = work / (operation+"-rebuilt-plan.txt")
    plan.write_text("".join(f"0 query {q} {depth[str(a)]} {a}\n" for a in ALPHAS[::-1]),encoding="ascii")
    time.sleep(600)
    for rep in range(1,4):
        saved = work/(operation+f"-rebuilt-r{rep}.jsonl")
        execute(work/(operation+f"-rebuilt-r{rep}.log"),
                [*command,"--ssd-replay",image,0,0,0,"-",plan,DEVICE,saved,10],env)
    shutil.rmtree(image)
    progress(args.experiment,"200 万全量重建查询 · " + operation,"同最终点集的 B 图五档查询三轮均完成。")


def run(args):
    work = args.output
    source = args.inputs
    if json.loads((source/"status.json").read_text())["state"] != "LAION2M_INPUTS_READY":
        raise RuntimeError("Laion2M sources have not finished")
    assert DEVICE.is_file()
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    write(work,"status",dict(state="CALIBRATING_FIXED_QUERY_L"))
    depth = calibrate(args,env)
    progress(args.experiment,"200 万调参与缓存排名","从冻结调参集获得插入和删除的固定查询 L 与热点码排名。")
    command = ["numactl","--physcpubind=72-75","--membind=3",args.driver]
    lock = args.lock.open("a")
    try:
        for size in (20_000, 2_000, 200_000):
            for operation in ("insert","delete"):
                n = N//2 if operation == "insert" else N
                plan_dir = work/f"{operation}-{size}-plan"
                plan_dir.mkdir()
                plan = make_inputs(source,plan_dir,size,operation,depth[operation])
                for budget in (0,5,20):
                    for rep, order in enumerate((ARMS,ARMS[::-1],(ARMS[1],ARMS[0],ARMS[2])),1):
                        for name, angle, stored, variant in order:
                            trial = "{}-{}-{}-r{}-{}".format(operation,size,budget,rep,name)
                            saved = work/(trial+".jsonl")
                            write(work,"status",dict(state="MEASURING_LAION2M_UPDATES",trial=trial))
                            fcntl.flock(lock,fcntl.LOCK_EX)
                            admin_check(args.stage, int((n+(N//10 if operation=="insert" else 0))*4900))
                            image = args.stage/trial
                            layout = source/(operation+"-initial")/variant
                            frozen = json.loads((layout.parent/"identity.json").read_text())["packed"]
                            for file in layout.iterdir():
                                if digest(file) != frozen[str(file.relative_to(layout.parent))]:
                                    raise RuntimeError("frozen 2M index hash mismatch")
                            stage(image,layout,args.shared,n,source/(operation+"-centers.bin"))
                            time.sleep(600)
                            execute(work/(trial+".log"), [*command,"--ssd-replay",image,angle,stored,budget,
                                     work/("rank-" + operation + ".u32") if budget else "-", plan, DEVICE,saved,10],env)
                            rows = [json.loads(row) for row in saved.read_text().splitlines()]
                            updates = [row for row in rows if row["phase"] == operation]
                            assert len(updates) == N//10//size and sum(row["points"] for row in updates) == N//10
                            assert all(row["new_zero_indegree"] == 0 for row in rows if row["phase"] == "audit")
                            progress(args.experiment,"Laion 200 万 · " + trial,"更新 {} 点，批吞吐中位数 {:.2f} 点/秒。".format(
                                    N//10,statistics.median(row["points_per_s"] for row in updates)))
                            if size == 20000 and budget == 0 and rep == 1 and name == "active":
                                snapshot = work/(operation+"-updated")
                                shutil.copytree(image,snapshot)
                                shutil.copyfile(str(saved)+".meta",snapshot/"index.meta")
                            shutil.rmtree(image)
                            fcntl.flock(lock,fcntl.LOCK_UN)
                shutil.rmtree(plan_dir)
                if size == 20_000:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    rebuild_reference(args,operation,depth[operation],env,command)
                    fcntl.flock(lock,fcntl.LOCK_UN)
        write(work,"status",dict(state="LAION2M_UPDATES_COMPLETE"))
    finally:
        lock.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for key in ("output","inputs","shared","driver","stage","lock","experiment"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output,"status",dict(state="STOPPED_LAION2M_UPDATES", reason=str(error)))
        raise
