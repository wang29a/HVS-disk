"""Paired NVMe3 comparisons of joint external PQ with split and coupled graph records."""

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

from prepare_smoke import ALPHAS, digest, write_matrix
from run_followup_gates import progress
from run_laion2m_updates import admin_check
from run_smoke import execute, write


GRID = (32,48,64,100,128,192,256,384,512,768,1024,1536)
RECALL = (.90,.95)
METRICS = ("latency_us","p99_us","qps","topology_pages","raw_vector_pages","pq_joint_pages","total_pages")


def compile_layouts(snapshot, scratch, pack, env):
    n, = struct.unpack_from("<I", (snapshot/"index.meta").read_bytes())
    source = scratch / "source"
    source.mkdir()
    for port,native in (("index.meta","_disk.index"),("graph.pages","disk_index_graph"),
                        ("coordinates.pages","disk_index_data"),("emb_pq_pivots.bin","emb_pq_pivots.bin"),
                        ("loc_pq_pivots.bin","loc_pq_pivots.bin")):
        os.link(snapshot/port,source/native)
    codes = np.memmap(snapshot/"pq.pages",dtype="u1",mode="r").reshape(-1,128)
    for name,offset in (("emb",0),("loc",64)):
        write_matrix(source/(name+"_pq_compressed.bin"),codes[:n,offset:offset+64])
    for layout in ("split","coupled"):
        execute(scratch/("pack-"+layout+".log"),[sys.executable,pack,"pack",source,scratch/layout,
                "--layout",layout,"--pq","joint","--pq-page",8192],env)
    return n


def bracket(ordered, target):
    for lo,hi in zip(ordered,ordered[1:]):
        if lo["recall"] <= target <= hi["recall"] and lo["recall"] < hi["recall"]:
            return lo,hi
    return None


@contextmanager
def conventional_capacity(root, projection):
    admin_check(root, projection)
    yield


def run(args):
    out = args.output
    sys.path.insert(0,str(args.pack.parent))
    from timing_guard import Guard, ResidualCachedPages, clean_cache

    env = dict(os.environ,LC_ALL="C",OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    n = compile_layouts(args.snapshot,out,args.pack,env)
    rank = np.fromfile(args.rank,dtype="<u4")
    hot = {}
    for budget in (5,20):
        path = out / ("hot-" + str(budget) + ".u32")
        selected = np.sort(rank[:len(rank)*128*budget//100//132])
        selected.tofile(path)
        hot[budget] = path
    write(out,"identity",dict(n=n,executor_sha256=digest(args.driver),packer_sha256=digest(args.pack),
                                snapshot_meta_sha256=digest(args.snapshot/"index.meta")))
    ids = out/"query-ids.txt"
    ids.write_text("".join(f"{i}\n" for i in range(500)),encoding="ascii")

    def command(layout,mode,cohort,alpha,depth,result,minimum,budget):
        items = [args.driver,layout,mode,cohort/"x.bin",cohort/"y.bin",ids,cohort/f"gt-{alpha}.bin",
                 alpha,depth,result,"--threads",4,"--node-cache-mib",1,"--seconds",minimum]
        return items + (["--hot-pq",hot[budget]] if budget else [])

    brackets = {}
    for alpha in ALPHAS[::-1]:
        tuning = []
        for depth in GRID:
            output = out / f"tune-{alpha}-{depth}.json"
            execute(out/f"tune-{alpha}-{depth}.log",["nice","-n",10,"numactl","--physcpubind=56-59","--membind=2",
                    *command(out/"split","dram",args.tune,alpha,depth,output,0,0)],env)
            tuning.append(json.loads(output.read_text()))
            if all(bracket(tuning,target) for target in RECALL):
                break
        needed = [bracket(tuning,target) for target in RECALL]
        if any(value is None for value in needed):
            raise RuntimeError(f"tuning cannot bracket both recall targets at alpha={alpha}")
        indices = {GRID.index(row["L"]) for pair in needed for row in pair}
        brackets[str(alpha)] = [GRID[i] for i in sorted({j for i in indices for j in (i-1,i,i+1)
                                                        if 0 <= j < len(GRID)})]
    write(out,"tuning",brackets)
    summary = {}
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        nvme = args.stage / args.snapshot.name
        # Both layouts share their identical PQ bytes on NVMe3 only.
        projection = sum(f.stat().st_size for layout in ("split","coupled") for f in (out/layout).iterdir())
        projection -= (out/"split/pq.pages").stat().st_size
        if args.tiered_capacity:
            from nvme_capacity import capacity
            lease = capacity(args.stage, projection + 32 * 2**20, out, "tier1-static-" + args.snapshot.name)
        else:
            lease = conventional_capacity(args.stage, projection)
        with lease:
            if nvme.exists():
                raise RuntimeError("comparison staging directory already exists: " + str(nvme))
            try:
                nvme.mkdir()
                shutil.copytree(out/"split",nvme/"split")
                (nvme/"coupled").mkdir()
                for file in (out/"coupled").iterdir():
                    dest = nvme/"coupled"/file.name
                    if file.name == "pq.pages":
                        if digest(file) != digest(nvme/"split"/file.name):
                            raise RuntimeError("paired PQ bytes differ")
                        os.link(nvme/"split"/file.name,dest)
                    else:
                        shutil.copyfile(file,dest)
                storage = list((nvme/"split").iterdir()) + list((nvme/"coupled").iterdir())
                time.sleep(600)
                guard = Guard(args.monitor,args.numa_guard,4)
                for budget in (0,5,20):
                    for rep, order in enumerate((("split","coupled"),("coupled","split"),("split","coupled")),1):
                        for alpha in ALPHAS[::-1]:
                            for layout in order:
                                raw = []
                                for depth in brackets[str(alpha)]:
                                    stem = f"{layout}-{budget}-r{rep}-{alpha}-{depth}"
                                    output = out/(stem+".json")
                                    accepted = False
                                    for attempt in range(3):
                                        mark = f"{stem}-try{attempt+1}"
                                        try:
                                            clean_cache(storage)
                                        except ResidualCachedPages:
                                            time.sleep(15)
                                            continue
                                        checks = guard.precheck()
                                        write(out, mark+"-precheck", checks)
                                        if not checks["accepted"]:
                                            time.sleep(15)
                                            continue
                                        samples = guard.run(command(nvme/layout,"ssd",args.report,alpha,depth,output,10,budget),
                                                            out/(mark+".log"))
                                        row = json.loads(output.read_text())
                                        measured = guard.validate(samples,dict(row,seconds=row["elapsed_s"]))
                                        write(out,mark+"-validation",measured)
                                        if measured["accepted"]:
                                            raw.append(row)
                                            accepted = True
                                            break
                                    if not accepted:
                                        raise RuntimeError("NVMe3 or the benchmark cores remained busy after three attempts")
                                for target in RECALL:
                                    bound = bracket(raw,target)
                                    if bound is None:
                                        raise RuntimeError("SSD report points failed recall bracketing at " +
                                                           f"{layout}/{budget}/{rep}/{alpha}/{target}")
                                    lo,hi = bound
                                    mix = (target-lo["recall"])/(hi["recall"]-lo["recall"])
                                    key = "{}:{}:{}:{}".format(layout,budget,alpha,target)
                                    summary.setdefault(key,[]).append({metric:lo[metric]+mix*(hi[metric]-lo[metric])
                                                                      for metric in METRICS})
                medians = {key:{m:statistics.median(row[m] for row in rows) for m in METRICS} for key,rows in summary.items()}
                write(out,"results",dict(rows=summary,medians=medians))
            finally:
                if nvme.is_dir():
                    shutil.rmtree(nvme)
    progress(args.experiment,"200 万静态布局 " + args.snapshot.name,
             "同盘重拷贝、三轮交替。已归档 90%/95% ID 召回下五个 α、三个 PQ 缓存预算的读页与延迟。")
    write(out,"status",dict(state="LAION2M_STATIC_PASSED"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output","snapshot","tune","report","stage","lock","rank","pack","driver","experiment",
                 "monitor","numa_guard"):
        p.add_argument(name,type=Path)
    p.add_argument("--tiered-capacity", action="store_true")
    args = p.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output,"status",dict(state="STOPPED_LAION2M_STATIC",reason=str(error)))
        raise
