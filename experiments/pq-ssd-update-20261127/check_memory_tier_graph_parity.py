"""Compare the archived SSD graph with a DRAM replay using its exact driver and inputs."""

import argparse
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from prepare_smoke import digest
from run_laion2m_paper import checkpoints, output_options, policy, publish_snapshot
from run_laion2m_pq_round2 import command, PMEM
from run_laion2m_pq_round5 import sample, staged_input
from run_smoke import execute, write


def readers(graph, n):
    data = np.memmap(graph, mode="r", dtype="u1")
    if data.nbytes != (n + 24) // 25 * 8192:
        raise RuntimeError("graph length differs from Merge-2 format")
    return np.ndarray(((n+24)//25, 25, 81), dtype="<u4", buffer=data,
                      strides=(8192, 324, 4)).reshape(-1,81)[:n]


def tag_aligned_difference(a, b, tags_a, tags_b):
    keys_a, keys_b = np.argsort(tags_a), np.argsort(tags_b)
    if not np.array_equal(tags_a[keys_a], tags_b[keys_b]):
        raise RuntimeError("the paired graphs do not contain the same live tags")
    changed = 0
    degrees = 0
    for lo in range(0, len(keys_a), 16384):
        rows_a = a[keys_a[lo:lo+16384]]
        rows_b = b[keys_b[lo:lo+16384]]
        degrees += np.count_nonzero(rows_a[:,0] != rows_b[:,0])
        for rows,tags in ((rows_a,tags_a),(rows_b,tags_b)):
            edges = rows[:,1::2]
            valid = np.arange(40) < rows[:,0,None]
            edges[valid] = tags[edges[valid]]
        changed += np.count_nonzero(np.any(rows_a != rows_b, axis=1))
    return int(changed), int(degrees)


def run(args):
    args.frozen = args.inputs / "measurements/pq-update-round5-20261129"
    r2 = args.inputs / "measurements/laion2m-paper-20261130-r2"
    identity = json.loads((r2 / "manifest.json").read_text())
    expected_driver = (r2 / "revised-driver.sha256").read_text().split()[0]
    if digest(args.driver) != expected_driver:
        raise RuntimeError("archived driver digest mismatch")
    ref_path = r2 / "G1-insert-results.json"
    ref = json.loads(ref_path.read_text())["archive"]
    archived = r2 / "final-G1-insert"
    for name in ("graph.pages","tags.u64"):
        if digest(archived / name) != ref[name]["sha256"]:
            raise RuntimeError("archived file digest mismatch: "+name)
    args.ram.mkdir()
    flags = policy("insert","G1","") + ["--max-points", 1_200_000]
    write(args.output,"status",dict(state="G1_INSERT_A_VS_C_GATE"))
    first_tags = None
    for label, rounds in (("a1",10),("a2",1)):
        base = args.ram / (label+"-0")
        staged_input(args, base, "insert", args.frozen/"insert-dense", args.frozen)
        for i in range(1, rounds+1):
            stem = "{}-{:02d}".format(label,i)
            x,y=(sample(args.frozen,"insert",i,k) for k in (0,1))
            if any(digest(v) != identity["samples"][v.name] for v in (x,y)):
                raise RuntimeError("a frozen insertion sample changed")
            plan = args.output / (stem+".plan")
            plan.write_text("{} insert {} {}\n".format(i,x,y),encoding="ascii")
            sides = args.ram / (stem+"-sides")
            sides.mkdir()
            new = args.ram / (stem+"-index")
            raw=args.output / (stem+".jsonl")
            execute(args.output/(stem+".log"), command(args,base,plan,raw,
                flags+output_options(base,sides,False)+["--dram-export",new],0,device=PMEM),os.environ)
            operations = [json.loads(line) for line in raw.read_text().splitlines()]
            update,audit=operations
            if (update["insert_threads"] != 8 or not update["uniform_update_simd"] or update["points"] != 20000
                    or audit["new_zero_indegree"]):
                raise RuntimeError("G1 graph parity pre-check failed its structure/geometry gate")
            for name in ("centers.bin","emb_pq_pivots.bin","loc_pq_pivots.bin"):
                shutil.copyfile(base/name, new/name)
            publish_snapshot(raw,new,sides)
            if not checkpoints(args,new,"insert",i*20000):
                raise RuntimeError("DRAM replay tags do not match the frozen workload")
            tags = np.fromfile(new/"tags.u64", dtype="<u8")
            if i==1 and label=="a1":
                first_tags=tags
                shutil.copyfile(new/"graph.pages", args.ram/"a1-first-graph.pages")
            if label=="a2":
                nonrepeat = tag_aligned_difference(
                    readers(args.ram/"a1-first-graph.pages", len(tags)), readers(new/"graph.pages", len(tags)),
                    first_tags,tags)
                write(args.output,"same_mode_repeat",dict(graph_a1=digest(args.ram/"a1-first-graph.pages"),
                    graph_a2=digest(new/"graph.pages"),physical_tag_differences=int(np.count_nonzero(first_tags!=tags)),
                    tag_aligned_changed_rows=nonrepeat[0],tag_aligned_changed_degrees=nonrepeat[1]))
            shutil.rmtree(base)
            sides.rmdir()
            base=new
            write(args.output,"status",dict(state="G1_INSERT_A_VS_C_GATE",replay=label,batch=i))
        if label=="a1":
            tags_ref = np.fromfile(archived/"tags.u64",dtype="<u8")
            rows_changed,degree_changed=tag_aligned_difference(readers(base/"graph.pages",len(tags)),
                readers(archived/"graph.pages",len(tags_ref)),tags,tags_ref)
            a,c=digest(base/"graph.pages"),ref["graph.pages"]["sha256"]
            write(args.output,"A_vs_C",dict(case="G1-insert",dram_sha256=a,archived_ssd_sha256=c,identical=a==c,
                physical_tag_differences=int(np.count_nonzero(tags!=tags_ref)), tag_aligned_changed_rows=rows_changed,
                tag_aligned_changed_degrees=degree_changed,points=len(tags),driver=expected_driver))
    result=json.loads((args.output/"A_vs_C.json").read_text())
    write(args.output,"status",dict(state="GATE_PASSED_G1_INSERT" if result["identical"] else "BYTE_PARITY_BLOCKED"))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for n in ("output","ram","driver","inputs"):
        p.add_argument(n,type=Path)
    args=p.parse_args()
    try:
        run(args)
    except Exception as e:
        write(args.output,"status",dict(state="STOPPED",reason=str(e)))
        raise
