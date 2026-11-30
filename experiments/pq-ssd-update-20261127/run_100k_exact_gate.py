"""Evaluate the frozen 90K+10K graph with the protocol's exact-navigation reference."""
import argparse
import json
import os
from pathlib import Path

from prepare_smoke import ALPHAS, digest
from run_followup_gates import LARGE_DEPTHS, progress
from run_matched_gate import exact_layout, matched, read_port_layout
from run_smoke import execute, write


def run(args):
    source, out = args.followup, args.output
    insertion = json.loads((source / "g2-updated.json").read_text())
    if insertion["final_allocated"] != 100000 or insertion["new_zero_indegree"]:
        raise RuntimeError("100K update did not pass structural validation")
    coord = source / "g2-updated/coordinates.pages"
    if digest(coord) != digest(source / "g2-full/coordinates.pages"):
        raise RuntimeError("100K rebuilt and updated coordinates differ")
    query = source / "g2-report"
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice","-n",10,"numactl","--physcpubind=60-63","--membind=2"]
    metrics = {}
    for graph in ("full","updated"):
        write(out,"status",dict(state="EVALUATING_100K_EXACT", graph=graph))
        entries, rows = read_port_layout(source / ("g2-" + graph))
        manifest = exact_layout(out / graph, coord, entries, rows)
        metrics[graph] = {}
        for a in ALPHAS:
            for grid in (LARGE_DEPTHS[:13], LARGE_DEPTHS):
                jobs = out / f"{graph}-{a}-jobs.txt"
                jobs.write_text("".join(f"L{depth} DEG_on {depth} 10 0 {a}\n" for depth in grid))
                raw = out / f"{graph}-{a}.json"
                execute(out / f"{graph}-{a}.log", [*bind,args.exact,manifest,query/"x.bin",query/"y.bin",
                        query/f"alpha-{a}.bin",query/f"gt-{a}.bin","-",raw,"dram",4,0,"exact",jobs,"-",1],env)
                points = json.loads(raw.read_text())
                metric = matched([dict(p,expanded=p["graphs"][0]["expanded"]) for p in points])
                if metric["expanded"] is not None:
                    break
            metrics[graph][str(a)] = metric
    values = {a:metrics["updated"][a]["expanded"]/m["expanded"]-1
             if m["expanded"] is not None and metrics["updated"][a]["expanded"] is not None else None
             for a,m in metrics["full"].items()}
    gate = .15  # README section 2: 100K vs full rebuild. The 10K method-parity gate uses .10.
    passed = all(v is not None and v<=gate for v in values.values())
    write(out,"results",dict(passed=passed, changes=values,metrics=metrics, gate=gate,
                             engine_sha256=digest(args.exact)))
    write(out,"status",dict(state="ALL_DRAM_GATES_COMPLETE" if passed else "STOPPED_100K_QUALITY"))
    progress(source.parent,"10 万点精确导航门槛",
             "9 万插入 1 万后新增零入度为 0。五档展开增幅 {}，门槛{}。".format(
                 " / ".join("{:+.2%}".format(v) if v is not None else "未夹住" for v in values.values()),
                 "通过" if passed else "未通过"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("output","followup","exact"):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output,"status",dict(state="STOPPED_100K_EXACT_ERROR", reason=str(error)))
        raise
