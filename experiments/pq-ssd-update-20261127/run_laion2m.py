"""Continue from sealed 2M inputs to the serial NVMe3 update and query experiments."""

import argparse
import collections
import json
import os
from pathlib import Path
import statistics
import sys

from prepare_smoke import digest
from run_followup_gates import progress
from run_smoke import execute, write


def render(out, experiment):
    updates = out / "updates"
    grouped = collections.defaultdict(list)
    for path in sorted(updates.glob("*-r*-*.jsonl")):
        tag = path.stem.split("-",4)
        if len(tag) != 5:
            continue
        operation, batch, budget, repeat, arm = tag
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        update = [r for r in rows if r["phase"] == operation]
        queries = [r for r in rows if r["phase"] == "query"]
        elapsed = sum(r["seconds"] for r in update)
        if not elapsed:
            continue
        grouped[operation,batch,budget,arm].append(dict(
            repeat=int(repeat[1:]), throughput=sum(r["points"] for r in update)/elapsed,
            elapsed=elapsed, query_checkpoint=queries,
            work={key:sum(r[key] for r in update) for key in
                  ("topology_read_pages","coordinates_read_pages","pq_read_pages","device_read_bytes",
                   "device_write_bytes","distance_pairs","backlink_prune_calls")}))
    write(out,"update-summary",{"|".join(k):v for k,v in grouped.items()})
    lines = ["# Laion 200 万外置 PQ 更新实测","",
             "入口诊断、DRAM 门槛和缓存口径修正详见 [PROGRESS.md]("+str(experiment/"PROGRESS.md")+").","",
             "| 操作 | 单批点数 | PQ 预算% | 方法 | 三轮中位点/秒 | 范围 |",
             "|---|---:|---:|---|---:|---:|"]
    for (operation,batch,budget,arm), rows in grouped.items():
        rates = [row["throughput"] for row in rows]
        if len(rates) != 3:
            raise RuntimeError("missing successful update repeats")
        lines.append("| {} | {} | {} | {} | {:.2f} | {:.2f}–{:.2f} |".format(
            operation,batch,budget,arm,statistics.median(rates),min(rates),max(rates)))
    lines.extend(["","[逐批更新、查询与设备计数](updates/)",""])
    lines.extend(["## 末批查询，单批 1%，零全局 PQ 缓存","",
                  "| 操作 | 方法 | α | 召回中位数 | 延迟中位数 ms | 读页／查询 |",
                  "|---|---|---:|---:|---:|---:|"])
    for (op,batch,budget,arm), rows in grouped.items():
        if batch != "20000" or budget != "0":
            continue
        for alpha in (.1,.3,.5,.7,.9):
            sample = [query for row in rows for query in row["query_checkpoint"]
                      if query["batch"]==10 and query["alpha"]==alpha]
            if not sample:
                continue
            page_count = statistics.median(sum(r[f+"_read_pages"] for f in ("topology","coordinates","pq"))
                                           / r["queries"] for r in sample)
            lines.append("| {} | {} | {:.1f} | {:.2%} | {:.3f} | {:.2f} |".format(
                op,arm,alpha,statistics.median(r["recall"] for r in sample),
                statistics.median(r["mean_us"] for r in sample)/1000,page_count))
    lines.extend(["","## 静态布局按召回对齐",""])
    for static in sorted(out.glob("static-*")):
        if (static/"results.json").exists():
            lines.append("["+static.name+" 的 90%/95% 匹配召回数据]("+str(static/"results.json")+")  ")
    (out/"TOTAL-REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(args):
    out, source = args.output,args.inputs
    prerequisite = json.loads((source/"status.json").read_text())
    if prerequisite["state"] != "LAION2M_INPUTS_READY":
        write(out,"status",dict(state="WAITING_FOR_2M_INPUTS",previous=prerequisite))
        return
    tools = Path(__file__).resolve().parent
    env = dict(os.environ,LC_ALL="C",TZ="America/Los_Angeles",OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    write(out,"run-identity",dict(update_driver_sha256=digest(args.update_driver),
                                  static_driver_sha256=digest(args.static_driver)))
    args.stage.mkdir(exist_ok=True)
    updates = out/"updates"
    updates.mkdir()
    write(out,"status",dict(state="RUNNING_2M_UPDATE_MATRIX"))
    execute(out/"updates.log",[sys.executable,tools/"run_laion2m_updates.py",updates,source,source/"shared",
            args.update_driver,args.stage,args.lock,args.experiment],env)
    for op in ("insert","delete"):
        for name, step in (("initial","000000"),("updated","200000")):
            tag = f"static-{op}-{name}"
            write(out,"status",dict(state="RUNNING_2M_STATIC_MATRIX",arm=tag))
            folder = out/tag
            folder.mkdir()
            snapshot = updates/(("tune-" if name=="initial" else "")+op+("-updated" if name=="updated" else ""))
            execute(out/(tag+".log"),[sys.executable,tools/"run_laion2m_static.py",folder,snapshot,
                    source/"tune-truth"/(op+"-"+step),source/"ground-truth"/(op+"-"+step),args.stage,args.lock,
                    updates/("rank-"+op+".u32"),args.packer,args.static_driver,args.experiment,args.monitor,
                    args.numa_guard],env)
    render(out,args.experiment)
    write(out,"status",dict(state="LAION2M_NVME3_COMPLETE"))
    progress(args.experiment,"Laion 200 万 NVMe3 完成","总报告位于 "+str(out/"TOTAL-REPORT.md")+"。")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for name in ("output","inputs","experiment","stage","lock","update_driver","static_driver","packer",
                 "monitor","numa_guard"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.output,"status",dict(state="STOPPED_2M_RUN",reason=str(error)))
        progress(args.experiment,"Laion 200 万运行停止",str(error)+"。详细日志位于 "+str(args.output)+"。")
        raise
