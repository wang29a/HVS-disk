"""Run equal-configuration L_ins scans on node2 after the G1 replay."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from prepare_smoke import ALPHAS, digest
from run_smoke import execute, write
from run_steady_quality import state
from run_laion2m_paper import direct_copy, output_options, policy, publish_snapshot
from run_laion2m_pq_round3 import protected_layout, settle_update
from steady_pq_supplement import at_target, sweep_rows

METHODS = ("G1", "G3-final")
WIDTHS = (100, 50, 60, 70, 80)
DEVICE = Path("/sys/block/nvme0n1/stat")
FROZEN2 = "pmem3/wz-pq-ssd-update-20261127"
FROZEN10 = "pmem2/wz-pq-update-laion-full-20261201"


def load(path):
    return json.loads(path.read_text())


def check(path, sha):
    if digest(path) != sha:
        raise RuntimeError(f"frozen input checksum mismatch: {path}")
    return path


def query_hashes(raw):
    return [(r["batch"], r["alpha"], r["L"], r["result_hash"])
            for r in rows(raw) if r["phase"] == "query"]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def preflight(campaign, out, driver):
    small_results = {}
    for name in METHODS:
        origin = campaign / "gate/one-thread" / name / "final-with-queries/node2-native"
        original = json.loads((origin/"replay.log").read_text().splitlines()[0])
        for width in WIDTHS:
            local = out / f"small-{name}-L{width}"
            local.mkdir()
            cmd = list(original)
            cmd[1] = "--physcpubind=0"
            cmd[3] = str(driver)
            cmd[cmd.index("--l-ins")+1] = str(width)
            raw = local/"results.jsonl"
            cmd[12] = str(raw)
            cmd[cmd.index("--dram-export")+1] = str(local/"image")
            with (local/"run.log").open("w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            if any(x["new_zero_indegree"] for x in rows(raw)
                   if x["phase"]=="zero_delta" and x["op"]=="insert"):
                raise RuntimeError(f"new zero in-degree in preflight: {name}/{width}")
            if width == 100:
                old, new = origin/"image", local/"image"
                if {p.name:digest(p) for p in new.iterdir()} != {p.name:digest(p) for p in old.iterdir()} or \
                    query_hashes(raw) != query_hashes(origin/"results.jsonl"):
                    raise RuntimeError(f"L_ins=100 parity failed: {name}")
            small_results[f"{name}-{width}"] = dict(structural_gate=True, parity_checked=width==100)
            write(out,"preflight",small_results)


def small_spec(archive, out):
    small = archive / FROZEN2
    dense = small / "measurements/pq-update-round5-20261129"
    small_identity = load(dense/"inputs.json")
    seed = small_identity["seed-insert.sum"]
    layout = small_identity["insert-dense"]
    image = {name:small/"insert-initial/off"/name for name in ("graph.pages","index.meta")}
    check(image["graph.pages"],layout["topology_sha256"])
    for name,key in (("pq.pages","reordered_pq_sha256"),("positions.u32","mapping_sha256")):
        image[name] = check(dense/"insert-dense"/name,layout[key])
    image["center.sum"] = check(dense/"seed-insert.sum",seed["sha256"])
    image["centers.bin"] = small/"insert-centers.bin"
    image["coordinates.pages"] = out/"2M-initial-coordinates.pages"
    if not image["coordinates.pages"].is_file():
        with (small/"shared/xy.pages").open("rb") as src, image["coordinates.pages"].open("xb") as dest:
            for _ in range(1000000*4096 // (1024*1024)):
                dest.write(src.read(1024*1024))
            dest.write(src.read(1000000*4096 % (1024*1024)))
    check(image["coordinates.pages"],seed["coordinates_sha256"])
    for name in ("emb_pq_pivots.bin","loc_pq_pivots.bin"):
        image[name] = small/"shared"/name
    trace = [[check(dense / f"insert-{step:02d}-{axis}.bin",
                    small_identity[f"insert-{step:02d}-{axis}.bin"])
              for axis in (0,1)] for step in range(1,11)]
    truth2 = small/"ground-truth/insert-200000"
    return dict(initial=1000000, files=image, inputs=trace, truth=truth2, batch=20000)


def specs(archive, campaign, out):
    small = small_spec(archive, out)

    big = archive/FROZEN10/"inputs"
    big_id = load(big/"initial/identity.json")
    paths = {name:check(big/"initial"/name,sha) for name,sha in big_id["hashes"].items()
             if name!="pack.log"}
    xy = campaign/"inputs/initial/coordinates.pages"
    paths["coordinates.pages"] = check(xy,load(campaign/"inputs/input-identity.json")["initial_coordinates"])
    big_trace = load(big/"trajectory.json")["sha256"]
    batches = [[check(big/f"insert-{step:02d}-{axis}.bin",big_trace[f"insert-{step:02d}-{axis}.bin"])
                for axis in ("x","y")] for step in range(1,6)]
    truth10 = big/"insert-report-05"
    true_ids = load(big/"truth-identity.json")["files"]
    for name in ("x.bin","y.bin",*(f"gt-{a}.bin" for a in ALPHAS)):
        check(truth10/name,true_ids[f"insert-report-05/{name}"])
    dataset = {
      "2M": small,
      "10.64M": dict(initial=10142155, files=paths, inputs=batches, truth=truth10, batch=100000),
    }
    manifest = {}
    for scale,d in dataset.items():
        manifest[scale] = dict(initial=d["initial"], batches=len(d["inputs"]), batch_size=d["batch"],
            files={name:digest(path) for name,path in d["files"].items()},
            inserts={p.name:digest(p) for xy in d["inputs"] for p in xy},
            truth={p.name:digest(p) for p in sorted(d["truth"].glob("*.bin"))})
    write(out,"frozen-sweep-inputs",manifest)
    return dataset


def cmd(driver, image, plan, raw, opts, angle, device):
    return [driver,"--ssd-replay",image,angle,0,0,"-",plan,device,raw,0,*opts]


def repack(image):
    # Match the frozen SSD campaign's direct source read and direct write,
    # using RAM-backed scratch on node2 for the intermediate layout.
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="wz-insert-repack-", dir="/dev/shm") as tmp:
        scratch = Path(tmp)
        direct_copy(image/"graph.pages",scratch/"graph.pages",direct_src=True)
        direct_copy(image/"pq.pages",scratch/"pq.pages",direct_src=True)
        for name in ("index.meta","positions.u32"):
            shutil.copyfile(image/name,scratch/name)
        rebuilt = scratch/"layout"
        protected_layout(scratch,scratch/"pq.pages",rebuilt,old_map=scratch/"positions.u32",page_slots=32)
        direct_copy(rebuilt/"pq.pages",image/"pq.replace",direct_dst=True)
        os.replace(image/"pq.replace",image/"pq.pages")
        shutil.copyfile(rebuilt/"positions.u32",image/"positions.replace")
        os.replace(image/"positions.replace",image/"positions.u32")
        check(image/"pq.pages",load(rebuilt/"identity.json")["reordered_pq_sha256"])
    return time.monotonic()-started


def run_case(output, stage, driver, scale, spec, method, width, *, name=None):
    name = name or f"{scale}-{method}-L{width}"
    done = output/(name+".json")
    if done.is_file():
        return load(done)
    d = output/name
    d.mkdir()
    stage = stage/name
    stage.mkdir()
    needed = sum(p.stat().st_size for p in spec["files"].values()) + \
        spec["batch"]*len(spec["inputs"])*(4096+324+128)
    if shutil.disk_usage(stage).free < 2*needed:
        raise RuntimeError("insufficient space for graph and PQ repack")
    for file,src in spec["files"].items():
        if file in ("graph.pages","coordinates.pages","pq.pages"):
            direct_copy(src,stage/file,direct_dst=True)
        else:
            shutil.copyfile(src,stage/file)
    settle_update(SimpleNamespace(output=d),stage,name)
    options = policy("insert", "G3" if method=="G3-final" else "G1", "")
    options[options.index("--l-ins")+1] = width
    total_n = spec["initial"]+spec["batch"]*len(spec["inputs"])
    options += ["--max-points",total_n]
    seconds = []
    maintenance = []
    for i,(x,y) in enumerate(spec["inputs"],1):
        state(SimpleNamespace(output=output),"SSD_INSERT",case=name,batch=i)
        side = stage/"next-state"
        side.mkdir()
        plan = d/f"{i:02d}.plan"
        raw = d/f"{i:02d}.jsonl"
        plan.write_text(f"{i} insert {x} {y}\n")
        args = options+output_options(stage,side,method=="G3-final")
        execute(d/f"{i:02d}.log",cmd(driver,stage,plan,raw,args,10 if method=="G3-final" else 0,DEVICE),os.environ)
        update,audit = rows(raw)
        if (update["phase"],update["points"],update["insert_threads"],update["pq_page_bytes"]) != \
           ("insert",spec["batch"],8,4096) or audit["phase"]!="audit" or audit["new_zero_indegree"]:
            raise RuntimeError(f"insert correctness failed: {name}, batch {i}")
        publish_snapshot(raw,stage,side)
        side.rmdir()
        total = spec["initial"]+i*spec["batch"]
        n, = struct.unpack("<I",(stage/"index.meta").read_bytes()[:4])
        tags = np.fromfile(stage/"tags.u64",dtype="<u8")
        if (n!=total or len(tags)!=n or not np.array_equal(np.sort(tags),np.arange(n,dtype="<u8")) or
                np.fromfile(stage/"deleted.u32",dtype="<u4").tolist()!=[0]):
            raise RuntimeError(f"persisted IDs or tombstones changed: {name}, batch {i}")
        m = repack(stage) if method=="G3-final" and i%5==0 else 0
        seconds.append(update["seconds"]+m)
        maintenance.append(m)
        write(d,"timings",dict(seconds=seconds,repack_seconds=maintenance))
    query_raw = d/"quality.jsonl"
    plan = d/"quality.plan"
    plan.write_text(f"0 audit {total_n} -\n"+''.join(f"0 query95 {spec['truth']} {a}\n" for a in ALPHAS))
    flags = ["--dram","--steady-quality","--report-delete-indegree","--query-threads",8,
             "--pq-page-kib",4,"--pq-order",stage/"positions.u32","--tags-in",stage/"tags.u64",
             "--deleted-in",stage/"deleted.u32","--center-state",stage/"center.sum"]
    execute(d/"quality.log",cmd(driver,stage,plan,query_raw,flags,0,"-"),os.environ)
    evaluated = rows(query_raw)
    audit, = [r for r in evaluated if r["phase"]=="quality_audit"]
    q = sweep_rows(evaluated)
    metrics = {str(a):at_target(q[0,a]) for a in ALPHAS}
    result = dict(scale=scale,method=method,l_ins=width,points=len(seconds)*spec["batch"],
                  seconds=sum(seconds),throughput=len(seconds)*spec["batch"]/sum(seconds),
                  batches=seconds,repack_seconds=maintenance,unreachable=audit["unreachable_live"],
                  metrics=metrics)
    write(output,name,result)
    return result


def passes(result, reference):
    if result["unreachable"] > reference["unreachable"]:
        return False
    for a in ALPHAS:
        now, base = (r["metrics"][str(a)]["L95"] for r in (result,reference))
        if now is None or base is None or now>1.05*base+1e-9:
            return False
    return True


def report(output, small, big, selected):
    lines = ["# 插入搜索深度扫描", "",
             "所有吞吐均为 node2 nvme0n1 上的 8 线程 O_DIRECT。刷新和重排计入吞吐。"
             "五权重质量用同一报告集和 DRAM 逻辑计数，在 95% ID Recall@10 处内插。",
             "", "| 规模 | 方法 | L_ins | 点/秒 | 不可达存活点 | 200 万门槛 |",
             "|---|---|---:|---:|---:|---|"]
    base = {r["method"]:r for r in small if r["l_ins"]==100}
    for r in small+big:
        verdict = ("通过" if passes(r,base[r["method"]]) else "未通过") if r in small else "确认"
        lines.append(f"| {r['scale']} | {r['method']} | {r['l_ins']} | {r['throughput']:.2f} | "
                     f"{r['unreachable']:,} | {verdict} |")
    lines += ["", "每格为 L / PQ 码数 / PQ 逻辑页数，后二者按每查询统计。", "",
              "| 规模 | 方法 | L_ins | α=0.1 | α=0.3 | α=0.5 | α=0.7 | α=0.9 |",
              "|---|---|---:|---|---|---|---|---|"]
    for r in small+big:
        cells = ["未达到" if x["L95"] is None else f"{x['L95']:.2f} / {x['pq_codes']:.1f} / {x['pq_pages']:.1f}"
                 for x in r["metrics"].values()]
        lines.append(f"| {r['scale']} | {r['method']} | {r['l_ins']} | " + " | ".join(cells) + " |")
    old = base["G3-final"]["throughput"]/base["G1"]["throughput"]
    new = selected["G3-final"]["throughput"]/selected["G1"]["throughput"]
    lines += ["", f"200 万的 G3-final/G1 吞吐由统一 L_ins=100 的 {old:.3f}× 变化为各组最小合格值的 {new:.3f}×。"]
    if big:
        ratio = big[1]["throughput"]/big[0]["throughput"]
        lines.append(f"千万确认 G3-final/G1 = {ratio:.3f}×（{ratio-1:+.2%}）。")
    (output/"L-INS-REPORT.md").write_text("\n".join(lines)+"\n")


def main(campaign, output, nvme, driver):
    if not nvme.is_dir() or nvme.stat().st_dev != Path("/dev/nvme0n1").stat().st_rdev:
        raise RuntimeError("working files must be on the nvme0n1 filesystem")
    scope = SimpleNamespace(output=output)
    state(scope,"SWEEP_PREFLIGHT")
    preflight(campaign,output,driver)
    state(scope,"FREEZING_SWEEP_INPUTS")
    dataset = specs(Path.home()/"node3-pmem-backup-20261201/data",campaign,output)
    small = [run_case(output,nvme,driver,"2M",dataset["2M"],m,w) for w in WIDTHS for m in METHODS]
    selected = {}
    for m in METHODS:
        r = [row for row in small if row["method"]==m]
        baseline, = [row for row in r if row["l_ins"]==100]
        eligible = [row for row in r if passes(row,baseline)]
        if not eligible:
            raise RuntimeError(f"no 200 万 operating point reaches the quality gate: {m}")
        selected[m] = min(eligible,key=lambda row:row["l_ins"])
    write(output,"selected-2M",selected)
    report(output,small,[],selected)
    big = [run_case(output,nvme,driver,"10.64M",dataset["10.64M"],m,selected[m]["l_ins"]) for m in METHODS]
    report(output,small,big,selected)
    state(scope,"SWEEP_COMPLETE",report="L-INS-REPORT.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("campaign","output","nvme","driver"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    try:
        main(a.campaign,a.output,a.nvme,a.driver)
    except Exception as error:
        state(SimpleNamespace(output=a.output),"STOPPED",error=str(error))
        raise
