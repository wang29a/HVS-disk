"""Validate DEG interval refresh, then measure G4 against the frozen r2 arms."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from prepare_smoke import digest, matrix, write_matrix
from report_laion2m_paper import aggregate, batch_rows, csv_file, read, static_rows
from run_delete_pq_round10 import link_reference
from run_followup_gates import progress
from run_laion2m_paper import PREP, final_query, policy, run_case, validate_cohort
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import sample
from run_laion2m_pq_round6 import prepare_image
from run_laion2m_performance import log_rows
from run_matched_gate import read_port_layout
from run_smoke import execute, write


RECIPE=("G4-insert","insert","G4","",10)
RECIPES=[(f"{g}-insert","insert",g,"",10) for g in ("G1","G3","G4")]
NAMES=[r[0] for r in RECIPES]


def verify(args):
    r2=read(args.r2,"manifest")
    r10=read(args.r10,"manifest")
    if digest(args.driver)!=r10["driver"]:
        raise RuntimeError("production executable differs from round 10")
    args.frozen=args.inputs/"measurements/pq-update-round5-20261129"
    for b in range(1,11):
        for axis in range(2):
            p=sample(args.frozen,"insert",b,axis)
            if digest(p)!=r2["samples"][p.name]:
                raise RuntimeError(f"r2 insertion trajectory mismatch: {p}")
        cohort=f"insert-{b*20000:06d}"
        if validate_cohort(args.inputs/"ground-truth"/cohort,b==10)!=r2["truth"][cohort]:
            raise RuntimeError(f"r2 report truth mismatch: {cohort}")
    if validate_cohort(args.inputs/"tune-truth/insert-200000",True)!=r2["truth"]["tune-insert-200000"]:
        raise RuntimeError("r2 tuning truth mismatch")
    refs={}
    for name in NAMES[:2]:
        result=args.r2/(name+"-results.json")
        refs[name]=digest(result)
        if refs[name]!=r10["reference"][name]:
            raise RuntimeError(f"r2 reference changed: {name}")
        link_reference(args.output,result.name,result)
        image=args.r2/("final-"+name)
        if not image.is_dir():
            raise RuntimeError(f"r2 final image missing: {name}")
        link_reference(args.output,image.name,image)
    source=args.r10_repo/"experiments/pq-ssd-update-20261127/implementation/dual_update.cpp"
    stamps={Path(name):sha for sha,name in (line.split("  ",1) for line in
                                             (args.r10/"source.sha256").read_text().splitlines())}
    if digest(source)!=stamps[source]:
        raise RuntimeError("production refresh source identity changed")
    text=source.read_text()
    for call in ("refresh_backlinks(stats, threads, min_stale, options_.acar_angle != 0);",
                 "refresh_backlinks(stats, threads, refresh_min_stale ? refresh_min_stale : 1, options_.acar_angle != 0);"):
        if text.count(call)!=1:
            raise RuntimeError("G4 refresh caller failed the source check")
    signature=dict(driver=digest(args.driver),refresh_source=digest(source),r2=digest(args.r2/"manifest.json"),
                   reference=refs,case=RECIPE,runner=digest(Path(__file__)))
    if (args.output/"manifest.json").exists() and read(args.output,"manifest")!=json.loads(json.dumps(signature)):
        raise RuntimeError("G4 frozen identity changed")
    write(args.output,"manifest",signature)
    return text


def build_control(args,root,text):
    # Override only the algorithm used inside refresh, leaving insertion and all other policy unchanged.
    marker="nullptr, true, force_active);"
    if text.count(marker)!=1:
        raise RuntimeError("unable to isolate the refresh pruning call")
    altered=root/"dual_update_refresh_control.cpp"
    altered.write_text(text.replace(marker,'nullptr, true, std::getenv("HVS_G4_REFRESH_ACAR") != nullptr);'),
                       encoding="utf-8")
    repo=args.r10_repo
    exp=repo/"experiments/pq-ssd-update-20261127"
    blas=Path(os.environ["OPENBLAS_ROOT"])
    output=root/"refresh-control"
    defs=("NDEBUG","HVS_PROFILE_PHASES","DELTA_PRUNING","DYN_PIPE_WIDTH","ENABLE_PQ_GEN","OVERLAP_INIT",
          "USE_AIO","USE_AVX512","REORDER_COMPUTE_PQ","USE_TOPO_DISK")
    includes=[exp/"implementation",repo/"include",repo/"include/tsl/include",
              repo/"third_party/liburing/src/include",blas/"include"]
    includes += [repo/"experiments"/name/"implementation" for name in (
        "update-beam-v3-2026-11-17","update-io-v2-2026-11-17","update-basic-2026-11-16")]
    argv=["g++-11","-std=gnu++17","-Ofast","-march=native","-mtune=native","-g","-ftree-vectorize",
          "-funroll-loops","-fno-fast-math","-ffp-contract=off","-static-libstdc++","-static-libgcc",
          "-fopenmp","-fopenmp-simd", *("-D"+v for v in defs), *("-I"+str(p) for p in includes),
          exp/"implementation/update_store.cpp",exp/"implementation/deg_prune.cpp",altered,
          exp/"dram_driver.cpp",args.driver.parent/"src/libpipeann.a",
          "-L"+str(blas/"lib"),"-Wl,-rpath,"+str(blas/"lib"),"-laio","-ljemalloc","-lopenblas","-pthread","-o",output]
    execute(root/"build-control.log",PREP+argv,os.environ)
    return output


def small(args,text):
    marker=args.output/"refresh-gate.json"
    if marker.exists():
        return
    root=args.output/"small"
    root.mkdir(exist_ok=False)
    binary=build_control(args,root,text)
    n=1000
    inputs=[]
    for i in range(2):
        path=root/f"insert-{i}.bin"
        write_matrix(path,matrix(sample(args.frozen,"insert",1,i),"<f4")[:n])
        inputs.append(path)
    source=args.experiment/"delete-gate-aligned/initial"
    if len(read_port_layout(source)[1])!=10_000:
        raise RuntimeError("G4 10K fixture identity differs")
    results, graphs = {}, {}
    for name,driver,trigger,force in (
        ("production-periodic",args.driver,"periodic",False),
        ("production-explicit",args.driver,"explicit",False),
        ("forced-deg",binary,"explicit",False),
        ("forced-acar",binary,"explicit",True)):
        work=root/name
        image,layout=prepare_image(source,work)
        plan,raw=work/"update.txt",work/"update.jsonl"
        exported=work/"exported"
        opts=layout+policy("insert","G4","no-refresh")+["--insert-threads",1,"--dram","--dram-export",exported]
        jobs=f"5 insert {inputs[0]} {inputs[1]}\n"
        if trigger=="periodic":
            opts+=["--refresh-every",5,"--refresh-min-stale",3]
        else:
            jobs+="5 refresh 3 -\n"
        plan.write_text(jobs,encoding="ascii")
        env=dict(os.environ)
        env.pop("HVS_G4_REFRESH_ACAR",None)
        if force:
            env["HVS_G4_REFRESH_ACAR"]="1"
        execute(work/"run.log",PREP+command(SimpleNamespace(driver=driver),image,plan,raw,opts,0,device=PMEM),env)
        rows=log_rows(raw)
        update=next(x for x in rows if x["phase"]=="insert")
        audit=next(x for x in rows if x["phase"]=="audit")
        refresh=update if trigger=="periodic" else next(x for x in rows if x["phase"]=="refresh")
        if update["points"]!=n or not refresh["backlink_refresh_rows"] or audit["new_zero_indegree"]:
            raise RuntimeError(f"refresh was not exercised or structure failed in {name}")
        if trigger=="explicit" and refresh["new_zero_indegree"]:
            raise RuntimeError(f"explicit refresh created zero indegree in {name}")
        graphs[name]=read_port_layout(exported)[1]
        results[name]=dict(graph_sha256=digest(exported/"graph.pages"),
                           refreshed=refresh["backlink_refresh_rows"],stale_edges=(audit if trigger=="periodic" else refresh)["stale_edges"])
    deg,acar=graphs["forced-deg"], graphs["forced-acar"]
    common_interval_diff=sum(a[v]!=b[v] for a,b in zip(deg,acar) for v in a.keys()&b.keys())
    both=("production-periodic","production-explicit")
    if any(results[m]["graph_sha256"]!=results["forced-deg"]["graph_sha256"] for m in both):
        raise RuntimeError("a production G4 refresh differs from the explicit DEG reference bytes")
    if common_interval_diff==0:
        raise RuntimeError("forced ACAR did not produce distinguishable interval bytes")
    write(args.output,"refresh-gate",dict(cases=results,initial_points=10000,inserted=n,
                                         control_sha256=digest(binary),common_edge_interval_differences=common_interval_diff))


def report(root):
    data={name:read(root,name+"-results") for name in NAMES}
    batches=list(batch_rows(RECIPES,data))
    query=list(static_rows(read(root,"insert-main-query-results"),"insert-main"))
    csv_file(root/"batches.csv",batches)
    csv_file(root/"final-query.csv",query)
    gate=read(root,"refresh-gate")
    cur=aggregate(data[NAMES[-1]])
    lines=["# Laion 200 万 · G4 插入","",
           f"1 万点初始夹具追加 1,000 点。生产周期刷新、显式刷新均与 DEG 对照逐字节一致。"
           f"强制 ACAR 对照在 {gate['common_edge_interval_differences']} 条共同边上产生了不同区间。","",
           "## 正式十批","",
           "G1、G3 更新来自 r2。G4 为 DEG（角度 0）、区间延迟更新、批量写回和第 5、10 批刷新并重排。"
           "各组 8 个 NUMA3 物理核，NVMe3 O_DIRECT。G4 吞吐包含刷新与重排。","",
           "| 组 | 点/秒 | G4 相对该组 | 累计新增零入度 | 末批不可达 | 固定 L 召回 | 峰值 RSS（MiB） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,d in data.items():
        rate=aggregate(d)
        zero=sum(x["new_zero_indegree"] for x in d["audits"])
        rss=max(x["peak_rss_kib_process"] for x in d["updates"])/1024
        lines.append(f"| {name} | {rate:.2f} | {cur/rate-1:+.2%} | {zero:,} | {d['audits'][-1]['unreachable_live']:,} | "
                     f"{d['queries'][-1]['recall']:.2%} | {rss:.1f} |")
    lines+=["","## G4 逐批","",
            "| 批次 | 点/秒 | 刷新节点 | 刷新秒 | 重排秒 | 新增零入度 | 不可达 | 固定 L 召回 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in batches:
        if b["case"]=="G4-insert":
            lines.append(f"| {b['batch']} | {b['throughput']:.2f} | {b['refreshed_nodes']:,} | {b['insert_refresh_s']:.2f} | "
                         f"{b['repack_s']:.2f} | {b['new_zero_indegree']:,} | {b['unreachable_live']:,} | {b['recall']:.2%} |")
    lines+=["","## 95% ID Recall@10 末图配对","",
            "同批上盘，遵守静置和三轮交替。延迟与 PQ 页取有效轮次内插的三轮中位数。","",
            "| 图 | α | 延迟（ms） | 三轮范围（ms） | PQ 页/查询 | 可内插轮数 |",
            "|---|---:|---:|---|---:|---:|"]
    for q in query:
        values=(f"{q['mean_ms']:.3f}",f"{q['min_ms']:.3f}–{q['max_ms']:.3f}",f"{q['pq_pages']:.2f}") \
            if q["paired_rounds"]==3 else ("—","—","—")
        lines.append(f"| {q['case']} | {q['alpha']} | "+" | ".join(values)+f" | {q['paired_rounds']}/3 |")
    (root/"LAION2M-G4-INSERT-REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if not (args.output/"PROGRESS.md").exists():
        progress(args.output,"G4 执行清单","DEG 刷新门槛 → G4 十批 → 三张末图三轮配对 → 只读盘点 1064 万 Laion → 停止。")
    status(args,"VERIFYING_INPUTS")
    text=verify(args)
    status(args,"VERIFYING_REFRESH")
    small(args,text)
    run_case(args,RECIPE)
    final_query(args,"insert",NAMES,"insert-main",ensure_report_bracket=True)
    report(args.output)
    progress(args.output,"G4 计时完成","三张末图计时已归档，进入大图只读资源盘点。")
    status(args,"TIMING_COMPLETE",report=str(args.output/"LAION2M-G4-INSERT-REPORT.md"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("output","r2","r10","r10_repo","inputs","experiment","lock","stage","driver"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    try:
        run(args)
    except Exception as e:
        status(args,"STOPPED",error=str(e))
        raise
