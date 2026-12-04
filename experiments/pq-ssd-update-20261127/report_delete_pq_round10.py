"""Render the round 10 report without repeating measurements."""
from pathlib import Path
import subprocess
import sys

from report_laion2m_paper import ablation_rows, aggregate, batch_rows, csv_file, read, static_rows
from run_laion2m_paper import MAIN
from run_delete_pq_round10 import ABLATIONS, DELETE_CASES, R2_G3


def generate(root):
    recipes = [*MAIN,R2_G3,*ABLATIONS]
    data = {r[0]:read(root,r[0]+"-results") for r in recipes}
    csv_file(root/"batches.csv",list(batch_rows(recipes,data)))
    query = list(static_rows(read(root,"delete-main-query-results"),"delete-main"))
    csv_file(root/"final-query.csv",query)
    ablations = list(ablation_rows(data,ABLATIONS))
    csv_file(root/"ablation.csv",ablations)
    plotter = Path(__file__).with_name("plot_laion2m_paper.R")
    subprocess.run(["Rscript",str(plotter),str(root),"delete"],check=True)
    report = ["# Laion 200 万 · B 正式删除和消融","",
              "NVMe3 O_DIRECT，8 个 NUMA3 物理核，4 KiB BFS PQ，零全局 PQ 缓存。每组更新一轮。"
              "G1、G2 删除和三组插入沿用 r2。删除均关闭入度保护。新 G3 使用 B、K=40 有限预筛、"
              "入口评分复用和批量写回，PQ 保持初始排布。","",
              "## 吞吐","",
              "| 组 | 插入（点/秒） | 删除（点/秒） |",
              "|---|---:|---:|"]
    for group in ("G1","G2","G3"):
        report.append(f"| {group} | {aggregate(data[group+'-insert']):.2f} | {aggregate(data[group+'-delete']):.2f} |")
    current, previous = aggregate(data["G3-delete"]), aggregate(data[R2_G3[0]])
    report += ["",f"新 G3 删除对 r2 G3 为 {previous:.2f} → {current:.2f} 点/秒（{current/previous-1:+.1%}）。","",
               "## 结构、召回与内存","",
               "新增零入度是累计事件。不可达、召回和延迟取各组末批，固定查询 α=0.5、L=100。"
               "峰值 RSS 取逐批最大值，入邻居表按容量单列。","",
               "| 组 | 批数 | 新增零入度 | 不可达存活点 | Recall@10 | 延迟（ms） | 峰值 RSS（MiB） | 入邻居表（MiB） |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _, _, _, count in recipes:
        d=data[name]
        q,a=d["queries"][-1],d["audits"][-1]
        zero=sum(a["new_zero_indegree"] for a in d["audits"])
        rss=max(u["peak_rss_kib_process"] for u in d["updates"])/1024
        incoming=max(u["incoming_bytes"] for u in d["updates"])/2**20
        report.append(f"| {name} | {count} | {zero:,} | {a['unreachable_live']:,} | "
                      f"{q['recall']:.2%} | {q['mean_us']/1000:.3f} | {rss:.1f} | {incoming:.1f} |")
    report += ["","## 删除末图配对查询","",
               "同批复制，静置 10 分钟，五权重倒序，三轮轮换顺序。"
               "先按调参集选 L，再用报告集检查括点并补充需计时的深度。"
               "95% ID Recall@10 从 SSD 实测内插，延迟和 PQ 页取三轮中位数。","",
               "| 组 | α | 平均延迟（ms） | 范围（ms） | PQ 页/查询 | 可内插轮数 |",
               "|---|---:|---:|---|---:|---:|"]
    for x in query:
        fields=(f"{x['mean_ms']:.3f}",f"{x['min_ms']:.3f}–{x['max_ms']:.3f}",f"{x['pq_pages']:.2f}") \
            if x["paired_rounds"]==3 else ("—","—","—")
        report.append(f"| {x['case']} | {x['alpha']} | "+" | ".join(fields)+f" | {x['paired_rounds']}/3 |")
    for case, rounds in read(root,"delete-main-query-results").items():
        for alpha in sorted(rounds[0],key=float):
            missing=[r[alpha] for r in rounds if "error" in r[alpha]]
            if missing:
                values=", ".join(f"L={v['max_L']} 时 {v['max_recall']:.2%}" for v in missing)
                report.append(f"\n{case} α={alpha} 未能内插的轮次为 {values}。")
    report += ["","## 删除消融","",
               "对照使用新 G3 前两批。不建入邻居表时由并行拓扑扫描定位受影响节点，用入度账本维持分档。","",
               "| 改动 | 点/秒 | 相对新 G3 前两批 | 末批召回差（百分点） | 末批延迟变化 | 不可达点变化 | 新增零入度事件变化 |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for r in ablations:
        report.append(f"| {r['case']} | {r['throughput']:.2f} | {r['delta_throughput']:+.1%} | "
                      f"{r['recall_delta_pp']:+.3f} | {r['latency_delta']:+.1%} | "
                      f"{r['unreachable_delta']:+,} | {r['zero_indegree_events_delta']:+,} |")
    first_two = data["G3-delete"]["updates"][:2]
    baseline_rss=max(r["peak_rss_kib_process"] for r in first_two)/1024
    baseline_table=max(r["incoming_bytes"] for r in first_two)/2**20
    small_table=max(r["peak_rss_kib_process"] for r in data["delete-no-incoming"]["updates"])/1024
    report += ["",f"新 G3 前两批为 {aggregate(data['G3-delete'],2):.2f} 点/秒，"
               f"峰值 RSS 为 {baseline_rss:.1f} MiB，最大入邻居表为 {baseline_table:.1f} MiB。"
               f"不建表时峰值 RSS 为 {small_table:.1f} MiB，变化 {small_table-baseline_rss:+.1f} MiB。","",
               "逐批吞吐与召回曲线见 update-curves.pdf。原始逐批、末图和消融数据见 batches.csv、final-query.csv、ablation.csv。"]
    (root/"LAION2M-DELETE-B-REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    generate(Path(sys.argv[1]))
