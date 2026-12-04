"""Write the two read-only analyses to one report after both are available."""
from datetime import datetime
import json
from pathlib import Path
import sys

from pyarrow import parquet


def main(root):
    ties = json.loads((root / "ties/tie-results.json").read_text())
    source = json.loads((root / "upstream/upstream-results.json").read_text())
    if not (root / "ties/tie-results.csv").is_file() or not ties:
        raise RuntimeError("complete recall table is required")
    for item in source["shards"]:
        meta = root / "upstream" / f"metadata_{item['shard']}.parquet"
        count = parquet.ParquetFile(meta).metadata.num_rows
        if count != item["rows"]:
            raise RuntimeError(f"metadata rows differ from embedding rows in {meta}")
        item["metadata_rows"] = count
    body = ["# LAION 并列召回与数据来源核查", "",
            "统计使用冻结报告查询和归档末图。是否跨越第 10 名边界由第 10 名与第 11 名的精确距离决定。",
            "匹配召回点使用原报告集的 L 括点和同样的内插权重。", "",
            "| 数据集 | 末图点集 | α | 第 10 名有并列 | 并列跨越第 10 名边界 |",
            "|---|---|---:|---:|---:|"]
    shown = set()
    for row in ties:
        key = tuple(row[k] for k in ("dataset", "workload", "alpha"))
        if key in shown:
            continue
        shown.add(key)
        body.append(f"| {key[0]} | {key[1]} | {key[2]} | {row['any_tie_at_rank10_queries']}/{row['queries']} "
                    f"({row['any_tie_at_rank10_rate']:.2%}) | {row['cutoff_tie_queries']}/{row['queries']} "
                    f"({row['cutoff_tie_rate']:.2%}) |")
    body += ["", "| 数据集 | 末图 | α | L 括点 | ID 召回 | 距离召回 | 差值（百分点） | 复核 |",
             "|---|---|---:|---|---:|---:|---:|---|"]
    for row in ties:
        base = f"| {row['dataset']} | {row['graph']} | {row['alpha']} | "
        if "lower_L" in row:
            body.append(base + f"{row['lower_L']}–{row['upper_L']} | {row['id_recall']:.2%} | "
                        f"{row['distance_recall']:.2%} | {row['difference_pp']:+.3f} | {row['status']} |")
        else:
            body.append(base + "— | — | — | — | 归档区间未夹住 95% |")
    body += ["", "## LAION-400M 前三个分片", "",
             f"LN {source['ln_matched']:,}/{source['ln_total']:,} 行命中，"
             f"命中率 {source['ln_hit_rate']:.4%}。匹配要求图像和文本向量在同一条样本上同时完全相同。"
             f" [官方目录]({source['source']})", "",
             "| 分片 | 上游命中 | 上游行数 | 命中率 | Metadata 行数 |",
             "|---|---:|---:|---:|---:|"]
    for item in source["shards"]:
        body.append(f"| {item['shard']} | {item['match']:,} | {item['rows']:,} | "
                    f"{item['hit_rate']:.4%} | {item['metadata_rows']:,} |")
    if source["exact_pairs"]:
        body += ["", f"官方目录全部文件合计 {source['catalogue_total_bytes']/2**40:.3f} TiB。"]
        if source["projected_serial_download_seconds"]:
            body.append(f"按本次分片端到端速度外推约 {source['projected_serial_download_seconds']/3600:.1f} 小时。"
                        "该数值是容量与传输估算。")
    output = root / "ANALYSES-REPORT.md"
    output.write_text("\n".join(body) + "\n")
    with (root.parent / "results/PROGRESS.md").open("a") as log:
        print(f"- {datetime.now().astimezone().isoformat(timespec='seconds')} 两项只读分析完成，报告 {output}", file=log)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
