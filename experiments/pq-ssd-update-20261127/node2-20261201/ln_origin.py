"""Extend the LN provenance check to a complete, row-level source mapping."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from upstream import FOLDERS, N, URL, download, files_in_index, pair_block, write as write_json

BLOCK = 8192
UNMATCHED = -1
SCHEMA_FIELDS = [
    pa.field("ln_row", pa.int64()), pa.field("source_shard", pa.int32()),
    pa.field("source_row", pa.int32()), pa.field("mapping_status", pa.string()),
    pa.field("candidate_count", pa.int32()), pa.field("alternative_shard", pa.int32()),
    pa.field("alternative_row", pa.int32()),
]


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write(root, name, value):
    write_json(root / (name + ".json"), value)


def update(root, progress, state, **extra):
    status = dict(time=timestamp(), state=state, **progress, **extra)
    write(root, "status", status)
    message = f"{status['time']} {state} {json.dumps(extra, ensure_ascii=False)}"
    print(message, flush=True)
    with (root / "PROGRESS.md").open("a", encoding="utf-8") as log:
        print(f"- {message}", file=log)


def group_index(coords, groups, path, expected):
    """Hash one verified representative per exact pair and check frozen coordinates."""
    idx = {}
    sha = hashlib.sha256()
    for lo in range(0, len(groups), BLOCK):
        hi = min(lo + BLOCK, len(groups))
        block = coords[lo:hi]
        sha.update(block)
        selected = np.flatnonzero(groups[lo:hi] == np.arange(lo, hi))
        representatives = block[selected]
        representatives[representatives == 0] = 0
        for rel, pair in zip(selected, representatives):
            key = hashlib.blake2b(pair, digest_size=16).digest()
            row = int(lo + rel)
            prior = idx.get(key)
            if prior is None:
                idx[key] = row
            elif isinstance(prior, list):
                prior.append(row)
            else:
                idx[key] = [prior, row]
        if lo % (128 * BLOCK) == 0:
            print(f"LN fingerprint index: {lo:,}/{len(groups):,}", flush=True)
    with path.open("rb") as stream:
        stream.seek(coords.nbytes)
        sha.update(stream.read())
    if sha.hexdigest() != expected:
        raise RuntimeError("frozen LN coordinate SHA-256 mismatch")
    return idx


def label_shard(x, y, coords, idx):
    labels = np.full(len(x), UNMATCHED, dtype="<i4")
    for lo in range(0, len(x), BLOCK):
        block = pair_block(x[lo:lo+BLOCK], y[lo:lo+BLOCK])
        for rel, pair in enumerate(block):
            key = hashlib.blake2b(pair, digest_size=16).digest()
            found = idx.get(key)
            candidates = found if isinstance(found, list) else (found,)
            for ln in candidates:
                if ln is not None and np.array_equal(coords[ln], pair):
                    labels[lo+rel] = ln
                    break
    return labels


def catalogue(download_dir):
    cols = {}
    for folder in FOLDERS:
        path = download_dir / (folder + ".html")
        download(URL + folder + "/", path)
        cols[folder] = files_in_index(path, folder)
    ids = sorted(cols[FOLDERS[0]])
    if ids != list(range(len(ids))) or any(sorted(cols[f]) != ids for f in FOLDERS[1:]):
        raise RuntimeError("official shard catalogues differ or contain gaps")
    return cols, ids


def fetch_shard(root, download_dir, cols, shard, coords, index):
    label_path = root / "labels" / f"{shard:03d}.npy"
    identity_path = label_path.with_suffix(".json")
    if label_path.is_file() and identity_path.is_file():
        identity = json.loads(identity_path.read_text())
        if file_sha(label_path) != identity["labels_sha256"]:
            raise RuntimeError(f"invalid shard label checksum: {shard}")
        for name, sha in identity["files_sha256"].items():
            if file_sha(download_dir / name) != sha:
                raise RuntimeError(f"cached shard input differs: {name}")
        return np.load(label_path, allow_pickle=False), identity

    paths = {}
    transferred = 0
    for folder in FOLDERS:
        name, size = cols[folder][shard]
        path = download_dir / name
        transferred += download(URL + folder + "/" + name, path, expected_size=size)
        paths[folder] = path
    x, y = (np.load(paths[folder], mmap_mode="r", allow_pickle=False) for folder in FOLDERS[:2])
    meta = pq.ParquetFile(paths["metadata"])
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 512 or len(x) != meta.metadata.num_rows:
        raise RuntimeError(f"invalid image/text/metadata alignment for shard {shard}")
    if any(v.dtype.kind != "f" or v.dtype.itemsize > 4 for v in (x, y)):
        raise RuntimeError(f"shard {shard} would require lossy conversion to float32")
    labels = label_shard(x, y, coords, index)
    tmp = label_path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.save(stream, labels, allow_pickle=False)
    tmp.replace(label_path)
    identity = dict(shard=shard, source_rows=len(labels), transferred_bytes=transferred,
                    files_sha256={p.name: file_sha(p) for p in paths.values()},
                    labels_sha256=file_sha(label_path),
                    embedding_dtype=[str(x.dtype), str(y.dtype)])
    write(label_path.parent, label_path.stem, identity)
    return labels, identity


def ordered_prefix(labels, groups):
    """Return the earliest strictly increasing witness for the longest LN prefix."""
    positions = np.empty(len(groups), dtype="<i4")
    i = 0
    for j, label in enumerate(labels):
        if label == groups[i]:
            positions[i] = j
            i += 1
            if i == len(groups):
                break
    return positions[:i]


def resolve(labels, groups, ln_counts, available):
    n = len(groups)
    early = ordered_prefix(labels, groups)
    latest = np.full(n, UNMATCHED, dtype="<i4")
    if len(early) == n:
        late = ordered_prefix(labels[::-1], groups[::-1])
        if len(late) != n:
            raise RuntimeError("reverse subsequence check did not match the forward witness")
        late = (len(labels)-1-late[::-1]).astype("<i4", copy=False)
        if np.any(late < early):
            raise RuntimeError("inconsistent ordered source witnesses")
        ambiguous = late != early
        status = np.where(ambiguous, 2, 1).astype("u1")
        latest[ambiguous] = late[ambiguous]
        return early, latest, status, n

    # Matching is independent across vector groups. Pair the stable occurrences
    # in each group to achieve maximum coverage while assigning each source row once.
    ln_order = np.argsort(groups, kind="stable")
    valid = np.flatnonzero(labels >= 0)
    order = valid[np.argsort(labels[valid], kind="stable")]
    starts_ln = np.cumsum(ln_counts)-ln_counts
    starts_source = np.cumsum(available)-available
    g = groups[ln_order]
    ranks = np.arange(n)-starts_ln[g]
    keep = ranks < available[g]
    which = ln_order[keep]
    assigned = np.full(n, UNMATCHED, dtype="<i4")
    pos = starts_source[g[keep]]
    assigned[which] = order[pos+ranks[keep]]
    status = np.zeros(n, dtype="u1")
    multiple = available[g[keep]] > 1
    definite = ~multiple & (ln_counts[g[keep]] == 1)
    status[which] = np.where(definite, 3, 4)
    if multiple.any():
        alt = order[pos[multiple]+available[g[keep][multiple]]-1]
        same = alt == assigned[which[multiple]]
        alt[same] = order[pos[multiple][same]]
        latest[which[multiple]] = alt
    return assigned, latest, status, len(early)


def source_coordinates(indices, ends, shard_ids):
    valid = indices >= 0
    shard = np.full(len(indices), UNMATCHED, dtype="<i4")
    local = shard.copy()
    k = np.searchsorted(ends, indices[valid], side="right")
    starts = np.r_[0, ends[:-1]]
    shard[valid] = shard_ids[k]
    local[valid] = indices[valid] - starts[k]
    return shard, local


def source_ranges(shard, local, total, records):
    for record in records:
        ids = np.flatnonzero(shard == record["shard"])
        local_ids = local[ids]
        record.update(assigned_ln_rows=int(len(ids)),
                      first_ln_row=int(ids[0]) if len(ids) else None,
                      last_ln_row=int(ids[-1]) if len(ids) else None,
                      first_source_row=int(local_ids[0]) if len(ids) else None,
                      last_source_row=int(local_ids[-1]) if len(ids) else None,
                      ln_contiguous=bool(len(ids) and np.all(np.diff(ids) == 1)),
                      source_contiguous_in_ln_order=bool(len(ids) and np.all(np.diff(local_ids) == 1)),
                      source_increases_in_ln_order=bool(len(ids) and np.all(np.diff(local_ids) > 0)))
    matched = total[total >= 0]
    return dict(consecutive_steps=int(np.count_nonzero(np.diff(matched) == 1)),
                increasing=bool(len(matched) and np.all(np.diff(matched) > 0)))


def scalar_key(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def export(root, download_dir, cols, records, groups, counts, available, labels,
           assigned, latest, status, ordered):
    matched = assigned >= 0
    if np.unique(assigned[matched]).size != matched.sum() or np.any(labels[assigned[matched]] != groups[matched]):
        raise RuntimeError("LN mapping has duplicate sources or mismatched vector groups")
    shards = np.array([r["shard"] for r in records], dtype="<i4")
    ends = np.cumsum([r["source_rows"] for r in records])
    shard, local = source_coordinates(assigned, ends, shards)
    other, other_row = source_coordinates(latest, ends, shards)
    order = source_ranges(shard, local, assigned, records)
    files = {s: download_dir / cols["metadata"][s][0] for s in shards.tolist()}
    meta_schema = pa.unify_schemas([pq.ParquetFile(path).schema_arrow.remove_metadata()
                                    for path in files.values()], promote_options="permissive")
    if {f.name for f in SCHEMA_FIELDS} & set(meta_schema.names):
        raise RuntimeError("metadata field collides with provenance field")
    schema = pa.schema([*SCHEMA_FIELDS, *meta_schema])
    safety_names = [c for c in meta_schema.names if any(
        key in c.lower() for key in ("nsfw", "safety", "unsafe", "adult", "toxic", "moderation"))]
    status_labels = ("unmatched", "ordered_unique", "ordered_ambiguous", "exact_unique", "exact_ambiguous")
    all_safety, definite_safety = ({name: Counter() for name in safety_names} for _ in range(2))
    reps = np.flatnonzero(counts > 1)
    top_reps = sorted(reps.tolist(), key=lambda k: (-int(counts[k]), k))[:10]
    duplicate_rows = defaultdict(list)

    @lru_cache(maxsize=2)
    def load_metadata(s):
        table = pq.read_table(files[s], use_threads=False)
        table = pa.Table.from_arrays(
            [table[f.name].cast(f.type) if f.name in table.column_names else pa.nulls(len(table), f.type)
             for f in meta_schema], schema=meta_schema)
        return table

    out = root / "ln-row-to-laion400m.parquet"
    tmp = out.with_suffix(".partial")
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for lo in range(0, len(groups), 65_536):
            hi = min(lo+65_536, len(groups))
            keys = shard[lo:hi]
            local_rows = local[lo:hi]
            sets = [np.flatnonzero(keys == s) for s in np.unique(keys)]
            fragments = []
            for rows in sets:
                s = int(keys[rows[0]])
                if s < 0:
                    fragments.append(pa.Table.from_arrays(
                        [pa.nulls(len(rows), f.type) for f in meta_schema], schema=meta_schema))
                else:
                    fragments.append(load_metadata(s).take(pa.array(local_rows[rows])))
            meta = pa.concat_tables(fragments).take(pa.array(np.argsort(np.concatenate(sets))))
            st = status[lo:hi]
            batch = pa.Table.from_arrays([
                pa.array(np.arange(lo, hi), type=pa.int64()),
                pa.array(keys, mask=keys < 0, type=pa.int32()),
                pa.array(local_rows, mask=keys < 0, type=pa.int32()),
                pa.array(status_labels).take(pa.array(st)),
                pa.array(available[groups[lo:hi]], type=pa.int32()),
                pa.array(other[lo:hi], mask=other[lo:hi] < 0, type=pa.int32()),
                pa.array(other_row[lo:hi], mask=other[lo:hi] < 0, type=pa.int32()),
                *meta.columns,
            ], schema=schema)
            writer.write_table(batch)
            is_definite = np.isin(st, [1, 3])
            for name in safety_names:
                for k, val in enumerate(meta[name].to_pylist()):
                    if keys[k] >= 0:
                        all_safety[name][scalar_key(val)] += 1
                        if is_definite[k]:
                            definite_safety[name][scalar_key(val)] += 1
            members = np.flatnonzero(np.isin(groups[lo:hi], top_reps))
            if len(members):
                columns = ["ln_row", "source_shard", "source_row", "mapping_status", "candidate_count"]
                columns += [name for name in ("url", "caption") if name in schema.names]
                for row in batch.select(columns).take(pa.array(members)).to_pylist():
                    duplicate_rows[int(groups[row["ln_row"]])].append(row)
    tmp.replace(out)
    expected = len(groups)
    if pq.ParquetFile(out).metadata.num_rows != expected:
        raise RuntimeError("mapping table row count differs from LN")
    top = []
    for rep in top_reps:
        members = duplicate_rows[rep]
        linked = [x for x in members if x["source_shard"] is not None]
        urls = Counter(x.get("url") for x in linked)
        captions = Counter(x.get("caption") for x in linked)
        top.append(dict(representative_ln_row=rep, size=len(members),
                        mapped_rows=len(linked),
                        ambiguous_members=sum(x["mapping_status"].endswith("ambiguous") for x in linked),
                        distinct_nonnull_urls=len(urls)-int(None in urls), missing_urls=urls[None],
                        selected_urls_all_identical=bool(linked and len(urls) == 1 and None not in urls),
                        captions=[dict(caption=caption, count=count) for caption, count in captions.most_common()],
                        members=members))
    write(root, "largest-duplicate-groups", top)
    def counts_rows(values):
        return [dict(label=label, count=count) for label, count in values.most_common()]
    safety = {name: dict(selected=counts_rows(all_safety[name]), definite=counts_rows(definite_safety[name]))
              for name in safety_names}
    write(root, "safety-labels", safety)
    return dict(mapping_file=out.name, mapping_sha256=file_sha(out), mapped_rows=int(matched.sum()),
                unmapped_rows=int((~matched).sum()),
                unmapped_no_equal_pair=int((~matched & (available[groups] == 0)).sum()),
                unmapped_too_few_source_rows=int((~matched & (available[groups] > 0)).sum()),
                assigned_status_counts={name:int(np.count_nonzero(status == i)) for i,name in enumerate(status_labels)},
                global_ordered_prefix_rows=ordered, metadata_columns=meta_schema.names,
                order=order, shards=records, top_groups=top, safety_labels=safety)


def report(root, result, reason, expected):
    lines = ["# LN 来源逐行核对", "",
             f"匹配 {result['mapped_rows']:,}/{expected:,} 行。停止原因为 {reason}。",
             f"按来源顺序可对应的 LN 前缀长度为 {result['global_ordered_prefix_rows']:,} 行。",
             f"已选对应中保留 {result['order']['consecutive_steps']:,} 对相邻的上游行。",
             f"映射状态为 {', '.join(f'{k} {v:,}' for k,v in result['assigned_status_counts'].items())}。",
             f"未匹配 {result['unmapped_rows']:,} 行，其中已查分片中无完全相同向量 "
             f"{result['unmapped_no_equal_pair']:,} 行，有相同向量但来源行数不足 "
             f"{result['unmapped_too_few_source_rows']:,} 行。", "",
             "| 片号 | 上游行数 | 上游命中 | 新增可一对一匹配 LN 行 | 最终分配 | LN 范围（闭区间） | 片内范围（闭区间） | 片内连续 |",
             "|---:|---:|---:|---:|---:|---|---|---|"]
    for r in result["shards"]:
        lines.append(f"| {r['shard']} | {r['source_rows']:,} | {r['upstream_hits']:,} | "
                     f"{r['new_ln_coverage']:,} | {r['assigned_ln_rows']:,} | "
                     f"{r['first_ln_row']}–{r['last_ln_row']} | {r['first_source_row']}–{r['last_source_row']} | "
                     f"{'是' if r['source_contiguous_in_ln_order'] else '否'} |")
    lines += ["", f"对照表 {result['mapping_file']}，SHA-256 `{result['mapping_sha256']}`。",
              "最大十个完全重复组的 URL 一致性及原始 caption 文本见 largest-duplicate-groups.json。",
              "安全标签的完整分布见 safety-labels.json，分别列出全部选定映射和可唯一定位的映射。"]
    if result["safety_labels"]:
        lines += ["", "## 安全标签"]
        for name, counts in result["safety_labels"].items():
            lines.append(f"{name}（全部选定映射） " + ", ".join(
                f"{row['label']} {row['count']:,}" for row in counts["selected"]) + "。")
    (root / "LN-ORIGIN-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(root, download_dir, coord_path, group_path, identity_path, trajectory_path):
    root.mkdir(exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    expected = json.loads(identity_path.read_text())["canonical_coordinates"]
    group_expected = json.loads(trajectory_path.read_text())["sha256"][group_path.name]
    if file_sha(group_path) != group_expected:
        raise RuntimeError("frozen LN duplicate-groups checksum mismatch")
    with group_path.open("rb") as stream:
        n, dimensions = np.frombuffer(stream.read(8), dtype="<u4")
    if n != N or dimensions != 1 or group_path.stat().st_size != 8+N*4:
        raise RuntimeError("invalid LN duplicate-group geometry")
    groups = np.memmap(group_path, mode="r", dtype="<u4", offset=8, shape=(N,))
    coords = np.memmap(coord_path, mode="r", dtype="<f4", shape=(N, 1024))
    counts = np.bincount(groups, minlength=N)
    if groups.max() >= N or np.any(groups[groups] != groups):
        raise RuntimeError("invalid LN duplicate-group representatives")
    cols, ids = catalogue(download_dir)
    state = dict(total_ln_rows=N, matched_rows=0, completed_shards=0, consecutive_zero_new=0)
    update(root, state, "INDEXING_LN")
    index = group_index(coords, groups, coord_path, expected)
    available = np.zeros(N, dtype="<i8")
    batches, records = [], []
    stop = "分片目录已查完"
    for shard in ids:
        update(root, state, "DOWNLOADING_AND_MATCHING", shard=shard)
        labels, identity = fetch_shard(root, download_dir, cols, shard, coords, index)
        observed, hits = np.unique(labels[labels >= 0], return_counts=True)
        old = np.minimum(counts[observed], available[observed])
        available[observed] += hits
        new = int((np.minimum(counts[observed], available[observed])-old).sum())
        records.append(dict(shard=shard, source_rows=len(labels), upstream_hits=int(hits.sum()),
                            matching_ln_rows=int(counts[observed].sum()), new_ln_coverage=new,
                            identity=identity))
        batches.append(labels)
        state["matched_rows"] += new
        state["consecutive_zero_new"] = 0 if new else state["consecutive_zero_new"]+1
        state["completed_shards"] += 1
        write(root, "per-shard", records)
        update(root, state, "SHARD_COMPLETE", shard=shard, upstream_hits=int(hits.sum()),
               new_ln_coverage=new)
        if state["matched_rows"] == N:
            stop = "全部 LN 行均有独立的精确来源"
            break
        if state["consecutive_zero_new"] == 2:
            stop = "连续两片未新增可一对一匹配的 LN 行"
            break
    del index
    update(root, state, "RESOLVING_PROVENANCE", reason=stop)
    labels = np.concatenate(batches)
    assigned, latest, status, ordered = resolve(labels, groups, counts, available)
    if np.count_nonzero(assigned >= 0) != state["matched_rows"]:
        raise RuntimeError("maximum match accounting differs from assignments")
    result = export(root, download_dir, cols, records, groups, counts, available, labels,
                    assigned, latest, status, ordered)
    result.pop("top_groups")
    result.update(stop_reason=stop, canonical_coordinates_sha256=expected,
                  duplicate_groups_sha256=group_expected, all_rows=N)
    write(root, "summary", result)
    report(root, result, stop, N)
    update(root, state, "COMPLETE", mapping_sha256=result["mapping_sha256"], report="LN-ORIGIN-REPORT.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("output", "download", "coordinates", "groups", "identity", "trajectory"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    main(args.output, args.download, args.coordinates, args.groups, args.identity, args.trajectory)
