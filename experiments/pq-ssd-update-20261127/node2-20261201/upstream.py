"""Compare the first three upstream Laion embedding shards with the full LN corpus."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import shutil
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

URL = "https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/"
FOLDERS = ("img_emb", "text_emb", "metadata")
N = 10_642_155


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def curl(parts):
    return subprocess.run(["curl", "--fail", "--show-error", "--silent", "--location",
                           "--connect-timeout", "20", "--retry", "5", "--retry-delay", "5",
                           "--retry-all-errors", "--speed-time", "90", "--speed-limit", "1024",
                           *parts], check=True)


def range_part(url, work, first, last, size):
    part = work / f"{first}-{last}"
    if part.is_file() and part.stat().st_size == last - first + 1:
        return part
    tmp = part.with_suffix(".tmp")
    headers = part.with_suffix(".headers")
    curl(["--range", f"{first}-{last}", "--dump-header", str(headers),
          "--output", str(tmp), url])
    expected = f"bytes {first}-{last}/{size}".lower()
    ranges = [line.split(":", 1)[1].strip().lower()
              for line in headers.read_text().splitlines()
              if line.lower().startswith("content-range:")]
    if not ranges or ranges[-1] != expected or tmp.stat().st_size != last - first + 1:
        raise RuntimeError(f"incorrect byte range {first}-{last}: {ranges}")
    tmp.replace(part)
    return part


def download(url, path, expected_size=None):
    if path.is_file() and (expected_size is None or path.stat().st_size == expected_size):
        return 0
    partial = path.with_suffix(path.suffix + ".partial")
    received = 0
    if expected_size is None:
        curl(["--output", str(partial), url])
    else:
        first = partial.stat().st_size if partial.exists() else 0
        work = path.with_suffix(path.suffix + ".ranges")
        work.mkdir(exist_ok=True)
        block = 8 * 1024 * 1024
        ranges = [(lo, min(lo + block, expected_size) - 1)
                  for lo in range(first, expected_size, block)]
        for lo, hi in ranges:
            cached = work / f"{lo}-{hi}"
            if not cached.is_file() or cached.stat().st_size != hi - lo + 1:
                received += hi - lo + 1
        with ThreadPoolExecutor(max_workers=12) as pool:
            for part in pool.map(lambda lo: range_part(
                    url, work, *lo, expected_size), ranges):
                with part.open("rb") as data, partial.open("ab") as out:
                    shutil.copyfileobj(data, out)
                part.unlink()
                part.with_suffix(".headers").unlink()
                if partial.stat().st_size // (64*1024*1024) != first // (64*1024*1024):
                    first = partial.stat().st_size
                    print(f"{path.name}: {first:,}/{expected_size:,} bytes", flush=True)
        if partial.stat().st_size != expected_size:
            raise RuntimeError(f"invalid advertised size for {path.name}")
        shutil.rmtree(work)
    partial.replace(path)
    return received


def files_in_index(path, folder):
    ext = "parquet" if folder == "metadata" else "npy"
    rgx = re.compile(r'href="(' + folder + r'_(\d+)\.' + ext + r')"[^\n]*?\s+(\d+)\s*$',
                     flags=re.MULTILINE)
    result = {int(idx): (name, int(size)) for name, idx, size in rgx.findall(path.read_text())}
    if not all(idx in result for idx in (0, 1, 2)):
        raise RuntimeError(f"missing advertised shards in {path.name}")
    return result


def pair_block(x, y):
    pairs = np.empty((len(x), 1024), dtype="<f4")
    if x.shape != y.shape or x.shape[1] != 512:
        raise RuntimeError("incompatible upstream vectors")
    pairs[:, :512] = x
    pairs[:, 512:] = y
    pairs[pairs == 0] = 0
    return pairs


def match(output, coords, shards):
    index = defaultdict(list)
    for sid, (x, y) in enumerate(shards):
        for start in range(0, len(x), 8192):
            batch = pair_block(x[start:start+8192], y[start:start+8192])
            for offset, v in enumerate(batch):
                index[hashlib.blake2b(v, digest_size=16).digest()].append((sid, start + offset))
    with (output / "matches.tsv").open("w") as dst:
        print("ln_row\tshard\tshard_row", file=dst)
        for start in range(0, len(coords), 8192):
            block = np.array(coords[start:start+8192], copy=True)
            block[block == 0] = 0
            for offset, v in enumerate(block):
                key = hashlib.blake2b(v, digest_size=16).digest()
                for sid, row in index.get(key, ()):
                    x, y = shards[sid]
                    if np.array_equal(v[:512], x[row]) and np.array_equal(v[512:], y[row]):
                        yield start + offset, sid, row
                        print(f"{start+offset}\t{sid}\t{row}", file=dst)
            if start % (256 * 8192) == 0:
                print(f"compared {start:,}/{N:,} LN rows", flush=True)


def main(root, coords_path):
    root.mkdir(exist_ok=True)
    cols = {}
    newly_downloaded_bytes = 0
    t0 = time.monotonic()
    for folder in FOLDERS:
        catalogue = root / (folder + ".html")
        download(URL + folder + "/", catalogue)
        cols[folder] = files_in_index(catalogue, folder)
        for sid in range(3):
            name, size = cols[folder][sid]
            newly_downloaded_bytes += download(URL + folder + "/" + name, root / name,
                                               expected_size=size)
    elapsed = time.monotonic() - t0
    shards = []
    shard_metadata_rows = []
    for sid in range(3):
        x, y = (np.load(root / cols[folder][sid][0], mmap_mode="r") for folder in FOLDERS[:2])
        if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 512:
            raise RuntimeError(f"embedding geometry mismatch at shard {sid}")
        metadata = root / cols["metadata"][sid][0]
        with metadata.open("rb") as f:
            head = f.read(4)
            f.seek(-4, 2)
            if head != b"PAR1" or f.read(4) != b"PAR1":
                raise RuntimeError(f"invalid Parquet envelope at shard {sid}")
        try:
            from pyarrow import parquet
        except ImportError:
            shard_metadata_rows.append(None)
        else:
            count = parquet.ParquetFile(metadata).metadata.num_rows
            if count != len(x):
                raise RuntimeError(f"metadata row count differs at shard {sid}")
            shard_metadata_rows.append(count)
        shards.append((x, y))

    coords = np.memmap(coords_path, mode="r", dtype="<f4", shape=(N, 1024))
    ln_hits = set()
    upstream_hits = [set() for _ in shards]
    pairs = 0
    for ln, sid, row in match(root, coords, shards):
        ln_hits.add(ln)
        upstream_hits[sid].add(row)
        pairs += 1
    catalogue_bytes = {name: sum(size for _, size in entries.values()) for name, entries in cols.items()}
    report = dict(source=URL, result_time=datetime.now().astimezone().isoformat(), exact_pairs=pairs,
                  ln_matched=len(ln_hits), ln_total=N, ln_hit_rate=len(ln_hits)/N,
                  shards=[dict(shard=i, match=len(upstream_hits[i]), rows=len(x),
                               hit_rate=len(upstream_hits[i])/len(x), dtype=[str(x.dtype), str(y.dtype)],
                               metadata_rows=shard_metadata_rows[i]) for i, (x, y) in enumerate(shards)],
                  catalogue_bytes=catalogue_bytes, catalogue_total_bytes=sum(catalogue_bytes.values()),
                  measured_download_bytes=newly_downloaded_bytes, measured_download_seconds=elapsed,
                  projected_serial_download_seconds=(sum(catalogue_bytes.values()) * elapsed / newly_downloaded_bytes
                                                      if newly_downloaded_bytes else None),
                  comparison="two aligned raw embeddings exact after lossless promotion to float32; signed zeros equal")
    write(root / "upstream-results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
