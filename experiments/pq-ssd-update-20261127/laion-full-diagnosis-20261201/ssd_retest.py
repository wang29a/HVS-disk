"""Stage the verified insertion checkpoints and monitor matched-recall SSD repeats."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from coordinate_suffixes import CASES, N, RECORD, START
from delete_summary import digest, read
from prepare_smoke import ALPHAS
from run_laion2m_paper import CPU, direct_copy, measured
from run_laion2m_pq_round2 import bracket, command, query_jobs, query_rows
from run_laion2m_pq_round5 import metadata
from run_laion_full_paper import disk_guard, storage_flags
from run_smoke import execute, write

GIB = 2**30
COPY_CHUNK = 2**21


def verify_segment_reader(args):
    marker = args.output / "coordinate-segment-gate.json"
    if marker.is_file() and read(marker)["driver"] == digest(args.driver):
        return
    root = Path(tempfile.mkdtemp(prefix="coordinate-segment-gate-", dir=str(args.output)))
    sample = args.campaign / "final/pilot-G1-delete"
    original = args.small_fixture / "initial/coordinates.pages"
    data = original.read_bytes()
    prefix = len(data) // 2 // 8192 * 8192
    cohort = args.small_fixture / "live-query-original-ids"
    job = root / "check.plan"
    query_jobs(job, cohort, {str(a): [100] for a in ALPHAS})
    results = {}
    for case in ("native", "segments"):
        image = root / case
        image.mkdir()
        for source in sample.iterdir():
            if source.name != "identity.json":
                (image / source.name).symlink_to(source)
        xy = image / "coordinates.pages"
        opts = storage_flags(image, "delete") + ["--dram", "--query-threads", 8,
                                                  "--max-points", metadata(image)[0]]
        if case == "native":
            xy.symlink_to(original)
        else:
            xy.write_bytes(data + data[prefix:])
            opts += ["--coordinate-tail", "{}:{}".format(prefix // RECORD, len(data) // RECORD)]
        raw = root / (case + ".jsonl")
        execute(root / (case + ".log"), command(args, image, job, raw, opts, 0, device="-"), os.environ)
        results[case] = [{k: r[k] for k in ("recall", "result_hash", "per_query_expanded", "per_query_pq_codes",
                                           "pq_read_pages", "topology_read_pages", "coordinates_read_pages")}
                         for r in (json.loads(line) for line in raw.read_text().splitlines())]
    if results["native"] != results["segments"] or len(results["native"]) != len(ALPHAS):
        raise ValueError("shared segments changed query bytes, search path or page requests")
    write(args.output, "coordinate-segment-gate", dict(state="PASSED", weights=len(ALPHAS),
                                                      driver=digest(args.driver)))


def append_suffix(suffix, destination, position):
    with destination.open("r+b") as out, suffix.open("rb") as src:
        out.seek(position)
        shutil.copyfileobj(src, out, COPY_CHUNK)
        out.flush()
        os.fsync(out.fileno())


def bytes_along(stream, count):
    while count:
        chunk = stream.read(min(count, COPY_CHUNK))
        if not chunk:
            raise ValueError("unexpected coordinate EOF")
        yield chunk
        count -= len(chunk)


def logical_sha(file, tail_pos):
    import hashlib
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for value in bytes_along(stream, START * RECORD):
            h.update(value)
        stream.seek(tail_pos * RECORD)
        for value in bytes_along(stream, ((N + 1) - START) * RECORD):
            h.update(value)
    return h.hexdigest()


def stage(args):
    names = list(CASES) + (["full-B"] if args.rebuild else [])
    assets = {name: (args.campaign / "inputs/full" if name == "full-B" else
                     args.campaign / "final" / name) for name in names}
    available = shutil.disk_usage(args.stage.parent).free
    suffixes = read(args.output / "coordinate-suffixes.json")
    coordinates_size = args.coordinates.stat().st_size
    mappings = {}
    block = subprocess.check_output(
        ["findmnt", "-n", "-o", "SOURCE", "--target", str(args.stage.parent)], universal_newlines=True).strip()
    if block != "/dev/nvme3n1":
        raise ValueError("staging is not on NVMe3")
    bytes_per_case = sum(p.stat().st_size for root in assets.values() for p in root.iterdir()
                         if p.is_file() and p.suffix not in (".json", ".log"))
    if args.rebuild:
        need = coordinates_size + sum(Path(v["suffix"]).stat().st_size for v in suffixes.values()) + bytes_per_case
    else:
        need = coordinates_size * len(names) + bytes_per_case
    disk_guard(args, need)
    args.stage.mkdir(exist_ok=False)
    write(args.output, "ssd-stage-budget", dict(free_bytes=available, planned_bytes=need, reserve_gib=25,
                                              coordinate_mode="shared prefix and exact archive tails" if args.rebuild
                                              else "separate byte-identical images"))
    original = read(args.campaign / "STAGE1-MANIFEST.json")["artifacts"]["shared/xy.pages"]["sha256"]
    if args.rebuild:
        coords_file = args.stage / "shared-coordinates.pages"
        direct_copy(args.coordinates, coords_file, direct_dst=True)
        expected = {"full-B": original}
        mappings["full-B"] = START
        for name in CASES:
            suffix = Path(suffixes[name]["suffix"])
            if digest(suffix) != suffixes[name]["suffix_sha256"]:
                raise ValueError("coordinate staging suffix changed")
            offset = coords_file.stat().st_size
            append_suffix(suffix, coords_file, offset)
            expected[name] = suffixes[name]["full_sha256"]
            mappings[name] = offset // RECORD
        for name in names:
            if logical_sha(coords_file, mappings[name]) != expected[name]:
                raise ValueError("shared image fails exact logical SHA-256: " + name)
    images = {}
    for name, source in assets.items():
        image = args.stage / name
        image.mkdir()
        images[name] = image
        stamp = read(source / "identity.json")
        identities = stamp.get("files", stamp.get("hashes"))
        for file, expected in identities.items():
            if file == "pack.log":
                continue
            src, dst = source / file, image / file
            if file in ("graph.pages", "pq.pages"):
                direct_copy(src, dst, direct_dst=True)
            else:
                shutil.copyfile(src, dst)
            if digest(dst) != expected:
                raise ValueError("staged image identity mismatch: " + name + "/" + file)
        new_coords = image / "coordinates.pages"
        if args.rebuild:
            os.link(str(coords_file), str(new_coords))
        else:
            direct_copy(args.coordinates, new_coords, direct_dst=True)
            append_suffix(Path(suffixes[name]["suffix"]), new_coords, suffixes[name]["prefix_bytes"])
            if digest(new_coords) != stamp["coordinates_sha256"]:
                raise ValueError("staged coordinates differ from archived bytes: " + name)
    # Drop buffered copies made by hash verification without flushing unrelated
    # mounts or processes. Query reads use O_DIRECT in the frozen engine.
    if hasattr(os, "posix_fadvise"):
        for image in images.values():
            for path in image.iterdir():
                with path.open("rb") as stream:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    write(args.output, "ssd-staged", dict(images={name: str(path) for name, path in images.items()},
                                        tail_start=START if mappings else None, tail_positions=mappings))
    return images, mappings


@contextmanager
def monitoring(args):
    sampler = Path(__file__).with_name("sample_ssd.py")
    with (args.output / "monitoring.log").open("w") as logs:
        proc = subprocess.Popen(["numactl", "--physcpubind=44", "--membind=1", sys.executable,
                                 str(sampler), str(args.output / "nvme3-monitor.jsonl"), str(os.getpid())],
                                stdout=logs, stderr=subprocess.STDOUT)
        try:
            time.sleep(2)
            if proc.poll() is not None:
                raise RuntimeError("device monitor failed to start")
            yield
            if proc.poll() is not None:
                raise RuntimeError("device monitor exited before measurement completion")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def case_flags(img, name, mappings):
    opts = storage_flags(img, "insert") + ["--read-only-coordinates", "--query-threads", 8,
                                             "--max-points", metadata(img)[0]]
    if mappings:
        opts += ["--coordinate-tail", "{}:{}".format(START, mappings[name])]
    return opts


def select_rebuild_grid(args, path, flags, report, tune):
    # Use the frozen query95 search-depth enumeration. Reuse only its legal
    # brackets, and select an SSD timing grid before the shared settle period.
    grid = {}
    for label, cohort in (("tuning", tune), ("report", report)):
        plan, raw = (args.output / ("full-B-" + label + ext) for ext in (".plan", ".jsonl"))
        plan.write_text("".join("0 query95 {} {}\n".format(cohort, a) for a in reversed(ALPHAS)))
        execute(args.output / ("full-B-" + label + ".log"),
                CPU + command(args, path, plan, raw, flags + ["--dram", "--steady-quality",
                                                              "--report-delete-indegree"], 0, device="-"), os.environ)
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        for alpha in ALPHAS:
            records = sorted([row for row in rows if row["alpha"] == alpha], key=lambda row: row["L"])
            matches = bracket(records)
            if matches is None:
                if label == "report":
                    raise ValueError("full B does not give a 95% recall bracket for alpha " + str(alpha))
                continue
            grid.setdefault(str(alpha), set()).update([matches[0]["L"], matches[1]["L"]])
    return {alpha: sorted(depths) for alpha, depths in grid.items()}


def old_fingerprints(args, name, rounds=1):
    expected = {}
    for path in args.campaign.glob("static-" + name + "-paired-r" + str(rounds) + "*-accepted.json"):
        src = args.campaign / read(path)["raw"]
        for line in src.read_text().splitlines():
            rec = json.loads(line)
            key = str(rec["alpha"]), rec["L"]
            expected[key] = rec["result_hash"]
    return expected


def measure_case(args, case, image, grid, report, round_no, mappings):
    disk_guard(args)
    stem = "{}-r{}".format(case, round_no)
    plan = args.output / (stem + ".plan")
    query_jobs(plan, report, grid)
    raw = measured(args, image, plan, "static-" + stem, case_flags(image, case, mappings), 0, 10)
    rows = query_rows(raw, grid)
    expected = old_fingerprints(args, case)
    if expected and not (set(rows) & set(expected)):
        raise ValueError("no common query fingerprints with the archive")
    for key in set(rows) & set(expected):
        if rows[key]["result_hash"] != expected[key]:
            raise ValueError("retimed search changed query results: " + str((case, key)))
    matched = {}
    for a, depths in grid.items():
        pair = bracket([rows[a, L] for L in depths])
        if pair is None:
            raise ValueError("retiming lost the frozen 95% bracket: " + str((case, a)))
        lo, hi, t = pair
        fields = {f: lo[f] * (1 - t) + hi[f] * t for f in ("mean_us", "p99_us", "qps")}
        fields.update({f: lo[f] / lo["queries"] * (1 - t) + hi[f] / hi["queries"] * t
                       for f in ("pq_read_pages", "topology_read_pages", "coordinates_read_pages")})
        bounds = [dict(L=x["L"], begin=x["query_monotonic_begin"], end=x["query_monotonic_end"],
                       recall=x["recall"], device_reads=x["device_reads"]) for x in (lo, hi)]
        matched[a] = dict(fields, bounds=bounds, source=raw.name)
    return matched


def summaries(results):
    aggregate = {}
    for name, rows in results.items():
        aggregate[name] = {}
        for a in rows[0]:
            cells = [r[a] for r in rows]
            fields = {key: statistics.median(r[key] for r in cells)
                      for key in ("mean_us", "p99_us", "qps", "pq_read_pages",
                                  "topology_read_pages", "coordinates_read_pages")}
            latencies = [r["mean_us"] for r in cells]
            spread = (max(latencies) - min(latencies)) / fields["mean_us"]
            aggregate[name][a] = dict(fields, min_us=min(latencies), max_us=max(latencies),
                                      range_fraction=spread, rounds=len(rows), repeat_us=latencies)
    return aggregate


def run(args):
    if read(args.output / "dram-status.json")["state"] != "DRAM_COMPLETE":
        raise ValueError("the read-only and first-batch DRAM stages must finish before SSD timing")
    if args.rebuild and read(args.output / "coordinate-segment-gate.json")["driver"] != digest(args.driver):
        raise ValueError("coordinate segment gate was run with a different driver")
    write(args.output, "ssd-status", dict(state="STAGING_SAME_WINDOW"))
    images, mappings = stage(args)
    grid = read(args.campaign / "insert-main-grid.json")
    report = args.campaign / "inputs/insert-report-05"
    if args.rebuild:
        grid["full-B"] = select_rebuild_grid(args, images["full-B"], case_flags(images["full-B"], "full-B", mappings),
                                             report, args.campaign / "inputs/insert-tune-05")
    write(args.output, "retest-grids", grid)
    # Stage before the shared ten-minute settle. The grid preparation above
    # loads DRAM and also finishes any input reads before settling.
    with monitoring(args):
        write(args.output, "ssd-status", dict(state="SETTLING", seconds=600))
        time.sleep(600)
        results = {case: [] for case in images}
        names = list(results)
        rounds = 3
        r = 0
        while r < rounds:
            i = r % len(names)
            for case in names[i:] + names[:i]:
                write(args.output, "ssd-status", dict(state="MEASURING", case=case, round=r + 1, rounds=rounds))
                result = measure_case(args, case, images[case], grid[case], report, r + 1, mappings)
                results[case].append(result)
                write(args.output, "retest-progress", results)
            r += 1
            if r == 3:
                three = summaries(results)
                write(args.output, "retest-first-three", three)
                if any(row["range_fraction"] > .10 for cells in three.values() for row in cells.values()):
                    rounds = 5
        write(args.output, "retest-final", summaries(results))
        write(args.output, "ssd-status", dict(state="COMPLETE", rounds=rounds))
    if args.stage.name == "pq-update-laion-full-retest-20261201" and args.stage.parent == Path("/mnt/nvme3/wz"):
        shutil.rmtree(str(args.stage))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "campaign", "coordinates", "driver", "stage", "small_fixture"):
        p.add_argument(name, type=Path)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--segment-check", action="store_true")
    args = p.parse_args()
    try:
        if args.segment_check:
            verify_segment_reader(args)
        else:
            run(args)
    except Exception as exc:
        write(args.output, "ssd-status", dict(state="STOPPED", reason=str(exc)))
        raise
