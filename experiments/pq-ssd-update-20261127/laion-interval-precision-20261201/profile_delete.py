"""Profile the same 2,000-delete ACTIVE prefix on both NVMe3 dataset sizes."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess

from prepare_smoke import digest, matrix, write_matrix
from quality import flags, load, raw
from run_delete_bottleneck import bindings, cycle_category, run_with_smt_guard
from run_laion2m_paper import CPU, direct_copy
from run_laion2m_pq_round2 import SAMPLE, command
from run_laion_full_paper import SSD_COORDS, disk_guard
from run_smoke import write


DEVICE = Path("/sys/block/nvme3n1/stat")
POINTS = 2_000


def copy_image(args, source, target, coords):
    disk_guard(args, sum(p.stat().st_size for p in source.iterdir() if p.name != "coordinates.pages"))
    target.mkdir()
    for p in source.iterdir():
        if p.name != "coordinates.pages":
            if p.name in ("graph.pages", "pq.pages"):
                direct_copy(p, target / p.name, direct_dst=True)
            else:
                shutil.copyfile(p, target / p.name)
            if digest(p) != digest(target / p.name):
                raise ValueError("profile staging changed " + p.name)
    os.link(str(coords), str(target / "coordinates.pages"))


def cycles(path, record):
    phases = {
        "update": (record["update_start_ns"], record["update_end_ns"]),
        "repair": (record["repair_monotonic_begin_ns"], record["repair_monotonic_end_ns"]),
    }
    events = {key: Counter() for key in phases}
    categories = {key: Counter() for key in phases}
    symbols = {key: Counter() for key in phases}
    count = Counter()

    def sample(tick, weight, stack):
        if not weight:
            return
        symbol = stack[0].split(None, 1)[-1].rsplit(" (", 1)[0].split("+0x", 1)[0] if stack else "unknown"
        if any(x in symbol for x in ("repair_distance::", "exact_pair", "avx512")):
            bucket = "距离计算"
        else:
            bucket = cycle_category(stack)
        for key, (start, finish) in phases.items():
            if start <= tick <= finish:
                categories[key][bucket] += weight
                symbols[key][symbol] += weight
                events[key]["cycles"] += weight
                count[key] += 1

    proc = subprocess.Popen(["perf", "script", "--ns", "-i", str(path)], stdout=subprocess.PIPE,
                            universal_newlines=True, encoding="utf-8", errors="replace")
    weight, tick, stack = 0, 0, []
    for line in proc.stdout:
        if line[0:1].isspace() and line.strip():
            if weight:
                stack.append(line.strip())
            continue
        sample(tick, weight, stack)
        weight, stack = 0, []
        matched = SAMPLE.search(line)
        if matched:
            second, ns, weight = map(int, matched.groups())
            tick = second * 10**9 + ns
    sample(tick, weight, stack)
    if proc.wait() or any(count[key] == 0 for key in phases):
        raise ValueError("perf did not capture timed update and repair samples")
    return {key: dict(samples=count[key], categories=categories[key], top_symbols=symbols[key].most_common(22))
            for key in phases}


def run_case(args, scale, frozen):
    source = Path(frozen["image"])
    trace = args.output / ("profile-" + scale + "-ids.bin")
    write_matrix(trace, matrix(frozen["ids"], "<u4")[:POINTS])
    plan = args.output / ("profile-" + scale + ".plan")
    plan.write_text("1 delete {} -\n".format(trace))
    coords = SSD_COORDS
    if scale == "2M":
        coords = args.stage / "2M-readonly-coordinates.pages"
        disk_guard(args, (source / "coordinates.pages").stat().st_size)
        direct_copy(source / "coordinates.pages", coords, direct_dst=True)
    if digest(coords) != digest(source / "coordinates.pages"):
        raise ValueError("profile coordinates differ from the frozen images")
    physical, siblings = bindings(8)
    attempt = 0
    while True:
        attempt += 1
        label = "profile-{}-a{}".format(scale, attempt)
        image = args.stage / label
        target = args.output / (label + ".jsonl")
        perf_file = args.output / (label + ".perf.data")
        copy_image(args, source, image, coords)
        try:
            opts = flags(image, "ACAR10", frozen["points"]) + ["--repair-device-profile"]
            perf = ["perf", "record", "--clockid", "mono", "-e", "cycles:u", "-F", 97,
                    "--call-graph", "dwarf,8192", "-o", perf_file, "--"]
            def interval():
                row = raw(target)[0]
                return row["update_start_ns"] / 1e9, row["update_end_ns"] / 1e9
            busy = run_with_smt_guard(args, label, CPU + perf + command(
                args, image, plan, target, opts, 10, device=DEVICE), physical, siblings, timed_interval=interval)
            if busy > .10:
                continue
            update, audit = raw(target)
            if (update["phase"] != "delete" or update["points"] != POINTS or update["merge_threads"] != 8 or
                    not update["repair_device_reads"] or audit["phase"] != "audit"):
                raise ValueError("unexpected perf repair configuration")
            proof = dict(update=update, audit=audit, cycles=cycles(perf_file, update), sibling_peak=busy, trace=label)
            write(args.output, "profile-" + scale, proof)
            break
        finally:
            shutil.rmtree(str(image))
    if scale == "2M":
        coords.unlink()


def run(args):
    args.stage.mkdir(exist_ok=False)
    mount = subprocess.check_output(["findmnt", "-n", "-o", "SOURCE", "--target", str(args.stage)],
                                    universal_newlines=True).strip()
    if mount != "/dev/nvme3n1":
        raise ValueError("profiling must use NVMe3")
    if load(args.output / "compatibility-gate.json")["driver"] != digest(args.driver):
        raise ValueError("profiling driver differs from compatibility gate")
    scales = load(args.output / "inputs.json")
    for scale in ("2M", "full"):
        write(args.output, "profile-status", dict(state="RUNNING", scale=scale))
        if not (args.output / ("profile-" + scale + ".json")).is_file():
            run_case(args, scale, scales[scale])
    args.stage.rmdir()
    write(args.output, "profile-status", dict(state="COMPLETE"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "stage", "driver"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    try:
        run(args)
    except Exception as exc:
        write(args.output, "profile-status", dict(state="STOPPED", reason=str(exc)))
        raise
