"""Freeze the archived inputs, exercise compatibility, and sweep deletion precision in DRAM."""

import argparse
import json
import os
from pathlib import Path
import struct

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_laion2m_paper import policy
from run_laion2m_pq_round2 import bracket, command
from run_laion2m_pq_round5 import metadata
from run_laion_full_paper import storage_flags
from run_smoke import execute, write


CASES = {"G1": "deg", "ACAR10": "acar:10", "ACAR20": "acar:20",
         "ACAR30": "acar:30", "ACAR45": "acar:45", "DEG": "deg"}
VOLUMES = {"full": 10_642_155, "2M": 2_000_000}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def state(args, name, **rest):
    write(args.output, args.mode + "-status", dict(state=name, **rest))


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError("frozen input hash changed: " + str(path))
    return path


def bind_files(target, files):
    target.mkdir(exist_ok=True)
    for name, source in files.items():
        link = target / name
        if not source.is_file():
            raise ValueError("required archive is missing: " + str(source))
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise ValueError("frozen image link changed: " + str(link))
        else:
            link.symlink_to(source)


def full_inputs(args):
    base = args.full / "inputs"
    image = base / "full"
    manifest = load(args.full / "STAGE1-MANIFEST.json")["artifacts"]
    for name, expected in load(image / "identity.json")["hashes"].items():
        verify(image / name, expected)
    coords = verify(args.full_coordinates, manifest["shared/xy.pages"]["sha256"])
    ids = verify(base / "delete-01.bin", load(base / "trajectory.json")["sha256"]["delete-01.bin"])
    truth = args.diagnosis / "first-delete-truth"
    for a, row in load(truth / "truth.json").items():
        verify(truth / ("gt-" + a + ".bin"), row["sha256"])
    for name in ("x.bin", "y.bin"):
        verify(truth / name, digest(base / "delete-report-01" / name))
    files = {name: image / name for name in ("graph.pages", "index.meta", "pq.pages", "positions.u32",
                                             "centers.bin", "center.sum", "emb_pq_pivots.bin", "loc_pq_pivots.bin")}
    files["coordinates.pages"] = coords
    return files, ids, truth


def two_million_inputs(args):
    p = args.two / "measurements"
    f = p / "pq-update-round5-20261129"
    identity = load(f / "delete-dense/identity.json")
    frozen = load(f / "inputs.json")
    r2 = load(p / "laion2m-paper-20261130-r2/manifest.json")
    root = args.two / "delete-initial/off"
    shared = args.two / "shared"
    centers = args.output / "2M-centers.bin"
    source_center = verify(f / "seed-delete.sum", frozen["seed-delete.sum"]["sha256"])
    header = source_center.read_bytes()
    dim, count, initial_frontier = struct.unpack_from("<III", header)
    if (dim, count, initial_frontier, len(header)) != (1024, 2_000_000, 0, 8204):
        raise ValueError("invalid archived 2M center checkpoint")
    center = (np.frombuffer(header[12:], dtype="<f8") / count).astype("<f4").reshape((1, dim))
    write_matrix(centers, center)
    truth = args.two / "ground-truth/delete-020000"
    for name, expected in r2["truth"]["delete-020000"].items():
        verify(truth / name, expected)
    ids = verify(f / "delete-01-0.bin", r2["samples"]["delete-01-0.bin"])
    files = {
        "graph.pages": verify(root / "graph.pages", identity["topology_sha256"]),
        "index.meta": root / "index.meta",
        "coordinates.pages": verify(shared / "xy.pages", frozen["seed-delete.sum"]["coordinates_sha256"]),
        "pq.pages": verify(f / "delete-dense/pq.pages", identity["reordered_pq_sha256"]),
        "positions.u32": verify(f / "delete-dense/positions.u32", identity["mapping_sha256"]),
        "centers.bin": centers,
        "center.sum": source_center,
    }
    for name in ("emb_pq_pivots.bin", "loc_pq_pivots.bin"):
        files[name] = shared / name
    return files, ids, truth


def prepare(args):
    prepared = {}
    for scale, loader in (("2M", two_million_inputs), ("full", full_inputs)):
        state(args, "VERIFYING", dataset=scale)
        files, ids, truth = loader(args)
        image = args.output / ("initial-" + scale)
        bind_files(image, files)
        n = metadata(image)[0]
        if n != VOLUMES[scale] or matrix(ids, "<u4").size != n // 100:
            raise ValueError("wrong frozen dataset size or first deletion count")
        prepared[scale] = dict(image=str(image), truth=str(truth), ids=str(ids), points=n)
    write(args.output, "inputs", prepared)
    state(args, "COMPLETE")


def flags(image, case, points, explicit=True, interval_profile=False):
    group = "G1" if case == "G1" else "G3"
    opts = storage_flags(image, "delete") + policy("delete", group, "no-shortlist")
    opts += ["--max-points", points]
    if group == "G3":
        opts += ["--repair-expand-deleted-only"]
    if explicit:
        opts += ["--delete-repair", "fresh" if group == "G1" else "active",
                 "--delete-interval", CASES[case]]
    if interval_profile:
        opts += ["--repair-interval-profile"]
    return opts


def replay(args, name, image, jobs, opts, angle, driver=None):
    plan = args.output / (name + ".plan")
    target = args.output / (name + ".jsonl")
    plan.write_text(jobs, encoding="ascii")
    replay_args = argparse.Namespace(driver=driver or args.driver)
    execute(args.output / (name + ".log"), command(replay_args, image, plan, target, opts, angle, device="-"), os.environ)
    return raw(target)


def compatibility(args):
    image = args.output / "small-initial"
    small = args.full / "pilot-inputs/initial"
    files = {name: small / name for name in ("graph.pages", "index.meta", "pq.pages", "positions.u32",
                                            "centers.bin", "center.sum", "emb_pq_pivots.bin", "loc_pq_pivots.bin")}
    files["coordinates.pages"] = args.small / "initial/coordinates.pages"
    bind_files(image, files)
    ids = args.small / "delete.bin"
    n = metadata(image)[0]
    cohort = args.small / "live-query-original-ids"
    jobs = "1 delete {} -\n1 audit {} -\n1 query {} 100 0.5\n".format(
        ids, n - matrix(ids, "<u4").size, cohort)
    proof = {}
    for case in ("G1", "ACAR10", "DEG"):
        variants = ("legacy", "explicit") if case != "DEG" else ("explicit",)
        for mode in variants:
            name = "gate-" + case + "-" + mode
            folder = args.output / (name + "-export")
            rows = replay(args, name, image, jobs,
                          flags(image, case, n, mode == "explicit") +
                          ["--dram", "--steady-quality", "--dram-export", folder],
                          0 if case == "G1" else 10,
                          args.full / "steady-driver" if mode == "legacy" else args.driver)
            audit = next(r for r in rows if r["phase"] == "quality_audit")
            q = next(r for r in rows if r["phase"] == "query")
            proof[(case, mode)] = dict(graph=digest(folder / "graph.pages"), search=q["result_hash"],
                                       incoming=audit["incoming_checked"], edges=audit["edges"])
        base = proof[(case, "explicit")]
        if base["incoming"] != (case != "G1"):
            raise ValueError("delete incidence table does not follow its switch")
        if case != "DEG" and base != proof[(case, "legacy")]:
            raise ValueError("explicit options changed frozen behavior: " + case)
    if proof["ACAR10", "explicit"]["graph"] == proof["DEG", "explicit"]["graph"]:
        raise ValueError("the independent precision switch did not exercise a changed topology")
    write(args.output, "compatibility-gate", dict(state="PASSED",
          records={"/".join(k): v for k, v in proof.items()}, driver=digest(args.driver)))
    state(args, "COMPLETE")


def summarize(rows):
    phases = {r["phase"]: r for r in rows if r["phase"] != "query"}
    update, audit = phases["delete"], phases["quality_audit"]
    n = update["repair_nodes"]
    samples = update["repair_interval_samples"]
    if not (samples and n and audit["edges"]):
        raise ValueError("no repair interval sample or audited edge")
    matched = {}
    for alpha in ALPHAS:
        scans = sorted((r for r in rows if r["phase"] == "query" and r["alpha"] == alpha), key=lambda r: r["L"])
        bounds = bracket(scans)
        if bounds is None:
            matched[str(alpha)] = dict(status="unbracketed", L=scans[-1]["L"], recall=scans[-1]["recall"])
            continue
        lo, hi, ratio = bounds
        pages = [r["pq_read_pages"] / r["queries"] for r in (lo, hi)]
        matched[str(alpha)] = dict(status="ok", L=lo["L"] * (1 - ratio) + hi["L"] * ratio,
                                  pq_pages=pages[0] * (1 - ratio) + pages[1] * ratio,
                                  bracket=[lo["L"], hi["L"]], recall=[lo["recall"], hi["recall"]])
    totals = [sum(t["distance_pairs"][i] for t in update["repair_tiers"]) for i in range(2)]
    return dict(width_pct=audit["interval_width_sum"] / audit["edges"],
                interval_us=update["repair_interval_sample_ns"] / samples / 1000,
                prune_inclusive_us=update["interval_ns"] / n / 1000,
                source_distances_per_repair=totals[0] / n, peer_distances_per_repair=totals[1] / n,
                interval_solves_per_repair=sum(t["range_counts"][1] for t in update["repair_tiers"]) / n,
                repair_nodes=n, interval_samples=samples, audit=audit, queries=matched)


def sweep(args):
    source = load(args.output / "inputs.json")[args.mode]
    trace, cohort, image = (Path(source[k]) for k in ("ids", "truth", "image"))
    n = source["points"]
    take = matrix(trace, "<u4").size
    jobs = "1 delete {} -\n1 audit {} -\n".format(trace, n - take)
    jobs += "".join("1 query95 {} {}\n".format(cohort, a) for a in reversed(ALPHAS))
    summary = {}
    for case in CASES:
        name = args.mode + "-" + case
        destination = args.output / (name + "-result.json")
        if destination.exists():
            summary[case] = load(destination)
            continue
        state(args, "RUNNING", case=case)
        rows = replay(args, name, image, jobs, flags(image, case, n, interval_profile=True) +
                      ["--dram", "--steady-quality"], 0 if case == "G1" else 10)
        result = summarize(rows)
        if result["audit"]["incoming_checked"] != (case != "G1") or result["audit"]["live"] != n - take:
            raise ValueError("repair method or live points changed")
        if summary and result["repair_nodes"] != summary["G1"]["repair_nodes"]:
            raise ValueError("variant changed the first batch repair set size")
        write(args.output, name + "-result", result)
        summary[case] = result
    write(args.output, args.mode + "-quality", summary)
    state(args, "COMPLETE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "full", "full_coordinates", "two", "diagnosis", "small", "driver"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("prepare", "gate", "2M", "full"))
    args = p.parse_args()
    try:
        if args.mode == "prepare":
            prepare(args)
        elif args.mode == "gate":
            compatibility(args)
        else:
            sweep(args)
    except Exception as exc:
        state(args, "STOPPED", reason=str(exc))
        raise
