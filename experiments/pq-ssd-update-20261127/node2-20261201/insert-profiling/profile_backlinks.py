"""Measure per-branch coordinate requests and full-degree rows in one frozen batch."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import profile
from prepare_smoke import digest
from run_smoke import write
import run_steady_quality as steady


def load(path):
    return json.loads(path.read_text())


def validate(trace, backlinks, optimistic_retries=0):
    stage = trace["stages"]["backlink"]
    rows = backlinks["outcomes"]
    reads = sum(row["coordinate_reads"] for row in rows.values())
    attempts = sum(row["attempts"] for row in rows.values())
    # A singleton backlink row is evaluated before compare_write validates
    # the version. The stage's edit hook runs only after a successful check.
    uncommitted_attempts = attempts - stage["edit_requests"][0]
    if reads != stage["reads"][1] or not 0 <= uncommitted_attempts <= optimistic_retries:
        raise RuntimeError("branch counts differ from the stage trace and retry bound")
    if backlinks["distinct_coordinate_pages"] > reads:
        raise RuntimeError("invalid backlink coordinate page cardinality")
    return uncommitted_attempts


def main(campaign, out, binary, method):
    args = SimpleNamespace(output=out, driver=binary)
    steady.BIND[:] = ["numactl", f"--physcpubind={profile.CPUSET}", "--membind=0"]
    steady.state(args, "PREFLIGHT")
    profile.preflight(campaign, out, binary)
    for fixture_method in profile.METHODS:
        fixture = out / ("small-" + fixture_method)
        validate(load(fixture / "insert-1.json"), load(fixture / "backlinks-1.json"))

    inputs = campaign / "inputs"
    initial = inputs / "initial"
    verified = load(inputs / "input-identity.json")
    for name in ("x-01.bin", "y-01.bin"):
        if digest(inputs / name) != verified["truth_and_inserts"][name]:
            raise RuntimeError(f"frozen batch changed: {name}")
    for name, key in (("coordinates.pages", "initial_coordinates"), ("graph.pages", "initial_graph")):
        if digest(initial / name) != verified[key]:
            raise RuntimeError(f"frozen graph changed: {name}")

    count(args, inputs, method)


def count(args, inputs, method):
    os.environ["HVS_INSERT_IO_TRACE_DIR"] = str(args.output)
    steady.state(args, "COUNTING", points=profile.POINTS, method=method)
    ops = [f"1 insert {inputs}/x-01.bin {inputs}/y-01.bin", f"1 audit {profile.BASE + profile.POINTS} -"]
    steady.run_driver(args, method, inputs / "initial", ops, profile.CAPACITY)
    validate_completed(args, method)


def validate_completed(args, method):
    out = args.output
    cmd = json.loads((out / (method + ".log")).read_text().splitlines()[0])
    if ("--deferred-backlinks" in cmd) != (method == "G3-final"):
        raise RuntimeError("run command disagrees with the requested backlink policy")
    raw = steady.rows(out / (method + ".jsonl"))
    insert, = [event for event in raw if event["phase"] == "insert"]
    zero, = [event for event in raw if event["phase"] == "zero_delta"]
    audit, = [event for event in raw if event["phase"] == "quality_audit"]
    trace = load(out / "insert-1.json")
    detail = load(out / "backlinks-1.json")
    profile.check_count(insert, trace)
    retries = validate(trace, detail, insert["optimistic_retries"])
    if zero["new_zero_indegree"] or (method == "G3-final" and not audit["incoming_checked"]):
        raise RuntimeError("structural gate failed or branch counts include retried transactions")
    prune = [value for key, value in detail["outcomes"].items() if key.endswith("_prune")]
    if sum(p["attempts"] for p in prune) != insert["backlink_prune_calls"]:
        raise RuntimeError("native prune count differs from measured prune branches")
    if sum(p["coordinate_reads"] for p in prune) != insert["backlink_coordinates_read_pages"]:
        raise RuntimeError("native prune coordinate reads differ from measured prune branches")
    write(out, "backlink-results", dict(points=insert["points"], detail=detail, audit=audit,
                                       stages=trace["stages"],
                                       backlink_attempts_before_retry=retries,
                                       batch_optimistic_retries=insert["optimistic_retries"],
                                       prune_coordinate_overlay_reads=insert["backlink_coordinates_overlay_reads"],
                                       peak_rss_kib=insert["peak_rss_kib_process"]))
    steady.state(args, "COMPLETE")


if __name__ == "__main__":
    recheck = sys.argv[1] == "--validate-existing"
    o = Path(sys.argv[2])
    try:
        if recheck:
            validate_completed(SimpleNamespace(output=o), sys.argv[3] if len(sys.argv) > 3 else "G3-final")
        else:
            main(Path(sys.argv[1]), o, Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "G3-final")
    except Exception as error:
        steady.state(SimpleNamespace(output=o), "STOPPED", error=str(error))
        raise
