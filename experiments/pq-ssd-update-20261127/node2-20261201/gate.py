"""Compare isolated node2 and node3 executables at identical search and update settings."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized_rows(path):
    fields = ("batch", "phase", "alpha", "L", "result_hash", "recall",
              "live", "allocated", "edges", "unreachable_live", "zero_indegree_live",
              "incoming_checked", "interval_width_sum", "stale_edges", "new_zero_indegree")
    return [{field: row[field] for field in fields if field in row}
            for row in map(json.loads, path.read_text().splitlines())
            if row["phase"] in ("query", "quality_audit", "zero_delta")]


def replay(base_command, binary, output, plan, original, method):
    raw = output / "results.jsonl"
    image = output / "image"
    substitutions = {
        base_command[3]: str(binary), str(original / (method + ".plan")): str(plan),
        str(original / (method + ".jsonl")): str(raw),
        str(original / (method + "-image")): str(image),
    }
    command = [substitutions.get(arg, arg) for arg in base_command]
    output.mkdir(parents=True)
    with (output / "replay.log").open("w") as log:
        print(json.dumps(command), file=log, flush=True)
        subprocess.run(command, env=os.environ, stdout=log, stderr=subprocess.STDOUT, check=True)
    files = {path.name: digest(path) for path in sorted(image.iterdir()) if path.is_file()}
    files["results.jsonl.meta"] = digest(raw.with_suffix(".jsonl.meta"))
    return files, normalized_rows(raw)


def run(root):
    preflight = root.parent / "node2-preflight-20261201/pilot"
    archive = Path.home() / "node3-pmem-backup-20261201/data"
    node3_root = archive / "pmem0/wz-pq-laion-interval-precision-20261201"
    node3_binary = node3_root / "diagnostic-driver"
    archived_sha = json.loads((node3_root / "compatibility-gate.json").read_text())["driver"]
    if digest(node3_binary) != archived_sha:
        raise RuntimeError("archived node3 driver identity mismatch")
    driver = root / "diagnostic-driver"
    gate = root / "gate/one-thread"
    gate.mkdir()
    outputs = {}
    for method in ("G1", "G3-final"):
        base = json.loads((preflight / (method + ".log")).open().readline())
        source_plan = (preflight / (method + ".plan")).read_text().splitlines()
        if any(base[base.index(flag) + 1] != "1"
               for flag in ("--insert-threads", "--merge-threads", "--query-threads")):
            raise RuntimeError("parity builds require identical one-thread settings")
        checkpoints = ("insert", "delete") if method == "G1" else ("insert", "delete", "refresh", "repack")
        for checkpoint in (*checkpoints, "final-with-queries"):
            target = gate / method / checkpoint
            target.mkdir(parents=True)
            plan = target / "frozen.plan"
            if checkpoint == "final-with-queries":
                steps = source_plan
            else:
                end = next(i for i, step in enumerate(source_plan) if step.split()[1] == checkpoint)
                steps = source_plan[:end+1]
            plan.write_text("\n".join(steps) + "\n")
            before, after = (replay(base, binary, target / name, plan, preflight, method)
                             for name, binary in (("node3-binary", node3_binary), ("node2-native", driver)))
            if not before[0] or len(before[0]) < 5:
                raise RuntimeError("exported state is incomplete")
            mismatches = [name for name in sorted(before[0].keys() | after[0].keys())
                          if before[0].get(name) != after[0].get(name)]
            outputs[method + "/" + checkpoint] = dict(files=after[0], file_mismatches=mismatches,
                audits_and_queries_equal=before[1] == after[1],
                query_fingerprints=sum("result_hash" in row for row in after[1]))
    passed = all(not item["file_mismatches"] and item["audits_and_queries_equal"] for item in outputs.values())
    proof = dict(passed=passed, node2_driver=digest(driver), node3_driver=archived_sha, results=outputs)
    (root / "gate/parity.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(dict(passed=passed, checkpoints=len(outputs),
          final_query_fingerprints={key: item["query_fingerprints"] for key, item in outputs.items()
                                    if key.endswith("final-with-queries")},
          mismatches={key: item for key, item in outputs.items()
                      if item["file_mismatches"] or not item["audits_and_queries_equal"]}), indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True))
