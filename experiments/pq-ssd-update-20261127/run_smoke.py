"""Run the node3 Laion 10K original ACTIVE gate. Stop on the first failed gate."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix


L = 100


def write(root, name, data):
    path = root / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def execute(log, args, env):
    with log.open("w") as out:
        args = list(map(str, args))
        print(json.dumps(args), file=out, flush=True)
        subprocess.run(args, check=True, stdout=out, stderr=subprocess.STDOUT, env=env)


def original_matrix(source, target, dtype):
    values = matrix(source, dtype)
    packed = np.empty((values.shape[0], values.shape[1] + 1), dtype="<u4")
    packed[:, 0] = values.shape[1]
    packed[:, 1:] = values.view("<u4")
    packed.tofile(target)
    replay = np.memmap(target, dtype="<u4", mode="r", shape=packed.shape)
    if not (replay[:, 0] == values.shape[1]).all() or not np.array_equal(replay[:, 1:], values.view("<u4")):
        raise RuntimeError(f"original input conversion changed records: {source}")
    return target


def run(args):
    d, f = args.output, args.fixture
    checkpoint = json.loads((f / "identity.json").read_text())
    if checkpoint["nodes"] != 10_000:
        raise RuntimeError("unexpected Laion 10K test identity")
    for name, expected in checkpoint["files"].items():
        if digest(f / name) != expected:
            raise RuntimeError(f"changed small fixture: {name}")
    env = dict(os.environ, LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    bind = ["nice", "-n", "10", "numactl", "--physcpubind=56-59", "--membind=2"]
    binary = args.output / "dram-driver"
    report = f / "report"
    active = d / "active-insert.json"
    if not active.exists():
        write(d, "status", dict(state="ACTIVE_INSERT_SMALL_STRUCTURE_AND_IO"))
        execute(d / "active-insert.log", [*bind, binary, f / "compact", 10, 0, 0, "-", "insert",
                f / "insert-x.bin", f / "insert-y.bin", report, L, active, "-", 1, 1], env)
    port = json.loads(active.read_text())
    if port["points"] != 1000 or len(port["query"]) != len(ALPHAS):
        raise RuntimeError("unexpected port result")
    write(d, "status", dict(state="ACTIVE_ORIGINAL_SAME_L"))
    original = args.active / "build/test/insert"
    original_digest = digest(original)
    original_inputs = d / "legacy-inputs"
    original_inputs.mkdir(exist_ok=True)
    bx, by = [original_matrix(f / (axis + ".bin"), original_inputs / (axis + ".fvecs"), "<f4")
              for axis in ("x", "y")]
    qx, qy = [original_matrix(report / (axis + ".bin"), original_inputs / ("query-" + axis + ".fvecs"), "<f4")
              for axis in ("x", "y")]
    results = []
    for alpha, got in zip(ALPHAS, port["query"]):
        log = d / f"original-a{alpha}.log"
        before, after = [original_matrix(report / (name + ".bin"), original_inputs / (name + ".ivecs"), "<u4")
                         for name in (f"gt-before-{alpha}", f"gt-{alpha}")]
        weight = original_matrix(report / f"alpha-{alpha}.bin", original_inputs / f"alpha-{alpha}.fvecs", "<f4")
        execute(log, [*bind, original, f / "compact.legacy", bx, by, f / "insert.ids",
                before, after, 200, 40, 1, 0, 8, L, 10, 10, weight, qx, qy], env)
        rows = re.findall(r"10 NN accuracy:\s*([0-9.eE+-]+)", log.read_text(encoding="utf-8", errors="replace"))
        if len(rows) != 2:
            raise RuntimeError(f"expected two original Recall@10 checkpoints at alpha {alpha}")
        reference = float(rows[-1])
        results.append(dict(alpha=alpha, L=L, original=reference, port=got["recall"],
                            absolute_pp=100 * abs(got["recall"] - reference)))
    write(d, "same-L-recall", dict(results=results, original_binary_sha256=original_digest,
                                   fixture_sha256=digest(f / "identity.json"), driver_sha256=digest(binary)))
    if any(row["absolute_pp"] > 1 for row in results):
        write(d, "status", dict(state="STOPPED_ACTIVE_SAME_L_RECALL", limit_pp=1, results=results))
        raise RuntimeError("ACTIVE original comparison exceeds the 1 pp gate")
    write(d, "status", dict(state="ACTIVE_SMALL_INSERT_GATE_PASSED", results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for p in ("fixture", "output", "active"):
        parser.add_argument(p, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        p = args.output / "status.json"
        if not p.exists() or not json.loads(p.read_text()).get("state", "").startswith("STOPPED_"):
            write(args.output, "status", dict(state="STOPPED_SMALL_GATE", reason=str(error)))
        raise
