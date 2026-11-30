"""Build an isolated export-enabled wrapper around the original ACTIVE driver."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex

from prepare_smoke import digest
from run_smoke import L, execute


def run(args):
    out = args.output
    out.mkdir(exist_ok=True)
    root = args.original
    case = args.fixture
    source = root / "test/insert.cpp"
    scratch = out / "active-insert-export.cpp"
    text = source.read_text(encoding="utf-8")
    marker = "    // builder.save_graph("
    if text.count(marker) != 1:
        raise RuntimeError("original export hook changed")
    scratch.write_text(text.replace(marker, """    const char *export_path = std::getenv("HVS_ACTIVE_EXPORT_GRAPH");
    if (export_path)
        builder.save_graph(stkq::TYPE::INDEX_DEG, const_cast<char *>(export_path));

""" + marker), encoding="utf-8")
    flags_file = root / "build/test/CMakeFiles/insert.dir/flags.make"
    flags = []
    for line in flags_file.read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            flags.extend(shlex.split(line.split("=", 1)[1]))
    compiled = out / "active-insert-export"
    lib = root / "build/src/libSTKQ.a"
    env = dict(os.environ, LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    execute(out / "build-original-export.log", ["g++-11", *flags, "-rdynamic", scratch,
                lib, "-ltbb", "-o", compiled], env)
    graph = out / "original-final.legacy"
    env["HVS_ACTIVE_EXPORT_GRAPH"] = str(graph)
    legacy = args.legacy_inputs
    execute(out / "original-export.log", ["nice", "-n", 10, "numactl", "--physcpubind=56-59", "--membind=2",
                compiled, case / "compact.legacy", legacy / "x.fvecs", legacy / "y.fvecs", case / "insert.ids",
                legacy / "gt-before-0.1.ivecs", legacy / "gt-0.1.ivecs", 200, 40, 1, 0, 8, L, 10, 10,
                legacy / "alpha-0.1.fvecs", legacy / "query-x.fvecs", legacy / "query-y.fvecs"], env)
    recalls = re.findall(r"10 NN accuracy:\s*([0-9.eE+-]+)",
                         (out / "original-export.log").read_text(errors="replace"))
    prior = json.loads((args.legacy_inputs.parent / "same-L-recall.json").read_text())["results"][0]["original"]
    if len(recalls) != 2 or float(recalls[-1]) != prior or not graph.is_file():
        raise RuntimeError("export wrapper did not reproduce the original final alpha=0.1 checkpoint")
    identity = dict(graph_sha256=digest(graph), driver_sha256=digest(compiled),
                    original_source_sha256=digest(source), library_sha256=digest(lib),
                    final_recall_alpha01=float(recalls[-1]))
    (out / "original-identity.json").write_text(json.dumps(identity, indent=2), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for p in ("original", "fixture", "legacy_inputs", "output"):
        parser.add_argument(p, type=Path)
    run(parser.parse_args())
