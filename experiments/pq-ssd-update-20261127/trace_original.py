"""Record the inputs and output of each original ACTIVE insertion prune."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from prepare_smoke import digest
from run_smoke import execute

HOOK = """
    if (type == 8) {
      const char *trace_path = std::getenv("HVS_ACTIVE_PRUNE_TRACE");
      if (trace_path) {
        static std::ofstream trace(trace_path);
        if (!trace) throw std::runtime_error("write ACTIVE prune trace");
        trace << std::setprecision(9) << insert_node->GetId() << ' ' << index->ef_construction_
              << ' ' << original_pool.size();
        for (const auto &p : original_pool)
          trace << ' ' << p.id_ << ' ' << p.emb_distance_ << ' ' << p.geo_distance_;
        trace << ' ' << result.size();
        for (const auto &e : result) {
          trace << ' ' << e.id_ << ' ' << e.available_range.size();
          for (auto r : e.available_range) trace << ' ' << r.first << ' ' << r.second;
        }
        trace << '\\n';
      }
    }
"""


def run(root, out, case):
    matched = case / "matched-small"
    source = root / "src/component_update.cpp"
    library = root / "build/src/libSTKQ.a"
    identity = json.loads((matched / "original-identity.json").read_text())
    if digest(library) != identity["library_sha256"]:
        raise RuntimeError("original library no longer matches exported graph")
    code = source.read_text(encoding="utf-8")
    anchor = "    std::vector<Index::DEGNeighbor> result;\n    if (type == 8)\n      a->DEG2NeighborOPT(insert_node"
    if code.count(anchor) != 1:
        raise RuntimeError("original new-point pruning entry changed")
    code = code.replace(anchor, "    const auto original_pool = pool;\n" + anchor)
    anchor = "    for (size_t j = 0; j < result.size(); j++)"
    first = code.index(anchor, code.index("const auto original_pool = pool;"))
    code = code[:first] + HOOK + code[first:]
    copy = out / "component_update_trace.cpp"
    copy.write_text("#include <cstdlib>\n#include <fstream>\n#include <iomanip>\n" + code, encoding="utf-8")
    flag_file = root / "build/src/CMakeFiles/STKQ.dir/flags.make"
    command = ["g++-11"]
    import shlex
    for line in flag_file.read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            command.extend(shlex.split(line.split("=", 1)[1]))
    driver = out / "original-trace"
    env = dict(os.environ, LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    execute(out / "original-trace-compile.log", [*command, "-rdynamic", matched / "active-insert-export.cpp",
                copy, library, "-ltbb", "-o", driver], env)
    trace, graph = out / "original-prune.txt", out / "original-final.legacy"
    inputs, fixture = case / "legacy-inputs", case / "small"
    env.update(HVS_ACTIVE_EXPORT_GRAPH=str(graph), HVS_ACTIVE_PRUNE_TRACE=str(trace))
    execute(out / "original-trace-run.log", ["nice", "-n", 10, "numactl", "--physcpubind=56-59", "--membind=2",
                driver, fixture / "compact.legacy", inputs / "x.fvecs", inputs / "y.fvecs", fixture / "insert.ids",
                inputs / "gt-before-0.1.ivecs", inputs / "gt-0.1.ivecs", 200, 40, 1, 0, 8, 100, 10, 10,
                inputs / "alpha-0.1.fvecs", inputs / "query-x.fvecs", inputs / "query-y.fvecs"], env)
    if digest(graph) != identity["graph_sha256"]:
        raise RuntimeError("tracing changed the original final graph")
    rows = [line.split() for line in trace.read_text().splitlines()]
    if [int(row[0]) for row in rows] != list(range(5000, 6000)):
        raise RuntimeError("unexpected original insertion order")
    counts = [int(row[2]) for row in rows]
    proof = dict(L=sorted({int(row[1]) for row in rows}), counts=counts, mean=sum(counts)/len(counts),
                 minimum=min(counts), maximum=max(counts), trace_sha256=digest(trace),
                 source_sha256=digest(source), library_sha256=digest(library), final_graph_sha256=digest(graph))
    (out / "original-trace-identity.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    run(*(Path(path) for path in sys.argv[1:]))
