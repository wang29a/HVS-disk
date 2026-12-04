"""Build a query trace observer and timed candidate probe from the frozen driver."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def replace(path, old, new):
    value = path.read_text()
    if value.count(old) != 1:
        raise RuntimeError(f"changed source anchor in {path.name}: {old}")
    path.write_text(value.replace(old,new))


def build(campaign, out):
    inputs = campaign/"analysis/insert-depth-20261202/sweep-build/src"
    src = out/"src"
    shutil.copytree(inputs,src)
    impl = src/"implementation"
    engine, driver = impl/"dual_update.cpp", src/"dram_driver.cpp"
    shutil.copyfile(Path(__file__).with_name("trace.h"),impl/"placement_trace.h")
    for path in (engine,driver):
        path.write_text('#include "placement_trace.h"\n'+path.read_text())
    hook = "  const uint8_t *DualUpdate::pq_code(uint32_t id, Context &context) {"
    replace(engine,hook,hook+"\n    placement_trace::code(id);")
    hook = "    auto selected = select(id, ids, true, context, {}, diagnosis ? diagnosis->new_edge_trace : nullptr);"
    replace(engine,hook,hook+"""
    if (placement_trace::directory) {
      uint32_t nearest = std::numeric_limits<uint32_t>::max();
      double distance = std::numeric_limits<double>::infinity();
      for (const auto &edge : selected) {
        const double sum = edge.distance.first + edge.distance.second;
        if (edge.id < initial_ && (sum < distance || (sum == distance && edge.id < nearest))) {
          nearest = edge.id;
          distance = sum;
        }
      }
      if (nearest == std::numeric_limits<uint32_t>::max())
        for (auto candidate : ids)
          if (candidate < initial_) {
            nearest = candidate;
            break;
          }
      placement_trace::anchor(id, nearest);
    }
""")
    hook = "          const auto results = index.search(x.row(i), y.row(i), weight, 10, depth, depth, local);"
    replace(driver,hook,"          placement_trace::begin();\n"+hook+
            "\n          placement_trace::finish(batch, std::lround(weight * 100), depth);")
    hook = "        for (uint32_t i = 0; i < x.n; ++i)\n          fingerprint = (fingerprint ^ index.probe_candidates"
    replace(driver,hook,"        const auto probe_start = std::chrono::steady_clock::now();\n"+hook)
    hook = '               << ",\\"result_hash\\":" << fingerprint;\n        stats(report, probe, options.pq_page_bytes);'
    replace(driver,hook,'               << ",\\"result_hash\\":" << fingerprint\n'
            '               << ",\\"seconds\\":" << std::chrono::duration<double>(std::chrono::steady_clock::now()-probe_start).count();\n'
            '        stats(report, probe, options.pq_page_bytes);')
    original = shlex.split((campaign/"gate/compile.command").read_text())
    frozen = next(Path(arg).parent for arg in original if arg.endswith("/dram_driver.cpp"))
    command = [arg.replace(str(frozen), str(src)) if arg != str(campaign/"diagnostic-driver") else str(out/"driver")
               for arg in original[3:]]
    with (out/"compile.log").open("w") as log:
        print(shlex.join(command),file=log,flush=True)
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    build(*map(Path,sys.argv[1:]))
