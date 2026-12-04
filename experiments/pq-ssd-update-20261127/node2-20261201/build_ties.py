"""Build a query-only trace variant of the already validated node2 driver."""
import os
from pathlib import Path
import shlex
import subprocess
import sys


def replace(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError(f"query trace anchor is ambiguous: {before}")
    return text.replace(before, after)


def main(root):
    flags = shlex.split((root / "gate/compile.command").read_text())
    source = next(Path(arg) for arg in flags if arg.endswith("/dram_driver.cpp"))
    text = source.read_text()
    start = text.index("  double ssd_query(")
    end = text.index("    return recall;", start)
    kernel = text[start:end]
    kernel = replace(kernel, "    std::vector<uint64_t> fingerprints(x.n);",
                     "    std::vector<uint64_t> fingerprints(x.n), returned_tags(size_t(x.n) * 10);")
    kernel = replace(kernel, "          for (const auto &result : results) {",
                     "          size_t rank = 0;\n          for (const auto &result : results) {\n"
                     "            returned_tags[size_t(i) * 10 + rank++] = result.tag;")
    kernel = replace(kernel, "    if (minimum_legal_depth)", """    report << ",\\"returned_tags\\":[";
    for (size_t i = 0; i < returned_tags.size(); ++i)
      report << (i ? "," : "") << returned_tags[i];
    report << ']';
    if (minimum_legal_depth)""")
    trace = root / "analysis/recall-trace-driver.cpp"
    trace.write_text(text[:start] + kernel + text[end:])
    target = root / "analysis/recall-trace-driver"
    flags = [str(trace) if arg == str(source) else str(target) if arg == str(root / "diagnostic-driver") else arg
             for arg in flags[3:]]
    if flags[0] != "g++":
        raise RuntimeError("unexpected compiler invocation")
    with (root / "analysis/recall-trace-compile.log").open("w") as log:
        subprocess.run(flags, env=os.environ, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
