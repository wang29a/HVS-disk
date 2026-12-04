"""Build an isolated diagnostic-only copy of the frozen full-Laion executor."""

import argparse
from pathlib import Path
import shutil
import subprocess


def replace(source, old, new):
    text = source.read_text()
    if text.count(old) != 1:
        raise ValueError("diagnostic source anchor changed: " + str(source) + ": " + old)
    source.write_text(text.replace(old, new))


def setup(source, dest):
    impl = dest / "implementation"
    shutil.copytree(source / "implementation", impl)
    driver = dest / "dram_driver.cpp"
    shutil.copyfile(source / driver.name, driver)
    replace(impl / "update_store.h",
            "    uint64_t phase_ns[7]", """    uint64_t repair_origin[3][3] = {}, repair_output_degree[3][41] = {};
    uint64_t phase_ns[7]""")
    replace(impl / "update_store.cpp",
            "      repair_tier_nodes[i] += worker.repair_tier_nodes[i];",
            """      repair_tier_nodes[i] += worker.repair_tier_nodes[i];
      for (unsigned origin = 0; origin < 3; ++origin)
        repair_origin[i][origin] += worker.repair_origin[i][origin];
      for (unsigned degree = 0; degree <= 40; ++degree)
        repair_output_degree[i][degree] += worker.repair_output_degree[i][degree];""")
    graph = impl / "dual_update.cpp"
    replace(graph, "        size_t preserved = 0;",
            """        size_t preserved = 0;
        const size_t surviving_outgoing = candidates.size();
        size_t end_of_incoming = surviving_outgoing;""")
    replace(graph, "          if (options_.expanded_only_prefilter)\n            preserved = candidates.size();",
            """          end_of_incoming = candidates.size();
          if (options_.expanded_only_prefilter)
            preserved = candidates.size();""")
    replace(graph, "        std::vector<Edge> replacement;\n        if (options_.repair_plan_only)",
            """        if (counts && !options_.delete_prefilter) {
          std::unordered_set<uint32_t> unique;
          for (size_t i = 0; i < candidates.size(); ++i)
            if (candidates[i] != id && unique.insert(candidates[i]).second)
              ++stats.repair_origin[tier][i < surviving_outgoing ? 0 : i < end_of_incoming ? 1 : 2];
        }
        std::vector<Edge> replacement;
        if (options_.repair_plan_only)""")
    replace(graph, "          ++stats.repair_tier_nodes[tier];",
            """          ++stats.repair_tier_nodes[tier];
          ++stats.repair_output_degree[tier][replacement.size()];""")
    replace(driver, '        out << ",\\"steps\\":[";',
            """        out << ",\\"origins\\":";
        write_counts(out, work.repair_origin[tier]);
        out << ",\\"output_degree\\":";
        write_counts(out, work.repair_output_degree[tier]);
        out << ",\\"steps\\":[";""")
    replace(driver, "    std::vector<uint64_t> fingerprints(x.n);",
            """    std::vector<uint64_t> fingerprints(x.n);
    std::vector<uint64_t> query_expansions(x.n), query_pq_codes(x.n);""")
    replace(driver, "          const auto expanded = local.expanded;",
            """          const auto expanded = local.expanded;
          const auto codes = local.pq_evaluations;""")
    replace(driver, "          fingerprints[i] = hash;",
            """          fingerprints[i] = hash;
          query_expansions[i] = local.expanded - expanded;
          query_pq_codes[i] = local.pq_evaluations - codes;""")
    replace(driver, "    stats(report, work.io, pq_bytes);",
            """    if (!seconds) {
      auto write_vector = [&](const auto &values) {
        report << '[';
        for (size_t i = 0; i < values.size(); ++i)
          report << (i ? "," : "") << values[i];
        report << ']';
      };
      report << ",\\"per_query_expanded\\":";
      write_vector(query_expansions);
      report << ",\\"per_query_pq_codes\\":";
      write_vector(query_pq_codes);
    }
    stats(report, work.io, pq_bytes);""")


def shared_coordinate_layout(source):
    impl = source / "implementation"
    replace(impl / "dual_update.h", "    bool read_only_coordinates = false;",
            """    bool read_only_coordinates = false;
    uint32_t coordinate_tail_start = 0, coordinate_tail_position = 0;""")
    replace(impl / "dual_update.cpp", "    store_ = std::make_unique<PageStore>(",
            """    auto coordinate_capacity = pages(options_.max_points, coord_per_page_);
    if (options_.coordinate_tail_start) {
      const auto start = options_.coordinate_tail_start;
      const auto position = options_.coordinate_tail_position;
      require(options_.read_only_coordinates && options_.max_points == initial_ &&
                  start < initial_ && start % coord_per_page_ == 0 && position % coord_per_page_ == 0 &&
                  (position == start || position >= initial_),
              "invalid read-only coordinate segment map");
      const auto bytes = std::filesystem::file_size(dir + "/coordinates.pages");
      const auto last_slot = uint64_t(position) + initial_ - start - 1;
      require(bytes % page_bytes == 0 && last_slot < std::numeric_limits<uint32_t>::max() &&
                  last_slot / coord_per_page_ < bytes / page_bytes,
              "read-only coordinate segment outside the file");
      coordinate_capacity = bytes / page_bytes;
      for (uint32_t id = start; id < initial_; ++id)
        coordinate_loc_[id] = position + id - start;
    }
    store_ = std::make_unique<PageStore>(""")
    replace(impl / "dual_update.cpp", "pages(options_.max_points, coord_per_page_), pages(pq_capacity, pq_per_page_)",
            "coordinate_capacity, pages(pq_capacity, pq_per_page_)")
    driver = source / "dram_driver.cpp"
    replace(driver, '      } else if (flag == "--tags-in") {',
            """      } else if (flag == "--coordinate-tail") {
        const auto colon = value.find(':');
        ensure(colon != std::string::npos, "coordinate tail needs logical:physical slots");
        options.coordinate_tail_start = std::stoul(value.substr(0, colon));
        options.coordinate_tail_position = std::stoul(value.substr(colon + 1));
        ensure(options.coordinate_tail_start, "coordinate tail needs a positive logical start");
      } else if (flag == "--tags-in") {""")
    replace(driver, "    while (plan >> batch >> op >> first >> second) {",
            """    while (plan >> batch >> op >> first >> second) {
      ensure(!options.coordinate_tail_start || op == "query" || op == "query95",
             "shared coordinate segments are query-only");""")
    replace(driver, '    if (minimum_legal_depth)\n      report',
            """    report << ",\\"query_monotonic_begin\\":" << std::setprecision(16)
           << std::chrono::duration<double>(start.time_since_epoch()).count()
           << ",\\"query_monotonic_end\\":"
           << std::chrono::duration<double>(start.time_since_epoch()).count() + elapsed
           << std::setprecision(6);
    if (minimum_legal_depth)
      report""")


def compile_driver(args):
    source = args.output / "diagnostic-src"
    if not source.exists():
        setup(args.source, source)
        if args.shared_coordinates:
            shared_coordinate_layout(source)
    impl = source / "implementation"
    includes = [impl, args.repo / "include", args.repo / "include/tsl/include",
                args.repo / "third_party/liburing/src/include", args.blas / "include"]
    includes += [args.repo / "experiments" / module / "implementation" for module in
                 ("update-beam-v3-2026-11-17", "update-io-v2-2026-11-17", "update-basic-2026-11-16")]
    definitions = ("NDEBUG", "HVS_PROFILE_PHASES", "DELTA_PRUNING", "DYN_PIPE_WIDTH", "ENABLE_PQ_GEN",
                   "OVERLAP_INIT", "USE_AIO", "USE_AVX512", "REORDER_COMPUTE_PQ", "USE_TOPO_DISK")
    subprocess.run([
        str(args.compiler), "-std=gnu++17", "-Ofast", "-march=native", "-mtune=native", "-g",
        "-ftree-vectorize", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
        "-static-libstdc++", "-static-libgcc", "-fopenmp", "-fopenmp-simd",
        *["-D" + definition for definition in definitions], *["-I" + str(p) for p in includes],
        str(impl / "update_store.cpp"), str(impl / "deg_prune.cpp"), str(impl / "dual_update.cpp"),
        str(source / "dram_driver.cpp"), str(args.library),
        "-L" + str(args.blas / "lib"), "-Wl,-rpath," + str(args.blas / "lib"),
        "-laio", "-ljemalloc", "-lopenblas", "-pthread", "-o", str(args.output / "diagnostic-driver"),
    ], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "output", "repo", "blas", "library", "compiler"):
        p.add_argument(name, type=Path)
    p.add_argument("--shared-coordinates", action="store_true")
    compile_driver(p.parse_args())
