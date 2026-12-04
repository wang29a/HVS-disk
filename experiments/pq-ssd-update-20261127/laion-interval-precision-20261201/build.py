"""Materialize and build an isolated executor with independent delete controls."""

import argparse
from pathlib import Path
import shutil
import sys


def replace(source, old, new):
    text = source.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError("frozen source anchor changed: {}: {}".format(source, old))
    source.write_text(text.replace(old, new), encoding="utf-8")


def materialize(args):
    sys.path.insert(0, str(args.helpers))
    from instrument import compile_driver

    source = args.output / "diagnostic-src"
    impl = source / "implementation"
    shutil.copytree(args.source / "implementation", impl)
    driver = source / "dram_driver.cpp"
    shutil.copyfile(args.source / driver.name, driver)

    header = impl / "dual_update.h"
    replace(header, "#include <mutex>", "#include <mutex>\n#include <optional>")
    replace(header, "    bool repair_stage_profile = false;",
            """    bool repair_stage_profile = false;
    bool repair_interval_profile = false;
    std::string repair_device_profile;
    std::optional<bool> active_delete;
    std::optional<unsigned> delete_interval_angle;
    bool uses_active_delete() const {
      return active_delete.value_or(acar_angle != 0);
    }
    unsigned repair_angle() const {
      return delete_interval_angle.value_or(acar_angle);
    }""")
    replace(header, "audit_topology(IOStats &stats, uint64_t *stale_edges = nullptr);",
            "audit_topology(IOStats &stats, uint64_t *stale_edges = nullptr, uint64_t *interval_width = nullptr);")
    replace(header, "PruneCounts *prune_counts = nullptr);",
            "PruneCounts *prune_counts = nullptr, std::optional<unsigned> repair_angle = {});")

    cpp = impl / "dual_update.cpp"
    for old, new in [
        ("!options.repair_expand_deleted_only || options.acar_angle", "!options.repair_expand_deleted_only || options.uses_active_delete()"),
        ("!options.repair_skip_incoming || options.acar_angle", "!options.repair_skip_incoming || options.uses_active_delete()"),
        ("(options.acar_angle && options.delete_prefilter)", "(options.uses_active_delete() && options.delete_prefilter)"),
        ("(options.acar_angle && options.exact_reprune && !options.repair_mixed", "(options.uses_active_delete() && options.exact_reprune && !options.repair_mixed"),
        ("if (options_.acar_angle && !options_.repair_skip_incoming)", "if (options_.uses_active_delete() && !options_.repair_skip_incoming)"),
        ("const bool active_repair = options_.acar_angle != 0;", "const bool active_repair = options_.uses_active_delete();"),
        ("options_.repair_entry_reuse && options_.acar_angle &&", "options_.repair_entry_reuse && active_repair &&"),
        ("    if (options_.acar_angle) {\n      refresh_repair_entries", "    if (active_repair) {\n      refresh_repair_entries"),
        ("PruneCounts *prune_counts) {", "PruneCounts *prune_counts, std::optional<unsigned> repair_angle) {"),
        ("distance, options_.acar_angle, prune_counts);", "distance, repair_angle.value_or(options_.acar_angle), prune_counts);"),
        ("mixed_distance ? &mixed_distance : nullptr, counts);",
         "mixed_distance ? &mixed_distance : nullptr, counts, options_.repair_angle());"),
    ]:
        replace(cpp, old, new)

    replace(cpp, "DualUpdate::audit_topology(IOStats &stats, uint64_t *stale_edges) {",
            """DualUpdate::audit_topology(IOStats &stats, uint64_t *stale_edges, uint64_t *interval_width) {
    if (interval_width)
      *interval_width = 0;""")
    replace(cpp, "          graph[id].push_back(row[i].id);",
            """          graph[id].push_back(row[i].id);
          if (interval_width) {
            const auto &range = row[i].ranges;
            *interval_width += range[1] - range[0] + range[3] - range[2];
          }""")

    replace(impl / "deg_prune.h", "    uint64_t candidates = 0, interval_solves = 0;",
            """    uint64_t candidates = 0, interval_solves = 0, interval_work_ns = 0;
    bool sample_interval_work = false;""")
    prune = impl / "deg_prune.cpp"
    replace(prune, "      const float ex = candidate.distance1, ey = candidate.distance2;",
            """      const bool sample = counts && counts->sample_interval_work;
      const auto begin = sample ? profile_now() : 0;
      uint64_t distance_ns = 0;
      const float ex = candidate.distance1, ey = candidate.distance2;""")
    replace(prune, "        const auto [dx, dy] = distance(peer.id_, candidate.id);",
            """        const auto distance_begin = sample ? profile_now() : 0;
        const auto [dx, dy] = distance(peer.id_, candidate.id);
        if (sample)
          distance_ns += profile_now() - distance_begin;""")
    replace(prune, "      if (width >= 0.1f)",
            """      if (sample)
        counts->interval_work_ns += profile_now() - begin - distance_ns;
      if (width >= 0.1f)""")
    replace(cpp, "        PruneCounts prune_counts;",
            """        PruneCounts prune_counts;
        prune_counts.sample_interval_work = options_.repair_interval_profile && id % 64 == 0;""")
    replace(cpp, "        if (counts) {\n          row_probe.take(steps[3]);",
            """        if (counts) {
          if (counts->sample_interval_work) {
            ++stats.repair_interval_samples;
            stats.repair_interval_sample_ns += counts->interval_work_ns;
          }
          row_probe.take(steps[3]);""")

    stats = impl / "update_store.h"
    replace(stats, "    uint64_t consolidate_repair_wall_ns = 0;",
            """    uint64_t consolidate_repair_wall_ns = 0;
    uint64_t repair_monotonic_begin_ns = 0, repair_monotonic_end_ns = 0;
    uint64_t repair_device_reads = 0, repair_device_read_sectors = 0, repair_device_io_ms = 0;
    uint64_t repair_interval_samples = 0, repair_interval_sample_ns = 0;
    uint64_t repair_incoming_plan_ns = 0, repair_incoming_rows_ns = 0;""")
    replace(impl / "update_store.cpp", "    repair_cpu_ns += worker.repair_cpu_ns;",
            """    repair_cpu_ns += worker.repair_cpu_ns;
    repair_interval_samples += worker.repair_interval_samples;
    repair_interval_sample_ns += worker.repair_interval_sample_ns;
    repair_incoming_rows_ns += worker.repair_incoming_rows_ns;""")
    replace(cpp, "      if (have_incoming) {\n        for (auto source : incoming_[id])",
            """      if (have_incoming) {
#ifdef HVS_PROFILE_PHASES
        ProfileScope incoming_timer(options_.repair_device_profile.empty() ? nullptr : &stats.repair_incoming_plan_ns);
#endif
        for (auto source : incoming_[id])""")
    replace(cpp, "          for (auto v : incoming_of(id)) {\n            if (!live(v) || v == id)",
            """          {
#ifdef HVS_PROFILE_PHASES
          ProfileScope incoming_timer(options_.repair_device_profile.empty() ? nullptr : &stats.repair_incoming_rows_ns);
#endif
          for (auto v : incoming_of(id)) {
            if (!live(v) || v == id)""")
    replace(cpp, "          if (options_.expanded_only_prefilter)\n            preserved = candidates.size();",
            """          }
          if (options_.expanded_only_prefilter)
            preserved = candidates.size();""")
    replace(cpp, "    const auto repair_start = profile_now();",
            """    const auto block_counts = [&]() {
      std::array<uint64_t, 11> result{};
      if (!options_.repair_device_profile.empty()) {
        std::ifstream in(options_.repair_device_profile);
        for (auto &number : result)
          require(bool(in >> number), "read repair device counters");
      }
      return result;
    };
    const auto device_before = block_counts();
    const auto repair_start = profile_now();
    stats.repair_monotonic_begin_ns = repair_start;""")
    replace(cpp, "    const auto repair_wall = profile_now() - repair_start;",
            """    stats.repair_monotonic_end_ns = profile_now();
    const auto device_after = block_counts();
    stats.repair_device_reads += device_after[0] - device_before[0];
    stats.repair_device_read_sectors += device_after[2] - device_before[2];
    stats.repair_device_io_ms += device_after[9] - device_before[9];
    const auto repair_wall = stats.repair_monotonic_end_ns - repair_start;""")

    replace(driver, "uint64_t *live_points = nullptr, uint64_t *zero_live = nullptr) {",
            """uint64_t *live_points = nullptr, uint64_t *zero_live = nullptr,
                 uint64_t *interval_width = nullptr) {""")
    replace(driver, "const auto graph = index.audit_topology(ignored, stale);",
            "const auto graph = index.audit_topology(ignored, stale, interval_width);")
    replace(driver, "        const bool incoming = options.acar_angle && !options.repair_skip_incoming;",
            "        const bool incoming = options.uses_active_delete() && !options.repair_skip_incoming;")
    replace(driver, """        uint64_t unreachable = 0, stale = 0, edges = 0, live = 0, zero = 0;
        audit(index, false, &unreachable, nullptr, nullptr, &stale, &edges, incoming, &live, &zero);""",
            """        uint64_t unreachable = 0, stale = 0, edges = 0, live = 0, zero = 0, interval_width = 0;
        audit(index, false, &unreachable, nullptr, nullptr, &stale, &edges, incoming, &live, &zero, &interval_width);""")
    replace(driver, '<< ",\\"incoming_checked\\":" << (incoming ? "true" : "false")',
            '<< ",\\"interval_width_sum\\":" << interval_width\n               << ",\\"incoming_checked\\":" << (incoming ? "true" : "false")')
    replace(driver, '      } else if (flag == "--tags-in") {',
            """      } else if (flag == "--delete-repair") {
        ensure(value == "fresh" || value == "active", "delete repair needs fresh or active");
        options.active_delete = value == "active";
      } else if (flag == "--delete-interval") {
        if (value == "deg") {
          options.delete_interval_angle = 0;
        } else {
          ensure(value.compare(0, 5, "acar:") == 0, "delete interval needs deg or acar:<angle>");
          const auto text = value.substr(5);
          size_t used;
          const auto angle = std::stoul(text, &used);
          ensure(used == text.size() && angle > 0 && angle <= 90, "delete ACAR angle outside (0,90]");
          options.delete_interval_angle = static_cast<unsigned>(angle);
        }
      } else if (flag == "--tags-in") {""")
    replace(driver, '      if (flag == "--steady-quality") {',
            """      if (flag == "--repair-interval-profile") {
        options.repair_interval_profile = true;
        continue;
      }
      if (flag == "--repair-device-profile") {
        ensure(std::string(argv[8]) != "-", "device profile needs block counters");
        options.repair_device_profile = argv[8];
        continue;
      }
      if (flag == "--steady-quality") {""")
    mark = '        << ",\\"repair_lock_ns\\":" << work.repair_lock_ns'
    replace(driver, mark, """
        << ",\\"repair_interval_samples\\":" << work.repair_interval_samples
        << ",\\"repair_interval_sample_ns\\":" << work.repair_interval_sample_ns
        << ",\\"repair_monotonic_begin_ns\\":" << work.repair_monotonic_begin_ns
        << ",\\"repair_monotonic_end_ns\\":" << work.repair_monotonic_end_ns
        << ",\\"repair_device_reads\\":" << work.repair_device_reads
        << ",\\"repair_device_read_sectors\\":" << work.repair_device_read_sectors
        << ",\\"repair_device_io_ms\\":" << work.repair_device_io_ms
        << ",\\"repair_incoming_plan_ns\\":" << work.repair_incoming_plan_ns
        << ",\\"repair_incoming_rows_ns\\":" << work.repair_incoming_rows_ns
""" + mark)
    args.shared_coordinates = False
    compile_driver(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "output", "repo", "blas", "library", "compiler", "helpers"):
        parser.add_argument(name, type=Path)
    materialize(parser.parse_args())
