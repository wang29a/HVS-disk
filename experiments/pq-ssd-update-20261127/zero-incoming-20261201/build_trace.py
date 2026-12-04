"""Build a diagnostic-only executor from the frozen failed campaign."""

import argparse
from pathlib import Path
import shutil
import sys


def replace(path, old, new):
    original = path.read_text(encoding="utf-8")
    if original.count(old) != 1:
        raise ValueError("frozen source anchor changed: " + str(path) + " " + old)
    path.write_text(original.replace(old, new), encoding="utf-8")


def instrument(source):
    impl = source / "implementation"
    (impl / "zero_incoming_trace.h").write_text("""#pragma once
#include <cstdint>
#include <vector>

namespace hvs_update {
  struct IncomingDominance {
    uint32_t peer;
    float lo, hi, dx, dy;
  };
  struct IncomingPrunePass {
    int layer;
    float width, candidate_x, candidate_y;
    std::vector<IncomingDominance> dominance;
  };
  struct IncomingBacklinkTrace {
    uint32_t target = 0, candidate = 0, old_degree = 0, ranked_degree = 0, final_degree = 0;
    bool repruned = false, raw_selected = false, final_selected = false, capacity_conflict = false;
    bool already_present = false;
    std::vector<IncomingPrunePass> passes;
  };
}
""", encoding="ascii")
    hdr = impl / "deg_prune.h"
    replace(hdr, '#include "neighbor.h"', '#include "neighbor.h"\n#include "zero_incoming_trace.h"')
    replace(hdr, "PruneCounts *counts = nullptr);",
            "PruneCounts *counts = nullptr, IncomingBacklinkTrace *trace = nullptr);")
    replace(hdr, "unsigned acar_angle);", "unsigned acar_angle, IncomingBacklinkTrace *trace = nullptr);")
    prune = impl / "deg_prune.cpp"
    replace(prune, "bool original_acar, PruneCounts *counts) {",
            "bool original_acar, PruneCounts *counts, IncomingBacklinkTrace *trace) {")
    replace(prune, "      std::vector<std::pair<float, float>> pruned;",
            """      std::vector<std::pair<float, float>> pruned;
      IncomingPrunePass *pass = nullptr;
      if (trace && trace->candidate == candidate.id) {
        trace->passes.push_back({layer, 0.f, ex, ey, {}});
        pass = &trace->passes.back();
      }""")
    replace(prune, """        if (interval.second > interval.first)
          intersection(peer.available_range, interval, pruned);""",
            """        if (interval.second > interval.first) {
          const auto size = pruned.size();
          intersection(peer.available_range, interval, pruned);
          if (pass)
            for (size_t i = size; i < pruned.size(); ++i)
              pass->dominance.push_back({peer.id_, pruned[i].first, pruned[i].second, dx, dy});
        }""")
    replace(prune, "      if (width >= 0.1f)",
            """      if (pass)
        pass->width = width;
      if (width >= 0.1f)""")
    replace(prune, "PruneCounts *counts) {\n    return prune_impl(std::move(pool), degree, distance, acar_angle, false, counts);",
            "PruneCounts *counts, IncomingBacklinkTrace *trace) {\n    return prune_impl(std::move(pool), degree, distance, acar_angle, false, counts, trace);")
    replace(prune, "unsigned acar_angle) {\n    return prune_impl(std::move(pool), degree, distance, acar_angle, true, nullptr);",
            "unsigned acar_angle, IncomingBacklinkTrace *trace) {\n    return prune_impl(std::move(pool), degree, distance, acar_angle, true, nullptr, trace);")

    header = impl / "dual_update.h"
    replace(header, "    bool repair_interval_profile = false;", """    bool repair_interval_profile = false;
    std::string zero_incoming_trace;
    uint64_t zero_incoming_trace_from = 0;""")
    replace(header, "std::optional<unsigned> repair_angle = {});",
            "std::optional<unsigned> repair_angle = {}, IncomingBacklinkTrace *backlink_trace = nullptr);")
    cpp = impl / "dual_update.cpp"
    replace(cpp, "std::optional<unsigned> repair_angle) {",
            "std::optional<unsigned> repair_angle, IncomingBacklinkTrace *backlink_trace) {")
    replace(cpp, "options_.degree, distance, active_angle)",
            "options_.degree, distance, active_angle, backlink_trace)")
    replace(cpp, "repair_angle.value_or(options_.acar_angle), prune_counts);",
            "repair_angle.value_or(options_.acar_angle), prune_counts, backlink_trace);")
    replace(cpp, """    for (const auto &group : groups) {
      modify_topology(group.first,""",
            """    const bool trace_zero = !options_.zero_incoming_trace.empty() && tag >= options_.zero_incoming_trace_from;
    std::vector<IncomingBacklinkTrace> reverse_trace;
    for (const auto &group : groups) {
      const size_t trace_prefix = reverse_trace.size();
      modify_topology(group.first,""")
    replace(cpp, """                      [&](unsigned char *page, DegreeChanges &undo) {
            for (auto target : group.second) {""",
            """                      [&](unsigned char *page, DegreeChanges &undo) {
            if (trace_zero)
              reverse_trace.resize(trace_prefix);
            for (auto target : group.second) {""")
    replace(cpp, """              auto candidates = ids(old);
              if (std::find(candidates.begin(), candidates.end(), id) != candidates.end())
                continue;""",
            """              IncomingBacklinkTrace *observed = nullptr;
              if (trace_zero) {
                reverse_trace.emplace_back();
                observed = &reverse_trace.back();
                observed->target = target;
                observed->candidate = id;
                observed->old_degree = old.size();
              }
              auto candidates = ids(old);
              if (std::find(candidates.begin(), candidates.end(), id) != candidates.end()) {
                if (observed) {
                  observed->already_present = true;
                  observed->final_selected = true;
                }
                continue;
              }""")
    replace(cpp, """                  ranked = select(target, candidates, options_.exact_reprune, context, stored, nullptr,
                                  native_reverse);""",
            """                  ranked = select(target, candidates, options_.exact_reprune, context, stored, nullptr,
                                  native_reverse, false, nullptr, nullptr, {}, observed);""")
    replace(cpp, "                ++transaction_counters().reverse_reprunes;",
            """                if (observed) {
                  observed->repruned = true;
                  observed->raw_selected = std::any_of(ranked.begin(), ranked.end(), [=](const Edge &e) { return e.id == id; });
                  observed->final_selected = std::find(protected_row.ids.begin(), protected_row.ids.end(), id) != protected_row.ids.end();
                  observed->ranked_degree = ranked.size();
                  observed->final_degree = protected_row.ids.size();
                  observed->capacity_conflict = protected_row.capacity_conflict;
                }
                ++transaction_counters().reverse_reprunes;""")
    replace(cpp, """              if (options_.deferred_backlinks && n < options_.degree) {
                backlink.ranges""",
            """              if (options_.deferred_backlinks && n < options_.degree) {
                if (observed)
                  observed->final_selected = true;
                backlink.ranges""")
    replace(cpp, """              } else {
                old.push_back(backlink);
                replace_neighbors(page, target, old, undo);
              }""",
            """              } else {
                if (observed)
                  observed->final_selected = true;
                old.push_back(backlink);
                replace_neighbors(page, target, old, undo);
              }""")
    replace(cpp, "    require(!protecting || ledger_.count(id) > 0,",
            r"""    const auto observed_incoming = ledger_.count(id);
    if (trace_zero && protecting && !observed_incoming) {
      static std::mutex trace_mutex;
      std::lock_guard<std::mutex> serialize(trace_mutex);
      std::ofstream log(options_.zero_incoming_trace, std::ios::app);
      log << std::setprecision(9) << "{\"id\":" << id << ",\"tag\":" << tag << ",\"outgoing\":[";
      for (size_t i = 0; i < selected.size(); ++i)
        log << (i ? "," : "") << "[" << selected[i].id << "," << selected[i].distance.first
            << "," << selected[i].distance.second << "]";
      log << "],\"reverse\":[";
      for (size_t i = 0; i < reverse_trace.size(); ++i) {
        const auto &r = reverse_trace[i];
        log << (i ? "," : "") << "{\"target\":" << r.target << ",\"old_degree\":" << r.old_degree
            << ",\"ranked_degree\":" << r.ranked_degree << ",\"final_degree\":" << r.final_degree
            << ",\"repruned\":" << r.repruned << ",\"raw_selected\":" << r.raw_selected
            << ",\"final_selected\":" << r.final_selected << ",\"capacity_conflict\":" << r.capacity_conflict
            << ",\"already_present\":" << r.already_present << ",\"passes\":[";
        for (size_t j = 0; j < r.passes.size(); ++j) {
          const auto &s = r.passes[j];
          log << (j ? "," : "") << "{\"layer\":" << s.layer << ",\"width\":" << s.width
              << ",\"candidate\":[" << s.candidate_x << "," << s.candidate_y << "],\"dominance\":[";
          for (size_t k = 0; k < s.dominance.size(); ++k) {
            const auto &d = s.dominance[k];
            log << (k ? "," : "") << "[" << d.peer << "," << d.lo << "," << d.hi
                << "," << d.dx << "," << d.dy << "]";
          }
          log << "]}";
        }
        log << "]}";
      }
      log << "],\"visible_round_tags\":[";
      {
        std::lock_guard<std::mutex> tags_guard(tag_mutex_);
        bool comma = false;
        for (uint32_t candidate = options_.zero_incoming_trace_from; candidate < allocated(); ++candidate)
          if (committed_.test(candidate) && !deleted_.test(candidate)) {
            log << (comma ? "," : "") << tags_[candidate];
            comma = true;
          }
      }
      log << "]}\n" << std::flush;
      require(bool(log), "zero-incoming trace write failed");
    }
    require(!protecting || observed_incoming > 0,""")
    driver = source / "dram_driver.cpp"
    replace(driver, '      } else if (flag == "--tags-in") {',
            """      } else if (flag == "--zero-incoming-trace") {
        options.zero_incoming_trace = value;
      } else if (flag == "--zero-incoming-trace-from") {
        options.zero_incoming_trace_from = std::stoull(value);
      } else if (flag == "--tags-in") {""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("frozen_source", "output", "repo", "blas", "library", "compiler", "helpers"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.helpers))
    from instrument import compile_driver
    target = args.output / "diagnostic-src"
    shutil.copytree(args.frozen_source, target)
    instrument(target)
    compile_driver(args)
