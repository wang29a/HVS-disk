#pragma once

#include "insert_io_trace.h"

namespace backlink_trace {
enum Outcome { append, full_prune, partial_prune, other, outcome_count };
inline thread_local Outcome outcome = other;
inline thread_local unsigned target = 0;
inline const char *names[] = {"append", "full_prune", "partial_prune", "other"};

struct Lane {
  uint64_t attempts[outcome_count] = {};
  uint64_t coordinate_reads[outcome_count] = {};
  uint64_t marks = 0;
  uint64_t kept_by_full_prune = 0;
  std::vector<bool> coordinate_pages;
  std::vector<bool> pruned_targets;
};

inline thread_local Lane *local = nullptr;
inline std::mutex mutex;
inline std::vector<std::unique_ptr<Lane>> lanes;

inline Lane &lane() {
  if (!local) {
    auto next = std::make_unique<Lane>();
    local = next.get();
    const std::lock_guard<std::mutex> guard(mutex);
    lanes.push_back(std::move(next));
  }
  return *local;
}

inline void mark(std::vector<bool> &bits, size_t id) {
  if (id >= bits.size())
    bits.resize(std::max(id + 1, 2 * bits.size()));
  bits[id] = true;
}

struct Row {
  Row() { outcome = other; }
  ~Row() {
    if (insert_io_trace::active) {
      auto &worker = lane();
      ++worker.attempts[outcome];
      if (outcome == full_prune || outcome == partial_prune)
        mark(worker.pruned_targets, target);
    }
    outcome = other;
  }
};

inline void reading(unsigned file, uint64_t page) {
  if (file == 1 && insert_io_trace::active && insert_io_trace::stage == insert_io_trace::backlink) {
    auto &worker = lane();
    ++worker.coordinate_reads[outcome];
    mark(worker.coordinate_pages, page);
  }
}

inline void merge(std::vector<bool> &target_bits, const std::vector<bool> &source_bits) {
  target_bits.resize(std::max(target_bits.size(), source_bits.size()));
  for (size_t i = 0; i < source_bits.size(); ++i)
    if (source_bits[i])
      target_bits[i] = true;
}

inline void finish(unsigned batch) {
  const auto *dir = std::getenv("HVS_INSERT_IO_TRACE_DIR");
  if (!dir)
    return;
  Lane total;
  for (auto &worker : lanes) {
    merge(total.coordinate_pages, worker->coordinate_pages);
    merge(total.pruned_targets, worker->pruned_targets);
    for (unsigned o = 0; o < outcome_count; ++o) {
      total.attempts[o] += worker->attempts[o];
      total.coordinate_reads[o] += worker->coordinate_reads[o];
    }
    total.marks += worker->marks;
    total.kept_by_full_prune += worker->kept_by_full_prune;
    *worker = Lane{};
  }
  std::ofstream out(std::string(dir) + "/backlinks-" + std::to_string(batch) + ".json");
  out << "{\"outcomes\":{";
  for (unsigned o = 0; o < outcome_count; ++o)
    out << (o ? "," : "") << "\"" << names[o] << "\":{\"attempts\":" << total.attempts[o]
        << ",\"coordinate_reads\":" << total.coordinate_reads[o] << "}";
  out << "},\"distinct_coordinate_pages\":"
      << std::count(total.coordinate_pages.begin(), total.coordinate_pages.end(), true)
      << ",\"distinct_prune_targets\":"
      << std::count(total.pruned_targets.begin(), total.pruned_targets.end(), true)
      << ",\"stale_marks_on_append\":" << total.marks
      << ",\"full_prune_retained_new_edge\":" << total.kept_by_full_prune << "}\n";
  if (!out)
    throw std::runtime_error("cannot persist backlink read summary");
}
} // namespace backlink_trace
