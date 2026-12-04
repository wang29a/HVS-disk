#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace insert_io_trace {
enum Stage { other, search, prune, backlink, refresh, repack, stage_count };
constexpr unsigned file_count = 3;
inline const char *stage_names[] = {"other", "search", "prune", "backlink", "refresh", "repack"};
inline const char *file_names[] = {"topology", "coordinates", "pq"};

struct Lane {
  uint64_t reads[stage_count][file_count] = {};
  uint64_t writes[stage_count][file_count] = {};
  std::array<std::vector<uint32_t>, file_count> reads_by_page;
  std::vector<uint8_t> backlink_topology_pages;
};

inline bool active = false;
inline Stage batch_stage = other;
inline thread_local Stage stage = other;
inline thread_local Lane *local = nullptr;
inline std::mutex lanes_mutex;
inline std::vector<std::unique_ptr<Lane>> lanes;

struct Scope {
  const Stage previous = stage;
  explicit Scope(Stage next) { stage = next; }
  ~Scope() { stage = previous; }
  void set(Stage next) const { stage = next; }
};

inline Lane &lane() {
  if (!local) {
    auto next = std::make_unique<Lane>();
    local = next.get();
    std::lock_guard<std::mutex> guard(lanes_mutex);
    lanes.push_back(std::move(next));
  }
  return *local;
}

inline void grow(std::vector<uint32_t> &v, size_t page) {
  if (page >= v.size())
    v.resize(std::max(page + 1, 2 * v.size()));
}

inline void read(unsigned file, uint64_t page) {
  if (!active)
    return;
  auto &worker = lane();
  ++worker.reads[batch_stage == other ? stage : batch_stage][file];
  auto &counts = worker.reads_by_page[file];
  grow(counts, page);
  ++counts[page];
}

inline void edit(unsigned file, uint64_t page) {
  if (!active)
    return;
  auto &worker = lane();
  const Stage current = batch_stage == other ? stage : batch_stage;
  ++worker.writes[current][file];
  if (current == backlink && file == 0) {
    auto &pages = worker.backlink_topology_pages;
    if (page >= pages.size())
      pages.resize(std::max<size_t>(page + 1, 2 * pages.size()));
    pages[page] = 1;
  }
}

inline void begin(Stage default_stage = other) {
  if (std::getenv("HVS_INSERT_IO_TRACE_DIR")) {
    if (active)
      throw std::runtime_error("overlapping logical I/O traces");
    for (auto &worker : lanes)
      *worker = Lane{};
    batch_stage = default_stage;
    active = true;
  }
}

inline void finish(const std::string &op, unsigned batch, uint64_t repack_pq_writes = 0) {
  if (!active)
    return;
  active = false;
  const auto prefix = std::string(std::getenv("HVS_INSERT_IO_TRACE_DIR")) + "/" + op + "-" + std::to_string(batch);
  std::array<std::vector<uint32_t>, file_count> total;
  std::vector<uint8_t> reverse;
  uint64_t read_stages[stage_count][file_count] = {}, writes[stage_count][file_count] = {};
  for (const auto &worker : lanes) {
    reverse.resize(std::max(reverse.size(), worker->backlink_topology_pages.size()));
    for (size_t i = 0; i < worker->backlink_topology_pages.size(); ++i)
      reverse[i] |= worker->backlink_topology_pages[i];
    for (unsigned f = 0; f < file_count; ++f) {
      const auto &part = worker->reads_by_page[f];
      total[f].resize(std::max(total[f].size(), part.size()));
      for (size_t i = 0; i < part.size(); ++i)
        total[f][i] += part[i];
      for (unsigned s = 0; s < stage_count; ++s) {
        read_stages[s][f] += worker->reads[s][f];
        writes[s][f] += worker->writes[s][f];
      }
    }
  }

  std::ofstream out(prefix + ".json");
  out << "{\"stages\":{";
  for (unsigned s = 0; s < stage_count; ++s) {
    out << (s ? "," : "") << "\"" << stage_names[s] << "\":{\"reads\":[";
    for (unsigned f = 0; f < file_count; ++f)
      out << (f ? "," : "") << read_stages[s][f];
    out << "],\"edit_requests\":[";
    for (unsigned f = 0; f < file_count; ++f)
      out << (f ? "," : "") << writes[s][f];
    out << "]}";
  }
  out << "},\"backlink_unique_topology_pages\":"
      << std::count(reverse.begin(), reverse.end(), 1)
      << ",\"repack_pq_write_page_equivalent\":" << repack_pq_writes << ",\"files\":{";
  for (unsigned f = 0; f < file_count; ++f) {
    auto &pages = total[f];
    while (!pages.empty() && !pages.back())
      pages.pop_back();
    std::map<uint32_t, uint64_t> hist;
    uint64_t hits = 0, distinct = 0, accounted = 0;
    for (const auto count : pages) {
      if (!count)
        continue;
      ++hist[count];
      hits += count;
      ++distinct;
    }
    for (unsigned s = 0; s < stage_count; ++s)
      accounted += read_stages[s][f];
    if (hits != accounted)
      throw std::runtime_error("logical read trace does not reconcile");
    std::ofstream raw(prefix + "-" + file_names[f] + ".u32", std::ios::binary);
    if (!pages.empty())
      raw.write(reinterpret_cast<const char *>(pages.data()), pages.size() * sizeof(uint32_t));
    if (!raw)
      throw std::runtime_error("cannot persist per-page counters");
    out << (f ? "," : "") << "\"" << file_names[f] << "\":{\"reads\":" << hits
        << ",\"unique\":" << distinct << ",\"repeat\":" << hits - distinct << ",\"histogram\":{";
    bool first = true;
    for (const auto &[count, occurrences] : hist) {
      out << (first ? "" : ",") << "\"" << count << "\":" << occurrences;
      first = false;
    }
    out << "}}";
  }
  out << "}}\n";
  if (!out)
    throw std::runtime_error("cannot persist insertion I/O summary");
}
} // namespace insert_io_trace
