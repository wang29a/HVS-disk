#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace placement_trace {
inline const char *directory = std::getenv("HVS_PQ_PLACEMENT_TRACE");
inline thread_local std::vector<uint32_t> codes;
inline thread_local bool capture = false;
inline std::atomic<unsigned> next_lane{0};
inline thread_local const unsigned lane = next_lane.fetch_add(1);

inline void begin() {
  capture = directory != nullptr;
  if (capture)
    codes.clear();
}

inline void code(uint32_t id) {
  if (capture)
    codes.push_back(id);
}

inline void finish(unsigned batch, unsigned alpha, unsigned depth) {
  if (!capture)
    return;
  capture = false;
  static thread_local std::ofstream out(
      std::string(directory) + "/queries-" + std::to_string(lane) + ".bin", std::ios::binary);
  const uint32_t header[] = {batch, alpha, depth, uint32_t(codes.size())};
  out.write(reinterpret_cast<const char *>(header), sizeof(header));
  out.write(reinterpret_cast<const char *>(codes.data()), codes.size() * sizeof(uint32_t));
  out.flush();
  if (!out)
    std::abort();
}

inline void anchor(uint32_t id, uint32_t nearest) {
  if (!directory)
    return;
  static thread_local std::ofstream out(
      std::string(directory) + "/insert-" + std::to_string(lane) + ".bin", std::ios::binary);
  const uint32_t row[] = {id, nearest};
  out.write(reinterpret_cast<const char *>(row), sizeof(row));
  out.flush();
  if (!out)
    std::abort();
}
} // namespace placement_trace
